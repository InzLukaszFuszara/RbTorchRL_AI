# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Deterministyczna polityka: zapisuje wynik sieci jako akcję.
    class Actor < TensorDictModule
      # Specyfikacja akcji albo nil.
      attr_reader :spec

      # spec: sprowadza akcje do dziedziny.
      def initialize(network, in_keys: [:observation], out_keys: [:action], spec: nil)
        super(network, in_keys: in_keys, out_keys: out_keys)
        @spec = spec
      end

      private

      def write(dict, outputs)
        super(dict, spec ? [spec.to(outputs.first.device).project(outputs.first), *outputs.drop(1)] : outputs)
      end
    end

    # Sieć wartości stanu, a dla in_keys z akcją – wartości pary stan i akcja.
    class ValueOperator < TensorDictModule
      def initialize(network, in_keys: [:observation], out_keys: nil)
        keys = Keys.list(in_keys)
        super(network, in_keys: keys,
                       out_keys: out_keys || [keys.include?(:action) ? :state_action_value : :state_value])
      end
    end

    # Polityka losowa: moduł wyznacza parametry rozkładu, z którego pochodzi akcja.
    #
    #   net = TensorDictModule.new(network, in_keys: [:observation], out_keys: %i[loc scale])
    #   actor = ProbabilisticActor.new(net, in_keys: %i[loc scale], distribution_class: Distributions::TanhNormal,
    #                                  return_log_prob: true)
    class ProbabilisticActor
      include ModuleState

      # Moduł parametrów, specyfikacja akcji, klasa rozkładu oraz wpisy parametrów, akcji i logarytmu
      # prawdopodobieństwa.
      attr_reader :param_module, :param_keys, :action_key, :log_prob_key, :spec, :distribution_class

      # in_keys to wpisy z parametrami rozkładu; nazwa wpisu jest nazwą argumentu konstruktora.
      # Hash { wpis => argument } podaje nazwy jawnie.
      def initialize(param_module, in_keys:, distribution_class:, distribution_options: {}, out_key: :action,
                     return_log_prob: false, log_prob_key: nil, spec: nil)
        @param_module = param_module
        @param_keys = in_keys.is_a?(Hash) ? in_keys : Keys.list(in_keys).to_h { |key| [key, Array(key).last] }
        @distribution_class = distribution_class
        @distribution_options = distribution_options
        @action_key = Keys.unravel(out_key)
        @return_log_prob = return_log_prob
        *group, name = Array(@action_key)
        @log_prob_key = Keys.unravel(log_prob_key || [*group, :"#{name}_log_prob"])
        @spec = spec
      end

      def networks
        param_module.networks
      end

      def in_keys
        (param_module.in_keys + param_keys.keys - param_module.out_keys).uniq
      end

      def out_keys
        [*param_module.out_keys, action_key, *(log_prob_key if @return_log_prob)]
      end

      # Zapisuje akcję wybraną zgodnie z Modules.exploration_type.
      def call(dict)
        distribution = dist_from_params(param_module.call(dict))
        action = distribution.sample_as(Modules.exploration_type)
        dict.set(log_prob_key, distribution.log_prob(action)) if @return_log_prob
        dict.set(action_key, action)
      end
      alias forward call

      # Rozkład akcji dla słownika, bez jego zmiany.
      def dist(dict)
        dist_from_params(param_module.call(dict.clone(recurse: false)))
      end

      # Rozkład na podstawie parametrów zapisanych w słowniku.
      def dist_from_params(dict)
        distribution_class.new(**param_keys.to_h { |key, name| [name, dict.get(key)] }, **@distribution_options)
      end

      def deep_copy
        dup.tap { |copy| copy.instance_variable_set(:@param_module, Modules.deep_copy(param_module)) }
      end
    end

    # Polityka zachłanna względem wartości akcji.
    #
    # Zapisuje :action_value, :action i :chosen_action_value. action_space to :one_hot albo :categorical.
    class QValueActor < TensorDictModule
      ACTION_SPACES = %i[one_hot categorical].freeze

      # Rodzaj akcji (:categorical albo :one_hot) i wpis z maską dozwolonych akcji.
      attr_reader :action_space, :action_mask_key

      # spec: ustala action_space. action_mask_key: wpis bool z dozwolonymi akcjami. out_keys: inne nazwy wyników
      # w tej samej kolejności, np. we wpisie grupy agentów.
      def initialize(network, in_keys: [:observation], action_space: nil, spec: nil, action_mask_key: nil,
                     out_keys: %i[action_value action chosen_action_value])
        super(network, in_keys: in_keys, out_keys: out_keys)
        @action_space = action_space || QValueActor.action_space_of(spec)
        @action_mask_key = action_mask_key
        return if ACTION_SPACES.include?(@action_space)

        raise ArgumentError, "Unknown action space #{@action_space.inspect}, expected one of #{ACTION_SPACES.inspect}"
      end

      # Rodzaj akcji wynikający ze specyfikacji.
      def self.action_space_of(spec)
        case spec
        when Data::OneHot then :one_hot
        when Data::Categorical then :categorical
        else raise ArgumentError, 'Pass action_space or a OneHot or Categorical spec'
        end
      end

      def call(dict)
        values = evaluate(dict)
        index = allowed(dict, values).argmax(-1)
        action = action_space == :one_hot ? one_hot(index, values) : index
        write(dict, [values, action, values.gather(-1, index.unsqueeze(-1))])
      end
      alias forward call

      private

      # Wartości akcji po zastosowaniu maski.
      def allowed(dict, values)
        action_mask_key ? values.masked_fill(~dict.get(action_mask_key), -Float::INFINITY) : values
      end

      def one_hot(index, values)
        T.one_hot(index, values.size(-1)).to(:bool)
      end
    end

    # Polityka zachłanna dla sieci zwracającej rozkład wartości każdej akcji (C51).
    #
    # Wynik sieci ma kształt [*wsad, atomy, akcje], np. MLP z out_features: [51, 4]. Wpis :action_value
    # zawiera logarytmy prawdopodobieństw atomów.
    class DistributionalQValueActor < QValueActor
      # Punkty rozkładu wartości.
      attr_reader :support

      # support: rosnące, równo oddalone wartości atomów, np. T.linspace(-10, 10, 51).
      def initialize(network, support:, **options)
        super(network, **options)
        @out_keys = %i[action_value action]
        @support = Ops.as_tensor(support).to(:float32)
      end

      def call(dict)
        dict.set(:action_value, T.log_softmax(evaluate(dict), -2))
        index = expected(dict).argmax(-1)
        dict.set(:action, action_space == :one_hot ? one_hot(index, dict.get(:action_value)) : index)
      end
      alias forward call

      # Numery akcji zapisanych w postaci action_space.
      def action_index(action)
        action_space == :one_hot ? action.to(:int64).argmax(-1) : action
      end

      private

      # Wartości oczekiwane akcji, z maską.
      def expected(dict)
        probabilities = dict.get(:action_value).exp
        @support = Ops.on(support, probabilities)
        values = (probabilities * support.unsqueeze(-1)).sum([-2])
        action_mask_key ? values.masked_fill(~dict.get(action_mask_key), -Float::INFINITY) : values
      end
    end
  end
end
