# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Wyznacza wpisy :advantage i :value_target na podstawie sieci wartości i nagród.
    #
    # Czas jest ostatnim wymiarem wsadu słownika. Bez sieci używane są wpisy :state_value
    # i [:next, :state_value].
    class ValueEstimator
      DEFAULT_KEYS = { advantage: :advantage, value_target: :value_target, value: :state_value, reward: :reward,
                       done: :done, terminated: :terminated, steps_to_next_obs: :steps_to_next_obs,
                       sample_log_prob: :action_log_prob }.freeze

      # Współczynnik dyskontowania, sieć wartości i nazwy używanych wpisów.
      attr_reader :gamma, :value_network, :tensor_keys

      # average: normalizuje przewagę. differentiable: przepuszcza gradient przez wartości.
      def initialize(gamma:, value_network: nil, average: false, differentiable: false, keys: {})
        @gamma = gamma
        @value_network = value_network
        @average = average
        @differentiable = differentiable
        @tensor_keys = DEFAULT_KEYS.dup
        set_keys(**keys)
      end

      # Zmienia nazwy używanych wpisów.
      def set_keys(**keys)
        unknown = keys.keys - tensor_keys.keys
        raise ArgumentError, "Unknown keys #{unknown.inspect}, expected #{tensor_keys.keys.inspect}" if unknown.any?

        tensor_keys.merge!(keys)
        self
      end

      # Dodaje do słownika wartości stanów, przewagę i cel. target_network: liczy wartość następnego stanu.
      def call(dict, target_network: nil)
        guarded do
          write_values(dict, target_network || value_network) if value_network
          value = dict.get(tensor_keys[:value])
          advantage, target = estimate(value, signals(dict, dict.get([:next, tensor_keys[:value]])))
          advantage = standardize(advantage) if @average
          dict.set(tensor_keys[:advantage], advantage).set(tensor_keys[:value_target], target)
        end
      end

      # Sam cel dla sieci wartości, bez zmiany słownika.
      def value_estimate(dict, target_network: nil, next_value: nil)
        guarded do
          next_value ||= following_value(dict, target_network || value_network)
          target_for(dict, signals(dict, next_value))
        end
      end

      private

      Signals = Struct.new(:gamma, :next_value, :reward, :done, :terminated)
      private_constant :Signals

      # Cel na podstawie Signals. Definiuje podklasa.
      def returns(_signals)
        raise NotImplementedError, "#{self.class} must define returns"
      end

      def estimate(value, signals)
        target = returns(signals)
        [target - value, target]
      end

      def target_for(_dict, signals)
        returns(signals)
      end

      def standardize(advantage) = Objectives.standardize(advantage, eps: 1e-4)

      def guarded(&block)
        Modules.with_recurrent_mode(true) do
          @differentiable ? block.call : T::NoGradGuard.new(&block)
        end
      end

      def write_values(dict, target_network)
        dict.set(tensor_keys[:value], value_of(value_network, dict))
        dict.set([:next, tensor_keys[:value]], following_value(dict, target_network).detach)
      end

      def following_value(dict, network)
        return dict.get([:next, tensor_keys[:value]]) unless network

        value_of(network, Objectives.next_states(dict))
      end

      def value_of(network, dict)
        network.call(dict.clone(recurse: false)).get(tensor_keys[:value])
      end

      def signals(dict, next_value)
        following = dict.get(:next)
        done = following.get(tensor_keys[:done])
        reward = following.get(tensor_keys[:reward])
        Signals.new(discount(dict, reward), next_value, reward, done, following.get(tensor_keys[:terminated], done))
      end

      # Po transformacji MultiStep nagroda obejmuje kilka kroków.
      def discount(dict, reward)
        steps = dict.get(tensor_keys[:steps_to_next_obs], nil)
        steps ? T.pow(gamma, steps.reshape(reward.sizes)).to(reward.dtype) : gamma
      end
    end

    # Cel jednokrokowy.
    class TD0Estimator < ValueEstimator
      private

      def returns(signals)
        ValueFunctional.td0_return_estimate(signals.gamma, signals.next_value, signals.reward, signals.terminated)
      end
    end

    # Cel z sumą nagród do końca trajektorii.
    class TD1Estimator < ValueEstimator
      private

      def returns(signals)
        ValueFunctional.td1_return_estimate(*signals.to_a)
      end
    end

    # Cel TD(lambda).
    class TDLambdaEstimator < ValueEstimator
      # Waga dłuższych sum nagród, od 0 do 1.
      attr_reader :lmbda

      def initialize(gamma:, lmbda:, **options)
        super(gamma: gamma, **options)
        @lmbda = lmbda
      end

      private

      def returns(signals)
        ValueFunctional.td_lambda_return_estimate(signals.gamma, lmbda, *signals.to_a.drop(1))
      end
    end

    # Uogólniony estymator przewagi (Schulman i in., GAE).
    class GAE < ValueEstimator
      # Waga dłuższych sum nagród, od 0 do 1.
      attr_reader :lmbda

      def initialize(gamma:, lmbda:, **options)
        super(gamma: gamma, **options)
        @lmbda = lmbda
      end

      private

      def estimate(value, signals)
        ValueFunctional.generalized_advantage_estimate(signals.gamma, lmbda, value, *signals.to_a.drop(1))
      end

      def target_for(dict, signals)
        value = value_network ? value_of(value_network, dict) : dict.get(tensor_keys[:value])
        estimate(value, signals).last
      end
    end

    # GAE dla wielu agentów. Wartości mają kształt [*wsad, czas, agenci, 1].
    #
    # Nagroda i :done mogą być wspólne, o kształcie [*wsad, czas, 1], albo osobne dla każdego agenta.
    class MultiAgentGAE < GAE
      private

      def estimate(value, signals)
        shared = signals.to_a.drop(1).map { |signal| signal.dim == value.dim ? signal : per_agent(signal, value) }
        gamma = signals.gamma
        gamma = per_agent(gamma, value) if gamma.is_a?(T::Tensor) && gamma.dim < value.dim
        ValueFunctional.generalized_advantage_estimate(gamma, lmbda, value, *shared, time_dim: -3)
      end

      def per_agent(tensor, value) = tensor.unsqueeze(-2).expand(value.sizes)

      def standardize(advantage) = Objectives.standardize(advantage, eps: 1e-4, exclude_dims: [-2])
    end

    # V-trace dla danych zebranych przez starszą politykę. Wymaga wpisu z logarytmem prawdopodobieństwa akcji.
    class VTrace < ValueEstimator
      # Polityka, dla której liczona jest wartość.
      attr_reader :actor

      # actor: bieżąca polityka z metodą dist.
      def initialize(gamma:, actor:, rho_thresh: 1.0, c_thresh: 1.0, action_key: :action, **options)
        super(gamma: gamma, **options)
        @actor = actor
        @limits = { rho_thresh: rho_thresh, c_thresh: c_thresh }
        @action_key = action_key
      end

      def call(dict, target_network: nil)
        guarded { @log_probs = log_probs(dict) }
        super
      end

      def value_estimate(dict, target_network: nil, **)
        call(dict.clone(recurse: false), target_network: target_network).get(tensor_keys[:value_target])
      end

      private

      def estimate(value, signals)
        ValueFunctional.vtrace_advantage_estimate(signals.gamma, *@log_probs, value, *signals.to_a.drop(1), **@limits)
      end

      def log_probs(dict)
        current = actor.dist(dict).log_prob(dict.get(@action_key))
        [current, dict.get(tensor_keys[:sample_log_prob])].map { |value| value.unsqueeze(-1) }
      end
    end

    # Klasy estymatorów według nazwy.
    VALUE_ESTIMATORS = { td0: TD0Estimator, td1: TD1Estimator, td_lambda: TDLambdaEstimator, gae: GAE,
                         multi_agent_gae: MultiAgentGAE,
                         vtrace: VTrace }.freeze
  end
end
