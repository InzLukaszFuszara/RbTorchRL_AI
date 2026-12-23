# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Włącza tryb sekwencji modułów rekurencyjnych na czas call.
    module SequenceMode
      def call(...)
        Modules.with_recurrent_mode(true) { super }
      end
    end
    private_constant :SequenceMode

    # Klasa bazowa funkcji straty.
    #
    # call(dict) zwraca TensorDict: wpisy loss_* podlegają optymalizacji, pozostałe są miarami.
    #
    #   losses = loss.call(batch)
    #   loss.total(losses).backward
    class LossModule
      # Domyślne hiperparametry estymatorów wartości.
      ESTIMATOR_DEFAULTS = { td0: { gamma: 0.99 }, td1: { gamma: 0.99 }, td_lambda: { gamma: 0.99, lmbda: 0.95 },
                             gae: { gamma: 0.99, lmbda: 0.95 },
                             multi_agent_gae: { gamma: 0.99, lmbda: 0.95 }, vtrace: { gamma: 0.99 } }.freeze
      DEFAULT_KEYS = { action: :action, reward: :reward, done: :done, terminated: :terminated,
                       priority: :td_error, priority_weight: :priority_weight }.freeze

      # Sposób łączenia próbek, nazwy używanych wpisów i pary sieci uczonych i docelowych.
      attr_reader :reduction, :tensor_keys, :target_pairs

      # reduction: :mean, :sum albo :none (strata każdej próbki).
      def initialize(reduction: :mean)
        unless %i[none mean sum].include?(reduction)
          raise ArgumentError, "Unknown reduction #{reduction.inspect}, expected :none, :mean or :sum"
        end

        @reduction = reduction
        @tensor_keys = default_keys.dup
        @target_pairs = []
        @value_estimator = nil
      end

      # Funkcje straty przetwarzają sieci rekurencyjne na całych sekwencjach.
      def self.inherited(subclass)
        super
        subclass.prepend(SequenceMode)
      end

      # Zmienia nazwy używanych wpisów, np. set_keys(reward: :shaped_reward).
      def set_keys(**keys)
        unknown = keys.keys - tensor_keys.keys
        raise ArgumentError, "Unknown keys #{unknown.inspect}, expected #{tensor_keys.keys.inspect}" if unknown.any?

        tensor_keys.merge!(keys)
        @value_estimator&.set_keys(**estimator_keys)
        self
      end

      def call(_dict)
        raise NotImplementedError, "#{self.class} must define call"
      end

      # Suma wpisów loss_*.
      def total(losses)
        losses.keys.select { |key| key.start_with?('loss_') || key == :loss }.map { |key| losses.get(key) }.inject(:+)
      end

      # Uczone sieci. Definiuje podklasa.
      def networks
        []
      end

      # Parametry do optymalizacji, bez sieci docelowych. Część wspólna aktora i krytyka jest liczona raz.
      def parameters
        networks.flat_map(&:networks).uniq(&:object_id).flat_map(&:parameters)
      end

      # Urządzenie wag. Sieci przenosi się na nie przed utworzeniem straty.
      def device
        networks.flat_map(&:networks).filter_map { |network| network.parameters.first&.device }.first || 'cpu'
      end

      # Wybiera estymator celu: nazwę z VALUE_ESTIMATORS, klasę albo gotowy obiekt.
      #
      #   loss.make_value_estimator(:td_lambda, gamma: 0.98, lmbda: 0.9)
      def make_value_estimator(type = default_estimator, **options)
        @value_estimator = type.is_a?(ValueEstimator) ? type : build_estimator(type, options)
        @value_estimator.set_keys(**estimator_keys)
        self
      end

      # Estymator celu; bez make_value_estimator jest domyślny dla danej straty.
      def value_estimator
        make_value_estimator unless @value_estimator
        @value_estimator
      end

      # Wagi sieci uczonych i docelowych.
      def state_dict
        stateful.each_with_index.with_object(TensorDict.new) do |(network, index), result|
          result.set(:"part#{index}", network.state_dict)
        end
      end

      def load_state_dict(state)
        stateful.each_with_index { |network, index| network.load_state_dict(state.get(:"part#{index}")) }
        self
      end

      private

      def default_keys = DEFAULT_KEYS
      def default_estimator = :td0

      # Sieć przekazywana do estymatora; nil oznacza, że strata sama podaje wartość następnego stanu.
      def estimator_network = nil

      def estimator_keys
        tensor_keys.slice(:advantage, :value_target, :value, :reward, :done, :terminated, :sample_log_prob)
      end

      def build_estimator(type, options)
        name = type.is_a?(Class) ? VALUE_ESTIMATORS.key(type) : type
        klass = if type.is_a?(Class)
                  type
                else
                  VALUE_ESTIMATORS.fetch(type) do
                    raise ArgumentError,
                          "Unknown value estimator #{type.inspect}, expected #{VALUE_ESTIMATORS.keys.inspect}"
                  end
                end
        klass.new(value_network: estimator_network, **ESTIMATOR_DEFAULTS.fetch(name, {}), **options)
      end

      def stateful
        networks + target_pairs.map(&:last)
      end

      # Tworzy sieć docelową bez gradientu i zapisuje parę dla obiektów aktualizujących.
      def create_target(network)
        target = Modules.deep_copy(network)
        target.parameters.each { |parameter| parameter.set_requires_grad(false) }
        target_pairs << [network, target]
        target
      end

      # Kilka niezależnie zainicjowanych sieci; tablica gotowych sieci pozostaje bez zmian.
      def ensemble(network, count)
        return network if network.is_a?(Array)

        [network] + Array.new(count - 1) do
          Modules.deep_copy(network).tap { |copy| copy.networks.each { |part| Modules.reset_parameters(part) } }
        end
      end

      # Wartości key wszystkich sieci: [liczba sieci, *wsad, ...].
      def evaluate(networks, dict, key)
        T.stack(networks.map { |network| network.call(dict.clone(recurse: false)).get(key) }, 0)
      end

      def reduce(loss, dict = nil)
        Objectives.reduce(loss, reduction, weights: dict&.get(tensor_keys[:priority_weight], nil))
      end

      # Średnie i strumienie strat jako TensorDict bez wsadu.
      def output(**entries)
        TensorDict.new(entries)
      end
    end
  end
end
