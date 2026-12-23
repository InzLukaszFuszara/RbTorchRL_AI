# frozen_string_literal: true

require 'forwardable'

module RbTorchRLAI
  module Modules
    # Wspólne operacje modułów pracujących na TensorDict: parametry, tryb pracy i zapis stanu.
    module ModuleState
      # Moduły Nn::Module, z których składa się obiekt.
      def networks
        []
      end

      # Sieć użyta w kilku miejscach jest liczona raz.
      def parameters
        networks.uniq(&:object_id).flat_map(&:parameters)
      end

      # Przenosi wagi na podane urządzenie, np. 'cuda'. Zrób to przed utworzeniem funkcji straty.
      def to(device)
        networks.uniq(&:object_id).each { |network| network.to(device.to_s) }
        self
      end

      # Moduły eksploracji wewnątrz obiektu.
      def explorations = []

      # Włącza tryb uczenia, a przy enabled: false tryb oceny.
      def train(enabled: true)
        networks.each { |network| network.train(enabled) }
        self
      end

      # Włącza tryb oceny.
      def eval
        train(enabled: false)
      end

      # Wagi i bufory jako TensorDict (kopie).
      def state_dict
        networks.each_with_index.with_object(TensorDict.new) do |(network, index), result|
          state_of(network).each { |name, tensor| result.set([:"net#{index}", name], tensor.detach.clone) }
        end
      end

      def load_state_dict(state)
        T::NoGradGuard.new do
          networks.each_with_index do |network, index|
            state_of(network).each { |name, tensor| tensor.copy_(state.get([:"net#{index}", name])) }
          end
        end
        self
      end

      private

      def state_of(network)
        network.named_parameters.to_a + network.named_buffers.to_a
      end
    end

    # Wywołuje sieć na wpisach in_keys i zapisuje wynik we wpisach out_keys.
    #
    #   network = MLP.new(in_features: 3, out_features: 1)
    #   policy = TensorDictModule.new(network, in_keys: [:observation], out_keys: [:action])
    #   policy.call(env.reset)[:action]
    class TensorDictModule
      include ModuleState

      # Sieć albo inny obiekt z metodą call.
      attr_reader :network, :in_keys, :out_keys

      # network to Nn::Module albo Proc. Kilka wyników zwraca się jako tablicę.
      def initialize(network, in_keys:, out_keys:)
        @network = network
        @in_keys = Keys.list(in_keys)
        @out_keys = Keys.list(out_keys)
      end

      def networks
        network.is_a?(T::Nn::Module) ? [network] : []
      end

      # Dodaje wyniki do słownika i go zwraca.
      def call(dict)
        outputs = evaluate(dict)
        write(dict, outputs.is_a?(Array) ? outputs : [outputs])
      end
      alias forward call

      # Kopia z niezależnymi wagami.
      def deep_copy
        dup.tap { |copy| copy.instance_variable_set(:@network, Modules.deep_copy(network)) if networks.any? }
      end

      private

      # Wynik sieci dla wpisów in_keys.
      def evaluate(dict)
        inputs = in_keys.map { |key| dict.get(key) }
        network.is_a?(T::Nn::Module) ? network.forward(*inputs) : network.call(*inputs)
      end

      def write(dict, outputs)
        unless outputs.size == out_keys.size
          raise ArgumentError, "The network returned #{outputs.size} tensors for out_keys #{out_keys.inspect}"
        end

        out_keys.zip(outputs) { |key, value| dict.set(key, value) }
        dict
      end
    end

    # Wykonuje moduły po kolei. Jeśli ostatni jest polityką zachłanną, np. QValueActor, całość może być siecią
    # funkcji straty DQN.
    class TensorDictSequential
      extend Forwardable
      include ModuleState

      # Moduły w kolejności wywołania.
      attr_reader :modules

      # Opis akcji ostatniego modułu.
      def_delegators :last_module, :action_space, :support, :action_index

      def initialize(*modules)
        @modules = modules.flatten
      end

      def networks
        modules.flat_map { |item| item.respond_to?(:networks) ? item.networks : [] }
      end

      def explorations
        modules.flat_map { |item| item.respond_to?(:explorations) ? item.explorations : [] }
      end

      # Klucze potrzebne na wejściu: bez wyników wcześniejszych modułów.
      def in_keys
        modules.each_with_object([[], []]) do |item, (needed, produced)|
          needed.concat(item.in_keys - produced)
          produced.concat(item.out_keys)
        end.first.uniq
      end

      def out_keys
        modules.flat_map(&:out_keys).uniq
      end

      def call(dict)
        modules.inject(dict) { |result, item| item.call(result) }
      end
      alias forward call

      # Rozkład ostatniego modułu probabilistycznego.
      def dist(dict)
        *previous, last = modules
        raise NoMethodError, "#{last.class} has no distribution" unless last.respond_to?(:dist)

        last.dist(previous.inject(dict.clone(recurse: false)) { |result, item| item.call(result) })
      end

      def deep_copy
        self.class.allocate.tap do |copy|
          copy.instance_variable_set(:@modules, modules.map { |item| Modules.deep_copy(item) })
        end
      end

      private

      def last_module = modules.last
    end
  end
end
