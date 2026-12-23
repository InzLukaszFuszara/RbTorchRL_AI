# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Łączy wartości akcji agentów [*wsad, agenci, 1] w jedną wartość zespołu [*wsad, 1].
    class Mixer < T::Nn::Module
      extend Rebuildable

      # Liczba agentów.
      attr_reader :n_agents

      def initialize(name, n_agents)
        super(name)
        @n_agents = n_agents
      end

      def forward(values, *state)
        return mix(values, *state) if values.sizes.last(2) == [n_agents, 1]

        raise ArgumentError, "Expected values of shape [*batch, #{n_agents}, 1], got #{values.sizes.inspect}"
      end
      alias call forward
    end

    # Suma wartości agentów (Sunehag i in., Value-Decomposition Networks).
    #
    #   mixer = TensorDictModule.new(VDNMixer.new(n_agents: 3), in_keys: [%i[agents chosen_action_value]],
    #                                                           out_keys: [:chosen_action_value])
    class VDNMixer < Mixer
      def initialize(n_agents:)
        super('VDNMixer', n_agents)
      end

      private

      def mix(values) = values.sum([-2])
    end

    # Mieszanie o wagach zależnych od stanu środowiska (Rashid i in., QMIX).
    #
    # Wagi są nieujemne, więc zwiększenie wartości dowolnego agenta nie zmniejsza wartości zespołu.
    class QMixer < Mixer
      # state_shape: kształt stanu środowiska podawanego jako drugie wejście.
      def initialize(state_shape:, n_agents:, mixing_embed_dim: 32)
        super('QMixer', n_agents)
        @state_shape = Array(state_shape)
        @width = mixing_embed_dim
        size = @state_shape.inject(:*)
        @hyper_w1 = register_module('hyper_w_1', T::Nn::LinearImpl.new(size, @width * n_agents))
        @hyper_w_final = register_module('hyper_w_final', T::Nn::LinearImpl.new(size, @width))
        @hyper_b1 = register_module('hyper_b_1', T::Nn::LinearImpl.new(size, @width))
        @bias = register_module('V', T::Nn::Sequential.new(T::Nn::LinearImpl.new(size, @width), T::Nn::ReLUImpl.new,
                                                           T::Nn::LinearImpl.new(@width, 1)))
      end

      private

      def mix(values, state)
        unless state.sizes.last(@state_shape.size) == @state_shape
          raise ArgumentError, "Expected a state ending with #{@state_shape.inspect}, got #{state.sizes.inspect}"
        end

        batch = values.sizes[0...-2]
        state = state.reshape([-1, @state_shape.inject(:*)])
        weights = @hyper_w1.forward(state).abs.reshape([-1, n_agents, @width])
        hidden = T.bmm(values.reshape([-1, 1, n_agents]), weights) + @hyper_b1.forward(state).unsqueeze(1)
        final = @hyper_w_final.forward(state).abs.unsqueeze(-1)
        (T.bmm(T.elu(hidden), final).squeeze(-1) + @bias.forward(state)).reshape(batch + [1])
      end
    end
  end
end
