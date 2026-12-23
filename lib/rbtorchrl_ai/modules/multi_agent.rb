# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Wspólna część sieci wielu agentów.
    #
    # centralized: każdy agent widzi obserwacje wszystkich. share_params: wszyscy agenci używają tej samej sieci,
    # a bez tego każdy ma własne wagi. Sieć scentralizowana o wspólnych wagach daje wszystkim ten sam wynik.
    class MultiAgentNet < T::Nn::Module
      extend Rebuildable

      # Liczba agentów, czy sieć widzi obserwacje wszystkich i czy agenci mają wspólne wagi.
      attr_reader :n_agents, :centralized, :share_params

      # Blok tworzy sieć jednego agenta.
      def initialize(name, n_agents:, centralized:, share_params:, event_dims:)
        super(name)
        @n_agents = n_agents
        @centralized = centralized
        @share_params = share_params
        @event_dims = event_dims
        @networks = Array.new(share_params ? 1 : n_agents) { |index| register_module("agent#{index}", yield) }
      end

      # Kilka wejść łączy wzdłuż ostatniego wymiaru.
      def forward(*inputs)
        input = inputs.size == 1 ? inputs.first : T.cat(inputs, -1)
        agent_dim = input.dim - @event_dims - 1
        unless agent_dim >= 0 && input.size(agent_dim) == n_agents
          raise ArgumentError,
                "Expected #{n_agents} agents in dimension #{-@event_dims - 1}, got #{input.sizes.inspect}"
        end

        output = run(centralized ? input.flatten(agent_dim, agent_dim + 1) : input, agent_dim)
        share_params && centralized ? repeat(output, agent_dim) : output
      end
      alias call forward

      private

      def run(input, agent_dim)
        return @networks.first.forward(input) if share_params

        outputs = @networks.each_with_index.map do |network, index|
          network.forward(centralized ? input : input.select(agent_dim, index))
        end
        T.stack(outputs, agent_dim)
      end

      def repeat(output, agent_dim)
        shape = output.sizes
        output.unsqueeze(agent_dim).expand(shape.insert(agent_dim, n_agents))
      end
    end

    # MLP dla wielu agentów. Wejście: [*wsad, agenci, in_features], wynik: [*wsad, agenci, out_features].
    #
    #   MultiAgentMLP.new(in_features: 8, out_features: 5, n_agents: 3, centralized: false, share_params: true)
    class MultiAgentMLP < MultiAgentNet
      # options: pozostałe argumenty MLP. in_features dotyczy jednego agenta.
      def initialize(in_features:, out_features:, n_agents:, centralized:, share_params:, **options)
        width = centralized ? in_features * n_agents : in_features
        super('MultiAgentMLP', n_agents: n_agents, centralized: centralized, share_params: share_params,
                               event_dims: 1) do
          MLP.new(in_features: width, out_features: out_features, **options)
        end
      end
    end

    # Sieć splotowa dla wielu agentów. Wejście: [*wsad, agenci, kanały, wysokość, szerokość], wynik:
    # [*wsad, agenci, cechy].
    class MultiAgentConvNet < MultiAgentNet
      # options: pozostałe argumenty ConvNet. in_channels dotyczy jednego agenta.
      def initialize(in_channels:, n_agents:, centralized:, share_params:, **options)
        channels = centralized ? in_channels * n_agents : in_channels
        super('MultiAgentConvNet', n_agents: n_agents, centralized: centralized, share_params: share_params,
                                   event_dims: 3) do
          ConvNet.new(in_channels: channels, **options)
        end
      end
    end
  end
end
