# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # PPO dla wielu agentów ze scentralizowanym krytykiem (Yu i in., MAPPO).
    #
    # Krytyk zwraca wartości [*wsad, agenci, 1], a przewagę liczy MultiAgentGAE. Przewaga jest standaryzowana osobno
    # dla każdego agenta. Nazwy wpisów pochodzą z aktora i krytyka; inną nagrodę wskazuje set_keys(reward: ...).
    class MAPPOLoss < ClipPPOLoss
      # Normalizacja celów krytyka albo nil.
      attr_reader :value_norm

      # value_norm: Modules::PopArtValueNorm albo RunningValueNorm, normalizuje cel i wynik krytyka.
      def initialize(actor_network, critic_network, value_norm: nil, normalize_advantage: true,
                     normalize_advantage_exclude_dims: [-2], **options)
        super(actor_network, critic_network, normalize_advantage: normalize_advantage,
                                             normalize_advantage_exclude_dims: normalize_advantage_exclude_dims,
                                             **options)
        @value_norm = value_norm
        set_keys(value: critic_network.out_keys.last)
      end

      private

      def default_estimator = :multi_agent_gae
      def stateful = [*super, *value_norm]

      def critic_inputs(target, value, old)
        return super unless value_norm

        value_norm.update(target)
        [target, value, old].map { |tensor| tensor && value_norm.normalize(tensor) }
      end
    end

    # Niezależne PPO: jak MAPPOLoss, ale krytyk każdego agenta widzi tylko jego obserwacje (de Witt i in., IPPO).
    #
    # O rodzaju krytyka decyduje sieć: MultiAgentMLP z centralized: false.
    class IPPOLoss < MAPPOLoss; end
  end
end
