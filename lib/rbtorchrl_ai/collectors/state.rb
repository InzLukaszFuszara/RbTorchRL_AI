# frozen_string_literal: true

module RbTorchRLAI
  module Collectors
    # Część stanu wspólna dla wszystkich kolektorów: licznik kroków, wagi polityki i postęp eksploracji.
    module State
      private

      def policy_state
        state = TensorDict.new({ frames: T.tensor(frames) })
        state.set(:policy, policy.state_dict) if policy.respond_to?(:state_dict)
        values = explorations.map { |item| item.schedule.value }
        values.empty? ? state : state.set(:exploration, T.tensor(values, dtype: :float64))
      end

      def load_policy_state(state)
        @frames = state.get(:frames).item
        policy.load_state_dict(state.get(:policy)) if state.key?(:policy)
        return unless state.key?(:exploration)

        explorations.zip(Ops.flat_values(state.get(:exploration))) { |item, value| item.schedule.value = value }
      end

      def explorations
        policy.respond_to?(:explorations) ? policy.explorations : []
      end
    end
    private_constant :State
  end
end
