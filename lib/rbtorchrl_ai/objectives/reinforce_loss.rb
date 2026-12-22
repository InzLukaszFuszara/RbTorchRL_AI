# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata REINFORCE z siecią wartości jako punktem odniesienia.
    class ReinforceLoss < PolicyGradientLoss
      def initialize(actor_network, critic_network, loss_critic_type: :smooth_l1, clip_value: nil, reduction: :mean)
        super(actor_network, critic_network, loss_critic_type: loss_critic_type, clip_value: clip_value,
                                             entropy_bonus: false, reduction: reduction)
      end

      def call(dict)
        dict = with_advantage(dict)
        _, log_prob = evaluate_actions(dict)
        output(loss_actor: reduce(-log_prob * dict.get(tensor_keys[:advantage])), **critic_entries(dict))
      end

      private

      def default_estimator = :td0
      def critic_loss_name = :loss_value
    end
  end
end
