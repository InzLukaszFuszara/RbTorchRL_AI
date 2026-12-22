# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata A2C: gradient polityki z przewagą, strata krytyka i premia za entropię.
    class A2CLoss < PolicyGradientLoss
      def call(dict)
        dict = with_advantage(dict)
        distribution, log_prob = evaluate_actions(dict)
        output(loss_objective: reduce(-log_prob * dict.get(tensor_keys[:advantage])),
               **entropy_entries(distribution), **critic_entries(dict))
      end
    end
  end
end
