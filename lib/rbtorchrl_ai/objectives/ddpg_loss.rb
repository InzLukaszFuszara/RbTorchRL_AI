# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata DDPG: deterministyczny aktor i jedna sieć wartości.
    class DDPGLoss < ActorCriticLoss
      # Docelowa polityka.
      attr_reader :target_actor_network

      def initialize(actor_network, value_network, loss_function: :l2, reduction: :mean)
        super(actor_network, [value_network], loss_function: loss_function, reduction: reduction)
        @target_actor_network = create_target(actor_network)
      end

      # Krytyk.
      def value_network = qvalue_networks.first

      def call(dict)
        predicted = state_action_values(qvalue_networks, dict)
        target = bootstrap(dict, next_value(dict))
        errors = (predicted - target).detach.square
        store_priority(dict, errors)
        output(loss_actor: actor_loss(dict), loss_value: reduce(ensemble_loss(predicted, target), dict),
               pred_value: predicted.detach.mean, target_value: target.mean, td_error: errors.mean)
      end

      private

      def next_value(dict)
        T::NoGradGuard.new do
          following = target_actor_network.call(Objectives.next_states(dict))
          state_action_values(target_qvalue_networks, following).squeeze(0)
        end
      end

      def actor_loss(dict)
        action = actor_network.call(dict.clone(recurse: false)).get(tensor_keys[:action])
        reduce(-frozen_values(dict, action).select(0, 0), dict)
      end
    end
  end
end
