# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata IQL do uczenia offline (Kostrikov i in.): regresja ekspektylowa wartości stanu.
    class IQLLoss < ActorCriticLoss
      # Sieć wartości stanu.
      attr_reader :value_network

      def initialize(actor_network, qvalue_network, value_network, temperature: 1.0, expectile: 0.5, **options)
        super(actor_network, qvalue_network, **options)
        @value_network = value_network
        @temperature = temperature
        @expectile = expectile
      end

      def networks = [*super, value_network]

      def call(dict)
        target_q = T::NoGradGuard.new { state_action_values(target_qvalue_networks, dict).amin([0]) }
        value = state_value(dict)
        log_prob = actor_network.dist(dict).log_prob(dict.get(tensor_keys[:action]))
        output(loss_actor: reduce(-advantage_weight(target_q, value) * log_prob, dict),
               loss_qvalue: qvalue_loss(dict), loss_value: reduce(expectile_loss(target_q - value), dict),
               entropy: -log_prob.detach.mean)
      end

      private

      def state_value(dict)
        value_network.call(dict.clone(recurse: false)).get(tensor_keys[:value]).squeeze(-1)
      end

      def advantage_weight(target_q, value)
        ((target_q - value.detach) * @temperature).exp.clamp_max(100)
      end

      def expectile_loss(difference)
        positive = difference.gt(0).to(difference.dtype)
        weight = (positive * @expectile) + ((1 - positive) * (1 - @expectile))
        weight * difference.square
      end

      def qvalue_loss(dict)
        next_value = T::NoGradGuard.new { state_value(Objectives.next_states(dict)) }
        target = bootstrap(dict, next_value)
        predicted = state_action_values(qvalue_networks, dict)
        store_priority(dict, (predicted - target).square)
        reduce(ensemble_loss(predicted, target), dict)
      end
    end

    # IQL dla akcji dyskretnych. Sieci wartości zwracają :action_value dla każdej akcji.
    class DiscreteIQLLoss < IQLLoss
      def initialize(actor_network, qvalue_network, value_network, action_space: :categorical, **options)
        super(actor_network, qvalue_network, value_network, **options)
        @action_space = action_space
      end

      private

      def state_action_values(networks, dict, _action = nil)
        select_values(evaluate(networks, dict, :action_value), dict, @action_space)
      end
    end
  end
end
