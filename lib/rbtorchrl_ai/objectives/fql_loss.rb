# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Flow Q-learning (Park i in.): metoda offline z polityką przepływową naśladującą zbiór danych.
    #
    # flow_policy uczy się akcji ze zbioru, a jednokrokowa polityka actor_network naśladuje ją i zwiększa wartość akcji.
    # alpha to waga naśladowania; im większa, tym bliżej zbioru.
    class FQLLoss < ActorCriticLoss
      AGGREGATIONS = { mean: ->(values) { values.mean([0]) }, min: ->(values) { values.amin([0]) } }.freeze
      private_constant :AGGREGATIONS

      # Polityka flow matching, od której uczy się polityka jednokrokowa.
      attr_reader :flow_policy

      # flow_policy: FlowMatchingPolicy, actor_network: OneStepPolicy. q_aggregation: :mean albo :min.
      # normalize_q_loss: dzieli wartości akcji przez ich średni moduł.
      def initialize(flow_policy, actor_network, qvalue_network, alpha: 10.0, q_aggregation: :mean,
                     normalize_q_loss: false, **options)
        super(actor_network, qvalue_network, loss_function: :l2, **options)
        @flow_policy = flow_policy
        @alpha = alpha
        @aggregate = AGGREGATIONS.fetch(q_aggregation) do
          raise ArgumentError, "Unknown q_aggregation #{q_aggregation.inspect}, expected :mean or :min"
        end
        @normalize_q_loss = normalize_q_loss
      end

      def networks = [*super, flow_policy]

      def call(dict)
        output(loss_flow: flow_loss(dict), **actor_loss(dict), **qvalue_loss(dict))
      end

      private

      def flow_loss(dict)
        action = dict.get(tensor_keys[:action])
        noise = T.randn_like(action)
        time = T.rand(action.sizes[0...-1] + [1], device: action.device)
        mixed = (noise * (1 - time)) + (action * time)
        velocity = flow_policy.network.velocity(observation(flow_policy, dict), mixed, time)
        reduce((velocity - (action - noise)).square.mean([-1]), dict)
      end

      def actor_loss(dict)
        noise = T.randn_like(dict.get(tensor_keys[:action]))
        target = T::NoGradGuard.new { flow_policy.network.forward(observation(flow_policy, dict), noise) }
        model = actor_network.network
        action = model.forward(observation(actor_network, dict), noise, clamped: false)
        distillation = (action - target).square.mean([-1])
        q_loss = value_loss(dict, model.clamp(action))
        { loss_actor: reduce((distillation * @alpha) + q_loss, dict), distillation_loss: distillation.detach.mean,
          q_loss: q_loss.detach.mean }
      end

      def value_loss(dict, action)
        value = frozen_values(dict, action).mean([0])
        return -value unless @normalize_q_loss

        weights = dict.get(tensor_keys[:priority_weight], nil)
        -value / Objectives.reduce(value.detach.abs, :mean, weights: weights).clamp_min(1e-7)
      end

      def qvalue_loss(dict)
        target = bootstrap(dict, next_value(dict))
        predicted = state_action_values(qvalue_networks, dict)
        errors = (predicted - target).square
        store_priority(dict, errors)
        { loss_qvalue: reduce(errors.mean([0]), dict), td_error: errors.detach.amax([0]).mean,
          target_value: target.mean }
      end

      def next_value(dict)
        T::NoGradGuard.new do
          following = Objectives.next_states(dict)
          action = actor_network.network.forward(observation(actor_network, following))
          @aggregate.call(state_action_values(target_qvalue_networks, following, action))
        end
      end

      def observation(policy, dict) = dict.get(policy.in_keys.first)
    end
  end
end
