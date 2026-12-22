# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata SAC z siecią docelową dla wartości par stan-akcja i uczonym współczynnikiem entropii.
    class SACLoss < ActorCriticLoss
      include EntropyTuning

      # target_entropy: :auto oznacza minus liczbę wymiarów akcji i wymaga action_spec.
      # fixed_alpha: wyłącza uczenie współczynnika entropii.
      def initialize(actor_network, qvalue_network, alpha_init: 1.0, target_entropy: :auto, action_spec: nil,
                     fixed_alpha: false, **options)
        super(actor_network, qvalue_network, **options)
        setup_alpha(alpha_init, target_entropy == :auto ? auto_entropy(action_spec) : target_entropy, fixed_alpha)
      end

      def call(dict)
        qvalue_loss = qvalue_loss(dict)
        action, log_prob = actor_network.dist(dict).rsample_and_log_prob
        actor = (log_prob * alpha) - frozen_values(dict, action).amin([0])
        output(loss_actor: reduce(actor, dict), loss_qvalue: qvalue_loss, loss_alpha: alpha_loss(log_prob, dict),
               alpha: alpha, entropy: -log_prob.detach.mean)
      end

      private

      def qvalue_loss(dict)
        target = bootstrap(dict, next_value(dict))
        predicted = state_action_values(qvalue_networks, dict)
        store_priority(dict, (predicted - target).abs)
        reduce(ensemble_loss(predicted, target), dict)
      end

      def next_value(dict)
        T::NoGradGuard.new do
          following = Envs.step_mdp(dict)
          action, log_prob = actor_network.dist(following).rsample_and_log_prob
          state_action_values(target_qvalue_networks, following, action).amin([0]) - (log_prob * alpha)
        end
      end

      def auto_entropy(spec)
        spec ||= actor_network.spec
        raise ArgumentError, 'target_entropy: :auto needs action_spec' unless spec

        -spec.shape.last.to_f
      end
    end
  end
end
