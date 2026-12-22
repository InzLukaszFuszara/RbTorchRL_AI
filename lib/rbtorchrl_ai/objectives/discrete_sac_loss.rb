# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata SAC dla akcji dyskretnych (Christodoulou). Sieci wartości zwracają :action_value dla każdej akcji.
    class DiscreteSACLoss < ActorCriticLoss
      include EntropyTuning

      # target_entropy: :auto oznacza target_entropy_weight * log(num_actions).
      def initialize(actor_network, qvalue_network, num_actions:, action_space: :categorical, alpha_init: 1.0,
                     target_entropy: :auto, target_entropy_weight: 0.98, fixed_alpha: false, **options)
        super(actor_network, qvalue_network, **options)
        @action_space = action_space
        target_entropy = target_entropy_weight * Math.log(num_actions) if target_entropy == :auto
        setup_alpha(alpha_init, target_entropy, fixed_alpha)
      end

      def call(dict)
        qvalue_loss = qvalue_loss(dict)
        actor, log_prob = actor_loss(dict)
        output(loss_actor: actor, loss_qvalue: qvalue_loss, loss_alpha: alpha_loss(log_prob, dict), alpha: alpha,
               entropy: -log_prob.mean)
      end

      private

      def default_keys
        super.merge(action_value: :action_value)
      end

      def action_values(networks, dict)
        evaluate(networks, dict, tensor_keys[:action_value])
      end

      # Strata aktora i średni logarytm prawdopodobieństwa akcji.
      def actor_loss(dict)
        distribution = actor_network.dist(dict)
        probs = distribution.probs
        log_probs = log_of(probs)
        values = T::NoGradGuard.new { action_values(qvalue_networks, dict).amin([0]) }
        loss = (probs * ((log_probs * alpha) - values)).sum([-1])
        [reduce(loss, dict), (probs * log_probs).sum([-1]).detach]
      end

      def qvalue_loss(dict)
        target = bootstrap(dict, next_value(dict))
        values = action_values(qvalue_networks, dict)
        action = dict.get(tensor_keys[:action])
        predicted = Objectives.select_action_value(@action_space, action.expand([values.size(0)] + action.sizes),
                                                   values)
        store_priority(dict, (predicted - target).abs)
        reduce(ensemble_loss(predicted, target), dict)
      end

      def next_value(dict)
        T::NoGradGuard.new do
          following = Envs.step_mdp(dict)
          probs = actor_network.dist(following).probs
          values = action_values(target_qvalue_networks, following).amin([0])
          (probs * (values - (log_of(probs) * alpha))).sum([-1])
        end
      end

      # Zerowe prawdopodobieństwo nie daje nieskończoności.
      def log_of(probs)
        probs.clamp_min(1e-8).log
      end
    end
  end
end
