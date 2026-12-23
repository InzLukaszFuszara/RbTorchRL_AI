# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata CrossQ (Bhatt i in.): SAC bez sieci docelowych.
    #
    # Sieci wartości powinny zawierać BatchRenorm1d. Bieżące i następne stany przechodzą przez nie w jednym wsadzie,
    # dzięki czemu statystyki normalizacji obejmują oba rozkłady danych. Wsad musi mieć jeden wymiar.
    class CrossQLoss < ActorCriticLoss
      include EntropyTuning

      def initialize(actor_network, qvalue_network, alpha_init: 1.0, target_entropy: :auto, action_spec: nil,
                     fixed_alpha: false, **options)
        super(actor_network, qvalue_network, **options)
        setup_alpha(alpha_init, continuous_target_entropy(target_entropy, action_spec), fixed_alpha)
      end

      def call(dict)
        raise ArgumentError, "Expected a batch with one dimension, got #{dict.batch_size}" if dict.batch_size.size != 1

        qvalue_loss = qvalue_loss(dict)
        action, log_prob = actor_network.dist(dict).rsample_and_log_prob
        actor = (log_prob * alpha) - in_eval_mode { frozen_values(dict, action).amin([0]) }
        output(loss_actor: reduce(actor, dict), loss_qvalue: qvalue_loss, loss_alpha: alpha_loss(log_prob, dict),
               alpha: alpha, entropy: -log_prob.detach.mean)
      end

      private

      def create_target(_network) = nil

      def in_eval_mode
        qvalue_networks.each(&:eval)
        yield
      ensure
        qvalue_networks.each(&:train)
      end

      def qvalue_loss(dict)
        following = Objectives.next_states(dict)
        action, log_prob = T::NoGradGuard.new { actor_network.dist(following).rsample_and_log_prob }
        following.set(tensor_keys[:action], action)
        predicted, next_values = state_action_values(qvalue_networks, joined(dict, following)).chunk(2, 1)
        target = bootstrap(dict, next_values.detach.amin([0]) - (log_prob * alpha))
        store_priority(dict, (predicted - target).abs)
        reduce(ensemble_loss(predicted, target), dict)
      end

      def joined(dict, following)
        keys = qvalue_networks.first.in_keys
        TensorDict.cat([dict, following].map { |part| part.select(*keys) })
      end
    end
  end
end
