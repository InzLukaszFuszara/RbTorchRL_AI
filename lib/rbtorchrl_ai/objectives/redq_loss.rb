# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata REDQ (Chen i in., Randomized Ensembled Double Q-Learning): duży zespół sieci wartości,
    # z którego cel korzysta z losowego podzbioru. Pozwala na wiele kroków optymalizacji na krok środowiska.
    class REDQLoss < ActorCriticLoss
      include EntropyTuning

      # sub_sample_len: liczba sieci docelowych losowanych do celu.
      def initialize(actor_network, qvalue_network, num_qvalue_nets: 10, sub_sample_len: 2, alpha_init: 1.0,
                     min_alpha: 0.1, max_alpha: 10.0, target_entropy: :auto, action_spec: nil, fixed_alpha: false,
                     **options)
        super(actor_network, qvalue_network, num_qvalue_nets: num_qvalue_nets, **options)
        @sub_sample_len = sub_sample_len.clamp(1, [qvalue_networks.size - 1, 1].max)
        setup_alpha(alpha_init, continuous_target_entropy(target_entropy, action_spec), fixed_alpha,
                    range: [min_alpha, max_alpha])
      end

      def call(dict)
        action, log_prob = actor_network.dist(dict).rsample_and_log_prob
        next_value, next_log_prob = next_value(dict)
        predicted, target = predictions(dict, next_value)
        log_probs = T.stack([log_prob, next_log_prob], 0).detach
        output(loss_actor: reduce_ensemble((log_prob * alpha) - frozen_values(dict, action), dict),
               loss_qvalue: reduce_ensemble(Objectives.distance_loss(predicted, target, @loss_function), dict),
               loss_alpha: reduce_ensemble(-log_alpha.exp * (log_probs + target_entropy), dict),
               alpha: alpha, entropy: -log_probs.mean, target_value: target.mean)
      end

      private

      def predictions(dict, next_value)
        predicted = state_action_values(qvalue_networks, dict)
        target = bootstrap(dict, next_value).expand(predicted.sizes)
        store_priority(dict, (predicted - target).square)
        [predicted, target]
      end

      # Średnia obejmuje też wymiar zespołu.
      def reduce_ensemble(loss, dict)
        weights = dict.get(tensor_keys[:priority_weight], nil)
        weights = weights.expand([loss.size(0)] + weights.sizes) if weights
        Objectives.reduce(loss, reduction, weights: weights)
      end

      def next_value(dict)
        chosen = Ops.to_a(T.randperm(qvalue_networks.size)).first(@sub_sample_len)
        T::NoGradGuard.new do
          following = Objectives.next_states(dict)
          action, log_prob = actor_network.dist(following).rsample_and_log_prob
          values = state_action_values(target_qvalue_networks.values_at(*chosen), following, action)
          [(values - (log_prob * alpha)).amin([0]), log_prob]
        end
      end
    end
  end
end
