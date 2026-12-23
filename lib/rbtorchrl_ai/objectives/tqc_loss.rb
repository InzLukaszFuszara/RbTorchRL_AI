# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata TQC (Kuznetsov i in., Truncated Quantile Critics): sieci zwracają kwantyle sumy nagród,
    # a cel pomija największe z nich, co ogranicza przeszacowanie wartości.
    class TQCLoss < SACLoss
      include DistributionalTarget

      # Ostatni wymiar :state_action_value to kwantyle. Z każdej sieci odrzuca się top_quantiles_to_drop_per_net.
      def initialize(actor_network, qvalue_network, num_qvalue_nets: 5, top_quantiles_to_drop_per_net: 2, **options)
        super(actor_network, qvalue_network, num_qvalue_nets: num_qvalue_nets, **options)
        if top_quantiles_to_drop_per_net.negative?
          raise ArgumentError,
                "top_quantiles_to_drop_per_net must not be negative, got #{top_quantiles_to_drop_per_net}"
        end

        @dropped = top_quantiles_to_drop_per_net * qvalue_networks.size
      end

      private

      # Kwantyle: [liczba sieci, *wsad, kwantyle].
      def state_action_values(networks, dict, action = nil)
        dict = dict.clone(recurse: false).set(tensor_keys[:action], action) if action
        evaluate(networks, dict, tensor_keys[:state_action_value])
      end

      def actor_value(dict, action)
        frozen_values(dict, action).mean([0, -1])
      end

      def qvalue_loss(dict)
        predicted = state_action_values(qvalue_networks, dict)
        difference = quantile_targets(dict).unsqueeze(-2).unsqueeze(0) - predicted.unsqueeze(-1)
        store_priority(dict, difference.abs.mean([-1, -2]))
        reduce((quantile_weights(difference) * huber(difference)).mean([-1, -2]).sum([0]), dict)
      end

      def quantile_targets(dict)
        T::NoGradGuard.new do
          following = Objectives.next_states(dict)
          action, log_prob = actor_network.dist(following).rsample_and_log_prob
          values = state_action_values(target_qvalue_networks, following, action).movedim(0, -2).flatten(-2)
          kept = values.size(-1) - @dropped
          raise ArgumentError, "Dropping #{@dropped} quantiles leaves none of #{values.size(-1)}" unless kept.positive?

          lowest = values.sort(-1).first.narrow(-1, 0, kept)
          distributional_target(dict, lowest - (log_prob.unsqueeze(-1) * alpha))
        end
      end

      # Waga kwantylu: ułamek tau, gdy cel jest większy od przewidywania, a 1 - tau w przeciwnym razie.
      def quantile_weights(difference)
        count = difference.size(-2)
        fractions = ((T.arange(count, dtype: difference.dtype, device: difference.device) + 0.5) / count).unsqueeze(-1)
        (fractions - difference.detach.lt(0).to(difference.dtype)).abs
      end

      def huber(difference)
        size = difference.abs
        T.where(size <= 1, difference.square * 0.5, size - 0.5)
      end
    end
  end
end
