# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata C51 (Bellemare i in., A Distributional Perspective on Reinforcement Learning) z wyborem akcji
    # przez uczoną sieć. value_network to Modules::DistributionalQValueActor.
    class DistributionalDQNLoss < LossModule
      include DistributionalTarget

      # Sieć uczona i docelowa.
      attr_reader :value_network, :target_network

      # gamma: współczynnik dyskontowania. delay_value: używa sieci docelowej.
      def initialize(value_network, gamma: 0.99, delay_value: true, reduction: :mean)
        super(reduction: reduction)
        @value_network = value_network
        @target_network = delay_value ? create_target(value_network) : value_network
        make_value_estimator(:td0, gamma: gamma)
      end

      def networks = [value_network]

      # Cel jest zawsze jednokrokowy; nagrody z kilku kroków daje transformacja MultiStep.
      def make_value_estimator(type = :td0, **options)
        raise ArgumentError, "Only the :td0 estimator is supported, got #{type.inspect}" unless type == :td0

        super
      end

      def call(dict)
        logits = value_network.call(dict.clone(recurse: false)).get(:action_value)
        log_probs = chosen(logits, value_network.action_index(dict.get(tensor_keys[:action])))
        loss = -(target_probs(dict) * log_probs).sum([-1])
        dict.set(tensor_keys[:priority], loss.detach.unsqueeze(-1))
        output(loss: reduce(loss, dict))
      end

      private

      # Rozkład wskazanej akcji: [*wsad, atomy].
      def chosen(values, index)
        index = index.unsqueeze(-1).unsqueeze(-1).expand(values.sizes[0...-1] + [1])
        values.gather(-1, index).squeeze(-1)
      end

      # Rozkład celu rzutowany na atomy sieci.
      def target_probs(dict)
        T::NoGradGuard.new do
          following = Objectives.next_states(dict)
          action = value_network.call(following.clone(recurse: false)).get(:action)
          next_probs = chosen(target_network.call(following).get(:action_value).exp, value_network.action_index(action))
          support = value_network.support
          project(distributional_target(dict, support.expand(next_probs.sizes)), next_probs, support)
        end
      end

      # Dzieli prawdopodobieństwo każdej przesuniętej wartości między dwa sąsiednie atomy.
      def project(targets, probs, support)
        low = support[0].item
        high = support[-1].item
        position = (targets.clamp(low, high) - low) / ((high - low) / (support.numel - 1))
        lower = position.floor.clamp(0, support.numel - 2)
        share = position - lower
        index = lower.to(:int64)
        T.zeros_like(probs).scatter_add(-1, index, probs * (1 - share)).scatter_add(-1, index + 1, probs * share)
      end
    end
  end
end
