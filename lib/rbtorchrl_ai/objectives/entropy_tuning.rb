# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Współczynnik entropii alpha dobierany do zadanej entropii docelowej.
    module EntropyTuning
      attr_reader :log_alpha, :target_entropy

      def parameters
        @fixed_alpha ? super : [*super, log_alpha]
      end

      # Bieżąca wartość współczynnika, bez gradientu.
      def alpha
        T::NoGradGuard.new { log_alpha.exp }
      end

      def state_dict
        super.set(:log_alpha, log_alpha.detach.clone)
      end

      def load_state_dict(state)
        T::NoGradGuard.new { log_alpha.copy_(state.get(:log_alpha)) }
        super
      end

      private

      def setup_alpha(initial, target_entropy, fixed)
        raise ArgumentError, "alpha_init must be positive, got #{initial}" unless initial.positive?

        @fixed_alpha = fixed
        @target_entropy = target_entropy
        @log_alpha = T.tensor(Math.log(initial), dtype: :float32).set_requires_grad(!fixed)
      end

      def alpha_loss(log_prob, dict)
        reduce(-log_alpha * (log_prob.detach + target_entropy), dict)
      end
    end
  end
end
