# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Współczynnik entropii alpha dobierany do zadanej entropii docelowej.
    module EntropyTuning
      # Logarytm wagi entropii i entropia, do której dąży polityka.
      attr_reader :log_alpha, :target_entropy

      def parameters
        @fixed_alpha ? super : [*super, log_alpha]
      end

      # Bieżąca wartość współczynnika, bez gradientu.
      def alpha
        T::NoGradGuard.new do
          log_alpha.clamp_(*@log_alpha_range) if @log_alpha_range
          log_alpha.exp
        end
      end

      def state_dict
        super.set(:log_alpha, log_alpha.detach.clone)
      end

      def load_state_dict(state)
        T::NoGradGuard.new { log_alpha.copy_(state.get(:log_alpha)) }
        super
      end

      private

      # range: [najmniejsza, największa] dopuszczalna wartość alpha.
      def setup_alpha(initial, target_entropy, fixed, range: nil)
        raise ArgumentError, "alpha_init must be positive, got #{initial}" unless initial.positive?

        @fixed_alpha = fixed
        @target_entropy = target_entropy
        @log_alpha_range = range&.map { |limit| Math.log(limit) }
        @log_alpha = T.tensor(Math.log(initial), dtype: :float32, device: device).set_requires_grad(!fixed)
      end

      def alpha_loss(log_prob, dict)
        reduce(-log_alpha * (log_prob.detach + target_entropy), dict)
      end

      # Entropia docelowa dla akcji ciągłych: podana wartość albo minus liczba wymiarów akcji.
      def continuous_target_entropy(value, spec)
        return value unless value == :auto

        spec ||= actor_network.spec
        raise ArgumentError, 'target_entropy: :auto needs action_spec' unless spec

        -spec.shape.last.to_f
      end
    end
  end
end
