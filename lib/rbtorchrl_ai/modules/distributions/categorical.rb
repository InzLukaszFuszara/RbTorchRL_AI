# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    module Distributions
      # Rozkład na n możliwościach, z wynikiem w postaci numeru.
      #
      # mask: tensor bool z dozwolonymi możliwościami (w TorchRL: MaskedCategorical).
      class Categorical < Distribution
        # Znormalizowane logarytmy prawdopodobieństw.
        attr_reader :logits

        def initialize(logits: nil, probs: nil, mask: nil)
          super()
          raise ArgumentError, 'Pass either logits or probs' unless logits.nil? ^ probs.nil?

          logits ||= probs.clamp_min(1e-38).log
          @mask = mask
          logits = logits.masked_fill(~mask, -Float::INFINITY) if mask
          @logits = T.log_softmax(logits, -1)
        end

        # Prawdopodobieństwa wartości.
        def probs
          @probs ||= logits.exp
        end

        def rsample? = false

        def sample(shape = [])
          T::NoGradGuard.new do
            count = shape.inject(1, :*)
            rows = probs.reshape([-1, probs.size(-1)])
            drawn = T.multinomial(rows, count, true).transpose(0, 1)
            drawn.reshape(shape + probs.sizes[0...-1])
          end
        end

        def log_prob(value)
          index = value.to(:int64).unsqueeze(-1)
          logits.expand(value.sizes + [logits.size(-1)]).gather(-1, index).squeeze(-1)
        end

        def entropy
          -(probs * finite_logits).sum([-1])
        end

        def mode
          logits.argmax(-1)
        end

        def kl_to(other)
          (probs * (finite_logits - other.finite_logits)).sum([-1])
        end

        protected

        # Niedozwolone możliwości mają prawdopodobieństwo 0, więc ich logarytm nie wpływa na sumy.
        def finite_logits
          @mask ? logits.masked_fill(~@mask, 0.0) : logits
        end
      end

      # Rozkład na n możliwościach, z wynikiem w postaci wektora one-hot typu bool.
      class OneHotCategorical < Categorical
        def sample(shape = [])
          one_hot(super)
        end

        def log_prob(value)
          super(value.to(:int64).argmax(-1))
        end

        def mode
          one_hot(super)
        end

        private

        def one_hot(index)
          T.one_hot(index, logits.size(-1)).to(:bool)
        end
      end
    end
  end
end
