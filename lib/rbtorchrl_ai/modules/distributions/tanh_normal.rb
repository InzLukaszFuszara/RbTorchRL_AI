# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    module Distributions
      # Rozkład normalny przekształcony przez tanh i przeskalowany do przedziału [low, high].
      class TanhNormal < Distribution
        LN2 = Math.log(2)
        # Margines, przy którym tanh nie osiąga 1 w float32.
        EPSILON = 1e-6
        private_constant :LN2, :EPSILON

        attr_reader :low, :high

        # low i high to liczby, tablice albo tensory. tanh_loc: ogranicza średnią przed przekształceniem.
        def initialize(loc:, scale:, low: -1.0, high: 1.0, tanh_loc: false, upscale: 5.0)
          super()
          @base = IndependentNormal.new(loc: loc, scale: scale, tanh_loc: tanh_loc, upscale: upscale)
          @low, @high = [low, high].map { |bound| Ops.as_tensor(bound, dtype: loc.dtype) }
          raise ArgumentError, 'high must be greater than low' unless (@high > @low).all.item

          @center = (@high + @low) / 2
          @half_width = (@high - @low) / 2
        end

        def loc = @base.loc
        def scale = @base.scale

        def rsample(shape = [])
          squash(@base.rsample(shape))
        end

        def rsample_and_log_prob(shape = [])
          raw = @base.rsample(shape)
          [squash(raw), raw_log_prob(raw)]
        end

        def log_prob(value)
          unit = ((value - @center) / @half_width).clamp(-1 + EPSILON, 1 - EPSILON)
          raw_log_prob(unit.atanh)
        end

        def deterministic_sample
          squash(loc)
        end

        private

        def squash(raw)
          (raw.tanh.clamp(-1 + EPSILON, 1 - EPSILON) * @half_width) + @center
        end

        # Gęstość z poprawką na pochodną przekształcenia, w postaci stabilnej dla dużych wartości.
        def raw_log_prob(raw)
          jacobian = ((-raw - T.softplus(raw * -2) + LN2) * 2) + @half_width.log
          (@base.log_prob_elementwise(raw) - jacobian).sum([-1])
        end
      end
    end
  end
end
