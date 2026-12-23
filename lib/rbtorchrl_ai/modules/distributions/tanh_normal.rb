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

        # low i high to liczby, tablice albo tensory. tanh_loc: ogranicza średnią przed przekształceniem.
        def initialize(loc:, scale:, low: -1.0, high: 1.0, tanh_loc: false, upscale: 5.0)
          super()
          @base = IndependentNormal.new(loc: loc, scale: scale, tanh_loc: tanh_loc, upscale: upscale)
          @bounds = [low, high]
          # Działania na liczbach są szybsze niż na tensorach.
          low, high = tensor_bounds unless @bounds.all?(Numeric)
          width = high - low
          raise ArgumentError, 'high must be greater than low' unless positive?(width)

          @center = (high + low) / 2.0
          @half_width = width / 2.0
          @log_half_width = width.is_a?(Numeric) ? Math.log(@half_width) : @half_width.log
        end

        # Dolna granica.
        def low = tensor_bounds.first
        # Górna granica.
        def high = tensor_bounds.last
        # Średnia przed przekształceniem tanh.
        def loc = @base.loc
        # Odchylenie przed przekształceniem tanh.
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

        def tensor_bounds
          @tensor_bounds ||= @bounds.map { |bound| Ops.as_tensor(bound, dtype: loc.dtype, device: loc.device) }
        end

        def positive?(width)
          width.is_a?(Numeric) ? width.positive? : width.gt(0).all.item
        end

        def squash(raw)
          (raw.tanh.clamp(-1 + EPSILON, 1 - EPSILON) * @half_width) + @center
        end

        # Gęstość z poprawką na pochodną przekształcenia, w postaci stabilnej dla dużych wartości.
        def raw_log_prob(raw)
          jacobian = ((-raw - T.softplus(raw * -2) + LN2) * 2) + @log_half_width
          (@base.log_prob_elementwise(raw) - jacobian).sum([-1])
        end
      end
    end
  end
end
