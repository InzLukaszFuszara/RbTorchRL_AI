# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    module Distributions
      # Rozkład normalny ucięty do przedziału [low, high].
      class TruncatedNormal < Distribution
        EPSILON = 1e-6
        LOG_SQRT_2PI = 0.5 * Math.log(2 * Math::PI)
        private_constant :EPSILON, :LOG_SQRT_2PI

        # Średnia i odchylenie przed ucięciem oraz granice.
        attr_reader :loc, :scale, :low, :high

        # low i high to liczby, tablice albo tensory. tanh_loc: ogranicza średnią do (-upscale, upscale).
        def initialize(loc:, scale:, low: -1.0, high: 1.0, tanh_loc: false, upscale: 5.0)
          super()
          @loc = tanh_loc ? (loc / upscale).tanh * upscale : loc
          @scale = Ops.as_tensor(scale, device: loc.device).clamp_min(EPSILON)
          @low, @high = [low, high].map { |bound| Ops.as_tensor(bound, dtype: loc.dtype, device: loc.device) }
          raise ArgumentError, 'high must be greater than low' unless (@high > @low).all.item

          @start, @stop = [@low, @high].map { |bound| (bound - @loc) / @scale }
          @start_cdf = cumulative(@start)
          @mass = (cumulative(@stop) - @start_cdf).clamp(EPSILON, 1 - EPSILON)
        end

        # Próbka przez odwróconą dystrybuantę.
        def rsample(shape = [])
          uniform = T.rand(shape + @start.sizes, dtype: loc.dtype, device: loc.device).clamp(EPSILON, 1 - EPSILON)
          position = (@start_cdf + (uniform * @mass)).clamp(EPSILON, 1 - EPSILON)
          bounded((((position * 2) - 1).erfinv * Math.sqrt(2) * scale) + loc)
        end

        # Minus nieskończoność poza przedziałem.
        def log_prob(value)
          outside = ((value < low) | (value > high)).any(-1)
          standard = (inner(value) - loc) / scale
          density = (standard.square * -0.5) - LOG_SQRT_2PI - @mass.log - scale.log
          density.sum([-1]).masked_fill(outside, -Float::INFINITY)
        end

        def entropy
          (@mass.log + scale.log + LOG_SQRT_2PI + 0.5 - (edge_moment * 0.5)).sum([-1])
        end

        def mode = inner(loc)

        def mean
          ((density(@start) - density(@stop)) / @mass * scale) + loc
        end

        def deterministic_sample = mean

        private

        def inner(value)
          T.minimum(T.maximum(value, low + EPSILON), high - EPSILON)
        end

        # Wartości spoza przedziału wynikają tylko z zaokrągleń, więc gradient je omija.
        def bounded(value)
          value + (T.minimum(T.maximum(value, low), high) - value).detach
        end

        def cumulative(value)
          (((value / Math.sqrt(2)).erf + 1) * 0.5).clamp(EPSILON, 1 - EPSILON)
        end

        def density(value)
          (value.square * -0.5).exp / Math.sqrt(2 * Math::PI)
        end

        def edge_moment
          ((density(@stop) * @stop) - (density(@start) * @start)) / @mass
        end
      end
    end
  end
end
