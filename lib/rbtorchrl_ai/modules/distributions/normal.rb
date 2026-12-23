# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    module Distributions
      # Rozkład normalny o niezależnych składowych. log_prob sumuje ostatni wymiar.
      class IndependentNormal < Distribution
        LOG_SQRT_2PI = 0.5 * Math.log(2 * Math::PI)
        private_constant :LOG_SQRT_2PI

        # Średnia i odchylenie standardowe.
        attr_reader :loc, :scale

        # tanh_loc: ogranicza średnią do przedziału (-upscale, upscale).
        def initialize(loc:, scale:, tanh_loc: false, upscale: 5.0)
          super()
          @loc = tanh_loc ? (loc / upscale).tanh * upscale : loc
          @scale = Ops.as_tensor(scale, device: loc.device)
        end

        def rsample(shape = [])
          loc + (T.randn(shape + loc.sizes, dtype: loc.dtype, device: loc.device) * scale)
        end

        def log_prob(value)
          log_prob_elementwise(value).sum([-1])
        end

        # Logarytm gęstości każdej składowej.
        def log_prob_elementwise(value)
          (((value - loc) / scale).square * -0.5) - scale.log - LOG_SQRT_2PI
        end

        def entropy
          (scale.log.expand(loc.sizes) + 0.5 + LOG_SQRT_2PI).sum([-1])
        end

        def mode = loc
        def mean = loc

        def kl_to(other)
          ratio = (scale / other.scale).square
          distance = ((loc - other.loc) / other.scale).square
          ((ratio + distance - 1 - ratio.log) * 0.5).sum([-1])
        end
      end
    end
  end
end
