# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    module Distributions
      # Rozkład skupiony w jednym punkcie, dla polityk deterministycznych.
      class Delta < Distribution
        # Punkt, w którym skupiony jest rozkład.
        attr_reader :param

        # atol i rtol: bezwzględna i względna odległość, przy której wartość jest uznawana za równą param.
        def initialize(param:, atol: 1e-6, rtol: 1e-6)
          super()
          @param = param
          @atol = atol
          @rtol = rtol
        end

        def rsample(shape = [])
          param.expand(shape + param.sizes)
        end

        # Nieskończoność dla wartości równej param, minus nieskończoność dla pozostałych.
        def log_prob(value)
          equal = ((value - param).abs < (param.abs * @rtol) + @atol).all(-1)
          T.full(equal.sizes, -Float::INFINITY, device: equal.device).masked_fill(equal, Float::INFINITY)
        end

        def mode = param
        def mean = param
      end
    end
  end
end
