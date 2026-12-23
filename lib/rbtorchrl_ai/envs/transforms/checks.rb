# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Ogranicza wartości wpisów do przedziału [low, high]; nil oznacza brak granicy.
    #
    # in_keys_inv: wpisy ograniczane przed przekazaniem do środowiska, np. [:action].
    class ClipTransform < Transform
      def initialize(low: nil, high: nil, in_keys: [], out_keys: nil, in_keys_inv: [])
        super(in_keys: in_keys, out_keys: out_keys)
        raise ArgumentError, 'Pass low, high or both' unless low || high
        raise ArgumentError, "low must be smaller than high, got #{low} and #{high}" if low && high && low >= high

        @low = low
        @high = high
        @in_keys_inv = Keys.list(in_keys_inv)
      end

      def inverse(dict)
        @in_keys_inv.each { |key| dict.set(key, apply_transform(dict.get(key))) }
        dict
      end

      private

      def apply_transform(tensor)
        tensor = tensor.clamp_min(@low) if @low
        @high ? tensor.clamp_max(@high) : tensor
      end

      def transform_spec(spec)
        return unbounded_like(spec) unless @low && @high

        Data::Bounded.new(low: @low, high: @high, shape: spec.shape, dtype: spec.dtype)
      end
    end

    # Zgłasza FloatDomainError, gdy dane środowiska zawierają NaN lub nieskończoność.
    class FiniteTensorDictCheck < Transform
      private

      def transform_entries(dict)
        dict.each_leaf do |key, value|
          next if !value.is_floating_point || value.isfinite.all.item

          raise FloatDomainError, "Entry #{key.inspect} contains non-finite values"
        end
        dict
      end
    end
  end
end
