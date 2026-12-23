# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Zmienia typ wskazanych wpisów.
    class DTypeCast < Transform
      # Typ wyniku.
      attr_reader :dtype

      # dtype: typ wyniku, np. :float32.
      def initialize(dtype, in_keys: [:observation], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        @dtype = dtype
      end

      private

      def apply_transform(tensor) = tensor.to(dtype)

      def transform_spec(spec)
        return unbounded_like(spec, dtype: dtype) unless spec.is_a?(Data::Bounded)

        Data::Bounded.new(low: spec.low, high: spec.high, dtype: dtype)
      end
    end

    # Zamienia float64 na float32.
    class DoubleToFloat < DTypeCast
      def initialize(in_keys: [:observation], out_keys: nil)
        super(:float32, in_keys: in_keys, out_keys: out_keys)
      end
    end

    # Wspólna część transformacji zmieniających tylko kształt.
    class ShapeTransform < Transform
      private

      def transform_spec(spec)
        dtype = output_dtype(spec)
        return unbounded_like(spec, shape: new_shape(spec), dtype: dtype) unless spec.is_a?(Data::Bounded)

        Data::Bounded.new(low: apply_transform(spec.low), high: apply_transform(spec.high), dtype: dtype)
      end

      def output_dtype(spec) = spec.dtype

      def new_shape(spec)
        apply_transform(spec.zero).sizes
      end
    end

    # Dodaje wymiar o rozmiarze 1. Ujemne dim liczy się od końca.
    class UnsqueezeTransform < ShapeTransform
      def initialize(dim, in_keys: [:observation], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        raise ArgumentError, 'dim must be negative: leading dimensions belong to the batch' unless dim.negative?

        @dim = dim
      end

      private

      def apply_transform(tensor) = tensor.unsqueeze(@dim)
    end

    # Usuwa wymiar o rozmiarze 1. Ujemne dim liczy się od końca.
    class SqueezeTransform < ShapeTransform
      def initialize(dim, in_keys: [:observation], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        raise ArgumentError, 'dim must be negative: leading dimensions belong to the batch' unless dim.negative?

        @dim = dim
      end

      private

      def apply_transform(tensor) = tensor.squeeze(@dim)
    end

    # Łączy wymiary od first_dim do last_dim (liczone od końca) w jeden.
    class FlattenObservation < ShapeTransform
      def initialize(first_dim, last_dim = -1, in_keys: [:observation], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        @first_dim = first_dim
        @last_dim = last_dim
      end

      private

      def apply_transform(tensor) = tensor.flatten(@first_dim, @last_dim)
    end
  end
end
