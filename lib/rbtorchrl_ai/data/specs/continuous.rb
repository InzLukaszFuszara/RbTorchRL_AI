# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Dziedzina bez ograniczeń. Typ całkowity losuje liczby z zakresu -1000...1000.
    class Unbounded < TensorSpec
      INTEGER_RANGE = 1000
      private_constant :INTEGER_RANGE

      def initialize(shape: [1], dtype: :float32)
        super(shape, dtype)
      end

      def rand(batch = [])
        size = Array(batch) + shape
        return T.randint(2, size, dtype: :bool, device: device) if dtype == :bool
        return T.randn(size, dtype: dtype, device: device) if T.empty([0], dtype: dtype).is_floating_point

        T.randint(-INTEGER_RANGE, INTEGER_RANGE, size, dtype: dtype, device: device)
      end
    end

    # Dziedzina ograniczona z obu stron, z granicami włącznie.
    class Bounded < TensorSpec
      # Granice: tensory o kształcie specyfikacji.
      attr_reader :low, :high

      # low i high to liczby, tablice albo tensory. Bez shape: kształt wynika z granic.
      def initialize(low:, high:, shape: nil, dtype: :float32)
        low, high = [low, high].map { |bound| Ops.as_tensor(bound, dtype: dtype) }
        high = Ops.on(high, low)
        super(shape || T.broadcast_tensors([low, high]).first.sizes, dtype)
        @device = low.device
        @low = low.expand(self.shape)
        @high = high.expand(self.shape)
        raise ArgumentError, 'low must not exceed high' unless (@low <= @high).all.item
      end

      def rand(batch = [])
        size = Array(batch) + shape
        return low + ((high - low) * T.rand(size, dtype: dtype, device: device)) if low.is_floating_point

        (low + (T.rand(size, dtype: :float64, device: device) * (high - low + 1)).floor).to(dtype)
      end

      private

      def valid_values?(tensor)
        ((tensor >= low) & (tensor <= high)).all.item
      end

      def nearest(tensor)
        T.minimum(T.maximum(tensor.to(dtype), low), high)
      end

      def prepend_shape(batch)
        super
        @low = low.expand(shape)
        @high = high.expand(shape)
      end

      def move(target)
        super
        @low, @high = [low, high].map { |bound| bound.to(device: target) }
      end

      def same_domain?(other)
        T.equal(low, other.low) && T.equal(high, other.high)
      end

      def details
        ", low=#{low.min.item}, high=#{high.max.item}"
      end
    end
  end
end
