# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Numer jednej z n możliwości: 0...n.
    class Categorical < TensorSpec
      # Liczba wartości.
      attr_reader :n

      def initialize(n, shape: [], dtype: :int64)
        super(shape, dtype)
        @n = Integer(n)
        raise ArgumentError, "n must be positive, got #{n}" unless @n.positive?
      end

      def rand(batch = [])
        T.randint(n, Array(batch) + shape, device: device).to(dtype)
      end

      # Losuje możliwości wskazane maską bool [*wsad, n].
      def masked_rand(mask)
        raise ArgumentError, 'Every element needs at least one allowed value' unless mask.any(-1).all.item

        T.multinomial(mask.reshape([-1, n]).to(:float32), 1).reshape(mask.sizes[0...-1]).to(dtype)
      end

      # Postać one-hot numerów, z dodanym wymiarem n.
      def to_one_hot(tensor)
        T.one_hot(tensor.to(:int64), n).to(:bool)
      end

      # Opis tej samej dziedziny w postaci one-hot.
      def to_one_hot_spec
        OneHot.new(n, shape: shape + [n]).to(device)
      end

      private

      def valid_values?(tensor)
        ((tensor >= 0) & (tensor < n)).all.item
      end

      def nearest(tensor)
        tensor.clamp(0, n - 1).to(dtype)
      end

      def same_domain?(other) = n == other.n
      def details = ", n=#{n}"
    end

    # Wektor n wartości z jedną jedynką.
    class OneHot < TensorSpec
      # Liczba wartości, równa długości wektora.
      attr_reader :n

      def initialize(n, shape: nil, dtype: :bool)
        super(shape || [n], dtype)
        @n = Integer(n)
        return if self.shape.last == @n

        raise ArgumentError, "The last dimension of shape must equal n=#{n}, got #{self.shape.inspect}"
      end

      def rand(batch = [])
        from_index(T.randint(n, Array(batch) + shape[0...-1], device: device))
      end

      # Losuje możliwości wskazane maską bool [*wsad, n].
      def masked_rand(mask) = from_index(to_categorical_spec.masked_rand(mask))

      # Zamienia numer możliwości albo gotowy wektor na tensor one-hot.
      def encode(value)
        value.is_a?(Integer) ? from_index(T.full(shape[0...-1], value, dtype: :int64, device: device)) : super
      end

      # Numery możliwości dla tensora one-hot.
      def to_categorical(tensor)
        tensor.to(:int64).argmax(-1)
      end

      # Opis tej samej dziedziny w postaci numerów.
      def to_categorical_spec
        Categorical.new(n, shape: shape[0...-1]).to(device)
      end

      private

      def from_index(index)
        T.one_hot(index, n).to(dtype)
      end

      def valid_values?(tensor)
        values = tensor.to(:int64)
        (values.eq(0) | values.eq(1)).all.item && values.sum([-1]).eq(1).all.item
      end

      def nearest(tensor)
        from_index(tensor.to(:float32).argmax(-1))
      end

      def same_domain?(other) = n == other.n
      def details = ", n=#{n}"
    end

    # Kilka niezależnych wyborów: ostatni wymiar przechowuje numer dla każdego elementu nvec.
    class MultiCategorical < TensorSpec
      # Liczby wartości kolejnych składowych.
      attr_reader :nvec

      def initialize(nvec, shape: nil, dtype: :int64)
        super(shape || [nvec.size], dtype)
        @nvec = nvec.map { |n| Integer(n) }.freeze
        return if self.shape.last == nvec.size

        raise ArgumentError, "The last dimension of shape must equal #{nvec.size}, got #{self.shape.inspect}"
      end

      def rand(batch = [])
        T.stack(nvec.map { |n| T.randint(n, Array(batch) + shape[0...-1], device: device) }, -1).to(dtype)
      end

      # Maska [*wsad, nvec.sum] to złączone maski kolejnych wyborów.
      def masked_rand(mask)
        T.stack(nvec.zip(mask.split(nvec, -1)).map { |n, part| Categorical.new(n).masked_rand(part) }, -1).to(dtype)
      end

      private

      def limits
        T.tensor(nvec, dtype: dtype, device: device)
      end

      def valid_values?(tensor)
        ((tensor >= 0) & (tensor < limits)).all.item
      end

      def nearest(tensor)
        T.minimum(tensor.to(dtype).clamp_min(0), limits - 1)
      end

      def same_domain?(other) = nvec == other.nvec
      def details = ", nvec=#{nvec.inspect}"
    end

    # Kilka niezależnych wyborów zapisanych jako złączone wektory one-hot.
    class MultiOneHot < TensorSpec
      # Liczby wartości kolejnych składowych.
      attr_reader :nvec

      def initialize(nvec, shape: nil, dtype: :bool)
        super(shape || [nvec.sum], dtype)
        @nvec = nvec.map { |n| Integer(n) }.freeze
        return if self.shape.last == nvec.sum

        raise ArgumentError, "The last dimension of shape must equal #{nvec.sum}, got #{self.shape.inspect}"
      end

      def rand(batch = [])
        T.cat(parts.map { |part| part.rand(Array(batch) + shape[0...-1]) }, -1)
      end

      # Maska [*wsad, nvec.sum] to złączone maski kolejnych wyborów.
      def masked_rand(mask)
        T.cat(parts.zip(mask.split(nvec, -1)).map { |part, allowed| part.masked_rand(allowed) }, -1)
      end

      private

      def parts
        nvec.map { |n| OneHot.new(n, dtype: dtype).to(device) }
      end

      def valid_values?(tensor)
        parts.zip(tensor.split(nvec, -1)).all? { |part, values| part.include?(values) }
      end

      def nearest(tensor)
        T.cat(parts.zip(tensor.split(nvec, -1)).map { |part, values| part.project(values) }, -1)
      end

      def same_domain?(other) = nvec == other.nvec
      def details = ", nvec=#{nvec.inspect}"
    end

    # Niezależne wartości 0 i 1.
    class Binary < TensorSpec
      def initialize(shape: [1], dtype: :bool)
        super(shape, dtype)
      end

      def rand(batch = [])
        T.randint(2, Array(batch) + shape, device: device).to(dtype)
      end

      private

      def valid_values?(tensor)
        dtype == :bool || (tensor.eq(0) | tensor.eq(1)).all.item
      end

      def nearest(tensor)
        tensor.to(:bool).to(dtype)
      end
    end
  end
end
