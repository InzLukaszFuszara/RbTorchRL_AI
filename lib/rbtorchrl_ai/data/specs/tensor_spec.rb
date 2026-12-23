# frozen_string_literal: true

module RbTorchRLAI
  # Dane: specyfikacje tensorów, bufory powtórek i przetwarzanie trajektorii.
  module Data
    # Opis dziedziny tensora: kształt, typ i dopuszczalne wartości. Klasa bazowa.
    class TensorSpec
      # Kształt, typ i urządzenie wartości.
      attr_reader :shape, :dtype, :device

      def initialize(shape, dtype)
        @shape = Array(shape).freeze
        @dtype = dtype
        @device = 'cpu'
      end

      # Losuje element dziedziny. batch dodaje wymiary z lewej strony.
      def rand(_batch = [])
        raise NotImplementedError, "#{self.class} must define rand"
      end
      alias sample rand

      # Czy tensor (z dowolnymi wymiarami wsadu) należy do dziedziny?
      def include?(tensor)
        matches_layout?(tensor) && valid_values?(tensor)
      end

      # Najbliższy element dziedziny.
      def project(tensor)
        include?(tensor) ? tensor : nearest(tensor)
      end

      # Tensor zer. batch dodaje wymiary z lewej strony.
      def zero(batch = [])
        T.zeros(Array(batch) + shape, dtype: dtype, device: device)
      end

      # Tensor jedynek. batch dodaje wymiary z lewej strony.
      def one(batch = [])
        T.ones(Array(batch) + shape, dtype: dtype, device: device)
      end

      # Zamienia wartość Ruby na tensor zgodny z opisem.
      def encode(value)
        tensor = Ops.as_tensor(value, dtype: dtype, device: device)
        tensor = tensor.reshape(shape) if tensor.numel == shape.inject(1, :*)
        return tensor if include?(tensor)

        raise ArgumentError, "Value #{value.inspect} does not belong to #{inspect}"
      end

      # Ten sam opis z wymiarami wsadu dodanymi z lewej strony.
      def expand(batch)
        dup.tap { |spec| spec.send(:prepend_shape, Array(batch)) }
      end

      # Ta sama specyfikacja dla tensorów na podanym urządzeniu.
      def to(target)
        target == device ? self : dup.tap { |spec| spec.send(:move, target) }
      end

      # Porównuje klasę, kształt, typ i granice.
      def ==(other)
        other.class == self.class && other.shape == shape && other.dtype == dtype && same_domain?(other)
      end

      def inspect
        "#{self.class.name.split('::').last}(shape=#{shape.inspect}, dtype=#{dtype}#{details})"
      end
      alias to_s inspect

      private

      def matches_layout?(tensor)
        tensor.dtype == dtype && tensor.sizes.last(shape.size) == shape
      end

      def prepend_shape(batch)
        @shape = (batch + shape).freeze
      end

      def move(target)
        @device = target
      end

      def valid_values?(_tensor) = true
      def nearest(tensor) = tensor.to(dtype)
      def same_domain?(_other) = true
      def details = ''
    end
  end
end
