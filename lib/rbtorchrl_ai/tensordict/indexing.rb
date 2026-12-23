# frozen_string_literal: true

module RbTorchRLAI
  class TensorDict
    # Dostęp przez []: symbole i napisy są kluczami, pozostałe wartości indeksują pierwszy wymiar wsadu.
    module Indexing
      # td[:obs], td[:next, :reward], td[0], td[1..3], td[tensor_indeksów], td[maska_bool].
      def [](*index)
        return get(index) if key_index?(index)
        raise ArgumentError, "Expected one index, got #{index.size}" unless index.size == 1

        idx = index.first
        idx = Ops.index_tensor(idx) if idx.is_a?(Array)
        apply(batch_size: Ops.indexed_shape(batch_size, idx)) { |tensor| Ops.index(tensor, idx) }
      end

      # td[:obs] = tensor albo td[indeks] = słownik. Zapis pod indeksem zmienia dane w miejscu.
      def []=(*index, value)
        if key_index?(index)
          set(index, value)
        elsif index.size == 1
          value.each_leaf { |key, tensor| Ops.index_set(get(key), index.first, tensor) }
        else
          raise ArgumentError, "Expected one index, got #{index.size}"
        end
      end

      # Liczba elementów pierwszego wymiaru wsadu.
      def size
        batch_size.first || raise(IndexError, 'A TensorDict with an empty batch_size has no size')
      end
      alias length size

      # Liczba elementów wsadu.
      def numel
        batch_size.inject(1, :*)
      end

      # Liczba wymiarów wsadu.
      def dim
        batch_size.size
      end

      private

      def key_index?(index)
        index.flatten.any? && index.flatten.all? { |part| part.is_a?(Symbol) || part.is_a?(String) }
      end
    end
  end
end
