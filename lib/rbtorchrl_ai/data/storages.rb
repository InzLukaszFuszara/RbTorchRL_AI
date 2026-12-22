# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Pamięć bufora powtórek. Klasa bazowa.
    class Storage
      attr_reader :max_size, :size

      def initialize(max_size)
        raise ArgumentError, "max_size must be positive, got #{max_size}" unless max_size.positive?

        @max_size = max_size
        @size = 0
      end
      alias length size

      # Zapisuje słownik o wsadzie [indeksy.size] pod wskazanymi pozycjami.
      def set(indices, dict)
        return if indices.empty?

        write(indices, dict)
        @size = [size, indices.max + 1].max
      end

      # Słownik z elementami spod wskazanych pozycji.
      def get(indices)
        out = indices.grep_v(0...size).first
        raise IndexError, "Index #{out} is out of bounds for storage of size #{size}" if out

        read(indices)
      end

      def empty?
        size.zero?
      end

      def clear
        @size = 0
      end
    end

    # Przechowuje osobny TensorDict na element. Kształty elementów przy odczycie muszą być zgodne.
    class ListStorage < Storage
      def initialize(max_size)
        super
        @items = []
      end

      def clear
        super
        @items.clear
      end

      private

      def write(indices, dict)
        indices.each_with_index { |index, position| @items[index] = dict[position].detach.clone }
      end

      def read(indices)
        TensorDict.stack(@items.values_at(*indices))
      end
    end

    # Przechowuje dane w ciągłych tensorach o rozmiarze max_size, tworzonych przy pierwszym zapisie.
    class LazyTensorStorage < Storage
      private

      def write(indices, dict)
        @data ||= dict.apply(batch_size: [max_size] + dict.batch_size.drop(1)) do |tensor|
          T.zeros([max_size] + tensor.sizes.drop(1), dtype: tensor.dtype)
        end
        check_keys(dict)
        @data[position(indices)] = dict.detach
      end

      def read(indices)
        @data[T.tensor(indices, dtype: :int64)]
      end

      # Ciągły zakres pozycji zapisuje się bez tensora indeksów.
      def position(indices)
        range = indices.first..indices.last
        range.size == indices.size && indices.each_cons(2).all? { |a, b| b == a + 1 } ? range : T.tensor(indices)
      end

      def check_keys(dict)
        difference = @data.leaf_keys.to_set ^ dict.leaf_keys.to_set
        return if difference.empty?

        raise KeyError, "Written data and the storage differ in keys: #{difference.to_a.inspect}"
      end
    end
  end
end
