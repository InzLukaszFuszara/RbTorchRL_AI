# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Drzewo przedziałowe: zmiana wartości i redukcja przedziału w czasie O(log n).
    class SegmentTree
      attr_reader :size

      def initialize(size, identity, &operation)
        @size = size
        @capacity = 1
        @capacity *= 2 while @capacity < size
        @identity = identity
        @operation = operation
        @nodes = Array.new(2 * @capacity, identity)
      end

      # Wartość liścia.
      def [](index)
        @nodes[@capacity + index]
      end

      # Zmienia liść i wyniki wszystkich węzłów nad nim.
      def []=(index, value)
        node = @capacity + index
        @nodes[node] = value
        while node > 1
          node /= 2
          @nodes[node] = @operation.call(@nodes[2 * node], @nodes[(2 * node) + 1])
        end
      end

      # Redukcja elementów first...last.
      def query(first = 0, last = size)
        left = @capacity + first
        right = @capacity + last
        result = @identity
        while left < right
          left, result = take(left, result) if left.odd?
          right, result = take_before(right, result) if right.odd?
          left /= 2
          right /= 2
        end
        result
      end

      private

      def take(node, result)
        [node + 1, @operation.call(result, @nodes[node])]
      end

      def take_before(node, result)
        [node - 1, @operation.call(result, @nodes[node - 1])]
      end
    end

    # Drzewo sum z wyszukiwaniem według sumy narastającej.
    class SumTree < SegmentTree
      def initialize(size)
        super(size, 0.0) { |left, right| left + right }
      end

      # Najmniejsza pozycja, dla której suma elementów do niej włącznie przekracza mass.
      def scan(mass)
        node = 1
        while node < @capacity
          node *= 2
          next if mass < @nodes[node] || @nodes[node + 1].zero?

          mass -= @nodes[node]
          node += 1
        end
        node - @capacity
      end
    end

    # Drzewo minimów.
    class MinTree < SegmentTree
      def initialize(size)
        super(size, Float::INFINITY) { |left, right| [left, right].min }
      end
    end
  end
end
