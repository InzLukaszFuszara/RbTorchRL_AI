# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Zapisuje kolejne elementy cyklicznie, zastępując najstarsze.
    class RoundRobinWriter
      # Pozycja następnego zapisu.
      attr_accessor :cursor

      def initialize
        @cursor = 0
      end

      # Dodaje elementy i zwraca pozycje, pod którymi je zapisano.
      def extend(storage, dict)
        dict = dict[(dict.size - storage.max_size)..] if dict.size > storage.max_size
        indices = Array.new(dict.size) { |offset| (cursor + offset) % storage.max_size }
        head = [storage.max_size - cursor, dict.size].min
        storage.set(indices.first(head), dict[0...head])
        storage.set(indices.drop(head), dict[head..]) if head < dict.size
        @cursor = (cursor + dict.size) % storage.max_size
        indices
      end

      def clear
        @cursor = 0
      end
    end

    # Zachowuje elementy o największej wartości wpisu rank_key.
    #
    # Dla wpisu wieloelementowego (np. całej trajektorii) wartości są sumowane.
    class MaxValueWriter
      # Wpis, według którego wybierane są elementy.
      attr_reader :rank_key

      # rank_key: wpis, według którego wybierane są elementy.
      def initialize(rank_key: %i[next reward])
        @rank_key = rank_key
        @ranks = []
      end

      # Zwraca pozycje zapisanych elementów; element zbyt słaby jest pomijany.
      def extend(storage, dict)
        scores = Ops.flat_values(dict.get(rank_key).to(:float32).flatten(1, -1).sum([1]))
        scores.each_with_index.filter_map do |score, row|
          index = slot_for(storage, score)
          next unless index

          @ranks[index] = score
          storage.set([index], dict[row..row])
          index
        end
      end

      # Liczba zapisanych elementów.
      def cursor
        @ranks.size
      end

      def clear
        @ranks.clear
      end

      private

      def slot_for(storage, score)
        return @ranks.size if @ranks.size < storage.max_size

        lowest = @ranks.each_with_index.min.last
        lowest if score > @ranks[lowest]
      end
    end
  end
end
