# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Dzieli sekwencje na odcinki rozpoczynane przez wpis is_init i układa je w wierszach dopełnionych zerami.
    class TrajectoryPadding
      # Długości odcinków.
      attr_reader :lengths

      # is_init: maska bool o kształcie [sekwencje, czas].
      def initialize(is_init)
        @shape = is_init.sizes
        steps = @shape.last
        marks = Ops.flat_values(is_init)
        starts = marks.each_index.select { |index| marks[index] || (index % steps).zero? }
        @lengths = (starts + [marks.size]).each_cons(2).map { |first, last| last - first }
      end

      # Długość najdłuższego odcinka.
      def width
        lengths.max
      end

      # Czy każda sekwencja jest jednym odcinkiem?
      def trivial?
        lengths.size == @shape.first
      end

      # [sekwencje, czas, ...] -> [odcinki, width, ...]
      def pad(tensor)
        return tensor if trivial?

        rows = tensor.flatten(0, 1).split_with_sizes(lengths, 0)
        T::Nn::Utils::Rnn.pad_sequence(rows, batch_first: true)
      end

      # Odwrotność pad.
      def unpad(tensor)
        return tensor if trivial?

        rows = lengths.each_with_index.map { |length, row| tensor.select(0, row).narrow(0, 0, length) }
        T.cat(rows, 0).reshape(@shape + tensor.sizes.drop(2))
      end

      # Umieszcza wartości [odcinki, ...] w ostatnich krokach odcinków, a w pozostałych krokach zera.
      def place_at_ends(values)
        ends = lengths.inject([]) { |sums, length| sums << ((sums.last || -1) + length) }
        ends = T.tensor(ends, dtype: :int64, device: values.device)
        flat = T.zeros([@shape.inject(:*)] + values.sizes.drop(1), dtype: values.dtype, device: values.device)
        flat.index_copy(0, ends, values).reshape(@shape + values.sizes.drop(1))
      end
    end
  end
end
