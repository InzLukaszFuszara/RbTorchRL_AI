# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Losuje fragmenty kolejnych kroków jednej trajektorii, np. do sieci rekurencyjnych.
    #
    # Dane muszą być zapisane w kolejności czasu. Próbka ma wsad [batch_size]; po reshape(-1, slice_len)
    # każdy wiersz jest fragmentem. Koniec fragmentu jest oznaczony wpisem [:next, :truncated].
    class SliceSampler < Sampler
      attr_reader :slice_len, :end_key, :traj_key

      # Trajektorie rozdziela wpis end_key (koniec epizodu) albo, gdy podano traj_key, zmiana numeru
      # trajektorii, np. [:collector, :traj_ids] z kolektora.
      def initialize(slice_len:, end_key: %i[next done], traj_key: nil, seed: nil)
        super(seed: seed)
        raise ArgumentError, "slice_len must be positive, got #{slice_len}" unless slice_len.positive?

        @slice_len = slice_len
        @end_key = end_key
        @traj_key = traj_key
        @last_written = nil
      end

      def written(indices)
        @last_written = indices.last
        @starts = nil
      end

      def clear
        @last_written = nil
        @starts = nil
      end

      def sample(storage, batch_size)
        check_not_empty(storage)
        unless (batch_size % slice_len).zero?
          raise ArgumentError, "batch_size #{batch_size} is not a multiple of slice_len #{slice_len}"
        end

        @starts ||= valid_starts(storage)
        raise "No trajectory has #{slice_len} consecutive steps" if @starts.empty?

        indices = Array.new(batch_size / slice_len) { @starts.sample(random: random) }.flat_map do |start|
          Array.new(slice_len) { |offset| (start + offset) % storage.size }
        end
        [indices, { %i[next truncated] => slice_ends(storage, indices) }]
      end

      private

      # Pozycje, od których slice_len kroków należy do jednej trajektorii.
      def valid_starts(storage)
        size = storage.size
        ends = trajectory_ends(storage.get((0...size).to_a))
        first = size == storage.max_size && @last_written ? @last_written + 1 : 0
        run = 0
        Array.new(size) { |offset| (first + offset) % size }.each_with_object([]) do |index, starts|
          run += 1
          starts << ((index - slice_len + 1) % size) if run >= slice_len
          run = 0 if ends[index]
        end
      end

      def trajectory_ends(data)
        return Ops.flat_values(data.get(end_key).reshape([data.size, -1]).any(1)) unless traj_key

        ids = Ops.flat_values(data.get(traj_key))
        ids.each_index.map { |index| ids[index] != ids[(index + 1) % ids.size] }
      end

      def slice_ends(storage, indices)
        marks = T.tensor(Array.new(indices.size) { |position| ((position + 1) % slice_len).zero? }).unsqueeze(-1)
        stored = storage.get(indices).get(%i[next truncated], nil)
        stored ? marks | stored : marks
      end
    end
  end
end
