# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Losuje fragmenty kolejnych kroków jednej trajektorii, np. do sieci rekurencyjnych.
    #
    # Dane muszą być zapisane w kolejności czasu. Próbka ma wsad [batch_size]; po reshape(-1, slice_len)
    # każdy wiersz jest fragmentem. Koniec fragmentu jest oznaczony wpisem [:next, :truncated], a początek
    # wpisem :is_init, jeśli dane go zawierają (transformacja InitTracker).
    class SliceSampler < Sampler
      # Długość fragmentu oraz wpisy z numerem trajektorii i końcem epizodu.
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
        count = slice_count(batch_size)
        allowed = starts(storage)
        slices(storage, Array.new(count) { allowed.sample(random: random) })
      end

      # Liczba fragmentów w partii.
      def slice_count(batch_size)
        return batch_size / slice_len if (batch_size % slice_len).zero?

        raise ArgumentError, "batch_size #{batch_size} is not a multiple of slice_len #{slice_len}"
      end

      # Pozycje, od których można zacząć fragment. Do następnego zapisu zwraca tę samą tablicę.
      def starts(storage)
        check_not_empty(storage)
        @starts ||= valid_starts(storage)
        raise "No trajectory has #{slice_len} consecutive steps" if @starts.empty?

        @starts
      end

      # Pozycje fragmentów o podanych początkach i wpisy oznaczające ich granice.
      def slices(storage, first)
        indices = first.flat_map { |start| Array.new(slice_len) { |offset| (start + offset) % storage.size } }
        [indices, boundaries(storage, indices)]
      end

      # Pozycja ostatniego zapisu; wyznacza początek danych w pełnej pamięci.
      def state_dict
        @last_written ? { last_written: T.tensor(@last_written, dtype: :int64) } : {}
      end

      def load_state_dict(state)
        @last_written = state[:last_written]&.item
        @starts = nil
        self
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

      def boundaries(storage, indices)
        stored = storage.get(indices)
        ends = marks(indices.size, slice_len - 1)
        ends |= stored.get(%i[next truncated]).cpu if stored.key?(%i[next truncated])
        entries = { %i[next truncated] => ends }
        entries[:is_init] = marks(indices.size, 0) | stored.get(:is_init).cpu if stored.key?(:is_init)
        entries
      end

      # Maska [size, 1] wskazująca krok position w każdym fragmencie.
      def marks(size, position)
        T.tensor(Array.new(size) { |index| index % slice_len == position }).unsqueeze(-1)
      end
    end
  end
end
