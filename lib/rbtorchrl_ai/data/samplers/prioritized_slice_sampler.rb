# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Losuje fragmenty trajektorii jak SliceSampler, z początkami wybieranymi według priorytetów.
    #
    # Szansa fragmentu zależy od priorytetu jego pierwszego kroku. Wszystkie kroki fragmentu mają tę samą
    # wagę we wpisie :priority_weight.
    class PrioritizedSliceSampler < PrioritizedSampler
      # Opcje slice_len, end_key i traj_key jak w SliceSampler, pozostałe jak w PrioritizedSampler.
      def initialize(max_capacity, slice_len:, alpha:, beta:, eps: 1e-8, end_key: %i[next done], traj_key: nil,
                     seed: nil)
        @slicer = SliceSampler.new(slice_len: slice_len, end_key: end_key, traj_key: traj_key, seed: seed)
        super(max_capacity, alpha: alpha, beta: beta, eps: eps, seed: seed)
      end

      # Długość fragmentu.
      def slice_len = @slicer.slice_len

      def clear
        super
        @slicer.clear
        forget_starts
      end

      def written(indices)
        super
        @slicer.written(indices)
      end

      def sample(storage, batch_size)
        count = @slicer.slice_count(batch_size)
        allow(@slicer.starts(storage))
        first = draw(@start_sums, storage.size, count)
        indices, entries = @slicer.slices(storage, first)
        repeated = weights(first, storage.size).flat_map { |weight| [weight] * slice_len }
        [indices, entries.merge(priority_weight: T.tensor(repeated, dtype: :float32))]
      end

      def update_priority(indices, priorities)
        super
        indices.each { |index| @start_sums[index] = @sums[index] if @allowed.key?(index) }
      end

      def state_dict = super.merge(@slicer.state_dict)

      def load_state_dict(state)
        super
        @slicer.load_state_dict(state)
        self
      end

      private

      def forget_starts
        @start_sums = SumTree.new(@max_capacity)
        @starts = nil
        @allowed = {}
      end

      # Utrzymuje drzewo priorytetów samych początków. Po zapisie zmienia tylko różniące się pozycje.
      def allow(starts)
        return if starts.equal?(@starts)

        allowed = starts.to_h { |index| [index, true] }
        @allowed.each_key { |index| @start_sums[index] = 0.0 unless allowed.key?(index) }
        allowed.each_key { |index| @start_sums[index] = @sums[index] unless @allowed.key?(index) }
        @starts = starts
        @allowed = allowed
      end
    end
  end
end
