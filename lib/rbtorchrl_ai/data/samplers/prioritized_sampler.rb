# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Losuje z prawdopodobieństwem proporcjonalnym do (priorytet + eps)**alpha.
    #
    # Wpis :priority_weight zawiera wagi (p / p_min)**-beta korygujące obciążenie próbek
    # (Schaul i in., Prioritized Experience Replay).
    class PrioritizedSampler < Sampler
      attr_reader :alpha, :eps, :max_priority
      # Wykładnik wag, zwykle zwiększany do 1 w trakcie uczenia.
      attr_accessor :beta

      def initialize(max_capacity, alpha:, beta:, eps: 1e-8, seed: nil)
        super(seed: seed)
        raise ArgumentError, "alpha must not be negative, got #{alpha}" if alpha.negative?
        raise ArgumentError, "beta must not be negative, got #{beta}" if beta.negative?

        @max_capacity = max_capacity
        @alpha = alpha
        @beta = beta
        @eps = eps
        clear
      end

      def clear
        @sums = SumTree.new(@max_capacity)
        @minima = MinTree.new(@max_capacity)
        @max_priority = nil
      end

      def sample(storage, batch_size)
        check_not_empty(storage)
        total = @sums.query(0, storage.size)
        lowest = @minima.query(0, storage.size)
        indices = Array.new(batch_size) { [@sums.scan(random.rand * total), storage.size - 1].min }
        weights = indices.map { |index| (@sums[index] / lowest)**-beta }
        [indices, { priority_weight: T.tensor(weights, dtype: :float32) }]
      end

      # Nowe elementy otrzymują największy dotychczasowy priorytet, więc zostaną szybko użyte.
      def written(indices)
        update_priority(indices, max_priority || 1.0)
      end

      # priorities to liczba albo tablica o rozmiarze indices.
      def update_priority(indices, priorities)
        priorities = Array.new(indices.size, priorities) if priorities.is_a?(Numeric)
        check_priorities(indices, priorities)
        indices.zip(priorities) do |index, priority|
          @sums[index] = @minima[index] = (priority + eps)**alpha
        end
        @max_priority = [max_priority, *priorities].compact.max
      end

      def state_dict
        leaves = Array.new(@max_capacity) { |index| @sums[index] }
        { priorities: T.tensor(leaves, dtype: :float64), max_priority: T.tensor(max_priority || -1.0, dtype: :float64) }
      end

      def load_state_dict(state)
        clear
        Ops.flat_values(state.fetch(:priorities)).each_with_index do |value, index|
          @sums[index] = @minima[index] = value if value.positive?
        end
        highest = state.fetch(:max_priority).item
        @max_priority = highest unless highest.negative?
        self
      end

      private

      def check_priorities(indices, priorities)
        unless indices.size == priorities.size
          raise ArgumentError, "Got #{priorities.size} priorities for #{indices.size} indices"
        end
        return if priorities.all? { |priority| priority.finite? && !priority.negative? }

        raise ArgumentError, 'Priorities must be finite and not negative'
      end
    end
  end
end
