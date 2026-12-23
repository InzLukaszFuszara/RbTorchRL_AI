# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Wybiera pozycje próbek. sample zwraca parę: tablica pozycji i Hash dodatkowych wpisów.
    class Sampler
      # Generator Random, z którego korzysta losowanie.
      attr_accessor :random

      # seed: ziarno; bez niego pochodzi z globalnego generatora LibTorch.
      def initialize(seed: nil)
        @random = Random.new(seed || Ops.random_seed)
      end

      def sample(_storage, _batch_size)
        raise NotImplementedError, "#{self.class} must define sample"
      end

      # Informacja o zapisie nowych elementów.
      def written(_indices); end

      # Zmienia priorytety; samplery bez priorytetów ją pomijają.
      def update_priority(_indices, _priorities); end

      def clear; end

      # Czy epoka danych się skończyła? Dotyczy losowania bez zwracania.
      def ran_out? = false

      # Stan do zapisu na dysk jako Hash tensorów.
      def state_dict = {}
      def load_state_dict(_state) = self

      private

      def check_not_empty(storage)
        raise 'Cannot sample from an empty storage' if storage.empty?
      end
    end

    # Losuje ze zwracaniem z rozkładu jednostajnego.
    class RandomSampler < Sampler
      def sample(storage, batch_size)
        check_not_empty(storage)
        [Array.new(batch_size) { random.rand(storage.size) }, {}]
      end
    end

    # Losuje bez zwracania. Po wyczerpaniu danych zaczyna nową epokę.
    class SamplerWithoutReplacement < Sampler
      # drop_last pomija niepełną partię na końcu epoki, shuffle: false zachowuje kolejność zapisu.
      def initialize(drop_last: false, shuffle: true, seed: nil)
        super(seed: seed)
        @drop_last = drop_last
        @shuffle = shuffle
        @pending = nil
        @ran_out = false
      end

      def sample(storage, batch_size)
        check_not_empty(storage)
        @pending ||= permutation(storage.size)
        if @drop_last && @pending.size < batch_size
          raise ArgumentError, "batch_size #{batch_size} exceeds the storage size #{storage.size} with drop_last: true"
        end

        batch = @pending.shift(batch_size)
        @ran_out = @pending.empty? || (@drop_last && @pending.size < batch_size)
        @pending = nil if @ran_out
        [batch, {}]
      end

      def written(_indices)
        @pending = nil
      end

      def clear
        @pending = nil
        @ran_out = false
      end

      def ran_out? = @ran_out

      # Pozycje, których nie wylosowano jeszcze w bieżącej epoce.
      def state_dict
        @pending ? { pending: T.tensor(@pending, dtype: :int64) } : {}
      end

      def load_state_dict(state)
        @pending = state[:pending] && Ops.flat_values(state[:pending])
        self
      end

      private

      def permutation(size)
        @shuffle ? (0...size).to_a.shuffle(random: random) : (0...size).to_a
      end
    end
  end
end
