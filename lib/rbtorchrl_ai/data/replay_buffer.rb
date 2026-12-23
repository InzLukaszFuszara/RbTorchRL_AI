# frozen_string_literal: true

require 'fileutils'

module RbTorchRLAI
  module Data
    # Bufor powtórek złożony z pamięci, samplera i sposobu zapisu.
    #
    #   buffer = ReplayBuffer.new(storage: LazyTensorStorage.new(10_000), batch_size: 64)
    #   buffer.extend(env.rollout(100))
    #   batch = buffer.sample
    #
    # Elementem może być krok albo cała sekwencja [czas]. Próbka zawiera wpis :index z pozycjami
    # elementów. Metody można wywoływać z wielu wątków.
    class ReplayBuffer
      include Enumerable

      # Części bufora i domyślna wielkość partii.
      attr_reader :storage, :sampler, :writer, :batch_size, :transform

      # transform: dowolny obiekt z metodą call(dict), stosowany do próbek.
      def initialize(storage:, sampler: RandomSampler.new, writer: RoundRobinWriter.new, batch_size: nil,
                     transform: nil)
        @storage = storage
        @sampler = sampler
        @writer = writer
        @batch_size = batch_size
        @transform = transform
        @lock = Monitor.new
      end

      # Dodaje słownik, którego pierwszy wymiar wsadu numeruje elementy. Zwraca pozycje zapisu.
      def extend(dict)
        raise ArgumentError, 'extend expects a TensorDict with a batch dimension; use add' if dict.batch_size.empty?

        @lock.synchronize do
          indices = writer.extend(storage, dict)
          sampler.written(indices) if indices.any?
          indices
        end
      end

      # Dodaje jeden element.
      def add(dict)
        extend(dict.unsqueeze(0)).first
      end

      # Losuje partię.
      def sample(count = batch_size)
        raise ArgumentError, 'Pass batch_size to the constructor or to sample' unless count

        batch = @lock.synchronize do
          indices, info = sampler.sample(storage, count)
          add_entries(storage.get(indices), info.merge(index: Ops.positions(indices)))
        end
        transform ? transform.call(batch) : batch
      end

      # Elementy spod wskazanych pozycji.
      def [](index)
        indices = Array(index.is_a?(Range) ? (0...size).to_a[index] : index)
        batch = @lock.synchronize { storage.get(indices) }
        index.is_a?(Integer) ? batch[0] : batch
      end

      # Losuje partie do końca epoki, a dla losowania ze zwracaniem bez końca.
      def each
        return enum_for(:each) unless block_given?

        loop do
          yield sample
          break if sampler.ran_out?
        end
        self
      end

      # Zmienia priorytety elementów o podanych pozycjach.
      def update_priority(indices, priorities)
        indices = Ops.flat_values(indices) if indices.is_a?(T::Tensor)
        priorities = Ops.flat_values(priorities) if priorities.is_a?(T::Tensor)
        @lock.synchronize { sampler.update_priority(indices, priorities) }
      end

      # Zmienia priorytety na podstawie próbki z wpisem priority_key zapisanym przez funkcję straty.
      def update_tensordict_priority(dict, priority_key: :td_error)
        index = dict.get(:index).reshape([dict.size, -1]).select(1, 0)
        update_priority(index, dict.get(priority_key).reshape([dict.size, -1]).amax([1]))
      end

      def size
        storage.size
      end
      alias length size

      def empty?
        storage.empty?
      end

      # Usuwa wszystkie elementy.
      def clear
        @lock.synchronize { [storage, sampler, writer].each(&:clear) }
        self
      end

      # Zapisuje dane, stan samplera i jego generatora liczb losowych do katalogu.
      def save(directory)
        FileUtils.mkdir_p(directory)
        @lock.synchronize do
          empty? ? Storage.remove_saved(directory) : storage.save(directory)
          state = { cursor: T.tensor(writer.cursor, dtype: :int64), random: Ops.random_state(sampler.random) }
          TensorDict.new(sampler.state_dict).update(state).save(File.join(directory, 'state.pt'))
        end
        self
      end

      # Odtwarza bufor zapisany przez save. Używaj wyłącznie zaufanych plików.
      def load(directory)
        state = TensorDict.load(File.join(directory, 'state.pt'))
        clear
        Storage.each_saved(directory) { |part| extend(part) }

        writer.cursor = state.delete(:cursor).item if writer.respond_to?(:cursor=)
        random = state.delete(:random) if state.key?(:random)
        sampler.load_state_dict(state.to_h)
        sampler.random = Ops.random_from_state(random) if random
        self
      end

      private

      # Wpisy opisujące elementy powtarza wzdłuż pozostałych wymiarów wsadu.
      def add_entries(batch, entries)
        shape = batch.batch_size
        device = batch.device || 'cpu'
        entries.each do |key, value|
          value = Ops.move(value, device)
          batch.set(key, value.dim < shape.size ? Ops.expand_right(value, shape) : value)
        end
        batch
      end
    end

    # Bufor losujący według priorytetów.
    class PrioritizedReplayBuffer < ReplayBuffer
      def initialize(storage:, alpha: 0.6, beta: 0.4, eps: 1e-8, **options)
        super(storage: storage, sampler: PrioritizedSampler.new(storage.max_size, alpha: alpha, beta: beta, eps: eps),
              **options)
      end
    end
  end
end
