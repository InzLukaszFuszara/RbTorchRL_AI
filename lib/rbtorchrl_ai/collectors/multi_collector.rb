# frozen_string_literal: true

module RbTorchRLAI
  module Collectors
    # Kolektor z kopią polityki działający w procesie potomnym.
    class CollectorWorker
      def initialize(collector)
        @collector = collector
      end

      # state: { weights: TensorDict, exploration: wartości harmonogramów } albo nil.
      def collect(state)
        load_state(state) if state
        @collector.collect
      end

      def reset
        @collector.reset
        nil
      end

      # Stan kolektora i globalnego generatora liczb losowych procesu.
      def state_dict
        @collector.state_dict.set(:generator, Ops.default_generator.get_state)
      end

      def load_state_dict(state)
        Ops.default_generator.set_state(state.get(:generator))
        @collector.load_state_dict(state)
        nil
      end

      def skip(frames)
        @collector.skip(frames)
        nil
      end

      def close = @collector.env.close

      private

      def load_state(state)
        policy = @collector.policy
        policy.load_state_dict(state[:weights])
        policy.explorations.zip(state[:exploration]) { |item, value| item.schedule.value = value }
      end
    end
    private_constant :CollectorWorker

    # Wspólna część kolektorów, które zbierają dane w kilku procesach.
    #
    # Procesy mają kopie polityki. Przy update_weights: true otrzymują bieżące wagi i postęp eksploracji przed każdą
    # partią, a przy false dopiero po wywołaniu update_policy_weights. Polityka z obiektu Proc nie jest aktualizowana.
    class MultiCollector
      include Enumerable
      include State

      # Polityka procesu głównego oraz liczby kroków: w jednej partii i łącznie (nil oznacza brak końca).
      attr_reader :policy, :frames_per_batch, :total_frames
      # Liczba kroków w odebranych partiach.
      attr_reader :frames

      # Blok tworzy środowisko procesu o podanym numerze. Pozostałe opcje jak w Collector; init_random_frames
      # dzieli się po równo między procesy.
      def initialize(count, policy = nil, frames_per_batch:, total_frames: nil, init_random_frames: 0,
                     update_weights: true, **options, &factory)
        raise ArgumentError, "#{self.class} needs a block that creates an environment" unless factory

        @policy = policy
        @frames_per_batch = frames_per_batch
        @total_frames = total_frames
        @update_weights = update_weights
        @frames = 0
        share = { frames_per_batch: worker_frames(count), init_random_frames: init_random_frames.fdiv(count).ceil }
        @workers = start(count, factory, options.merge(share))
      end

      # Zwraca partie do osiągnięcia total_frames.
      def each
        return enum_for(:each) unless block_given?

        yield collect while total_frames.nil? || frames < total_frames
        self
      end

      # Przekazuje bieżące wagi polityki przy najbliższym zleceniu dla każdego procesu.
      def update_policy_weights
        @outdated = @workers.dup
        self
      end

      # Kończy procesy.
      def close
        @workers.each(&:close)
        @workers = []
      end

      private

      def start(count, factory, options)
        base = Ops.random_seed
        policy = local_policy
        Array.new(count) do |index|
          Workers::WorkerProcess.new(seed: base + index) do
            CollectorWorker.new(Collector.new(factory.call(index), policy, **options))
          end
        end
      end

      # CUDA nie działa w procesach utworzonych przez fork, więc kolektory w procesach używają kopii na procesorze.
      def local_policy
        return policy unless policy.respond_to?(:networks) && Ops.cuda?(Modules.device_of(policy))

        Modules.deep_copy(policy).to('cpu')
      end

      def request(worker)
        worker.send_call(:collect, (worker_state if @update_weights || @outdated&.delete(worker)))
      end

      def worker_state
        return unless policy.respond_to?(:state_dict)

        { weights: policy.state_dict, exploration: explorations.map { |item| item.schedule.value } }
      end

      # Numery trajektorii różnych procesów nie mogą się powtarzać. Błąd w jednym procesie kończy wszystkie.
      def receive(worker)
        batch = worker.receive
        key = %i[collector traj_ids]
        batch.set(key, (batch.get(key) * @workers.size) + @workers.index(worker))
      rescue Workers::WorkerError
        close
        raise
      end

      def check_open
        raise IOError, "The #{self.class.name.split('::').last} is closed" if @workers.empty?
      end
    end

    # Czeka na wszystkie procesy i łączy ich dane w jedną partię o frames_per_batch krokach.
    #
    #   collector = MultiSyncCollector.new(4, policy, frames_per_batch: 4000, total_frames: 1_000_000) do |index|
    #     GymnasiumEnv.new('Hopper-v5', seed: index)
    #   end
    #   collector.each { |batch| ... }
    #   collector.close
    #
    # Partia ma wsad [procesy, czas], a dla środowisk z własnym wsadem [procesy * n, ..., czas].
    class MultiSyncCollector < MultiCollector
      # Zwraca partię złożoną z danych wszystkich procesów.
      def collect
        check_open
        @workers.each { |worker| request(worker) }
        batches = @workers.map { |worker| receive(worker) }
        @frames += frames_per_batch
        batches.first.dim == 1 ? TensorDict.stack(batches) : TensorDict.cat(batches)
      end

      # Kończy bieżące epizody.
      def reset
        @workers.each { |worker| worker.call(:reset) }
        self
      end

      # Stan wszystkich procesów.
      def state_dict
        check_open
        @workers.each_with_index.with_object(policy_state) do |(worker, index), state|
          state.set(:"worker#{index}", worker.call(:state_dict))
        end
      end

      # Liczba procesów musi być taka sama jak przy zapisie.
      def load_state_dict(state)
        check_open
        saved = state.keys.count { |key| key.start_with?('worker') }
        raise ArgumentError, "Saved state has #{saved} workers, not #{@workers.size}" if saved != @workers.size

        load_policy_state(state)
        @workers.each_with_index { |worker, index| worker.call(:load_state_dict, state.get(:"worker#{index}")) }
        self
      end

      private

      def worker_frames(count)
        return frames_per_batch / count if (frames_per_batch % count).zero?

        raise ArgumentError, "frames_per_batch #{frames_per_batch} is not a multiple of #{count} workers"
      end
    end

    # Zwraca partie w kolejności ukończenia. Procesy zbierają kolejne dane, gdy program uczy sieć.
    #
    # Każda partia o frames_per_batch krokach pochodzi z jednego procesu, a wagi użyte do jej zebrania mogą być starsze
    # o kilka kroków optymalizacji. Pasuje więc do metod off-policy.
    class MultiAsyncCollector < MultiCollector
      # Zwraca najwcześniej ukończoną partię jednego procesu.
      def collect
        check_open
        @requested ||= 0
        @waiting ||= []
        @workers.each { |worker| schedule(worker) } if @waiting.empty?
        schedule(@workers.first, force: true) if @waiting.empty?
        worker = next_ready
        batch = receive(worker)
        @frames += frames_per_batch
        schedule(worker)
        batch
      end

      # Procesy pracują w tle, więc stan nie zawiera ich epizodów: po wczytaniu zaczynają się od nowa.
      def state_dict = policy_state

      def load_state_dict(state)
        check_open
        @waiting&.each(&:receive)
        @waiting = []
        load_policy_state(state)
        @requested = frames
        @workers.each { |worker| worker.call(:skip, frames / @workers.size) }
        self
      end

      private

      def worker_frames(_count) = frames_per_batch

      # Zleca zbieranie, dopóki zlecone partie nie wyczerpią total_frames.
      def schedule(worker, force: false)
        return if total_frames && @requested >= total_frames && !force

        request(worker)
        @requested += frames_per_batch
        @waiting << worker
      end

      # Spośród gotowych procesów wybiera ten, który czeka najdłużej.
      def next_ready
        ready, = IO.select(@waiting.map(&:socket))
        worker = @waiting.find { |item| ready.include?(item.socket) }
        @waiting.delete(worker)
      end
    end
  end
end
