# frozen_string_literal: true

module RbTorchRLAI
  module Trainers
    # Zapisuje stan uczenia co interval kroków środowiska i zostawia keep najnowszych kopii.
    #
    #   trainer.attach(Checkpointer.new('kopie', interval: 50_000))
    #   latest = Checkpointer.latest('kopie')
    #   trainer.load(latest) if latest
    #   trainer.train
    #
    # Każda kopia ma katalog step_<liczba kroków>. Powstaje pod inną nazwą i dostaje właściwą dopiero po zapisaniu
    # wszystkich plików, więc przerwany program nie zostawia niepełnej kopii.
    class Checkpointer
      PATTERN = /\Astep_(\d+)\z/
      private_constant :PATTERN

      # Katalog kopii, liczba kroków między nimi i liczba przechowywanych kopii (nil oznacza wszystkie).
      attr_reader :directory, :interval, :keep

      # Katalogi kopii od najstarszej.
      def self.all(directory)
        return [] unless Dir.exist?(directory)

        names = Dir.children(directory).grep(PATTERN).sort_by { |name| name[PATTERN, 1].to_i }
        names.map { |name| File.join(directory, name) }
      end

      # Katalog najnowszej kopii albo nil.
      def self.latest(directory) = all(directory).last

      # keep: nil zostawia wszystkie kopie. buffer: false nie zapisuje danych bufora.
      def initialize(directory, interval:, keep: 3, buffer: true)
        raise ArgumentError, "interval must be positive, got #{interval}" unless interval.positive?
        raise ArgumentError, "keep must be positive, got #{keep}" if keep && !keep.positive?

        @directory = directory
        @interval = interval
        @keep = keep
        @buffer = buffer
        @saved = 0
      end

      # Zapisuje kopie w czasie uczenia trenera.
      def attach_to(trainer)
        trainer.on(:checkpoint) do |_, _|
          save(trainer) if trainer.collector.frames / interval > @saved
        end
      end

      # Zapisuje kopię niezależnie od interval i zwraca jej katalog.
      def save(trainer)
        frames = trainer.collector.frames
        @saved = frames / interval
        target = File.join(directory, "step_#{frames}")
        partial = "#{target}.partial"
        FileUtils.rm_rf(partial)
        trainer.save(partial, buffer: @buffer)
        FileUtils.rm_rf(target)
        File.rename(partial, target)
        remove_old
        target
      end

      def state_dict = TensorDict.new({ saved: T.tensor(@saved) })

      def load_state_dict(state)
        @saved = state.get(:saved).item
        self
      end

      private

      def remove_old
        FileUtils.rm_rf(self.class.all(directory)[0...-keep]) if keep
      end
    end

    # Kończy uczenie, gdy miara trenera nie poprawia się przez patience kroków środowiska.
    #
    # monitor to nazwa z trainer.metrics, np. wynik Evaluator. Dołącz ten składnik po tym, który zapisuje miarę.
    class EarlyStopping
      # Najlepsza dotychczasowa wartość miary.
      attr_reader :best_score

      # mode: :max albo :min. wait_for: liczba kroków, po której zaczyna się obserwacja miary.
      def initialize(monitor: :evaluation_reward, mode: :max, min_delta: 0.0, patience: 100_000, wait_for: 0)
        raise ArgumentError, "Unknown mode #{mode.inspect}, expected :max or :min" unless %i[max min].include?(mode)
        raise ArgumentError, 'patience and wait_for must not be negative' if patience.negative? || wait_for.negative?

        @monitor = monitor.to_sym
        @sign = mode == :max ? 1 : -1
        @min_delta = min_delta
        @patience = patience
        @wait_for = wait_for
        @best_frames = 0
      end

      # Sprawdza miarę po każdej partii danych trenera.
      def attach_to(trainer)
        trainer.on(:batch_done) { |_, _| check(trainer) }
      end

      def state_dict
        TensorDict.new({ best: T.tensor(best_score || Float::NAN, dtype: :float64), frames: T.tensor(@best_frames) })
      end

      def load_state_dict(state)
        best = state.get(:best).item
        @best_score = best.nan? ? nil : best
        @best_frames = state.get(:frames).item
        self
      end

      private

      def check(trainer)
        score = trainer.metrics[@monitor]
        frames = trainer.collector.frames
        return if score.nil? || frames < @wait_for
        return trainer.request_stop("#{@monitor} became non-finite (#{score})") unless score.to_f.finite?

        if best_score.nil? || (score - best_score) * @sign > @min_delta
          @best_score = score
          @best_frames = frames
        elsif frames - @best_frames >= @patience
          trainer.request_stop("#{@monitor} did not improve for #{frames - @best_frames} frames")
        end
      end
    end

    # Zmienia krok uczenia tak, aby rozbieżność KL kolejnych polityk była bliska target_kl (Rudin i in., Learning to
    # Walk in Minutes). Dotyczy strat z wpisem :kl_approx, np. ClipPPOLoss.
    #
    # Rozbieżność większa niż 2 * target_kl dzieli krok przez factor, a dodatnia i mniejsza niż target_kl / 2 mnoży go.
    class KLAdaptiveLR
      # Optymalizator i ostatnia rozbieżność.
      attr_reader :optimizer, :last_kl

      # min_lr i max_lr: granice kroku uczenia.
      def initialize(optimizer, target_kl:, factor: 1.5, min_lr: 1e-5, max_lr: 1e-2)
        raise ArgumentError, "target_kl must be positive, got #{target_kl}" unless target_kl.positive?
        raise ArgumentError, "factor must be greater than 1, got #{factor}" unless factor > 1
        raise ArgumentError, "Expected 0 < min_lr <= max_lr, got #{min_lr}, #{max_lr}" unless min_lr.positive? &&
                                                                                              min_lr <= max_lr

        @optimizer = optimizer
        @target_kl = target_kl
        @factor = factor
        @range = min_lr..max_lr
      end

      # Po każdym kroku optymalizacji używa rozbieżności zmierzonej na jego partii.
      def attach_to(trainer)
        trainer.on(:after_optim) { |_, losses| step(losses.get(:kl_approx)) }
      end

      def step(divergence)
        divergence = divergence.item if divergence.is_a?(T::Tensor)
        raise ArgumentError, "The KL divergence must be finite, got #{divergence}" unless divergence.finite?

        scale = scale_for(divergence)
        optimizer.param_groups.each { |group| group.options.lr = (group.options.lr * scale).clamp(@range) }
        @last_kl = divergence
        self
      end

      # Bieżący krok uczenia każdej grupy parametrów.
      def last_lr = optimizer.param_groups.map { |group| group.options.lr }

      private

      def scale_for(divergence)
        return 1.0 / @factor if divergence > 2 * @target_kl

        divergence.positive? && divergence < 0.5 * @target_kl ? @factor : 1.0
      end
    end

    # Przerywa kroki optymalizacji na bieżącej partii, gdy polityka oddaliła się od tej, która zebrała dane:
    # wpis :kl_approx przekracza max_kl.
    class KLStopping
      # max_kl: największa dopuszczalna rozbieżność.
      def initialize(max_kl)
        raise ArgumentError, "max_kl must be positive, got #{max_kl}" unless max_kl.positive?

        @max_kl = max_kl
      end

      # Sprawdza rozbieżność po każdym kroku optymalizacji trenera.
      def attach_to(trainer)
        trainer.on(:after_optim) { |_, losses| trainer.skip_updates if losses.get(:kl_approx).item > @max_kl }
      end
    end
  end
end
