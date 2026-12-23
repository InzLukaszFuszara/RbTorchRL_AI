# frozen_string_literal: true

require_relative 'collectors/split_trajectories'
require_relative 'collectors/state'
require_relative 'collectors/multi_collector'

module RbTorchRLAI
  # Zbieranie danych ze środowisk.
  module Collectors
    # Zbiera kolejne partie kroków w bieżącym wątku. Epizody trwają między partiami.
    #
    #   collector = Collector.new(env, policy, frames_per_batch: 256, total_frames: 10_000)
    #   collector.each { |batch| buffer.extend(batch.flatten) }
    #
    # Partia ma wsad [*env.batch_size, czas]. Wpis [:collector, :traj_ids] numeruje trajektorie.
    class Collector
      include Enumerable
      include State

      # Środowisko, polityka oraz liczby kroków: w jednej partii i łącznie (nil oznacza brak końca).
      attr_reader :env, :policy, :frames_per_batch, :total_frames
      # Liczba dotychczas zebranych kroków.
      attr_reader :frames

      # policy: nil daje akcje losowe. init_random_frames: liczba początkowych kroków z losowymi akcjami.
      # total_frames: nil zbiera bez końca. postproc: obiekt z metodą call, np. Data::MultiStep.
      def initialize(env, policy = nil, frames_per_batch:, total_frames: nil, init_random_frames: 0,
                     exploration_type: :random, postproc: nil, policy_device: nil, storing_device: nil)
        @env = env
        @policy = policy
        @frames_per_batch = frames_per_batch
        @total_frames = total_frames
        @init_random_frames = init_random_frames
        @exploration_type = exploration_type
        @postproc = postproc
        @devices = { policy: policy_device&.to_s, storing: storing_device&.to_s }
        @frames = 0
        @width = env.batch_size.inject(1, :*)
        return if frames_per_batch.positive? && (frames_per_batch % @width).zero?

        raise ArgumentError, "frames_per_batch #{frames_per_batch} is not a positive multiple of #{@width} environments"
      end

      # Zwraca partie do osiągnięcia total_frames.
      def each
        return enum_for(:each) unless block_given?

        yield collect while total_frames.nil? || frames < total_frames
        self
      end

      # Zbiera jedną partię.
      def collect
        batch = T::NoGradGuard.new do
          Modules.with_exploration_type(@exploration_type) { gather(frames_per_batch / @width) }
        end
        batch = batch.to(device: @devices[:storing]) if @devices[:storing]
        @postproc ? @postproc.call(batch) : batch
      end

      # Kończy bieżące epizody; następna partia zacznie się od resetu.
      def reset
        @current = nil
        renumber if @ids
        self
      end

      # Ustawia licznik kroków i zaczyna nowe epizody.
      def skip(count)
        @frames = count
        reset
      end

      # Stan do wznowienia zbierania: licznik kroków, bieżące epizody, środowisko i polityka.
      def state_dict
        state = policy_state.set(:env, env.state_dict)
        state.set(:current, @current) if @current && env.resumable?
        state.set(:traj_ids, T.tensor([*@ids, @next_id], dtype: :int64)) if @ids
        state
      end

      # Epizody środowisk, których stanu nie da się zapisać (np. Gymnasium), zaczynają się od nowa.
      def load_state_dict(state)
        load_policy_state(state)
        env.load_state_dict(state.get(:env))
        *@ids, @next_id = Ops.flat_values(state.get(:traj_ids)) if state.key?(:traj_ids)
        return reset unless state.key?(:current)

        @current = state.get(:current).rebatch(env.batch_size).to(device: env.device)
        self
      end

      private

      def gather(length)
        @current ||= env.reset
        steps = Array.new(length) { advance }
        TensorDict.stack(steps, env.batch_size.size)
      end

      def advance
        input = @current.clone(recurse: false)
        acted = frames < @init_random_frames || policy.nil? ? random_step(input) : act(input)
        full, @current = env.step_and_maybe_reset(acted)
        @frames += @width
        full.set(%i[collector traj_ids], trajectory_ids(full.get(%i[next done])))
      end

      # Losowa akcja. Pozostałe wyniki polityki to zera, dzięki czemu wszystkie partie mają te same wpisy.
      # Polityka może działać na innym urządzeniu niż środowisko.
      def act(input) = Modules.call_on(@devices[:policy], policy, input)

      def random_step(input)
        return env.rand_action(input) unless policy

        input = input.to(device: @devices[:policy]) if @devices[:policy]
        before = input.clone(recurse: false)
        output = policy.call(input)
        output.each_leaf { |key, value| output.set(key, T.zeros_like(value)) unless value.equal?(before.get(key, nil)) }
        env.rand_action(output.to(device: env.device))
      end

      # Nadaje nowe numery wszystkim bieżącym trajektoriom.
      def renumber
        @ids = Array.new(@width) { |index| @next_id + index }
        @next_id += @width
      end

      # Numery trajektorii kroku; zakończone trajektorie otrzymują potem nowe numery.
      def trajectory_ids(done)
        @ids ||= Array.new(@width) { |index| index }
        @next_id ||= @width
        current = T.tensor(@ids, dtype: :int64, device: done.device).reshape(env.batch_size)
        Ops.flat_values(done).each_with_index do |finished, index|
          next unless finished

          @ids[index] = @next_id
          @next_id += 1
        end
        current
      end
    end
  end
end
