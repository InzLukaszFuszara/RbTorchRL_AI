# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Numeruje epizody we wpisie :traj_count. Każdy reset nadaje kolejny numer.
    class TrajCounter < Transform
      # Liczba rozpoczętych epizodów.
      attr_reader :count

      def initialize(out_key: :traj_count)
        super()
        @target = Keys.unravel(out_key)
        @count = 0
      end

      def call(dict) = dict

      def reset(dict, fresh)
        numbers = Envs.reset_flags(dict, parent.batch_size).map { |flag| flag ? (@count += 1) - 1 : 0 }
        fresh.set(@target, T.tensor(numbers, dtype: :int64, device: device).reshape(parent.batch_size + [1]))
      end

      def step(dict, following) = following.set(@target, dict.get(@target))

      def transform_observation_spec(spec)
        spec[*Array(@target)] = Data::Bounded.new(low: 0, high: (2**62) - 1, shape: parent.batch_size + [1],
                                                  dtype: :int64)
        spec
      end
    end

    # Przerywa epizody po losowej liczbie kroków, dzięki czemu równoległe środowiska nie kończą ich jednocześnie.
    #
    # Umieść ją za StepCounter. Pierwszy epizod ma od 1 do max_horizon kroków. W kolejnych z prawdopodobieństwem prob
    # granica jest losowana z min_horizon..max_horizon, a w pozostałych wynosi max_horizon.
    class RandomTruncationTransform < Transform
      def initialize(min_horizon, max_horizon, prob: 0.0, step_count_key: :step_count)
        super()
        unless min_horizon.between?(1, max_horizon)
          raise ArgumentError, "Expected 1 <= min_horizon <= max_horizon, got #{min_horizon} and #{max_horizon}"
        end
        raise ArgumentError, "prob must be in [0, 1], got #{prob}" unless prob.between?(0, 1)

        @range = min_horizon..max_horizon
        @prob = prob
        @step_count_key = step_count_key
      end

      def call(dict) = dict

      def reset(dict, fresh)
        random = Random.new(Ops.random_seed)
        first = @horizons.nil?
        flags = Envs.reset_flags(dict, parent.batch_size)
        @horizons = flags.each_with_index.map do |flag, index|
          next random.rand(1..@range.end) if first

          flag ? next_horizon(random) : @horizons[index]
        end
        fresh
      end

      def step(_dict, following)
        limits = T.tensor(@horizons, dtype: :int64, device: device).reshape(parent.batch_size + [1])
        truncated = following.get(@step_count_key) >= limits
        following.set(:truncated, following.get(:truncated) | truncated)
        following.set(:done, following.get(:done) | truncated)
      end

      def transform_observation_spec(spec)
        return spec if spec.key?(@step_count_key)

        raise ArgumentError, "Add StepCounter before RandomTruncationTransform: no entry #{@step_count_key.inspect}"
      end

      def state_dict
        TensorDict.new(@horizons ? { horizons: T.tensor(@horizons, dtype: :int64) } : {})
      end

      def load_state_dict(state)
        @horizons = Ops.flat_values(state.get(:horizons))
        self
      end

      private

      def next_horizon(random)
        random.rand < @prob ? random.rand(@range) : @range.end
      end
    end

    # Wykonuje po resecie losową liczbę (0...noops) losowych kroków. Umieść ją jako pierwszą transformację.
    #
    # Działa dla pojedynczego środowiska; wiele środowisk połącz przez SerialEnv.
    class NoopResetEnv < Transform
      MAX_TRIALS = 10
      private_constant :MAX_TRIALS

      # random: false wykonuje zawsze dokładnie noops kroków.
      def initialize(noops = 30, random: true)
        super()
        raise ArgumentError, "noops must be positive, got #{noops}" unless noops.positive?

        @noops = noops
        @random = random
      end

      def parent=(env)
        raise ArgumentError, 'NoopResetEnv supports a single environment' if env.batch_size.inject(1, :*) > 1

        super
      end

      def call(dict) = dict

      def reset(_dict, fresh)
        raise ArgumentError, 'NoopResetEnv must be the first transform' unless first?

        count = @random ? T.randint(@noops, [1]).item : @noops
        MAX_TRIALS.times do
          state = advance(fresh, count)
          return state.select(*fresh.keys) if state

          fresh = parent.base_env.reset
        end
        raise "The episode ended within #{count} random steps in #{MAX_TRIALS} trials"
      end

      private

      def first? = parent.transform.transforms.first.equal?(self)

      # Stan po count krokach albo nil, gdy epizod się skończył.
      def advance(state, count)
        count.times do
          acted = parent.base_env.step(parent.base_env.rand_action(state.clone(recurse: false)))
          return nil if acted.get(%i[next done]).any.item

          state = Envs.step_mdp(acted)
        end
        state
      end
    end

    # Oznacza utratę życia w grze wpisem :end_of_life, bez kończenia epizodu.
    #
    #   EndOfLifeTransform.new { |env| env.source.lives }
    #   loss.set_keys(done: :end_of_life, terminated: :end_of_life)
    #
    # Blok otrzymuje środowisko bazowe i zwraca liczbę żyć: liczbę, tablicę albo tensor o kształcie wsadu.
    class EndOfLifeTransform < Transform
      def initialize(eol_key: :end_of_life, lives_key: :lives, &lives)
        super()
        raise ArgumentError, 'EndOfLifeTransform needs a block that returns the number of lives' unless lives

        @eol_key = Keys.unravel(eol_key)
        @lives_key = Keys.unravel(lives_key)
        @lives = lives
      end

      def call(dict) = dict

      def reset(_dict, fresh)
        fresh.set(@eol_key, T.zeros(parent.batch_size + [1], dtype: :bool, device: device)).set(@lives_key, lives)
      end

      def step(dict, following)
        current = lives
        lost = (dict.get(@lives_key) > current).unsqueeze(-1)
        following.set(@eol_key, lost | following.get(:done)).set(@lives_key, current)
      end

      def transform_observation_spec(spec)
        spec[*Array(@eol_key)] = Data::Binary.new(shape: parent.batch_size + [1])
        spec[*Array(@lives_key)] = Data::Unbounded.new(shape: parent.batch_size, dtype: :int64)
        spec
      end

      private

      def lives
        Ops.as_tensor(@lives.call(parent.base_env), dtype: :int64, device: device).reshape(parent.batch_size)
      end
    end
  end
end
