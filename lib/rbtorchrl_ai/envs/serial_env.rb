# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Łączy kilka środowisk w jeden wsad i wykonuje je kolejno w tym samym procesie.
    #
    #   env = SerialEnv.new(4) { |index| GymLikeEnv.new(MyGame.new, seed: index, **specs) }
    class SerialEnv < EnvBase
      attr_reader :envs

      def initialize(count, seed: nil, &factory)
        raise ArgumentError, 'SerialEnv needs a block that creates one environment' unless factory

        @envs = Array.new(count) { |index| factory.arity.zero? ? factory.call : factory.call(index) }
        first = @envs.first
        super(batch_size: [count] + first.batch_size, seed: seed)
        self.observation_spec = first.observation_spec.expand([count])
        self.action_spec = first.action_spec.expand([count])
        self.reward_spec = first.reward_spec.expand([count])
        self.done_spec = first.done_spec.expand([count])
        self.seed = seed if seed
      end

      # Każde środowisko otrzymuje kolejne ziarno.
      def seed=(value)
        super
        envs.each_with_index { |env, index| env.seed = value + index }
      end

      def action_mask_key = envs.first.action_mask_key

      def reset_env(dict)
        mask = dict&.get(RESET_KEY, nil)
        @current = envs.each_with_index.map do |env, index|
          next @current[index] if mask && @current && !mask[index].any.item

          mask ? own_entries(env.reset(partial(dict, mask, index))) : first_reset(env)
        end
        TensorDict.stack(@current)
      end

      def step_env(dict)
        results = envs.each_with_index.map { |env, index| env.step(dict[index]).get(:next) }
        @current = results.map { |result| own_entries(result) }
        TensorDict.stack(results)
      end

      def close
        envs.each(&:close)
      end

      private

      # Wpisy zwracane przez reset środowiska, bez nagrody i wyników polityki.
      def own_entries(dict)
        @keys ? dict.select(*@keys, strict: false) : dict.exclude(:reward)
      end

      def first_reset(env)
        env.reset.tap { |fresh| @keys = fresh.leaf_keys }
      end

      def partial(dict, mask, index)
        dict.exclude(RESET_KEY)[index].set(RESET_KEY, mask[index])
      end
    end
  end
end
