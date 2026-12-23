# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Operacje jednego środowiska należącego do wsadu; w ParallelEnv wykonywane w procesie potomnym.
    class EnvWorker
      attr_reader :env

      def initialize(env)
        @env = env
      end

      def describe
        { batch_size: env.batch_size, action_mask_key: env.action_mask_key,
          specs: [env.observation_spec, env.action_spec, env.reward_spec, env.done_spec] }
      end

      def reset(dict) = env.reset(dict)
      def step(dict) = env.step(dict).get(:next)

      def seed(value)
        env.seed = value
        nil
      end

      def close = env.close
    end
    private_constant :EnvWorker

    # Wspólna część SerialEnv i ParallelEnv: łączy środowiska wzdłuż nowego pierwszego wymiaru wsadu.
    #
    # Podklasa definiuje run(metoda, { numer => argument }), które zwraca { numer => wynik }.
    class BatchedEnv < EnvBase
      attr_reader :action_mask_key

      # Każde środowisko otrzymuje kolejne ziarno.
      def seed=(value)
        super
        run(:seed, Array.new(@count) { |index| [index, value + index] }.to_h) if @specs_ready
      end

      def reset_env(dict)
        mask = dict&.get(RESET_KEY, nil) if @current
        results = run(:reset, reset_arguments(dict, mask))
        @keys = results[0].leaf_keys unless mask
        @current = Array.new(@count) { |index| results.key?(index) ? own_entries(results[index]) : @current[index] }
        TensorDict.stack(@current)
      end

      def step_env(dict)
        results = run(:step, (0...@count).to_h { |index| [index, dict[index]] }).values
        @current = results.map { |result| own_entries(result) }
        TensorDict.stack(results)
      end

      private

      # Przyjmuje opis jednego środowiska. Wszystkie muszą mieć takie same specyfikacje.
      def adopt(description, count, seed)
        @count = count
        @action_mask_key = description[:action_mask_key]
        @batch_size = ([count] + description[:batch_size]).freeze
        specs = description[:specs].map { |spec| spec.expand([count]) }
        self.observation_spec, self.action_spec, self.reward_spec, self.done_spec = specs
        @specs_ready = true
        self.seed = seed if seed
      end

      # Wpisy zwracane przez reset środowiska, bez nagrody i wyników polityki.
      def own_entries(dict)
        @keys ? dict.select(*@keys, strict: false) : dict.exclude(*reward_keys)
      end

      # Słowniki wejściowe tylko tych środowisk, które wymagają resetu.
      def reset_arguments(dict, mask)
        return Array.new(@count) { |index| [index, nil] }.to_h unless mask

        chosen = (0...@count).select { |index| mask[index].any.item }
        chosen.to_h { |index| [index, dict.exclude(RESET_KEY)[index].set(RESET_KEY, mask[index])] }
      end
    end
  end
end
