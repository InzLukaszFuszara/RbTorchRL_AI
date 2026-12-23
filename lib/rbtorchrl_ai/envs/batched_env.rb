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
          resumable: env.resumable?,
          specs: [env.observation_spec, env.action_spec, env.reward_spec, env.done_spec] }
      end

      def reset(dict) = env.reset(dict)
      def step(dict) = env.step(dict).get(:next)

      def seed(value)
        env.seed = value
        nil
      end

      def state_dict(_argument) = env.state_dict

      def load_state_dict(state)
        env.load_state_dict(state)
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

      # Środowiska składowe działają na procesorze, a na wybrane urządzenie trafiają ich wspólne wyniki.
      def reset_env(dict)
        dict = dict&.to(device: 'cpu')
        mask = dict&.get(RESET_KEY, nil) if @current
        results = run(:reset, reset_arguments(dict, mask))
        @keys = results[0].leaf_keys unless mask
        @current = Array.new(@count) { |index| results.key?(index) ? own_entries(results[index]) : @current[index] }
        TensorDict.stack(@current).to(device: device)
      end

      def step_env(dict)
        dict = dict.to(device: 'cpu')
        results = run(:step, (0...@count).to_h { |index| [index, dict[index]] }).values
        @current = results.map { |result| own_entries(result) }
        TensorDict.stack(results).to(device: device)
      end

      def resumable? = @resumable

      def state_dict
        state = super.set(:envs, TensorDict.new(numbered(run(:state_dict, (0...@count).to_h { |index| [index, nil] }))))
        @current ? state.set(:current, TensorDict.new(numbered((0...@count).zip(@current).to_h))) : state
      end

      def load_state_dict(state)
        super
        run(:load_state_dict, (0...@count).to_h { |index| [index, state.get([:envs, :"env#{index}"])] })
        @current = load_current(state.get(:current)) if state.key?(:current)
        self
      end

      private

      def numbered(items) = items.transform_keys { |index| :"env#{index}" }

      def load_current(state)
        entries = Array.new(@count) { |index| state.get(:"env#{index}").rebatch(batch_size.drop(1)) }
        @keys = entries.first.leaf_keys
        entries
      end

      # Przyjmuje opis jednego środowiska. Wszystkie muszą mieć takie same specyfikacje.
      def adopt(description, count, seed)
        @count = count
        @action_mask_key, @resumable = description.values_at(:action_mask_key, :resumable)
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
