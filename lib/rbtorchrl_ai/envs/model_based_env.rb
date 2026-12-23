# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Środowisko, w którym następny stan i nagrodę wyznacza uczony model świata.
    #
    # world_model to moduł na TensorDict: z obserwacji i akcji tworzy wpisy następnego stanu o tych samych nazwach,
    # :reward oraz opcjonalnie :terminated. Specyfikacje opisują jeden element, bez wymiarów wsadu.
    #
    #   env = ModelBasedEnv.new(model, observation_spec: Composite.new({ observation: Unbounded.new(shape: [3]) }),
    #                                  action_spec: Bounded.new(low: -2.0, high: 2.0, shape: [1]))
    #   env.with_batch_size([64]).rollout(10, policy: policy, tensordict: start)
    #
    # Krok liczy gradient, więc politykę można uczyć przez model. Epizod nie jest resetowany w środku rolloutu.
    class ModelBasedEnv < EnvBase
      # Model, który wykonuje krok.
      attr_reader :world_model

      def initialize(world_model, observation_spec:, action_spec:, reward_spec: nil, batch_size: [], seed: nil)
        super(batch_size: batch_size, seed: seed)
        @world_model = world_model
        @element_specs = { observation: observation_spec, action: action_spec,
                           reward: reward_spec || Data::Unbounded.new(shape: [1]) }
        make_specs
      end

      # Model środowiska env: przejmuje jego specyfikacje i batch_size.
      def self.from_env(world_model, env)
        single = env.batch_size.empty? ? env : env.with_batch_size([])
        new(world_model, observation_spec: single.observation_spec, action_spec: single.action_spec,
                         reward_spec: single.reward_spec, batch_size: env.batch_size)
      end

      # Zaczyna od stanu ze słownika, a bez niego od losowego.
      def reset_env(dict)
        keys = observation_spec.keys(nested: true, leaves: true)
        return observation_spec.rand unless dict && keys.all? { |key| dict.key?(key) }

        dict.select(*keys)
      end

      def step_env(dict)
        result = world_model.call(dict.exclude(:next, *DONE_KEYS))
        result.select(*observation_spec.keys, *reward_keys, *DONE_KEYS, strict: false)
      end

      def step_and_maybe_reset(dict)
        step(dict)
        [dict, next_input(dict)]
      end

      private

      def make_specs
        self.observation_spec = @element_specs[:observation].expand(batch_size)
        self.action_spec = @element_specs[:action].expand(batch_size)
        self.reward_spec = @element_specs[:reward].expand(batch_size)
      end
    end
  end
end
