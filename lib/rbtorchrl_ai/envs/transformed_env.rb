# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Środowisko z transformacjami wejść i wyjść.
    #
    #   env = TransformedEnv.new(CartPoleEnv.new, StepCounter.new(max_steps: 200), RewardSum.new)
    class TransformedEnv < EnvBase
      # Środowisko bez transformacji i transformacja, zwykle Compose.
      attr_reader :base_env, :transform

      def initialize(base_env, *transforms)
        @base_env = base_env
        @transform = Compose.new(*transforms)
        super(batch_size: base_env.batch_size, seed: 0)
        base_env.seed = Ops.random_seed if base_env.generator.nil?
        @transform.parent = self
        refresh_specs
      end

      # Ziarno trafia do środowiska bazowego.
      def device = base_env.device

      def to(target)
        base_env.to(target)
        refresh_specs
        self
      end

      def seed=(value)
        super
        base_env.seed = value if @transform&.parent
      end

      # Dodaje transformację na końcu ciągu.
      def append_transform(added)
        transform.append(added)
        refresh_specs
        self
      end

      def action_mask_key
        transform.action_mask_key || base_env.action_mask_key
      end

      def reset_env(dict)
        transform.reset(dict, with_done(base_env.reset_env(dict)))
      end

      def step_env(dict)
        input = transform.inverse(dict.clone(recurse: false))
        transform.step(input, keep_preset(input, with_done(base_env.step_env(input))))
      end

      def resumable? = base_env.resumable?

      def state_dict
        TensorDict.new({ base: base_env.state_dict, transform: transform.state_dict })
      end

      def load_state_dict(state)
        base_env.load_state_dict(state.get(:base))
        transform.load_state_dict(state.get(:transform) { TensorDict.new })
        self
      end

      def render(dict) = base_env.render(dict)
      def render_shape = base_env.render_shape

      def close
        base_env.close
      end

      def inspect
        names = transform.transforms.map { |item| item.class.name.split('::').last }
        "TransformedEnv(#{base_env.inspect}, [#{names.join(', ')}])"
      end
      alias to_s inspect

      private

      def refresh_specs
        self.observation_spec = transform.transform_observation_spec(base_env.observation_spec.clone)
        self.reward_spec = transform.transform_reward_spec(base_env.reward_spec)
        self.action_spec = transform.transform_action_spec(base_env.action_spec)
        self.done_spec = base_env.done_spec
      end
    end
  end
end
