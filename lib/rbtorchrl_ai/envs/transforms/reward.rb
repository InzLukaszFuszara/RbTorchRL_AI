# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Skaluje nagrodę: reward * scale + loc, a przy standard_normal: true (reward - loc) / scale.
    class RewardScaling < Transform
      def initialize(loc:, scale:, in_keys: [:reward], out_keys: nil, standard_normal: false)
        super(in_keys: in_keys, out_keys: out_keys)
        @loc = loc
        @scale = scale
        @standard_normal = standard_normal
      end

      private

      def apply_transform(tensor)
        @standard_normal ? (tensor - @loc) / @scale : (tensor * @scale) + @loc
      end

      def transform_spec(spec) = unbounded_like(spec)
    end

    # Ogranicza nagrodę do przedziału [min, max].
    class RewardClipping < Transform
      def initialize(min: -1.0, max: 1.0, in_keys: [:reward], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        @min = min
        @max = max
      end

      private

      def apply_transform(tensor) = tensor.clamp(@min, @max)

      def transform_spec(spec)
        Data::Bounded.new(low: @min, high: @max, shape: spec.shape, dtype: spec.dtype)
      end
    end

    # Zamienia wartości na ich znak: -1, 0 lub 1.
    class SignTransform < Transform
      def initialize(in_keys: [:reward], out_keys: nil)
        super
      end

      private

      def apply_transform(tensor) = tensor.sign

      def transform_spec(spec)
        Data::Bounded.new(low: -1, high: 1, shape: spec.shape, dtype: spec.dtype)
      end
    end

    # Sumuje nagrody od początku epizodu we wpisie :episode_reward.
    class RewardSum < Transform
      # Wpis nagrody i wpis z sumą.
      attr_reader :source, :target

      def initialize(in_key: :reward, out_key: :episode_reward)
        super()
        @source = Keys.unravel(in_key)
        @target = Keys.unravel(out_key)
      end

      # Suma narastająca jest liczona tylko w środowisku.
      def call(dict) = dict

      def reset(_dict, fresh)
        fresh.set(target, parent.base_env.reward_spec_of(source).zero)
      end

      def step(dict, following)
        following.set(target, dict.get(target) + following.get(source))
      end

      def transform_observation_spec(spec)
        reward = parent.base_env.reward_spec_of(source)
        spec[*Array(target)] = Data::Unbounded.new(shape: reward.shape, dtype: reward.dtype)
        spec
      end
    end
  end
end
