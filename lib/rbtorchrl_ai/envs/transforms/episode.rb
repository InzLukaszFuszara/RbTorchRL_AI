# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Liczy kroki epizodu we wpisie :step_count i przerywa epizod po max_steps krokach.
    class StepCounter < Transform
      # Największa liczba kroków epizodu albo nil i wpis z licznikiem.
      attr_reader :max_steps, :target

      # max_steps: liczba kroków, po której epizod jest przerywany; nil tylko liczy kroki.
      def initialize(max_steps: nil, out_key: :step_count)
        super()
        raise ArgumentError, "max_steps must be positive, got #{max_steps}" if max_steps && max_steps < 1

        @max_steps = max_steps
        @target = out_key
      end

      def call(dict) = dict

      def reset(_dict, fresh)
        fresh.set(target, T.zeros(count_shape, dtype: :int64, device: device))
      end

      def step(dict, following)
        count = dict.get(target) + 1
        following.set(target, count)
        return following unless max_steps

        truncated = following.get(:truncated) | (count >= max_steps)
        following.set(:truncated, truncated).set(:done, following.get(:done) | truncated)
      end

      def transform_observation_spec(spec)
        spec[target] = Data::Bounded.new(low: 0, high: max_steps || ((2**62) - 1), shape: count_shape, dtype: :int64)
        spec
      end

      private

      def count_shape
        parent.batch_size + [1]
      end
    end

    # Oznacza pierwszy krok epizodu we wpisie :is_init.
    class InitTracker < Transform
      # Wpis z oznaczeniem pierwszego kroku.
      attr_reader :target

      # out_key: wpis z oznaczeniem pierwszego kroku.
      def initialize(out_key: :is_init)
        super()
        @target = out_key
      end

      def call(dict) = dict
      def reset(_dict, fresh) = fresh.set(target, flag(true))
      def step(_dict, following) = following.set(target, flag(false))

      def transform_observation_spec(spec)
        spec[target] = Data::Binary.new(shape: parent.batch_size + [1])
        spec
      end

      private

      def flag(value)
        T.full(parent.batch_size + [1], value, dtype: :bool, device: device)
      end
    end

    # Powtarza akcję przez frame_skip kroków i sumuje nagrody. Umieść ją jako pierwszą transformację.
    #
    # Element wsadu, którego epizod się zakończył, zachowuje ostatni stan.
    class FrameSkip < Transform
      # Liczba powtórzeń akcji.
      attr_reader :frame_skip

      # frame_skip: liczba powtórzeń akcji.
      def initialize(frame_skip)
        super()
        raise ArgumentError, "frame_skip must be positive, got #{frame_skip}" if frame_skip < 1

        @frame_skip = frame_skip
      end

      def call(dict) = dict

      def step(dict, following)
        (frame_skip - 1).times do
          done = following.get(:done)
          break if done.all.item

          following = merge(done, following, repeat(dict, following))
        end
        following
      end

      private

      def repeat(dict, following)
        input = dict.clone(recurse: false).update(following)
        TensorDict.new({ next: parent.base_env.step(input).get(:next) }, dict.batch_size).get(:next)
      end

      def merge(done, old, new)
        parent.base_env.reward_keys.each { |key| new.set(key, new.get(key) + old.get(key)) }
        new.named_apply do |key, value|
          mask = value.dim == parent.batch_size.size ? done.squeeze(-1) : done
          Ops.where_right(mask, old.get(key), value)
        end
      end
    end
  end
end
