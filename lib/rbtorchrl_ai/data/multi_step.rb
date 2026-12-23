# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Zamienia nagrody jednokrokowe na zdyskontowane sumy n kolejnych nagród.
    #
    # Czas musi być ostatnim wymiarem wsadu. Wpis :next pochodzi z ostatniego sumowanego kroku,
    # a :steps_to_next_obs podaje liczbę kroków, z której korzystają estymatory wartości.
    class MultiStep
      # Współczynnik dyskontowania i liczba sumowanych kroków.
      attr_reader :gamma, :n_steps

      # gamma: współczynnik dyskontowania. n_steps: liczba sumowanych kroków.
      def initialize(gamma:, n_steps:)
        raise ArgumentError, "n_steps must be positive, got #{n_steps}" unless n_steps.positive?
        raise ArgumentError, "gamma must be in (0, 1], got #{gamma}" unless gamma.positive? && gamma <= 1

        @gamma = gamma
        @n_steps = n_steps
      end

      def call(dict)
        following = dict.get(:next)
        reward = following.get(:reward)
        total, ahead = accumulate(reward, following.get(:done), dict.dim - 1)
        moved = gather(following.exclude(:reward), ahead, dict.dim - 1)
        moved.set(:reward, total).set(:original_reward, reward)
        dict.clone(recurse: false).set(:next, moved).set(:steps_to_next_obs, ahead + 1)
      end

      private

      # Suma nagród i liczba dodatkowych kroków do obserwacji docelowej.
      def accumulate(reward, done, time)
        total = reward.clone
        ahead = T.zeros_like(done, dtype: :int64)
        active = ~done
        (1...[n_steps, reward.size(time)].min).each do |offset|
          active &= T.ones_like(done).then { |ones| shift(ones, offset, time) }
          total += shift(reward, offset, time) * active * (gamma**offset)
          ahead += active
          active &= ~shift(done, offset, time)
        end
        [total, ahead]
      end

      # Przesuwa dane o offset kroków wstecz; brakujące kroki są zerami.
      def shift(tensor, offset, time)
        kept = tensor.narrow(time, offset, tensor.size(time) - offset)
        T.cat([kept, T.zeros_like(tensor.narrow(time, 0, offset))], time)
      end

      def gather(following, ahead, time)
        ahead = ahead.squeeze(-1)
        shape = Array.new(ahead.dim, 1).tap { |sizes| sizes[time] = -1 }
        position = ahead + T.arange(ahead.size(time), dtype: :int64, device: ahead.device).reshape(shape)
        following.apply { |tensor| tensor.gather(time, Ops.expand_right(position, tensor.sizes)) }
      end
    end
  end
end
