# frozen_string_literal: true

module RbTorchRLAI
  module Trainers
    # Co interval kroków uczenia sprawdza politykę w osobnym środowisku.
    #
    #   trainer.attach(Evaluator.new(test_env, actor, interval: 10_000, max_steps: 500))
    #
    # Zapisuje w trenerze miarę name: średnią sumę nagród pierwszego epizodu w każdym elemencie wsadu środowiska.
    # Suma obejmuje nagrody po transformacjach środowiska.
    class Evaluator
      # Środowisko i oceniana polityka.
      attr_reader :env, :policy

      # recorder: Record::VideoRecorder należący do env; po ocenie jego obrazy trafiają do dziennika.
      def initialize(env, policy, interval:, max_steps: 1000, exploration_type: :deterministic,
                     name: :evaluation_reward, reward_key: :reward, recorder: nil, policy_device: nil)
        raise ArgumentError, "interval must be positive, got #{interval}" unless interval.positive?

        @env = env
        @policy = policy
        @interval = interval
        @max_steps = max_steps
        @exploration_type = exploration_type
        @name = name
        @reward_key = Keys.join(:next, reward_key)
        @recorder = recorder
        @policy_device = policy_device&.to_s
        @rounds = 0
      end

      # Bez policy_device polityka działa na urządzeniu trenera.
      def attach_to(trainer)
        @policy_device ||= trainer.device
        trainer.on(:batch_done) do |_, _|
          rounds = trainer.collector.frames / @interval
          next if rounds <= @rounds

          @rounds = rounds
          trainer.record(@name, evaluate)
          @recorder&.dump(step: trainer.collector.frames)
        end
      end

      # Średnia suma nagród jednego epizodu, najwyżej max_steps kroków.
      def evaluate
        T::NoGradGuard.new do
          Modules.with_exploration_type(@exploration_type) { episode_returns.mean.item }
        end
      end

      def state_dict = TensorDict.new({ rounds: T.tensor(@rounds), env: env.state_dict })

      def load_state_dict(state)
        @rounds = state.get(:rounds).item
        env.load_state_dict(state.get(:env))
        self
      end

      private

      # Element wsadu przestaje się liczyć po końcu swojego pierwszego epizodu.
      def episode_returns
        size = env.batch_size.inject(1, :*)
        total = T.zeros([size], device: env.device)
        active = T.ones([size], dtype: :bool, device: env.device)
        current = env.reset
        @max_steps.times do
          full, current = env.step_and_maybe_reset(Modules.call_on(@policy_device, policy,
                                                                   current.clone(recurse: false)))
          reward = full.get(@reward_key).to(:float32).reshape([size, -1]).mean([1])
          total += reward * active.to(:float32)
          active &= full.get(%i[next done]).reshape([size]).logical_not
          break unless active.any.item
        end
        total
      end
    end
  end
end
