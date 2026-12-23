# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Klasa bazowa planowania na modelu środowiska.
    #
    # Planer jest polityką: call(dict) sprawdza wiele ciągów akcji w środowisku env i zapisuje pierwszą akcję
    # najlepszego planu. env to ModelBasedEnv z uczonym modelem albo symulator, który obsługuje with_batch_size
    # i odczytuje pełny stan ze słownika, np. PendulumEnv. Akcje muszą być ciągłe.
    class MPCPlanner
      include ModuleState

      # Środowisko, w którym sprawdzane są plany.
      attr_reader :env

      # planning_horizon: liczba planowanych kroków. optim_steps: liczba poprawek rozkładu akcji.
      # num_candidates: liczba losowanych ciągów, top_k: liczba najlepszych użytych do poprawki.
      def initialize(env, planning_horizon:, optim_steps:, num_candidates:, top_k:)
        raise ArgumentError, 'Planners need a floating point action spec' unless continuous?(env.action_spec)
        unless top_k.between?(1, num_candidates)
          raise ArgumentError, "top_k must be between 1 and #{num_candidates}, got #{top_k}"
        end

        @env = env
        @horizon = planning_horizon
        @optim_steps = optim_steps
        @candidates = num_candidates
        @top_k = top_k
        @planning_envs = {}
      end

      def in_keys = env.observation_spec.keys(nested: true, leaves: true)
      def out_keys = [:action]

      def call(dict)
        dict.set(:action, T::NoGradGuard.new { plan(dict) })
      end
      alias forward call

      private

      def continuous?(spec) = spec.respond_to?(:dtype) && %i[float32 float64].include?(spec.dtype)

      def plan(dict)
        batch = dict.batch_size
        planning_env = @planning_envs[batch] ||= env.with_batch_size(batch + [@candidates])
        planning_env.to(dict.device)
        event = planning_env.action_spec.shape.drop(batch.size + 1)
        start = dict.select(*in_keys).unsqueeze(-1).expand(*batch, @candidates)
        mean = T.zeros(batch + [1, @horizon] + event, dtype: planning_env.action_spec.dtype,
                                                      device: dict.device)
        std = T.ones_like(mean)
        @optim_steps.times { mean, std = improve(planning_env, start, mean, std) }
        mean.select(batch.size, 0).select(batch.size, 0)
      end

      # Nowa średnia i odchylenie akcji.
      def improve(planning_env, start, mean, std)
        spot = start.dim - 1
        noise = T.randn(mean.sizes.tap { |sizes| sizes[spot] = @candidates }, dtype: mean.dtype,
                                                                              device: mean.device)
        steps = (mean + (std * noise)).unbind(spot + 1).map { |action| planning_env.action_spec.project(action) }
        score, top = scores(simulate(planning_env, start, steps)).topk(@top_k, spot)
        summarize(chosen(T.stack(steps, spot + 1), top, spot), score, spot)
      end

      def chosen(actions, top, spot)
        sizes = actions.sizes.tap { |shape| shape[spot] = @top_k }
        actions.gather(spot, top.reshape(top.sizes.first(spot + 1) + ([1] * (sizes.size - spot - 1))).expand(sizes))
      end

      def simulate(planning_env, start, steps)
        remaining = steps.dup
        policy = ->(dict) { dict.set(:action, remaining.shift) }
        rollout = planning_env.rollout(@horizon, policy: policy, tensordict: start, break_when_any_done: false)
        rollout.set(%i[next reward], before_done(rollout.get(:next)))
      end

      # Nagrody po zakończeniu epizodu są zerowane.
      def before_done(following)
        done = following.get(:done).to(:int64)
        following.get(:reward) * done.cumsum(-2).eq(done).to(:float32)
      end
    end

    # Metoda entropii krzyżowej: nowy rozkład akcji pochodzi z ciągów o największej sumie nagród.
    #
    #   policy = CEMPlanner.new(PendulumEnv.new, planning_horizon: 15, optim_steps: 4, num_candidates: 200, top_k: 20)
    #   env.rollout(200, policy: policy)
    class CEMPlanner < MPCPlanner
      private

      # Kształt [*wsad, ciągi, 1].
      def scores(rollout) = rollout.get(%i[next reward]).sum([-2])

      def summarize(best, _score, dim)
        [best.mean([dim], true), best.std([dim], @top_k > 1, true)]
      end
    end

    # MPPI: nowy rozkład akcji to średnia ważona najlepszych ciągów, z wagami exp(temperature * przewaga).
    class MPPIPlanner < MPCPlanner
      # advantage_module: estymator zapisujący :advantage, np. Objectives::TDLambdaEstimator z siecią wartości.
      def initialize(env, advantage_module:, temperature: 1.0, **options)
        super(env, **options)
        @advantage_module = advantage_module
        @temperature = temperature
      end

      private

      def scores(rollout) = @advantage_module.call(rollout).get(:advantage).select(-2, 0)

      # Odjęcie największej przewagi nie zmienia wyniku, a chroni przed przepełnieniem.
      def summarize(best, score, dim)
        weight = ((score - score.amax([dim], true)) * @temperature).exp
        weight /= weight.sum([dim], true)
        weight = weight.reshape(weight.sizes + ([1] * (best.dim - weight.dim)))
        mean = (best * weight).sum([dim], true)
        [mean, ((best - mean).square * weight).sum([dim], true).sqrt]
      end
    end
  end
end
