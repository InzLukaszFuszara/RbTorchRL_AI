# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Planowanie TD-MPC2: MPPI w przestrzeni stanów modelu, z częścią planów proponowaną przez politykę i wartością
    # ostatniego stanu z sieci Q.
    #
    # Jest polityką dla akcji z [-1, 1]. Średnia planu przechodzi do następnego kroku we wpisie :planner_mean, więc
    # środowisko potrzebuje transformacji InitTracker i make_tensordict_primer. Bez nich planuje za każdym razem
    # od zera. W trybie eksploracji :random do akcji dodawany jest szum.
    class TdMpc2Planner
      include ModuleState

      MEAN_KEY = :planner_mean

      # Sieci, długość planu i współczynnik dyskontowania.
      attr_reader :world_model, :policy_prior, :q_ensemble, :horizon, :discount

      # num_samples: liczba sprawdzanych planów, w tym num_pi_trajs z polityki. num_elites: liczba najlepszych użytych
      # do poprawki. iterations: liczba poprawek, o 2 większa dla co najmniej 20 wymiarów akcji. min_std i max_std
      # ograniczają odchylenie, a temperature wyostrza wagi planów.
      def initialize(world_model, policy_prior, q_ensemble, action_dim:, horizon: 3, discount: 0.99, num_samples: 512,
                     num_elites: 64, num_pi_trajs: 24, iterations: 6, min_std: 0.05, max_std: 2.0, temperature: 0.5)
        @world_model = world_model
        @policy_prior = policy_prior
        @q_ensemble = q_ensemble
        @action_dim = action_dim
        @horizon = horizon
        @discount = discount
        @counts = { samples: num_samples, elites: num_elites, policy: num_pi_trajs }
        @iterations = iterations + (action_dim >= 20 ? 2 : 0)
        @std_range = [min_std, max_std]
        @temperature = temperature
        check_arguments
      end

      def networks = [world_model, policy_prior, q_ensemble].flat_map(&:networks)
      def in_keys = [*world_model.encoder.in_keys, :is_init, MEAN_KEY]
      def out_keys = [:action, [:next, MEAN_KEY]]

      def to(device)
        [world_model, policy_prior, q_ensemble].each { |part| part.to(device) }
        self
      end

      # Transformacja, która dodaje do środowiska zerową średnią planu na początku epizodu.
      def make_tensordict_primer
        Envs::TensorDictPrimer.new({ MEAN_KEY => Data::Unbounded.new(shape: [horizon, @action_dim]) })
      end

      # Dodaje do środowiska skalowanie akcji i transformacje, których potrzebuje planowanie.
      def prepare_env(env)
        Envs::TransformedEnv.new(env, Envs::ActionScaling.new, Envs::InitTracker.new, make_tensordict_primer)
      end

      def call(dict)
        T::NoGradGuard.new { evaluating { plan(dict) } }
      end
      alias forward call

      private

      def check_arguments
        raise ArgumentError, 'horizon and iterations must be positive' unless [horizon, @iterations].all?(&:positive?)
        unless @counts[:policy].between?(0, @counts[:samples]) && @counts[:elites].between?(1, @counts[:samples])
          raise ArgumentError, "num_pi_trajs and num_elites must not exceed num_samples, got #{@counts.inspect}"
        end
        return if @std_range.first.between?(0, @std_range.last)

        raise ArgumentError, "Expected 0 <= min_std <= max_std, got #{@std_range.inspect}"
      end

      # Wyłącza dropout na czas planowania.
      def evaluating
        training = networks.select(&:is_training)
        training.each(&:eval)
        yield
      ensure
        training&.each(&:train)
      end

      def plan(dict)
        latent = world_model.encode(dict.select(*world_model.encoder.in_keys)).get(:latent)
        batch = dict.batch_size
        latent = latent.reshape([-1, latent.size(-1)])
        mean, std, actions, score = optimize(latent, start_mean(dict, latent))
        action = choose(actions, score)
        action += T.randn_like(action) * std.select(1, 0) if Modules.exploration_type == :random
        dict.set(:action, action.clamp(-1, 1).reshape(batch + [@action_dim]))
        dict.set([:next, MEAN_KEY], mean.reshape(batch + [horizon, @action_dim]))
      end

      # Poprzedni plan przesunięty o jeden krok, a na początku epizodu zera.
      def start_mean(dict, latent)
        rows = latent.size(0)
        previous = dict.get(MEAN_KEY, nil)
        fresh = T.zeros([rows, horizon, @action_dim], device: latent.device)
        return fresh unless previous

        previous = previous.reshape([rows, horizon, @action_dim])
        shifted = T.cat([previous.narrow(1, 1, horizon - 1), fresh.narrow(1, 0, 1)], 1)
        reset = dict.get(:is_init, nil)
        reset ? shifted * ~reset.reshape([rows, 1, 1]) : shifted
      end

      # Zwraca średnią i odchylenie akcji oraz najlepsze plany z ich wagami. Plany: [wsad, plany, czas, akcja].
      def optimize(latent, mean)
        proposed = policy_plans(latent)
        starts = repeat(latent, @counts[:samples])
        std = T.full(mean.sizes, @std_range.last.to_f, device: mean.device)
        elites = score = nil
        @iterations.times do
          actions = T.cat([*proposed, sampled_plans(mean, std)], 1)
          values = T.nan_to_num(plan_values(starts, actions)).squeeze(-1)
          best, order = values.topk(@counts[:elites], 1)
          elites = actions.gather(1, order.reshape(order.sizes + [1, 1]).expand(order.sizes + mean.sizes.drop(1)))
          score = T.softmax((best - best.amax([1], true)) * @temperature, 1)
          mean, std = summarize(elites, score)
        end
        [mean, std, elites, score]
      end

      def repeat(latent, count)
        latent.unsqueeze(1).expand([latent.size(0), count, latent.size(-1)])
      end

      def policy_plans(latent)
        return if @counts[:policy].zero?

        state = repeat(latent, @counts[:policy])
        actions = [policy_action(state)]
        (horizon - 1).times do
          state = step(state, actions.last).get(%i[next latent])
          actions << policy_action(state)
        end
        T.stack(actions, 2)
      end

      def sampled_plans(mean, std)
        noise = T.randn([mean.size(0), @counts[:samples] - @counts[:policy], horizon, @action_dim],
                        device: mean.device)
        (mean.unsqueeze(1) + (std.unsqueeze(1) * noise)).clamp(-1, 1)
      end

      # Suma przewidzianych nagród i wartości ostatniego stanu.
      def plan_values(state, actions)
        value = 0.0
        actions.unbind(2).each_with_index do |action, index|
          result = step(state, action)
          state = result.get(%i[next latent])
          value += q_ensemble.codec.decode(result.get(%i[next reward_logits])) * (@discount**index)
        end
        value + (q_ensemble.value(state, policy_action(state), reduction: :mean) * (@discount**horizon))
      end

      def summarize(elites, score)
        weight = score.reshape(score.sizes + [1, 1])
        mean = (elites * weight).sum([1])
        std = ((elites - mean.unsqueeze(1)).square * weight).sum([1]).sqrt
        [mean, std.clamp(*@std_range)]
      end

      # Pierwsza akcja planu wylosowanego z prawdopodobieństwem równym jego wadze.
      def choose(elites, score)
        gumbel = -(-T.rand(score.sizes, device: score.device).clamp_min(1e-20).log).log
        order = (score.log + gumbel).argmax(1)
        first = elites.select(2, 0)
        first.gather(1, order.reshape([-1, 1, 1]).expand([first.size(0), 1, @action_dim])).squeeze(1)
      end

      def step(state, action)
        world_model.step(TensorDict.new({ latent: state, action: action }, state.sizes[0...-1]))
      end

      def policy_action(state)
        policy_prior.call(TensorDict.new({ latent: state }, state.sizes[0...-1])).get(:action)
      end
    end
  end
end
