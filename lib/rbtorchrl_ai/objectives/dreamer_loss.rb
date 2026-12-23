# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Uczenie modelu świata Dreamer (Hafner i in.): odtworzenie obserwacji, przewidywanie nagrody i zgodność stanu
    # przewidzianego z poprawionym obserwacją.
    #
    # world_model zapisuje we wpisie :next średnie i odchylenia :prior_* i :posterior_*, :reco_pixels oraz :reward.
    # Obserwacja jest we wpisie [:next, :pixels]; inną nazwę ustawia set_keys(pixels: ...). Czas to ostatni wymiar
    # wsadu.
    class DreamerModelLoss < LossModule
      KEYS = { reward: :reward, true_reward: :true_reward, prior_mean: :prior_mean, prior_std: :prior_std,
               posterior_mean: :posterior_mean, posterior_std: :posterior_std, pixels: :pixels,
               reco_pixels: :reco_pixels }.freeze
      private_constant :KEYS

      # world_data: wynik modelu świata z ostatniego wywołania, bez gradientu. Jest wejściem DreamerActorLoss.
      attr_reader :world_model, :world_data

      # free_nats: rozbieżność poniżej tej wartości nie jest karana. delayed_clamp: porównuje z nią średnią partii.
      # global_average: uśrednia także po cechach, zamiast je sumować.
      def initialize(world_model, lambda_kl: 1.0, lambda_reco: 1.0, lambda_reward: 1.0, reco_loss: :l2,
                     reward_loss: :l2, free_nats: 3, delayed_clamp: false, global_average: false)
        super()
        @world_model = world_model
        @weights = { kl: lambda_kl, reco: lambda_reco, reward: lambda_reward }
        @distances = { reco: reco_loss, reward: reward_loss }
        @free_nats = free_nats
        @delayed_clamp = delayed_clamp
        @global_average = global_average
      end

      def networks = [world_model]

      def call(dict)
        following = dict.get(:next).clone(recurse: false)
        following.set(tensor_keys[:true_reward], following.delete(tensor_keys[:reward]))
        result = world_model.call(dict.clone(recurse: false).set(:next, following))
        @world_data = result.detach
        following = result.get(:next)
        output(loss_model_kl: divergence(following) * @weights[:kl],
               loss_model_reco: distance(following, :pixels, :reco_pixels, :reco, dict.dim),
               loss_model_reward: distance(following, :true_reward, :reward, :reward, dict.dim))
      end

      private

      def default_keys = KEYS

      def divergence(following)
        prior_mean, prior_std, mean, std = %i[prior_mean prior_std posterior_mean posterior_std].map do |name|
          following.get(tensor_keys[name])
        end
        value = (prior_std / std).log + ((std.square + (prior_mean - mean).square) / (prior_std.square * 2)) - 0.5
        value = value.sum([-1]) unless @global_average
        @delayed_clamp ? value.mean.clamp_min(@free_nats) : value.clamp_min(@free_nats).mean
      end

      def distance(following, expected, predicted, name, dims)
        pair = [expected, predicted].map { |key| following.get(tensor_keys[key]) }
        value = Objectives.distance_loss(*pair, @distances[name])
        value = value.sum((dims...value.dim).to_a) unless @global_average
        value.mean * @weights[name]
      end
    end

    # Uczenie polityki Dreamer na wyobrażonych trajektoriach: gradient sumy przyszłych nagród przechodzi przez model.
    #
    # Wejściem jest world_data z DreamerModelLoss, a env to ModelBasedEnv z obserwacjami :state i :belief.
    # imagined_data z ostatniego wywołania jest wejściem DreamerValueLoss.
    class DreamerActorLoss < LossModule
      # Polityka, krytyk, środowisko wyobrażone i trajektorie z ostatniego wywołania.
      attr_reader :actor_model, :value_model, :env, :imagined_data

      # imagination_horizon: długość trajektorii. discount_loss: dalsze kroki mają mniejszą wagę.
      def initialize(actor_model, value_model, env, imagination_horizon: 15, discount_loss: true)
        super()
        @actor_model = actor_model
        @value_model = value_model
        @env = env
        @horizon = imagination_horizon
        @discount_loss = discount_loss
        make_value_estimator
      end

      def networks = [actor_model]

      def make_value_estimator(type = default_estimator, **options)
        super(type, differentiable: true, **options)
      end

      def call(dict)
        start = dict.select(:state, :belief).detach.flatten
        # Gradient przechodzi przez model i krytyka, ale nie zmienia ich wag.
        frozen = [env.world_model, value_model].flat_map(&:parameters)
        data = Modules.hold_out(frozen) { imagine(start) }
        target = data.get(:lambda_target)
        @imagined_data = data.detach
        target *= discounts(target) if @discount_loss
        output(loss_actor: -target.sum([-2, -1]).mean)
      end

      private

      def default_estimator = :td_lambda
      def default_keys = super.merge(value: :state_value, value_target: :value_target)

      def imagine(start)
        policy = lambda do |state|
          state.set(actor_model.action_key, actor_model.dist(state).rsample)
        end
        data = env.with_batch_size(start.batch_size).to(start.device).rollout(@horizon, policy: policy,
                                                                                        tensordict: start)
        value = value_model.call(Envs.step_mdp(data)).get(tensor_keys[:value])
        data.set(:lambda_target, value_estimator.value_estimate(data, next_value: value))
      end

      def discounts(target) = Objectives.discounts(target, value_estimator.gamma)
    end

    # Uczenie krytyka Dreamer: wartości stanów z imagined_data mają zgadzać się z :lambda_target.
    class DreamerValueLoss < LossModule
      # Uczony krytyk.
      attr_reader :value_model

      def initialize(value_model, value_loss: :l2, discount_loss: true, gamma: 0.99)
        super()
        @value_model = value_model
        @value_loss = value_loss
        @gamma = discount_loss ? gamma : 1.0
      end

      def networks = [value_model]

      def call(dict)
        target = dict.get(:lambda_target)
        value = value_model.call(dict.select(*value_model.in_keys)).get(tensor_keys[:value])
        loss = Objectives.distance_loss(value, target, @value_loss) * Objectives.discounts(target, @gamma)
        output(loss_value: loss.sum([-2, -1]).mean)
      end

      private

      def default_keys = super.merge(value: :state_value)
    end
  end
end
