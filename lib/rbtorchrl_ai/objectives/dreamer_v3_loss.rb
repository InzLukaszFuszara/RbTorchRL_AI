# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Uczenie modelu świata Dreamer V3 (Hafner i in.): odtworzenie obserwacji, nagroda zapisana dwoma sąsiednimi
    # punktami, koniec epizodu i zgodność stanu przewidzianego z poprawionym obserwacją.
    #
    # world_model zapisuje we wpisie :next logity :prior_logits i :posterior_logits, odtworzone obserwacje oraz
    # :reward_logits, a gdy lambda_continue > 0, także :continue_pred. Czas to ostatni wymiar wsadu.
    class DreamerV3ModelLoss < LossModule
      KEYS = { reward: :reward, reward_logits: :reward_logits, true_reward: :true_reward, prior_logits: :prior_logits,
               posterior_logits: :posterior_logits, continue_pred: :continue_pred, done: :done,
               terminated: :terminated }.freeze
      WEIGHTS = { kl: 1.0, reco: 1.0, reward: 1.0, continue: 0.0, dynamic: 1.0, representation: 0.1 }.freeze
      private_constant :KEYS, :WEIGHTS

      # world_data: wynik modelu świata z ostatniego wywołania.
      attr_reader :world_model, :world_data, :detach_output

      # reconstructions: { obserwacja => jej odtworzenie } we wpisie :next. reco_symlog: porównuje je w skali symlog,
      # jedna wartość albo tablica dla kolejnych obserwacji.
      # kl_mode: :balanced daje jeden wpis loss_model_kl z proporcją kl_alpha, a :separate osobne loss_model_dynamic
      # i loss_model_representation. free_bits: mniejsza rozbieżność nie jest karana.
      # reward_two_hot: false porównuje [:next, :reward] w skali symlog. global_average: uśrednia także po cechach.
      # continue_target_scale: cel dla trwającego epizodu, np. 1 - 1/333. detach_output: usuwa gradient z world_data.
      # Pozostałe opcje lambda_* to wagi: kl, reco, reward, continue, dynamic i representation.
      def initialize(world_model, reconstructions: { pixels: :reco_pixels }, reco_symlog: true, reco_loss: :l2,
                     kl_mode: :balanced, kl_alpha: 0.8, free_bits: 1.0, unimix: 0.0, reward_two_hot: true,
                     num_reward_bins: 255, continue_target_scale: 1.0, global_average: false, detach_output: true,
                     **weights)
        super()
        @world_model = world_model
        @weights = parse_weights(weights)
        @reconstruction = { keys: reconstructions, symlog: reco_symlog, type: reco_loss, average: global_average }
        @divergence = { mode: kl_mode, alpha: kl_alpha, free_bits: free_bits, unimix: unimix }
        @codec = Modules::SymExpTwoHot.new(num_reward_bins) if reward_two_hot
        @continue_target_scale = continue_target_scale
        @detach_output = detach_output
        check_options
      end

      def networks = [world_model]

      def call(dict)
        following = dict.get(:next).clone(recurse: false)
        following.set(tensor_keys[:true_reward], following.delete(tensor_keys[:reward]))
        result = world_model.call(dict.clone(recurse: false).set(:next, following))
        @world_data = detach_output ? result.detach : result
        following = result.get(:next)
        output(loss_model_reco: reconstruction_loss(following, dict.dim) * @weights[:reco],
               loss_model_reward: reward_loss(following) * @weights[:reward],
               **divergence_losses(following), **continue_loss(following))
      end

      private

      def default_keys = KEYS

      def parse_weights(options)
        weights = options.transform_keys { |key| key.to_s.delete_prefix('lambda_').to_sym }
        unknown = options.keys.reject { |key| key.start_with?('lambda_') && WEIGHTS.key?(key[7..].to_sym) }
        raise ArgumentError, "Unknown options: #{unknown.inspect}" if unknown.any?

        WEIGHTS.merge(weights)
      end

      def check_options
        unless %i[balanced separate].include?(@divergence[:mode])
          raise ArgumentError, "kl_mode must be :balanced or :separate, got #{@divergence[:mode].inspect}"
        end
        return if @continue_target_scale.positive? && @continue_target_scale <= 1

        raise ArgumentError, "continue_target_scale must be in (0, 1], got #{@continue_target_scale}"
      end

      def reconstruction_loss(following, dims)
        scaled = @reconstruction[:symlog]
        @reconstruction[:keys].each_with_index.sum(0.0) do |(expected, predicted), index|
          symlog = scaled.is_a?(Array) ? scaled.fetch(index) : scaled
          target, prediction = observations(following.get(expected), following.get(predicted), symlog)
          value = Objectives.distance_loss(target, prediction, @reconstruction[:type])
          value = value.sum((dims...value.dim).to_a) if value.dim > dims && !@reconstruction[:average]
          value.mean
        end
      end

      def observations(target, prediction, symlog)
        scale = target.is_floating_point || symlog ? 1.0 : 255.0
        target = target.to(prediction.dtype) / scale
        symlog ? [Modules.symlog(target), Modules.symlog(prediction)] : [target, prediction]
      end

      def reward_loss(following)
        target = following.get(tensor_keys[:true_reward])
        return @codec.loss(following.get(tensor_keys[:reward_logits]), target).mean if @codec

        (Modules.symlog(target) - Modules.symlog(following.get(tensor_keys[:reward]))).square.mean
      end

      def divergence_losses(following)
        posterior, prior = %i[posterior_logits prior_logits].map do |key|
          Modules::CategoricalState.probabilities(following.get(tensor_keys[key]), @divergence[:unimix])
        end
        dynamic = divergence(posterior.detach, prior)
        representation = divergence(posterior, prior.detach)
        if @divergence[:mode] == :separate
          { loss_model_dynamic: dynamic * @weights[:kl] * @weights[:dynamic],
            loss_model_representation: representation * @weights[:kl] * @weights[:representation] }
        else
          alpha = @divergence[:alpha]
          { loss_model_kl: ((dynamic * alpha) + (representation * (1 - alpha))) * @weights[:kl] }
        end
      end

      # W trybie :separate próg free_bits dotyczy sumy po zmiennych stanu, a w :balanced każdej zmiennej osobno.
      def divergence(first, second)
        first, second = [first, second].map { |value| value.clamp_min(1e-8) }
        value = (first * (first.log - second.log)).sum(@divergence[:mode] == :separate ? [-2, -1] : [-1])
        value.clamp_min(@divergence[:free_bits]).mean
      end

      def continue_loss(following)
        return {} unless @weights[:continue].positive?

        ended = following.get(tensor_keys[:terminated]) { following.get(tensor_keys[:done]) }
        prediction = following.get(tensor_keys[:continue_pred])
        target = (~ended).to(prediction.dtype) * @continue_target_scale
        loss = T::Nn::Functional.binary_cross_entropy_with_logits(prediction, target)
        { loss_model_continue: loss * @weights[:continue] }
      end
    end

    # Uczenie polityki Dreamer V3 na wyobrażonych trajektoriach.
    #
    # Wejściem są wpisy :state i :belief, a env to ModelBasedEnv z takimi obserwacjami. Sumy nagród są dzielone przez
    # rozstęp ich kwantyli, dzięki czemu entropy_bonus nie zależy od skali nagród. imagined_data z ostatniego
    # wywołania jest wejściem DreamerV3ValueLoss.
    class DreamerV3ActorLoss < LossModule
      # return_norm: PercentileValueNorm albo nil, gdy sumy nagród nie są skalowane.
      attr_reader :actor_model, :value_model, :env, :imagined_data, :return_norm

      # continuation_model: zapisuje :continuation, prawdopodobieństwo trwania epizodu, na podstawie stanu.
      # use_reinforce: gradient z logarytmu prawdopodobieństwa akcji. Bez niego przechodzi przez model, więc akcje
      # muszą być ciągłe. discount_loss: dalsze kroki mają mniejszą wagę.
      def initialize(actor_model, value_model, env, continuation_model: nil, imagination_horizon: 15,
                     discount_loss: true, entropy_bonus: 3e-4, use_reinforce: false,
                     return_norm: Modules::PercentileValueNorm.new)
        super()
        @actor_model = actor_model
        @value_model = value_model
        @env = env
        @continuation_model = continuation_model
        @horizon = imagination_horizon
        @discount_loss = discount_loss
        @entropy_bonus = entropy_bonus
        @use_reinforce = use_reinforce
        @return_norm = return_norm
        make_value_estimator
      end

      def networks = [actor_model]

      # Współczynniki sumy nagród: make_value_estimator(gamma: 0.99, lmbda: 0.95).
      def make_value_estimator(type = default_estimator, **options)
        raise ArgumentError, "DreamerV3ActorLoss supports only :td_lambda, got #{type.inspect}" if type != :td_lambda

        super(type, differentiable: true, **options)
      end

      def call(dict)
        start = dict.select(:state, :belief).detach.flatten
        # Gradient przechodzi przez model i krytyka, ale nie zmienia ich wag.
        frozen = [env.world_model, value_model, *@continuation_model].flat_map(&:parameters)
        data = Modules.hold_out(frozen) { without_gradient(@use_reinforce) { imagine(start) } }
        @imagined_data = data.detach
        objective, entropy = policy_objective(data)
        scale = return_scale(data.get(:lambda_target))
        output(loss_actor: -(objective / scale).mean - (entropy * @entropy_bonus),
               actor_entropy: entropy.detach, return_scale: scale,
               continuation_mean: data.get(%i[next continuation]).detach.mean, **return_range)
      end

      private

      def default_estimator = :td_lambda
      def default_keys = super.merge(value: :state_value, value_target: :value_target)
      def stateful = [*super, *return_norm]

      def without_gradient(enabled, &)
        enabled ? T::NoGradGuard.new(&) : yield
      end

      def imagine(start)
        policy = ->(state) { state.set(actor_model.action_key, action(state)) }
        model = env.with_batch_size(start.batch_size).to(start.device)
        data = model.rollout(@horizon, policy: policy, tensordict: start, break_when_any_done: false)
        following = Envs.step_mdp(data)
        value = value_model.call(following.clone(recurse: false)).get(tensor_keys[:value])
        root, continuation = continuations(data, following, value)
        data.set(%i[next continuation], continuation)
        data.set(:lambda_target, lambda_target(data.get([:next, tensor_keys[:reward]]), value, continuation))
        data.set(:discount_weight, discount_weight(root))
      end

      def action(state)
        distribution = actor_model.dist(state)
        @use_reinforce ? distribution.sample : distribution.rsample
      end

      # Prawdopodobieństwa trwania epizodu w stanie wyjściowym i następnym każdego kroku.
      def continuations(data, following, value)
        return [T.ones_like(value)] * 2 unless @continuation_model

        first, continuation = [data.narrow(-1, 0, 1), following].map do |states|
          @continuation_model.call(states.select(:state, :belief)).get(:continuation)
        end
        [T.cat([first, continuation.narrow(-2, 0, @horizon - 1)], -2), continuation]
      end

      def lambda_target(reward, value, continuation)
        gamma = value_estimator.gamma
        lmbda = value_estimator.lmbda
        result = value.select(-2, -1)
        steps = [reward, value, continuation].map { |tensor| tensor.unbind(-2) }.transpose
        targets = steps.reverse.map do |gain, following, ongoing|
          result = gain + (ongoing * gamma * ((following * (1 - lmbda)) + (result * lmbda)))
        end
        T.stack(targets.reverse, -2)
      end

      def discount_weight(root)
        return T.ones_like(root) unless @discount_loss

        first = root.narrow(-2, 0, 1)
        T.cat([first, root.narrow(-2, 1, @horizon - 1) * value_estimator.gamma], -2).cumprod(-2).detach
      end

      # Ważony cel polityki przed podzieleniem przez skalę i średnia entropia.
      def policy_objective(data)
        discount, target = %i[discount_weight lambda_target].map { |key| data.get(key) }
        distribution = actor_model.dist(imagined_data.select(*actor_model.in_keys))
        if @use_reinforce
          baseline = value_model.call(imagined_data.select(*value_model.in_keys)).get(tensor_keys[:value]).detach
          log_prob = distribution.log_prob(imagined_data.get(actor_model.action_key)).unsqueeze(-1)
          target = log_prob * (target - baseline)
        end
        [discount * target, mean_entropy(distribution, discount)]
      end

      def mean_entropy(distribution, discount)
        return T.zeros([], device: discount.device) if @entropy_bonus.zero?

        (discount * distribution.entropy_estimate.unsqueeze(-1)).mean
      end

      def return_scale(target)
        return T.ones([], device: target.device) unless return_norm

        return_norm.update(target)
        return_norm.scale.squeeze(-1)
      end

      def return_range
        return {} unless return_norm

        { return_low: return_norm.low.squeeze(-1), return_high: return_norm.high.squeeze(-1) }
      end
    end

    # Uczenie krytyka Dreamer V3 na imagined_data, a przez replay_value_loss także na zebranych danych.
    class DreamerV3ValueLoss < LossModule
      # Krytyk uczony i docelowy.
      attr_reader :value_model, :target_value_model

      # value_loss: :two_hot porównuje logity :state_value_logits z zapisem celu, a :symlog_mse same wartości.
      # slow_critic_regularization: waga podobieństwa do sieci docelowej, którą aktualizuje SoftUpdate.
      # gamma: maleją wagi kolejnych kroków dla danych bez wpisu :discount_weight.
      def initialize(value_model, value_loss: :symlog_mse, discount_loss: true, gamma: 0.99, num_value_bins: 255,
                     slow_critic_regularization: 0.0, reduction: :mean)
        super(reduction: reduction)
        unless %i[symlog_mse two_hot].include?(value_loss)
          raise ArgumentError, "value_loss must be :symlog_mse or :two_hot, got #{value_loss.inspect}"
        end
        raise ArgumentError, 'slow_critic_regularization must not be negative' if slow_critic_regularization.negative?

        @value_model = value_model
        @codec = Modules::SymExpTwoHot.new(num_value_bins) if value_loss == :two_hot
        @gamma = discount_loss ? gamma : 1.0
        @regularization = slow_critic_regularization
        @target_value_model = create_target(value_model) if slow_critic_regularization.positive?
      end

      def networks = [value_model]

      def call(dict)
        target = dict.get(:lambda_target)
        discount = dict.get(tensor_keys[:discount_weight]) { Objectives.discounts(target, @gamma) }
        loss, slow = losses(dict, target)
        output(loss_value: reduce(discount * loss), value_slow_loss: reduce(discount * slow).detach)
      end

      # Strata na zebranej sekwencji. Wpis :bootstrap zawiera oszacowanie sumy nagród od każdego ze stanów, a wpisy
      # :next nagrodę i koniec epizodu przy dotarciu do tego stanu.
      def replay_value_loss(dict, horizon: 333.0, lmbda: 0.95)
        steps = dict.batch_size.last - 1
        reward, done, terminated = %i[reward done terminated].map { |key| dict.get([:next, tensor_keys[key]]) }
        bootstrap = dict.get(tensor_keys[:bootstrap])
        later = [bootstrap, reward, done, terminated].map { |tensor| tensor.detach.narrow(-2, 1, steps) }
        target = ValueFunctional.td_lambda_return_estimate(1 - (1 / horizon.to_f), lmbda, *later)
        loss, = losses(dict, target, steps: steps)
        output(loss_replay_value: reduce(loss * ~done.narrow(-2, 0, steps)))
      end

      private

      def default_keys
        super.merge(value: :state_value, value_logits: :state_value_logits, discount_weight: :discount_weight,
                    bootstrap: :bootstrap)
      end

      # Strata względem celu razem z karą za odejście od sieci docelowej oraz sama kara.
      def losses(dict, target, steps: target.size(-2))
        states = dict.select(*value_model.in_keys)
        prediction = value_model.call(states.clone(recurse: false)).get(tensor_keys[@codec ? :value_logits : :value])
        prediction = prediction.narrow(-2, 0, steps)
        loss = distance(prediction, target)
        return [loss, T.zeros_like(loss)] unless target_value_model

        slow = T::NoGradGuard.new { target_value_model.call(states).get(tensor_keys[:value]) }
        slow_loss = distance(prediction, slow.narrow(-2, 0, steps))
        [loss + (slow_loss * @regularization), slow_loss]
      end

      def distance(prediction, target)
        return @codec.loss(prediction, target) if @codec

        (Modules.symlog(prediction) - Modules.symlog(target)).square
      end
    end

    # Wszystkie straty Dreamer V3 w jednym wywołaniu: model świata, polityka, krytyk i krytyk na zebranych danych.
    #
    # Wejściem jest sekwencja [*wsad, czas] w układzie opisanym przy RSSMRolloutV3. model_loss musi mieć
    # detach_output: false, gdy replay_value_loss_weight > 0, bo ta strata uczy także model świata.
    # Stany modelu dla tej sekwencji są potem w model_loss.world_data.
    class DreamerV3Loss < LossModule
      # Straty modelu, polityki i krytyka.
      attr_reader :model_loss, :actor_loss, :value_loss

      # continuation_horizon i lmbda dotyczą krytyka na zebranych danych.
      def initialize(model_loss, actor_loss, value_loss, replay_value_loss_weight: 0.3, continuation_horizon: 333.0,
                     lmbda: 0.95)
        super()
        raise ArgumentError, 'replay_value_loss_weight must not be negative' if replay_value_loss_weight.negative?
        if replay_value_loss_weight.positive? && model_loss.detach_output
          raise ArgumentError, 'Replay value learning requires a model loss with detach_output: false'
        end

        @model_loss = model_loss
        @actor_loss = actor_loss
        @value_loss = value_loss
        @replay_weight = replay_value_loss_weight
        @replay_options = { horizon: continuation_horizon, lmbda: lmbda }
      end

      def networks = parts.flat_map(&:networks)
      # Pary sieci uczonych i docelowych wszystkich strat.
      def target_pairs = parts.flat_map(&:target_pairs)

      def call(dict)
        losses = model_loss.call(dict)
        states = model_loss.world_data.get(:next)
        losses.update(actor_loss.call(states))
        imagined = actor_loss.imagined_data
        losses.update(value_loss.call(imagined))
        return losses if @replay_weight.zero?

        replay = replay_loss(dict, states, imagined)
        losses.set(:loss_replay_value, replay * @replay_weight).set(:replay_value, replay.detach)
      end

      private

      def parts = [model_loss, actor_loss, value_loss].compact
      def stateful = parts

      def replay_loss(dict, states, imagined)
        keys = value_loss.tensor_keys
        features = states.select(*value_loss.value_model.in_keys)
        features.set(keys[:bootstrap], imagined.get(:lambda_target).select(-2, 0).reshape(dict.batch_size + [1]))
        features.set(:next, dict.get(:next).select(*keys.values_at(:reward, :done, :terminated)))
        value_loss.replay_value_loss(features, **@replay_options).get(:loss_replay_value)
      end
    end
  end
end
