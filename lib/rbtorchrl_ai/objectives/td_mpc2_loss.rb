# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Straty TD-MPC2 (Hansen i in.): zgodność przewidzianych stanów z zakodowanymi obserwacjami, nagroda
    # i wartość akcji.
    #
    # Wejściem są fragmenty trajektorii o długości horizon: wsad [..., horizon]. Model i politykę uczą osobne
    # optymalizatory: najpierw call, a po kroku modelu actor_loss na stanach z tego samego wywołania.
    #
    #   loss.total(loss.call(batch)).backward        # wagi loss.model_parameters
    #   loss.total(loss.actor_loss).backward         # wagi loss.policy_parameters
    #   SoftUpdate.new(loss, tau: 0.01).step         # sieci docelowe Q
    class TdMpc2Loss < LossModule
      # Rozstęp 5. i 95. centyla wartości akcji, nie mniejszy niż 1, uśredniany w czasie.
      class RunningScale < Modules::ValueNorm
        def initialize(rate)
          super()
          @rate = rate
          @state = { value: T.ones([1]) }
        end

        def scale = @state[:value]
        def mean = T.zeros_like(scale)

        private

        def accumulate(rows)
          low, high = T.quantile(rows, T.tensor([0.05, 0.95], device: rows.device), 0).unbind(0)
          @state = { value: scale.lerp((high - low).clamp_min(1.0), @rate) }
        end
      end
      private_constant :RunningScale

      # Sieci, liczba kroków planu i stany z ostatniego wywołania, wejście actor_loss.
      attr_reader :world_model, :policy_prior, :q_ensemble, :horizon, :latents

      # rho: waga kolejnych kroków. Współczynniki *_coef mnożą wpisy straty. scale_tau: tempo zmian skali wartości.
      def initialize(world_model, policy_prior, q_ensemble, horizon: 3, discount: 0.99, rho: 0.5,
                     consistency_coef: 20.0, reward_coef: 0.1, value_coef: 0.1, entropy_coef: 1e-4, scale_tau: 0.01)
        super()
        raise ArgumentError, "horizon must be positive, got #{horizon}" unless horizon.positive?

        @world_model = world_model
        @policy_prior = policy_prior
        @q_ensemble = q_ensemble
        @horizon = horizon
        @discount = discount
        @rho = rho
        @coefficients = { consistency: consistency_coef, reward: reward_coef, value: value_coef,
                          entropy: entropy_coef }
        @scale = RunningScale.new(scale_tau)
        target_pairs << [q_ensemble, q_ensemble.target]
      end

      def networks = [world_model, q_ensemble, policy_prior]
      # Parametry modelu świata i sieci wartości.
      def model_parameters = [world_model, q_ensemble].flat_map(&:parameters)
      # Parametry polityki.
      def policy_parameters = policy_prior.parameters

      def call(dict)
        unless dict.dim.positive? && dict.batch_size.last == horizon
          raise ArgumentError, "Expected #{horizon} time steps in the last batch dimension, " \
                               "got batch_size #{dict.batch_size.inspect}"
        end

        output(**errors(dict).to_h { |name, error| [:"loss_#{name}", over_time(error) * @coefficients[name]] })
      end

      # Strata polityki: duża wartość akcji i duża entropia w stanach states: [..., czas, latent_dim].
      def actor_loss(states = latents)
        choice = policy_at(states.detach)
        value = q_ensemble.value(choice.get(:latent), choice.get(:action), reduction: :mean, source: :detached)
        @scale.update(value.select(-2, 0))
        objective = (value / @scale.scale) + (choice.get(:scaled_entropy) * @coefficients[:entropy])
        output(loss_actor: -(objective * decay(states.size(-2), states.device).unsqueeze(-1)).mean,
               pi_entropy: choice.get(:entropy).detach.mean, pi_scale: @scale.scale.clone)
      end

      private

      def default_keys = super.merge(observation: :observation)
      def stateful = [*super, @scale]
      def codec = q_ensemble.codec

      # Błędy w kolejnych krokach, o kształcie wsadu.
      def errors(dict)
        following, targets = T::NoGradGuard.new { expectations(dict) }
        states, reward_logits = imagine(dict)
        @latents = states.detach
        starts, predicted = [0, 1].map { |start| states.narrow(-2, start, horizon) }
        q_logits = q_ensemble.logits(starts, dict.get(tensor_keys[:action]))
        { consistency: (predicted - following).square.mean([-1]),
          reward: codec.loss(reward_logits, dict.get([:next, tensor_keys[:reward]])).squeeze(-1),
          value: value_errors(q_logits, targets) }
      end

      # Zakodowane następne obserwacje i cele wartości akcji.
      def expectations(dict)
        following = encode(dict.get([:next, tensor_keys[:observation]]))
        value = q_ensemble.value(following, policy_at(following).get(:action), reduction: :min, source: :target)
        reward, terminated = %i[reward terminated].map { |key| dict.get([:next, tensor_keys[key]]) }
        [following, reward + (value * ~terminated * @discount)]
      end

      # Stany przewidziane z pierwszej obserwacji i samych akcji oraz logity nagród.
      def imagine(dict)
        state = encode(dict.get(tensor_keys[:observation]).select(-2, 0))
        states = [state]
        logits = dict.get(tensor_keys[:action]).unbind(-2).map do |action|
          result = world_model.step(TensorDict.new({ latent: state, action: action }, state.sizes[0...-1])).get(:next)
          states << (state = result.get(:latent))
          result.get(:reward_logits)
        end
        [T.stack(states, -2), T.stack(logits, -2)]
      end

      def encode(observation)
        key = world_model.encoder.in_keys.first
        world_model.encode(TensorDict.new({ key => observation }, observation.sizes[0...-1])).get(:latent)
      end

      def policy_at(latent)
        policy_prior.call(TensorDict.new({ latent: latent }, latent.sizes[0...-1]))
      end

      # Średnia po sieciach błędu względem wspólnego celu.
      def value_errors(logits, targets)
        sizes = logits.sizes[0...-1] + [1]
        codec.loss(logits, targets.unsqueeze(-2).expand(sizes)).mean([-2, -1])
      end

      def decay(steps, device) = T.pow(@rho, T.arange(steps, device: device).to(:float32))
      def over_time(errors) = (errors * decay(horizon, errors.device)).mean
    end
  end
end
