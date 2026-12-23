# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata TD3: dwie sieci wartości i szum wygładzający akcję docelową.
    #
    # Opóźnioną aktualizację aktora uzyskasz, licząc actor_loss co kilka wywołań value_loss.
    class TD3Loss < ActorCriticLoss
      # Docelowa polityka.
      attr_reader :target_actor_network

      # Granice akcji podaje action_spec (Bounded) albo bounds: [low, high].
      def initialize(actor_network, qvalue_network, action_spec: nil, bounds: nil, policy_noise: 0.2, noise_clip: 0.5,
                     **options)
        super(actor_network, qvalue_network, **options)
        raise ArgumentError, 'Pass either action_spec or bounds' unless action_spec.nil? ^ bounds.nil?

        @low, @high = Objectives.action_bounds(action_spec || Data::Bounded.new(low: bounds.first, high: bounds.last))
        @policy_noise = policy_noise
        @noise_clip = noise_clip
        @target_actor_network = create_target(actor_network)
      end

      def call(dict)
        output(**actor_loss(dict), **value_loss(dict))
      end

      # Strata aktora i miary jako Hash.
      def actor_loss(dict)
        values = frozen_values(dict, policy_action(dict)).select(0, 0)
        { loss_actor: reduce(-values, dict), state_action_value_actor: values.detach.mean }
      end

      # Strata sieci wartości i miary jako Hash. Zapisuje priorytety w słowniku.
      def value_loss(dict)
        next_value = next_value(dict)
        target = bootstrap(dict, next_value)
        predicted = state_action_values(qvalue_networks, dict)
        errors = (predicted - target).detach.square
        store_priority(dict, errors)
        { loss_qvalue: reduce(ensemble_loss(predicted, target), dict), pred_value: predicted.detach.mean,
          target_value: target.mean, next_state_value: next_value.mean, td_error: errors.mean }
      end

      private

      def policy_action(dict)
        actor_network.call(dict.clone(recurse: false)).get(tensor_keys[:action])
      end

      def next_value(dict)
        T::NoGradGuard.new do
          following = target_actor_network.call(Objectives.next_states(dict))
          action = following.get(tensor_keys[:action])
          noise = (T.randn_like(action) * @policy_noise).clamp(-@noise_clip, @noise_clip)
          action = T.minimum(T.maximum(action + noise, @low), @high)
          state_action_values(target_qvalue_networks, following, action).amin([0])
        end
      end
    end

    # TD3 z karą za odejście od akcji ze zbioru danych (Fujimoto i Gu, TD3+BC), do uczenia offline.
    class TD3BCLoss < TD3Loss
      def initialize(actor_network, qvalue_network, alpha: 2.5, **options)
        super(actor_network, qvalue_network, **options)
        @alpha = alpha
      end

      def actor_loss(dict)
        action = policy_action(dict)
        values = frozen_values(dict, action).select(0, 0)
        bc_loss = T::Nn::Functional.mse_loss(action, dict.get(tensor_keys[:action]))
        lmbda = values.detach.abs.mean.reciprocal * @alpha
        { loss_actor: reduce(bc_loss - (values * lmbda), dict), bc_loss: bc_loss.detach, lmbd: lmbda }
      end
    end
  end
end
