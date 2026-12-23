# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Wspólna część metod on-policy: strata krytyka, entropia i przewaga.
    #
    # Gdy słownik nie ma wpisu :advantage, wyznacza go estymator wartości (domyślnie GAE), a czas musi być
    # wtedy ostatnim wymiarem wsadu. Do uczenia w partiach policz przewagę wcześniej, na całych trajektoriach.
    class PolicyGradientLoss < LossModule
      # Polityka i krytyk.
      attr_reader :actor_network, :critic_network

      # clip_value: ogranicza zmianę wartości stanu względem wpisu :state_value.
      def initialize(actor_network, critic_network, critic_coeff: 1.0, loss_critic_type: :smooth_l1, clip_value: nil,
                     entropy_bonus: true, entropy_coeff: 0.01, samples_mc_entropy: 1, reduction: :mean)
        super(reduction: reduction)
        @actor_network = actor_network
        @critic_network = critic_network
        @critic_coeff = critic_coeff
        @loss_critic_type = loss_critic_type
        @clip_value = clip_value
        @entropy_coeff = entropy_bonus ? entropy_coeff : nil
        @samples_mc_entropy = samples_mc_entropy
        actor_keys if actor_network.respond_to?(:log_prob_key)
      end

      def networks = [actor_network, critic_network].compact

      private

      def default_keys
        super.merge(advantage: :advantage, value_target: :value_target, value: :state_value,
                    sample_log_prob: :action_log_prob)
      end

      def default_estimator = :gae
      def estimator_network = critic_network

      def actor_keys
        set_keys(sample_log_prob: actor_network.log_prob_key, action: actor_network.action_key)
      end

      # Kopia słownika z wpisem przewagi.
      def with_advantage(dict)
        dict = dict.clone(recurse: false)
        dict.key?(tensor_keys[:advantage]) ? dict : value_estimator.call(dict)
      end

      # Rozkład akcji i logarytm prawdopodobieństwa wykonanych akcji z wymiarem 1 na końcu.
      def evaluate_actions(dict)
        distribution = actor_network.dist(dict)
        [distribution, distribution.log_prob(dict.get(tensor_keys[:action])).unsqueeze(-1)]
      end

      def critic_entries(dict)
        return {} unless critic_network && @critic_coeff

        target = dict.get(tensor_keys[:value_target])
        old = dict.get(tensor_keys[:value]) if @clip_value
        value = critic_network.call(dict.clone(recurse: false)).get(tensor_keys[:value])
        target, value, old = critic_inputs(target, value, old)
        loss = Objectives.distance_loss(target, value, @loss_critic_type)
        if old
          loss, fraction = Objectives.clip_value_loss(old, value, target, loss, clip_value: @clip_value,
                                                                                type: @loss_critic_type)
        end
        { critic_loss_name => reduce(loss * @critic_coeff), explained_variance: explained_variance(target, value),
          value_clip_fraction: fraction }.compact
      end

      def critic_loss_name = :loss_critic

      # Miejsce na normalizację celu, wartości i poprzedniej wartości.
      def critic_inputs(target, value, old) = [target, value, old]

      def explained_variance(target, value)
        residual = (target - value.detach).var(false)
        1 - (residual / (target.var(false) + (2.0**-23)))
      end

      def entropy_entries(distribution)
        return {} unless @entropy_coeff

        entropy = distribution.entropy_estimate(@samples_mc_entropy).unsqueeze(-1)
        { entropy: entropy.detach.mean, loss_entropy: reduce(entropy * -@entropy_coeff) }
      end
    end
  end
end
