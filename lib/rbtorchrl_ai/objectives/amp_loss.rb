# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Dyskryminator stylu ruchu z karą gradientu na danych eksperta (Peng i in., Adversarial Motion Priors).
    #
    # Dane polityki są na pierwszym poziomie słownika, a eksperta we wpisie :expert. Sieć czyta swoje in_keys i zapisuje
    # :discriminator_score. style_reward zamienia tę ocenę na nagrodę polityki.
    class AMPLoss < LossModule
      VARIANTS = %i[least_squares logistic].freeze
      private_constant :VARIANTS

      # Uczony dyskryminator.
      attr_reader :discriminator_network

      def initialize(discriminator_network, gradient_penalty: 10.0, variant: :least_squares, reduction: :mean)
        super(reduction: reduction)
        unless VARIANTS.include?(variant)
          raise ArgumentError, "Unknown variant #{variant.inspect}, expected #{VARIANTS.inspect}"
        end

        @discriminator_network = discriminator_network
        @gradient_penalty = gradient_penalty
        @variant = variant
      end

      def networks = [discriminator_network]

      def call(dict)
        keys = discriminator_network.in_keys
        expert = dict.get(tensor_keys[:expert]).select(*keys).apply { |tensor| tensor.detach.requires_grad_(true) }
        expert_score = score(expert)
        gradients = T::Autograd.grad([expert_score.sum], keys.map { |key| expert.get(key) }, create_graph: true)
        penalty = gradients.map { |tensor| tensor.square.reshape(expert_score.sizes + [-1]).sum([-1]) }.inject(:+)
        expert_loss, policy_loss = distances(expert_score, score(dict.select(*keys)))
        output(loss_discriminator: reduce(expert_loss) + reduce(policy_loss),
               loss_gradient_penalty: reduce(penalty * (@gradient_penalty / 2)))
      end

      # Dodaje do słownika nagrodę :style_reward: większą, gdy ruch przypomina dane eksperta.
      def style_reward(dict)
        value = T::NoGradGuard.new { score(dict.select(*discriminator_network.in_keys)) }
        reward = if @variant == :logistic
                   T.softplus(value).clamp_max(-Math.log(1e-4))
                 else
                   (1 - ((value - 1).square / 4)).clamp_min(0)
                 end
        dict.set(tensor_keys[:style_reward], reward.unsqueeze(-1))
      end

      private

      def default_keys
        super.merge(expert: :expert, discriminator_score: :discriminator_score, style_reward: :style_reward)
      end

      def score(dict)
        discriminator_network.call(dict).get(tensor_keys[:discriminator_score]).reshape(dict.batch_size)
      end

      def distances(expert, policy)
        return [T.softplus(-expert), T.softplus(policy)] if @variant == :logistic

        [(expert - 1).square, (policy + 1).square]
      end
    end
  end
end
