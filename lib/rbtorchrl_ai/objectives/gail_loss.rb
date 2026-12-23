# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Dyskryminator odróżniający dane eksperta od danych polityki (Ho i Ermon, GAIL).
    #
    # Wpisy :action i :observation pochodzą od eksperta, a :collector_action i :collector_observation od polityki.
    # Sieć zapisuje we wpisie :d_logits prawdopodobieństwo z przedziału (0, 1), że dane są od eksperta.
    class GAILLoss < LossModule
      # Uczony dyskryminator.
      attr_reader :discriminator_network

      # gp_lambda: waga kary za odchylenie normy gradientu od 1, używanej przy use_grad_penalty: true.
      def initialize(discriminator_network, use_grad_penalty: false, gp_lambda: 10.0, reduction: :mean)
        super(reduction: reduction)
        @discriminator_network = discriminator_network
        @gp_lambda = use_grad_penalty ? gp_lambda : nil
      end

      def networks = [discriminator_network]

      def call(dict)
        expert = %i[expert_observation expert_action].map { |name| dict.get(tensor_keys[name]) }
        policy = %i[collector_observation collector_action].map { |name| dict.get(tensor_keys[name]) }
        real, fake = predict(expert.zip(policy).map { |pair| T.cat(pair, 0) }).chunk(2, 0)
        loss = reduce(cross_entropy(real, T.ones_like(real)) + cross_entropy(fake, T.zeros_like(fake)))
        return output(loss: loss) unless @gp_lambda

        penalty = gradient_penalty(expert, policy)
        output(loss: loss + penalty, gp_loss: penalty.detach)
      end

      private

      def default_keys
        super.merge(expert_action: :action, expert_observation: :observation, collector_action: :collector_action,
                    collector_observation: :collector_observation, discriminator_pred: :d_logits)
      end

      def predict(inputs)
        observation, action = inputs
        dict = TensorDict.new({}, observation.sizes.first(1))
        dict.set(tensor_keys[:expert_observation], observation).set(tensor_keys[:expert_action], action)
        discriminator_network.call(dict).get(tensor_keys[:discriminator_pred])
      end

      def cross_entropy(probability, label)
        T::Nn::Functional.binary_cross_entropy(probability, label, reduction: :none)
      end

      # Kara w losowych punktach między danymi eksperta i polityki.
      def gradient_penalty(expert, policy)
        mixed = expert.zip(policy).map do |real, fake|
          share = T.rand(real.sizes, device: real.device)
          ((share * fake) + ((1 - share) * real)).detach.requires_grad_(true)
        end
        gradients = T::Autograd.grad([predict(mixed).sum], mixed, create_graph: true)
        (T.cat(gradients, -1).square.sum([-1]).sqrt - 1).square.mean * @gp_lambda
      end
    end
  end
end
