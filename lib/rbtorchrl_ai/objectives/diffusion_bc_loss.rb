# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Klonowanie zachowania dla DiffusionActor: uczy sieć przewidywać szum dodany do akcji ze zbioru.
    class DiffusionBCLoss < LossModule
      # Uczona polityka.
      attr_reader :actor_network

      def initialize(actor_network, reduction: :mean)
        super(reduction: reduction)
        @actor_network = actor_network
      end

      def networks = [actor_network]

      def call(dict)
        action = dict.get(tensor_keys[:action])
        model = actor_network.network
        steps = T.randint(model.num_steps, action.sizes[0...-1], device: action.device)
        noisy, noise = model.add_noise(action, steps)
        predicted = model.predict_noise(noisy, dict.get(tensor_keys[:observation]), steps.unsqueeze(-1))
        output(loss_diffusion_bc: reduce((predicted - noise).square))
      end

      private

      def default_keys = super.merge(observation: :observation)
    end
  end
end
