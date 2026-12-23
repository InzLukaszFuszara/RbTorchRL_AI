# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata ACT: błąd bezwzględny fragmentu akcji i dywergencja KL zmiennej ukrytej od rozkładu normalnego.
    #
    #   actor = TensorDictModule.new(ACTModel.new(3, 1, chunk_size: 10), in_keys: %i[observation action_chunk],
    #                                                                    out_keys: %i[action_pred mu log_var])
    #   ACTLoss.new(actor).call(batch) # batch z ActionChunkTransform
    class ACTLoss < LossModule
      # Uczona polityka.
      attr_reader :actor_network

      # kl_weight: waga rozbieżności rozkładu zmiennej ukrytej od normalnego.
      def initialize(actor_network, kl_weight: 10.0, reduction: :mean)
        super(reduction: reduction)
        @actor_network = actor_network
        @kl_weight = kl_weight
      end

      def networks = [actor_network]

      def call(dict)
        result = actor_network.call(dict.clone(recurse: false))
        predicted, mean, log_var = tensor_keys.values_at(:action_pred, :mu, :log_var).map { |key| result.get(key) }
        reconstruction = reduce((predicted - dict.get(tensor_keys[:action_chunk])).abs.mean([-2, -1]))
        divergence = reduce((mean.square + log_var.exp - 1 - log_var).sum([-1]) * 0.5)
        output(loss_act: reconstruction + (divergence * @kl_weight), loss_reconstruction: reconstruction.detach,
               loss_kl: divergence.detach)
      end

      # Pozostałe wpisy loss_ to składniki loss_act.
      def total(losses) = losses.get(:loss_act)

      private

      def default_keys
        super.merge(action_chunk: :action_chunk, action_pred: :action_pred, mu: :mu, log_var: :log_var)
      end
    end
  end
end
