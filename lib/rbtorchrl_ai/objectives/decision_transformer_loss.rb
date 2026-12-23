# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata Decision Transformera: odległość przewidzianych akcji od akcji ze zbioru.
    #
    # Polityka przyjmuje :observation, :action i :return_to_go o kształcie [wsad, czas, wartości].
    class DTLoss < LossModule
      # Uczona polityka.
      attr_reader :actor_network

      def initialize(actor_network, loss_function: :l2, reduction: :mean)
        super(reduction: reduction)
        @actor_network = actor_network
        @loss_function = loss_function
      end

      def networks = [actor_network]

      def call(dict)
        target = dict.get(tensor_keys[:action]).detach
        predicted = actor_network.call(dict.clone(recurse: false)).get(tensor_keys[:action_pred])
        output(loss: reduce(Objectives.distance_loss(predicted, target, @loss_function)))
      end

      private

      # action_pred: wpis z przewidzianą akcją.
      def default_keys = super.merge(action_pred: :action)
    end

    # Strata Online Decision Transformera: wiarygodność akcji ze zbioru i entropia polityki z uczonym współczynnikiem.
    class OnlineDTLoss < LossModule
      include EntropyTuning

      # Uczona polityka.
      attr_reader :actor_network

      # target_entropy: wartość albo :auto, czyli minus liczba wymiarów akcji z action_spec.
      # alpha_range: [najmniejsza, największa] wartość alpha.
      def initialize(actor_network, action_spec: nil, alpha_init: 1.0, alpha_range: nil, fixed_alpha: false,
                     target_entropy: :auto, samples_mc_entropy: 1, reduction: :mean)
        super(reduction: reduction)
        @actor_network = actor_network
        @samples = samples_mc_entropy
        setup_alpha(alpha_init, continuous_target_entropy(target_entropy, action_spec), fixed_alpha, range: alpha_range)
      end

      def networks = [actor_network]

      def call(dict)
        distribution = actor_network.dist(dict)
        entropy = -distribution.log_prob(distribution.rsample([@samples])).mean([0])
        current = alpha
        output(loss_log_likelihood: reduce(-distribution.log_prob(dict.get(tensor_keys[:action]).detach)),
               loss_entropy: reduce(-entropy * current),
               loss_alpha: reduce((entropy.detach - target_entropy) * log_alpha.exp),
               entropy: entropy.detach.mean, alpha: current)
      end
    end
  end
end
