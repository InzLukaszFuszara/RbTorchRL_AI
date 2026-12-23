# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Wspólna część metod off-policy z aktorem i zespołem sieci wartości par stan-akcja.
    class ActorCriticLoss < LossModule
      # Polityka oraz krytycy uczeni i docelowi.
      attr_reader :actor_network, :qvalue_networks, :target_qvalue_networks

      # qvalue_network to jedna sieć powielana num_qvalue_nets razy z nowymi wagami albo tablica sieci.
      def initialize(actor_network, qvalue_network, num_qvalue_nets: 2, loss_function: :smooth_l1, reduction: :mean)
        super(reduction: reduction)
        @actor_network = actor_network
        @qvalue_networks = ensemble(qvalue_network, num_qvalue_nets)
        @target_qvalue_networks = qvalue_networks.map { |network| create_target(network) }
        @loss_function = loss_function
      end

      def networks = [actor_network, *qvalue_networks]

      private

      def default_keys
        super.merge(value: :state_value, state_action_value: :state_action_value)
      end

      # Wartości par stan-akcja: [liczba sieci, *wsad].
      def state_action_values(networks, dict, action = nil)
        dict = dict.clone(recurse: false).set(tensor_keys[:action], action) if action
        evaluate(networks, dict, tensor_keys[:state_action_value]).squeeze(-1)
      end

      # Wartości z gradientem względem akcji, ale nie wag sieci wartości.
      def frozen_values(dict, action)
        Modules.hold_out(qvalue_networks.flat_map(&:parameters)) do
          state_action_values(qvalue_networks, dict, action)
        end
      end

      # Wartości akcji ze słownika dla każdej sieci: [liczba sieci, *wsad].
      def select_values(values, dict, action_space)
        action = dict.get(tensor_keys[:action])
        Objectives.select_action_value(action_space, action.expand([values.size(0)] + action.sizes), values)
      end

      # Cel wspólny dla wszystkich sieci.
      def bootstrap(dict, next_value)
        value_estimator.value_estimate(dict, next_value: next_value.unsqueeze(-1)).squeeze(-1)
      end

      # Suma strat po sieciach, bez redukcji wsadu.
      def ensemble_loss(predicted, target)
        Objectives.distance_loss(predicted, target.expand(predicted.sizes), @loss_function).sum([0])
      end

      # Priorytet to największy błąd wśród sieci.
      def store_priority(dict, errors)
        dict.set(tensor_keys[:priority], errors.detach.amax([0]).unsqueeze(-1))
      end
    end
  end
end
