# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata DQN, a przy double_dqn: true – Double DQN.
    #
    # Zapisuje w słowniku priorytet :td_error dla bufora priorytetowego.
    class DQNLoss < LossModule
      # Sieć uczona i docelowa oraz rodzaj akcji.
      attr_reader :value_network, :target_network, :action_space

      # value_network to Modules::QValueActor. delay_value: tworzy sieć docelową.
      def initialize(value_network, loss_function: :l2, delay_value: true, double_dqn: false, reduction: :mean)
        super(reduction: reduction)
        raise ArgumentError, 'double_dqn: true requires delay_value: true' if double_dqn && !delay_value

        @value_network = value_network
        @action_space = value_network.action_space
        @loss_function = loss_function
        @double_dqn = double_dqn
        @target_network = delay_value ? create_target(value_network) : value_network
      end

      def networks = [value_network]

      def call(dict)
        predicted = Objectives.select_action_value(action_space, dict.get(tensor_keys[:action]), action_values(dict))
        output(loss: value_loss(dict, predicted))
      end

      private

      def action_values(dict)
        value_network.call(dict.clone(recurse: false)).get(:action_value)
      end

      # Strata względem celu. Zapisuje priorytety w słowniku.
      def value_loss(dict, predicted)
        target = value_estimator.value_estimate(dict, next_value: next_value(dict)).squeeze(-1)
        dict.set(tensor_keys[:priority], (predicted - target).detach.square.unsqueeze(-1))
        reduce(Objectives.distance_loss(predicted, target, @loss_function), dict)
      end

      def default_keys
        super.merge(value: :chosen_action_value)
      end

      def next_value(dict)
        T::NoGradGuard.new do
          following = Objectives.next_states(dict)
          target = target_network.call(following.clone(recurse: false))
          next target.get(:chosen_action_value) unless @double_dqn

          action = value_network.call(following).get(:action)
          Objectives.select_action_value(action_space, action, target.get(:action_value)).unsqueeze(-1)
        end
      end
    end
  end
end
