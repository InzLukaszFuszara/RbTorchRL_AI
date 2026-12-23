# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata metod QMIX i VDN: uczy sieci agentów wspólną nagrodą przez wartość zespołu.
    #
    # local_value_network to QValueActor zapisujący wpisy grupy, a mixer_network to moduł z VDNMixer albo QMixer, który
    # zapisuje :chosen_action_value.
    class QMixerLoss < LossModule
      # Sieć wartości agentów i mikser.
      attr_reader :local_value_network, :mixer_network

      # delay_value: tworzy sieci docelowe.
      def initialize(local_value_network, mixer_network, loss_function: :l2, delay_value: true, reduction: :mean)
        super(reduction: reduction)
        @local_value_network = local_value_network
        @mixer_network = mixer_network
        @loss_function = loss_function
        @targets = delay_value ? networks.map { |network| create_target(network) } : networks
        %i[action_value action local_value].zip(local_value_network.out_keys) { |name, key| tensor_keys[name] = key }
        tensor_keys[:value] = mixer_network.out_keys.first
      end

      def networks = [local_value_network, mixer_network]

      def call(dict)
        predicted = team_value(dict)
        target = value_estimator.value_estimate(dict, next_value: next_value(dict)).squeeze(-1)
        dict.set(tensor_keys[:priority], (predicted - target).detach.square.unsqueeze(-1))
        output(loss: reduce(Objectives.distance_loss(predicted, target, @loss_function), dict))
      end

      private

      def default_keys
        super.merge(action_value: %i[agents action_value], action: %i[agents action],
                    local_value: %i[agents chosen_action_value], value: :chosen_action_value)
      end

      # Wartość zespołu dla akcji ze słownika.
      def team_value(dict)
        values = local_value_network.call(dict.clone(recurse: false)).get(tensor_keys[:action_value])
        action = dict.get(tensor_keys[:action])
        chosen = Objectives.select_action_value(local_value_network.action_space, action, values)
        mixed = mixer_network.call(dict.clone(recurse: false).set(tensor_keys[:local_value], chosen.unsqueeze(-1)))
        mixed.get(tensor_keys[:value]).squeeze(-1)
      end

      def next_value(dict)
        T::NoGradGuard.new do
          @targets.inject(Objectives.next_states(dict)) do |result, network|
            network.call(result)
          end.get(tensor_keys[:value])
        end
      end
    end
  end
end
