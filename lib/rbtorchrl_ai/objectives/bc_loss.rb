# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Klonowanie zachowania: uczy politykę akcji ze zbioru danych.
    #
    # Polityka z rozkładem maksymalizuje prawdopodobieństwo akcji, a deterministyczna minimalizuje
    # odległość loss_function.
    class BCLoss < LossModule
      # Uczona polityka.
      attr_reader :actor_network

      # loss_function: odległość akcji polityki deterministycznej: :l2, :l1 albo :smooth_l1.
      def initialize(actor_network, loss_function: :l2, reduction: :mean)
        super(reduction: reduction)
        @actor_network = actor_network
        @loss_function = loss_function
      end

      def networks = [actor_network]

      def call(dict)
        expert = dict.get(tensor_keys[:action])
        output(loss_bc: reduce(actor_network.respond_to?(:dist) ? likelihood(dict, expert) : distance(dict, expert)))
      end

      private

      def likelihood(dict, expert)
        -actor_network.dist(dict).log_prob(expert)
      end

      def distance(dict, expert)
        action = actor_network.call(dict.clone(recurse: false)).get(tensor_keys[:action])
        Objectives.distance_loss(action, expert, @loss_function)
      end
    end
  end
end
