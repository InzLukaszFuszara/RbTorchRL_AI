# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Wspólna część modeli tworzących akcje z szumu: losowanie i granice akcji.
    module NoiseToAction
      attr_reader :action_dim

      # Sprowadza akcje do granic modelu.
      def clamp(action)
        action.clamp(@low, @high)
      end

      private

      def setup_actions(action_dim, low, high)
        raise ArgumentError, "low #{low} must be less than high #{high}" unless low < high

        @action_dim = action_dim
        @low = low
        @high = high
      end

      def draw_noise(observation)
        T.randn(observation.sizes[0...-1] + [action_dim], device: observation.device)
      end
    end
    private_constant :NoiseToAction

    # Zamienia szum w akcję, całkując uczone pole prędkości metodą Eulera (flow matching).
    #
    # velocity_network przyjmuje połączone: obserwację, akcję i czas z przedziału od 0 do 1.
    class FlowMatchingModel < T::Nn::Module
      extend Rebuildable
      include NoiseToAction

      # Liczba kroków całkowania.
      attr_reader :num_steps

      # num_steps: liczba kroków całkowania. low i high: granice akcji.
      def initialize(velocity_network, action_dim:, num_steps: 10, low: -1.0, high: 1.0)
        super('FlowMatchingModel')
        raise ArgumentError, "num_steps must be positive, got #{num_steps}" unless num_steps.positive?

        @velocity_network = register_module('velocity_network', velocity_network)
        @num_steps = num_steps
        setup_actions(action_dim, low, high)
      end

      # Prędkość dla akcji w chwili time o kształcie [*wsad, 1].
      def velocity(observation, action, time)
        @velocity_network.forward(T.cat([observation, action, time], -1))
      end

      def forward(observation, noise = draw_noise(observation))
        action = noise
        num_steps.times do |step|
          time = T.full(action.sizes[0...-1] + [1], step.fdiv(num_steps), device: action.device)
          action += velocity(observation, action, time) / num_steps
        end
        clamp(action)
      end
      alias call forward
    end

    # Zamienia szum w akcję jednym przejściem przez sieć, która przyjmuje połączone: obserwację i szum.
    class OneStepModel < T::Nn::Module
      extend Rebuildable
      include NoiseToAction

      def initialize(network, action_dim:, low: -1.0, high: 1.0)
        super('OneStepModel')
        @network = register_module('network', network)
        setup_actions(action_dim, low, high)
      end

      def forward(observation, noise = draw_noise(observation), clamped: true)
        action = @network.forward(T.cat([observation, noise], -1))
        clamped ? clamp(action) : action
      end
      alias call forward
    end

    # Polityka z FlowMatchingModel, w FQLLoss naśladuje akcje ze zbioru danych.
    class FlowMatchingPolicy < Actor
      def initialize(velocity_network, action_dim:, num_steps: 10, low: -1.0, high: 1.0, **options)
        super(FlowMatchingModel.new(velocity_network, action_dim: action_dim, num_steps: num_steps, low: low,
                                                      high: high),
              **options)
      end
    end

    # Polityka z OneStepModel, w FQLLoss wybiera akcje w środowisku.
    class OneStepPolicy < Actor
      def initialize(network, action_dim:, low: -1.0, high: 1.0, **options)
        super(OneStepModel.new(network, action_dim: action_dim, low: low, high: high), **options)
      end
    end
  end
end
