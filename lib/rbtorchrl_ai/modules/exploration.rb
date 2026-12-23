# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Wartość malejąca liniowo od initial do final w ciągu steps kroków.
    class LinearSchedule
      attr_reader :initial, :final
      attr_accessor :value

      def initialize(initial, final, steps)
        raise ArgumentError, "The final value #{final} exceeds the initial value #{initial}" if final > initial

        @initial = @value = initial.to_f
        @final = final.to_f
        @change = (initial - final).fdiv(steps)
      end

      def step(count = 1)
        @value = [@value - (@change * count), final].max
      end
    end

    # Wspólna część modułów, które zmieniają akcję tylko przy eksploracji :random.
    # Umieść je za polityką w TensorDictSequential i wywołuj step po każdej partii danych.
    class ExplorationModule
      attr_reader :spec, :action_key, :schedule

      def initialize(spec, action_key)
        @spec = spec
        @action_key = Keys.unravel(action_key)
      end

      def in_keys = [action_key]
      def out_keys = [action_key]

      # Moduły eksploracji, których postęp przekazują kolektory wieloprocesowe.
      def explorations = [self]

      # Eksploracja nie ma wag: kopia modułu współdzieli jej stan.
      def deep_copy = self

      # Przesuwa harmonogram o podaną liczbę kroków środowiska.
      def step(count = 1)
        @schedule.step(count)
      end

      def call(dict)
        Modules.exploration_type == :random ? explore(dict) : dict
      end
      alias forward call

      private

      # Akcja polityki. Losowe akcje i granice są na jej urządzeniu.
      def current_action(dict)
        dict.get(action_key).tap { |action| @spec = spec.to(action.device) }
      end
    end

    # Z prawdopodobieństwem eps zastępuje akcję losową.
    class EGreedyModule < ExplorationModule
      # spec opisuje akcję jednego środowiska albo całego wsadu. action_mask_key: wpis bool z dozwolonymi akcjami.
      def initialize(spec:, eps_init: 1.0, eps_end: 0.1, annealing_num_steps: 1000, action_key: :action,
                     action_mask_key: nil)
        super(spec, action_key)
        @action_mask_key = action_mask_key
        @schedule = LinearSchedule.new(eps_init, eps_end, annealing_num_steps)
      end

      def in_keys = [action_key, *([@action_mask_key] if @action_mask_key)]

      def eps
        @schedule.value
      end

      private

      def explore(dict)
        action = current_action(dict)
        random = if @action_mask_key
                   spec.masked_rand(dict.get(@action_mask_key))
                 else
                   spec.rand(action.sizes[0...(action.dim - spec.shape.size)])
                 end
        replaced = T.rand(decision_shape(dict, action), device: action.device) < eps
        dict.set(action_key, Ops.where_right(replaced, random, action))
      end

      # Dla wpisu grupy, np. [:agents, :action], każdy agent losuje niezależnie.
      def decision_shape(dict, action)
        action_key.is_a?(Array) ? action.sizes.first(dict.dim + 1) : dict.batch_size
      end
    end

    # Dodaje do akcji szum normalny o malejącym odchyleniu i sprowadza wynik do dziedziny.
    class AdditiveGaussianModule < ExplorationModule
      def initialize(spec:, sigma_init: 1.0, sigma_end: 0.1, annealing_num_steps: 1000, action_key: :action)
        super(spec, action_key)
        @schedule = LinearSchedule.new(sigma_init, sigma_end, annealing_num_steps)
      end

      def sigma
        @schedule.value
      end

      private

      def explore(dict)
        action = current_action(dict)
        dict.set(action_key, spec.project(action + (T.randn_like(action) * sigma)))
      end
    end

    # Dodaje do akcji skorelowany w czasie szum Ornsteina-Uhlenbecka.
    #
    # Stan szumu jest częścią słownika. Wpis :is_init (transformacja InitTracker) zeruje go na początku epizodu.
    class OrnsteinUhlenbeckModule < ExplorationModule
      NOISE_KEY = :_ou_noise

      def initialize(spec:, eps_init: 1.0, eps_end: 0.1, annealing_num_steps: 1000, theta: 0.15, sigma: 0.2,
                     dt: 1e-2, action_key: :action, is_init_key: :is_init)
        super(spec, action_key)
        @schedule = LinearSchedule.new(eps_init, eps_end, annealing_num_steps)
        @theta = theta
        @sigma = sigma
        @dt = dt
        @is_init_key = is_init_key
      end

      def eps
        @schedule.value
      end

      def out_keys = [action_key, NOISE_KEY]

      private

      def explore(dict)
        action = current_action(dict)
        noise = previous_noise(dict, action)
        noise = (noise * (1 - (@theta * @dt))) + (T.randn_like(action) * (@sigma * Math.sqrt(@dt)))
        dict.set(NOISE_KEY, noise)
        dict.set(action_key, spec.project(action + (noise * eps)))
      end

      def previous_noise(dict, action)
        noise = dict.get(NOISE_KEY) { T.zeros_like(action) }
        start = dict.get(@is_init_key, nil)
        start ? Ops.where_right(start, T.zeros_like(noise), noise) : noise
      end
    end

    # Losowa polityka zgodna ze specyfikacją akcji.
    class RandomPolicy
      def initialize(action_spec, action_key: :action)
        @action_spec = action_spec
        @action_key = action_key
      end

      def call(dict)
        dict.set(@action_key, @action_spec.rand)
      end
    end
  end
end
