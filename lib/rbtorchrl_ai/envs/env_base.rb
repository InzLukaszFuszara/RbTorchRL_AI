# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Klasa bazowa środowisk.
    #
    # Podklasa ustawia specyfikacje (z kształtem zaczynającym się od batch_size) i definiuje:
    # * reset_env(dict) – słownik z obserwacją początkową,
    # * step_env(dict) – słownik z obserwacją, :reward i :terminated (opcjonalnie :truncated i :done).
    class EnvBase
      attr_reader :batch_size, :observation_spec, :action_spec, :reward_spec, :done_spec, :generator

      def initialize(batch_size: [], seed: nil)
        @batch_size = Array(batch_size).freeze
        @done_spec = Data::Composite.new(DONE_KEYS.to_h { |key| [key, Data::Binary.new(shape: @batch_size + [1])] },
                                         shape: @batch_size)
        @reward_spec = Data::Unbounded.new(shape: @batch_size + [1])
        self.seed = seed || Ops.random_seed
      end

      # Ustawia ziarno generatora liczb losowych środowiska.
      def seed=(value)
        @generator = T::Generator.new(value)
      end

      # Rozpoczyna epizod. Maska :_reset ogranicza reset do wybranych elementów wsadu.
      def reset(dict = nil)
        mask = dict&.get(RESET_KEY, nil)
        fresh = with_done(reset_env(dict))
        return fresh if mask.nil? || mask.all.item

        merge_reset(dict, fresh, mask)
      end

      # Wykonuje akcję i dodaje do słownika wpis :next. Wpisy zapisane w :next przez politykę, np. stan sieci
      # rekurencyjnej, zostają, jeśli środowisko nie zwraca wpisów o tych samych nazwach.
      def step(dict)
        dict.set(:next, keep_preset(dict, with_done(step_env(dict))))
      end

      # Wykonuje krok i zwraca parę: pełny słownik oraz słownik wejściowy następnego kroku (po ewentualnym resecie).
      def step_and_maybe_reset(dict)
        step(dict)
        following = Envs.step_mdp(dict)
        done = following.get(:done)
        return [dict, following] unless done.any.item

        [dict, reset(following.set(RESET_KEY, done))]
      end

      # Wpis z maską dozwolonych akcji albo nil.
      def action_mask_key = nil

      # Dodaje losową akcję, zgodną z maską ze słownika.
      def rand_action(dict = TensorDict.new({}, batch_size))
        mask = dict.get(action_mask_key, nil) if action_mask_key
        dict.set(:action, mask ? action_spec.masked_rand(mask) : action_spec.rand)
      end

      def rand_step(dict = reset)
        step(rand_action(dict))
      end

      # Zbiera do max_steps kroków. Czas jest ostatnim wymiarem wsadu wyniku.
      #
      # policy przyjmuje i zwraca TensorDict; bez niej akcje są losowe. Przy break_when_any_done: false
      # zakończone epizody są resetowane, a zbieranie trwa dalej.
      def rollout(max_steps, policy: nil, tensordict: nil, break_when_any_done: true)
        current = tensordict || reset
        steps = []
        while steps.size < max_steps
          acted = policy ? policy.call(current.clone(recurse: false)) : rand_action(current.clone(recurse: false))
          current = advance(acted, steps, break_when_any_done)
          break if current.nil?
        end
        TensorDict.stack(steps, batch_size.size)
      end

      # Specyfikacje wyjść pogrupowane według wpisu słownika: nil to pierwszy poziom.
      def output_specs
        following = observation_spec.clone.update(done_spec)
        following[:reward] = reward_spec
        root = observation_spec.clone.update(done_spec)
        root[:action] = action_spec
        { nil => root, next: following }
      end

      # Zwalnia zasoby środowiska.
      def close; end

      def inspect
        "#{self.class.name.split('::').last}(batch_size=#{batch_size.inspect})"
      end
      alias to_s inspect

      # Wynik resetu bez łączenia z poprzednim stanem. Definiuje podklasa.
      def reset_env(_dict)
        raise NotImplementedError, "#{self.class} must define reset_env"
      end

      # Wynik kroku bez wpisu :next. Definiuje podklasa.
      def step_env(_dict)
        raise NotImplementedError, "#{self.class} must define step_env"
      end

      private

      attr_writer :observation_spec, :action_spec, :reward_spec, :done_spec

      def advance(acted, steps, break_when_any_done)
        unless break_when_any_done
          full, following = step_and_maybe_reset(acted)
          steps << full
          return following
        end

        steps << step(acted)
        acted.get(%i[next done]).any.item ? nil : Envs.step_mdp(acted)
      end

      # Uzupełnia brakujące wpisy końca epizodu.
      def with_done(dict)
        done = dict.get(:done, nil)
        terminated = dict.get(:terminated) { done || flags }
        truncated = dict.get(:truncated) { flags }
        done = done ? done | truncated : terminated | truncated
        dict.set(:done, done).set(:terminated, terminated).set(:truncated, truncated)
      end

      def keep_preset(dict, following)
        dict.get(:next, nil)&.each_leaf { |key, value| following.set(key, value) unless following.key?(key) }
        following
      end

      def flags
        T.zeros(batch_size + [1], dtype: :bool)
      end

      def merge_reset(dict, fresh, mask)
        result = dict.exclude(RESET_KEY)
        fresh.each_leaf do |key, value|
          old = dict.get(key, nil)
          result.set(key, old ? Ops.where_right(mask_for(mask, value), value, old) : value)
        end
        result
      end

      # Maska ma kształt wsadu z wymiarem 1 na końcu.
      def mask_for(mask, value)
        value.dim == batch_size.size ? mask.squeeze(-1) : mask
      end
    end
  end
end
