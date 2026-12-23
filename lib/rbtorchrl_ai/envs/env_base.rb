# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Klasa bazowa środowisk.
    #
    # Podklasa ustawia specyfikacje (z kształtem zaczynającym się od batch_size) i definiuje:
    # * reset_env(dict) – słownik z obserwacją początkową,
    # * step_env(dict) – słownik z obserwacją, :reward i :terminated (opcjonalnie :truncated i :done).
    #
    # Środowisko wielu agentów podaje action_spec, a w razie potrzeby też reward_spec, jako Composite z wpisami grup,
    # np. { agents: { action: Categorical.new(5, shape: [n_agents]) } }. Wpisy :done dotyczą całego środowiska.
    class EnvBase
      include Placement

      # Kształt wsadu, specyfikacje wejść i wyjść oraz generator liczb losowych.
      attr_reader :batch_size, :observation_spec, :action_spec, :reward_spec, :done_spec, :generator

      # seed: ziarno generatora środowiska; bez niego pochodzi z globalnego generatora LibTorch.
      def initialize(batch_size: [], seed: nil)
        resize(batch_size)
        self.seed = seed || Ops.random_seed
      end

      # Kopia środowiska o innym batch_size, np. do sprawdzania wielu planów naraz. Generator jest wspólny.
      # Potrafią to środowiska, których specyfikacje tworzy metoda make_specs.
      def with_batch_size(size)
        raise NotImplementedError, "#{self.class} has a fixed batch size" unless respond_to?(:make_specs, true)

        dup.tap do |copy|
          copy.send(:resize, size)
          copy.send(:make_specs)
        end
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
        following = next_input(dict)
        done = following.get(:done)
        return [dict, following] unless done.any.item

        [dict, reset(following.set(RESET_KEY, done))]
      end

      # Wpis z maską dozwolonych akcji albo nil.
      def action_mask_key = nil

      # Dodaje losową akcję, zgodną z maską ze słownika.
      def rand_action(dict = TensorDict.new({}, batch_size))
        mask = dict.get(action_mask_key, nil) if action_mask_key
        each_action { |key, spec| dict.set(key, mask ? spec.masked_rand(mask) : spec.rand) }
        dict
      end

      # Klucze wszystkich akcji i nagród: [:action] albo klucze wpisów grup agentów.
      def action_keys = action_spec.is_a?(Data::Composite) ? action_spec.keys(nested: true, leaves: true) : [:action]
      # Klucze wszystkich nagród: [:reward] albo klucze wpisów grup agentów.
      def reward_keys = reward_spec.is_a?(Data::Composite) ? reward_spec.keys(nested: true, leaves: true) : [:reward]

      # Opis nagrody o podanym kluczu.
      def reward_spec_of(key)
        reward_spec.is_a?(Data::Composite) ? reward_spec[*Array(key)] : reward_spec
      end

      # Wykonuje krok z losową akcją, domyślnie od nowego epizodu.
      def rand_step(dict = reset)
        step(rand_action(dict))
      end

      # Zbiera do max_steps kroków. Czas jest ostatnim wymiarem wsadu wyniku.
      #
      # policy przyjmuje i zwraca TensorDict; bez niej akcje są losowe. Przy break_when_any_done: false
      # zakończone epizody są resetowane, a zbieranie trwa dalej.
      def rollout(max_steps, policy: nil, tensordict: nil, break_when_any_done: true)
        current = tensordict ? with_done(tensordict.clone(recurse: false)) : reset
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
        reward_keys.each { |key| following[*Array(key)] = reward_spec_of(key) }
        root = observation_spec.clone.update(done_spec)
        each_action { |key, spec| root[*Array(key)] = spec }
        { nil => root, next: following }
      end

      # Czy stan epizodu mieści się w słowniku i state_dict, więc przerwany epizod można dokończyć w innym programie?
      def resumable? = true

      # Stan spoza słownika kroku: generator liczb losowych i statystyki transformacji.
      def state_dict
        TensorDict.new({ generator: generator.get_state })
      end

      def load_state_dict(state)
        generator.set_state(state.get(:generator))
        self
      end

      # Obraz RGB [*batch_size, wysokość, szerokość, 3] typu uint8 dla słownika zwróconego przez reset albo step.
      def render(_dict)
        raise NotImplementedError, "#{self.class} cannot be rendered"
      end

      # [wysokość, szerokość, 3] obrazu z metody render.
      def render_shape
        raise NotImplementedError, "#{self.class} cannot be rendered"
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

      def resize(size)
        @batch_size = Array(size).freeze
        self.done_spec = Data::Composite.new(DONE_KEYS.to_h { |key| [key, Data::Binary.new(shape: batch_size + [1])] },
                                             shape: batch_size)
        self.reward_spec = Data::Unbounded.new(shape: batch_size + [1])
      end

      def each_action(&)
        return yield(:action, action_spec) unless action_spec.is_a?(Data::Composite)

        action_spec.each_leaf(&)
      end

      # Słownik wejściowy następnego kroku.
      def next_input(dict)
        Envs.step_mdp(dict, action_key: action_keys, reward_key: reward_keys)
      end

      def advance(acted, steps, break_when_any_done)
        unless break_when_any_done
          full, following = step_and_maybe_reset(acted)
          steps << full
          return following
        end

        steps << step(acted)
        acted.get(%i[next done]).any.item ? nil : next_input(acted)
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
        T.zeros(batch_size + [1], dtype: :bool, device: device)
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
