# frozen_string_literal: true

module RbTorchRLAI
  # Środowiska i ich transformacje.
  module Envs
    # Klucze stanu końca epizodu: koniec z dowolnej przyczyny, stan końcowy i przerwanie.
    DONE_KEYS = %i[done terminated truncated].freeze
    # Maska częściowego resetu.
    RESET_KEY = :_reset

    module_function

    # Przesuwa słownik o krok: wpisy z :next trafiają na pierwszy poziom.
    #
    # Nagroda i akcja są domyślnie pomijane, a pozostałe klucze pierwszego poziomu zachowane. action_key i reward_key to
    # klucz albo tablica kluczy.
    def step_mdp(dict, keep_other: true, exclude_reward: true, exclude_done: false, exclude_action: true,
                 action_key: :action, reward_key: :reward)
      actions = Keys.list(action_key)
      rewards = Keys.list(reward_key)
      base = keep_other ? dict.exclude(:next, *rewards, *DONE_KEYS) : dict.select(*actions, strict: false)
      actions.each { |key| base.delete(key) } if exclude_action
      hidden = exclude_done ? DONE_KEYS.dup : []
      hidden.concat(rewards) if exclude_reward
      base.update(dict.get(:next).exclude(*hidden))
    end

    # Tablica flag elementów wsadu, które resetuje słownik wejściowy resetu. Bez maski resetowane są wszystkie.
    def reset_flags(dict, batch_size)
      mask = dict&.get(RESET_KEY, nil)
      mask ? Ops.flat_values(mask) : Array.new(batch_size.inject(1, :*), true)
    end

    # Sprawdza zgodność środowiska z jego specyfikacjami. Zwraca true albo zgłasza ArgumentError.
    # Nazwa pochodzi z TorchRL.
    # rubocop:disable-next Naming/PredicateMethod
    def check_env_specs(env, steps: 3)
      data = env.rollout(steps, break_when_any_done: false)
      time = env.batch_size.size
      env.output_specs.each do |prefix, spec|
        spec.each_leaf { |key, leaf| check_entry(data, Keys.join(prefix, key), leaf, env.batch_size, time) }
      end
      true
    end

    def check_entry(data, key, spec, batch, time)
      raise ArgumentError, "Entry #{key.inspect} declared in the specs is missing" unless data.key?(key)

      value = data.get(key).movedim(time, 0)
      raise ArgumentError, "Entry #{key.inspect} does not match #{spec.inspect}" unless spec.include?(value)

      expected = [value.size(0)] + spec.shape
      return if value.sizes == expected && spec.shape.first(batch.size) == batch

      raise ArgumentError, "Entry #{key.inspect} has shape #{value.sizes.inspect}, expected #{expected.inspect}"
    end
    private_class_method :check_entry
  end
end
