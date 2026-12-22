# frozen_string_literal: true

module RbTorchRLAI
  # Sieci, moduły pracujące na TensorDict, rozkłady i eksploracja.
  module Modules
    # Sposoby wyboru akcji: losowanie, moda, średnia albo deterministyczny odpowiednik próbki.
    EXPLORATION_TYPES = %i[random mode mean deterministic].freeze

    module_function

    # Obowiązujący w bieżącym wątku sposób wyboru akcji, domyślnie :random.
    def exploration_type
      Thread.current.thread_variable_get(:rbtorchrl_exploration) || :random
    end

    # Zmienia sposób wyboru akcji na czas bloku.
    #
    #   Modules.with_exploration_type(:deterministic) { env.rollout(200, policy: actor) }
    def with_exploration_type(type)
      raise ArgumentError, "Unknown exploration type #{type.inspect}" unless EXPLORATION_TYPES.include?(type)

      previous = Thread.current.thread_variable_get(:rbtorchrl_exploration)
      Thread.current.thread_variable_set(:rbtorchrl_exploration, type)
      yield
    ensure
      Thread.current.thread_variable_set(:rbtorchrl_exploration, previous) if EXPLORATION_TYPES.include?(type)
    end
  end
end
