# frozen_string_literal: true

module RbTorchRLAI
  module Modules # :nodoc:
    module_function

    # Obowiązujący w bieżącym wątku sposób pracy modułów rekurencyjnych.
    #
    # true: ostatni wymiar wsadu to czas i moduł przetwarza całe sekwencje. false: każdy element wsadu jest
    # jednym krokiem. nil (domyślnie): decyduje ustawienie modułu.
    def recurrent_mode
      Thread.current.thread_variable_get(:rbtorchrl_recurrent)
    end

    # Zmienia sposób pracy modułów rekurencyjnych na czas bloku.
    #
    #   Modules.with_recurrent_mode(true) { lstm.call(trajectories) }
    #
    # Funkcje straty i estymatory wartości same włączają tryb sekwencji.
    def with_recurrent_mode(mode)
      previous = recurrent_mode
      Thread.current.thread_variable_set(:rbtorchrl_recurrent, mode)
      yield
    ensure
      Thread.current.thread_variable_set(:rbtorchrl_recurrent, previous)
    end
  end
end
