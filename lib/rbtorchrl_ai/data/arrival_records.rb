# frozen_string_literal: true

module RbTorchRLAI
  module Data # :nodoc:
    module_function

    # Zamienia przejścia na zapisy dotarcia do obserwacji, których wymaga RSSMRolloutV3.
    #
    # Zapis zawiera we wpisie :next obserwację, a poza nim akcję, która do niej doprowadziła. Pierwsza obserwacja
    # epizodu, oznaczona w dict przez :is_init, dostaje osobny zapis z zerową akcją i nagrodą. Wynik jest jednym
    # ciągiem: kolejne wiersze dict (np. środowiska) są w nim jeden po drugim, a każdy kończy się wpisem
    # [:next, :done], więc można go dodać do bufora ze SliceSampler. Wpis :sequence_end oznacza tylko koniec wiersza;
    # SliceSampler z end_key: :sequence_end losuje fragmenty, które mogą obejmować kilka krótkich epizodów.
    #
    #   buffer.extend(Data.arrival_records(env.rollout(200, policy: policy)))
    def arrival_records(dict, observation_keys: [:observation], action_key: :action)
      is_init = dict.get(:is_init).reshape(dict.batch_size)
      following = dict.get(:next)
      done = following.get(:done).clone
      done.select(dict.dim - 1, -1).fill_(true)
      flags = { terminated: following.get(:terminated), done: done, reward: following.get(:reward) }
      arrival = record(dict.get(action_key), T.zeros_like(is_init), following.select(*observation_keys), flags)
      start = record(T.zeros_like(dict.get(action_key)), is_init, dict.select(*observation_keys),
                     flags.transform_values { |value| T.zeros_like(value) })
      used = T.stack([is_init, T.ones_like(is_init)], -1).flatten
      mark_ends(start, arrival)
      TensorDict.stack([start, arrival], dict.dim).flatten[used.nonzero.squeeze(-1)]
    end

    def record(action, is_init, observations, flags)
      observations = observations.clone(recurse: false)
      flags.each { |key, value| observations.set(key, value) }
      TensorDict.new({ action: action, is_init: is_init.unsqueeze(-1), next: observations }, is_init.sizes)
    end

    # Zaznacza ostatni zapis każdego wiersza.
    def mark_ends(start, arrival)
      start.set(:sequence_end, T.zeros_like(start.get(:is_init)))
      ends = T.zeros_like(arrival.get(:is_init))
      ends.select(-2, -1).fill_(true)
      arrival.set(:sequence_end, ends)
    end
    private_class_method :record, :mark_ends
  end
end
