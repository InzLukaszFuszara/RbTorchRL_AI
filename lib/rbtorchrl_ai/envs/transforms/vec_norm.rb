# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Normalizuje wpisy bieżącą średnią i odchyleniem, z wygładzaniem wykładniczym decay.
    #
    # Statystyki są liczone po wszystkich wymiarach wsadu. freeze_stats wyłącza ich aktualizację, np. do oceny polityki.
    class VecNorm < Transform
      Stats = Struct.new(:total, :squares, :weight)

      # Waga dotychczasowych statystyk i statystyki poszczególnych wpisów.
      attr_reader :stats, :decay

      # eps: najmniejsze odchylenie, przez które dzielone są wartości.
      def initialize(in_keys: %i[observation reward], out_keys: nil, decay: 0.9999, eps: 1e-2)
        super(in_keys: in_keys, out_keys: out_keys)
        @decay = decay
        @eps = eps
        @stats = {}
        @frozen_stats = false
      end

      def call(dict)
        each_pair { |from, to| dict.set(to, normalize(from, dict.get(from))) if dict.key?(from) && stats[from] }
        dict
      end

      # Zatrzymuje aktualizację statystyk, np. na czas oceny polityki. enabled: false wznawia ją.
      def freeze_stats(enabled: true)
        @frozen_stats = enabled
        self
      end

      # Statystyki do zapisu na dysk.
      def state_dict
        stats.each_with_object(TensorDict.new) do |(key, value), result|
          value.each_pair { |field, tensor| result.set(Keys.join(key, field), tensor) }
        end
      end

      def load_state_dict(state)
        saved = in_keys.select { |key| state.key?(Keys.join(key, :total)) }
        @stats = saved.to_h do |key|
          [key, Stats.new(*%i[total squares weight].map { |field| state.get(Keys.join(key, field)).clone })]
        end
        self
      end

      private

      def transform_entries(dict)
        each_pair do |from, to|
          next unless dict.key?(from)

          value = dict.get(from)
          refresh(from, value) unless @frozen_stats && stats[from]
          dict.set(to, normalize(from, value))
        end
        dict
      end

      def refresh(key, value)
        flat = value.detach.reshape([-1] + value.sizes.drop(parent.batch_size.size))
        added = [flat.sum([0]), flat.square.sum([0]), T.tensor(flat.size(0).to_f, device: flat.device)]
        previous = stats[key]&.map { |tensor| Ops.on(tensor, flat) }
        added = previous.zip(added).map { |old, value| (old * decay) + value } if previous
        stats[key] = Stats.new(*added)
      end

      def normalize(key, value)
        entry = Stats.new(*stats.fetch(key).map { |tensor| Ops.on(tensor, value) })
        mean = entry.total / entry.weight
        deviation = ((entry.squares / entry.weight) - mean.square).clamp_min(0).sqrt.clamp_min(@eps)
        (value - mean) / deviation
      end

      def transform_spec(spec) = unbounded_like(spec)
    end
  end
end
