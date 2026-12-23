# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Normalizacja celów krytyka statystykami zbieranymi w czasie uczenia, dla MAPPOLoss.
    #
    # shape: kształt końcowych wymiarów o osobnych statystykach.
    class ValueNorm
      # epsilon chroni przed dzieleniem przez zero.
      def initialize(shape: [1], epsilon: 1e-5)
        @shape = Array(shape)
        @epsilon = epsilon
        @state = {}
      end

      # Zamienia cele na znormalizowaną skalę.
      def normalize(target)
        follow(target)
        (target - mean) / scale
      end

      # Zamienia wynik krytyka na zwykłą skalę.
      def denormalize(value)
        follow(value)
        (value * scale) + mean
      end

      # Uwzględnia nowe cele o kształcie [*wsad, *shape].
      def update(target)
        unless target.sizes.last(@shape.size) == @shape
          raise ArgumentError, "Expected targets ending with #{@shape.inspect}, got #{target.sizes.inspect}"
        end

        follow(target)
        T::NoGradGuard.new { accumulate(target.detach.reshape([-1, *@shape])) }
        self
      end

      # Bieżące odchylenie standardowe.
      def scale = variance.clamp_min(@epsilon).sqrt

      def state_dict
        TensorDict.new(@state.transform_values(&:clone))
      end

      def load_state_dict(state)
        @state = @state.to_h { |key, _| [key, state.get(key).clone] }
        self
      end

      private

      # Statystyki są na urządzeniu danych.
      def follow(tensor)
        @state = @state.transform_values { |value| Ops.on(value, tensor) }
      end
    end

    # Średnia krocząca z poprawką na początkowe zera (van Hasselt i in., PopArt). beta: waga poprzednich statystyk.
    class PopArtValueNorm < ValueNorm
      def initialize(beta: 0.99999, **options)
        super(**options)
        @beta = beta
        @state = { mean: T.zeros(@shape), mean_square: T.zeros(@shape), weight: T.zeros([]) }
      end

      def mean = @state[:mean] / weight

      private

      def weight = @state[:weight].clamp_min(@epsilon)
      def variance = (@state[:mean_square] / weight) - mean.square

      def accumulate(rows)
        fresh = { mean: rows.mean([0]), mean_square: rows.square.mean([0]), weight: T.ones([], device: rows.device) }
        @state = @state.to_h { |key, value| [key, (value * @beta) + (fresh[key] * (1 - @beta))] }
      end
    end

    # Średnia i wariancja wszystkich dotychczasowych celów.
    class RunningValueNorm < ValueNorm
      def initialize(**options)
        super
        @state = { mean: T.zeros(@shape), squares: T.zeros(@shape), count: T.zeros([]) }
      end

      def mean = @state[:mean]

      private

      def variance = @state[:squares] / @state[:count].clamp_min(1)

      def accumulate(rows)
        count = rows.size(0)
        total = @state[:count] + count
        change = rows.mean([0]) - mean
        squares = @state[:squares] + (rows.var([0], false) * count) + (change.square * @state[:count] * count / total)
        @state = { mean: mean + (change * count / total), squares: squares, count: total }
      end
    end

    # Skala jako odległość między dwoma kwantylami celów, uśredniana w czasie (Dreamer V3).
    #
    # rate: waga nowych celów. min_scale: małe wartości nie są powiększane. center: odejmuje też dolny kwantyl.
    class PercentileValueNorm < ValueNorm
      # quantiles: dolny i górny kwantyl celów.
      def initialize(quantiles: [0.05, 0.95], rate: 0.01, min_scale: 1.0, center: false, **options)
        super(**options)
        low, high = quantiles
        unless low >= 0 && low < high && high <= 1
          raise ArgumentError, "quantiles must satisfy 0 <= low < high <= 1, got #{quantiles.inspect}"
        end

        @quantiles = T.tensor([low.to_f, high.to_f])
        @rate = rate
        @min_scale = min_scale
        @center = center
        @state = { low: T.zeros(@shape), high: T.zeros(@shape) }
      end

      # Dolny kwantyl.
      def low = @state[:low]
      # Górny kwantyl.
      def high = @state[:high]
      def mean = @center ? low : T.zeros_like(low)
      def scale = (high - low).clamp_min(@min_scale)

      private

      def accumulate(rows)
        fresh = T.quantile(rows, Ops.on(@quantiles, rows).to(rows.dtype), 0).unbind(0)
        @state = { low: low.lerp(fresh.first, @rate), high: high.lerp(fresh.last, @rate) }
      end
    end
  end
end
