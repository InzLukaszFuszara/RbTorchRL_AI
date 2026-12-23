# frozen_string_literal: true

module RbTorchRLAI
  module Modules # :nodoc:
    module_function

    # Symetryczny logarytm: zmniejsza rozpiętość dużych liczb obu znaków, a blisko zera prawie nic nie zmienia.
    def symlog(value) = value.sign * value.abs.log1p

    # Odwrotność symlog.
    def symexp(value) = value.sign * value.abs.expm1

    # Zapis liczby jako rozkładu na ustalonych punktach: wagę dostają dwa punkty sąsiadujące z liczbą.
    #
    # Sieć zwraca wtedy logity [..., num_bins] zamiast jednej liczby, a uczy się jej entropią krzyżową.
    # Liczby mają kształt [..., 1].
    class TwoHot
      # Punkty rozkładu w kolejności rosnącej.
      attr_reader :bins

      # bins: rosnące punkty rozkładu, tensor 1D.
      def initialize(bins)
        raise ArgumentError, "num_bins must be at least 2, got #{bins.size(0)}" if bins.size(0) < 2

        @bins = bins
        @low = bins.select(0, 0).item
        @high = bins.select(0, -1).item
      end

      # Liczba punktów.
      def num_bins = bins.size(0)

      # Rozkład [..., num_bins] dla liczb [..., 1]. Liczby spoza zakresu trafiają do skrajnego punktu.
      def encode(value)
        follow(value)
        position = project(value).clamp(@low, @high)
        lower = (position.ge(bins).to(:int64).sum([-1], true) - 1).clamp(0, num_bins - 2)
        start, finish = [lower, lower + 1].map { |index| Ops.index(bins, index.flatten).reshape(index.sizes) }
        weight = (position - start) / (finish - start)
        target = T.zeros(value.sizes[0...-1] + [num_bins], dtype: value.dtype, device: value.device)
        target.scatter(-1, lower, 1 - weight).scatter(-1, lower + 1, weight)
      end

      # Entropia krzyżowa logitów i zapisu liczb target, o kształcie [..., 1].
      def loss(logits, target)
        unless logits.sizes == target.sizes[0...-1] + [num_bins] && target.size(-1) == 1
          raise ArgumentError, "Expected logits [..., #{num_bins}] and targets [..., 1], " \
                               "got #{logits.sizes.inspect} and #{target.sizes.inspect}"
        end

        -(encode(target) * T.log_softmax(logits, -1)).sum([-1], true)
      end

      # Moduł w TensorDictModule zamienia logity na liczby.
      def call(logits) = decode(logits)

      private

      def project(value) = value

      # Punkty są na urządzeniu danych.
      def follow(tensor)
        @bins = Ops.on(bins, tensor)
      end
    end

    # Punkty Dreamer V3: rozmieszczone gęsto wokół zera i rzadko dla dużych liczb, od -symexp(20) do symexp(20).
    #
    #   reward = TensorDictModule.new(SymExpTwoHot.new, in_keys: [:reward_logits], out_keys: [:reward])
    class SymExpTwoHot < TwoHot
      RANGE = 20.0
      private_constant :RANGE

      # num_bins: liczba punktów.
      def initialize(num_bins = 255)
        half = num_bins / 2
        step = 2 * RANGE / (num_bins - 1)
        lower = Modules.symexp((T.arange(half).to(:float32) * step) - RANGE)
        super(T.cat([lower, *(T.zeros([1]) if num_bins.odd?), -lower.flip([0])], 0))
      end

      # Średnia rozkładu. Punkty przeciwnych znaków są liczone parami, więc równe wagi dają dokładnie zero.
      def decode(logits)
        follow(logits)
        half = num_bins / 2
        weights = T.softmax(logits, -1)
        upper = weights.narrow(-1, num_bins - half, half)
        lower = weights.narrow(-1, 0, half).flip([-1])
        ((upper - lower) * bins.narrow(0, num_bins - half, half)).sum([-1], true)
      end
    end

    # Punkty TD-MPC2: równe odstępy między vmin i vmax w skali symlog.
    class SymlogTwoHot < TwoHot
      # vmin i vmax: granice w skali symlog.
      def initialize(num_bins: 101, vmin: -10.0, vmax: 10.0)
        raise ArgumentError, "vmax must be greater than vmin, got #{vmin} and #{vmax}" unless vmax > vmin

        super(T.linspace(vmin, vmax, num_bins))
      end

      # Średnia rozkładu [..., num_bins] w zwykłej skali, o kształcie [..., 1].
      def decode(logits)
        follow(logits)
        Modules.symexp((T.softmax(logits, -1) * bins).sum([-1], true))
      end

      private

      def project(value) = Modules.symlog(value)
    end
  end
end
