# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Wspólna część obiektów aktualizujących sieci docelowe funkcji straty.
    class TargetNetUpdater
      # loss: strata z sieciami docelowymi.
      def initialize(loss)
        raise ArgumentError, "#{loss.class} has no target networks" if loss.target_pairs.empty?

        @pairs = loss.target_pairs.flat_map do |source, target|
          tensors(source).zip(tensors(target))
        end
      end

      # Postęp potrzebny do wznowienia uczenia.
      def state_dict = TensorDict.new
      def load_state_dict(_state) = self

      # Kopiuje wagi sieci uczonych do docelowych.
      def init
        T::NoGradGuard.new { @pairs.each { |source, target| target.copy_(source) } }
        self
      end

      private

      def tensors(network)
        network.networks.flat_map { |part| part.parameters + part.buffers }
      end
    end

    # Średnia wykładnicza wag: cel = cel * (1 - tau) + źródło * tau. eps to 1 - tau, jak w TorchRL.
    class SoftUpdate < TargetNetUpdater
      # Waga nowych wag.
      attr_reader :tau

      # Wymaga dokładnie jednej z opcji tau i eps.
      def initialize(loss, tau: nil, eps: nil)
        super(loss)
        raise ArgumentError, 'Pass either tau or eps' unless tau.nil? ^ eps.nil?

        @tau = tau || (1.0 - eps)
        raise ArgumentError, "tau must be in [0, 1], got #{@tau}" unless (0..1).cover?(@tau)
      end

      def step
        T::NoGradGuard.new do
          @pairs.each do |source, target|
            target.is_floating_point ? target.lerp_(source, tau) : target.copy_(source)
          end
        end
        self
      end
    end

    # Kopiuje wagi co interval wywołań step.
    class HardUpdate < TargetNetUpdater
      # Liczba kroków między kopiami.
      attr_reader :interval

      # interval: liczba kroków między kopiami.
      def initialize(loss, interval: 1000)
        super(loss)
        raise ArgumentError, "interval must be positive, got #{interval}" unless interval.positive?

        @interval = interval
        @count = 0
      end

      def state_dict = TensorDict.new({ count: T.tensor(@count) })

      def load_state_dict(state)
        @count = state.get(:count).item
        self
      end

      def step
        @count += 1
        init if (@count % interval).zero?
        self
      end
    end
  end
end
