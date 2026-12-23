# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Odtwarza stan sieci rekurencyjnej z początkowych kroków sekwencji (Kapturowski i in., R2D2).
    #
    # Stan zapisany w buforze pochodzi ze starszych wag. Transformacja przetwarza pierwsze burn_in kroków
    # bieżącymi wagami bez gradientu, zapisuje otrzymany stan w następnym kroku i zwraca pozostałe kroki.
    #
    #   sequences = ->(batch) { batch.reshape(-1, 20) }
    #   burn_in = BurnInTransform.new(lstm, burn_in: 5)
    #   buffer = ReplayBuffer.new(storage: storage, sampler: SliceSampler.new(slice_len: 20), batch_size: 640,
    #                             transform: ->(batch) { burn_in.call(sequences.call(batch)) })
    class BurnInTransform
      # Moduły rekurencyjne i liczba kroków rozgrzewki.
      attr_reader :modules, :burn_in, :out_keys

      # modules: moduł albo tablica modułów. out_keys: wpisy stanu, domyślnie wyniki modułów z :next.
      def initialize(modules, burn_in:, out_keys: nil)
        raise ArgumentError, "burn_in must not be negative, got #{burn_in}" if burn_in.negative?

        @modules = Array(modules)
        @burn_in = burn_in
        states = @modules.flat_map(&:out_keys).select { |key| key.is_a?(Array) && key.first == :next }
        @out_keys = out_keys ? Keys.list(out_keys) : states.map { |key| Keys.unravel(key.drop(1)) }.uniq
      end

      # Ostatni wymiar wsadu dict to czas.
      def call(dict)
        return dict if burn_in.zero?

        time = dict.dim - 1
        steps = dict.batch_size.last
        raise ArgumentError, "burn_in #{burn_in} must be smaller than the #{steps} steps" if burn_in >= steps

        warm = process(dict.narrow(time, 0, burn_in))
        rest = dict.narrow(time, burn_in, steps - burn_in)
        out_keys.each { |key| rest.set(key, start_with(rest, key, warm.get([:next, *key]), time)) }
        rest
      end

      private

      def process(dict)
        T::NoGradGuard.new do
          Modules.with_recurrent_mode(true) { modules.inject(dict) { |result, item| item.call(result) } }
        end
      end

      # Wpis key, którego pierwszy krok jest ostatnim stanem rozgrzewki. Nowy epizod zachowuje własny stan.
      def start_with(rest, key, states, time)
        stored = rest.get(key) do
          T.zeros(rest.batch_size + states.sizes.drop(time + 1), dtype: states.dtype, device: states.device)
        end
        first = states.narrow(time, states.size(time) - 1, 1)
        fresh = rest.get(:is_init, nil)&.narrow(time, 0, 1)&.reshape(rest.batch_size[0...-1] + [1])
        first = Ops.where_right(fresh, stored.narrow(time, 0, 1), first) if fresh
        T.cat([first, stored.narrow(time, 1, stored.size(time) - 1)], time)
      end
    end
  end
end
