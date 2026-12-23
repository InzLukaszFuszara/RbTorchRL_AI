# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Dodaje do każdego kroku fragment chunk_size kolejnych akcji, potrzebny w ACTLoss.
    #
    #   ActionChunkTransform.new(10).call(data) # data: [*wsad, czas]
    #
    # Fragment :action_chunk ma kształt [*wsad, czas, chunk_size, akcja]. Za końcem epizodu albo danych powtarza
    # ostatnią akcję, a :action_is_pad oznacza te miejsca. Epizody rozdziela wpis [:next, :done].
    class ActionChunkTransform
      # Liczba akcji w jednym fragmencie.
      attr_reader :chunk_size

      def initialize(chunk_size, action_key: :action, chunk_key: :action_chunk, pad_key: :action_is_pad)
        raise ArgumentError, "chunk_size must be positive, got #{chunk_size}" unless chunk_size.positive?

        @chunk_size = chunk_size
        @action_key = action_key
        @chunk_key = chunk_key
        @pad_key = pad_key
      end

      def call(dict)
        time = dict.batch_size.last
        wanted = T.arange(time, device: dict.device).unsqueeze(-1) + T.arange(chunk_size, device: dict.device)
        wanted = wanted.expand(dict.batch_size + [chunk_size])
        index = T.minimum(wanted, last_steps(dict).unsqueeze(-1))
        dict.set(@chunk_key, gather(dict.get(@action_key), index))
        dict.set(@pad_key, index.ne(wanted))
      end

      private

      # Dla każdego kroku numer ostatniego kroku jego epizodu.
      def last_steps(dict)
        time = dict.batch_size.last
        steps = T.arange(time, device: dict.device).expand(dict.batch_size)
        done = dict.get(%i[next done], nil)
        return T.full_like(steps, time - 1) unless done

        ends = steps.masked_fill(~done.reshape(dict.batch_size), time - 1)
        ends.flip([-1]).cummin(-1)[0].flip([-1])
      end

      # Akcje [*wsad, czas, *akcja] spod pozycji [*wsad, czas, chunk_size].
      def gather(action, index)
        lead = index.sizes[0...-2]
        shape = action.sizes.drop(lead.size + 1)
        flat = action.reshape([-1, action.size(lead.size), shape.inject(1, :*)])
        position = index.reshape([flat.size(0), -1, 1]).expand([-1, -1, flat.size(-1)])
        flat.gather(1, position).reshape(index.sizes + shape)
      end
    end
  end
end
