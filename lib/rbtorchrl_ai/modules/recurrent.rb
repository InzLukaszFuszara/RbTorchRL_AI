# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Wspólna część LSTMModule i GRUModule.
    #
    # Wpis is_init (transformacja InitTracker) rozdziela epizody. W trybie sekwencji, zob.
    # Modules.with_recurrent_mode, stan początkowy każdego odcinka pochodzi z jego pierwszego kroku, a stan
    # końcowy trafia do ostatniego kroku; pozostałe kroki mają w kluczach stanu zera.
    class RecurrentModule < TensorDictModule
      # Klucz początku epizodu.
      INIT_KEY = :is_init

      # Argumenty jak w warstwie Nn::LSTM lub Nn::GRU. network: gotowa warstwa z batch_first: true.
      #
      # in_key i out_key nazywają wejście i wyjście, a wpisy stanu mają nazwy domyślne. in_keys i out_keys
      # podają wszystkie nazwy: wejście lub wyjście i kolejne stany.
      def initialize(input_size: nil, hidden_size: nil, in_key: nil, out_key: nil, in_keys: nil, out_keys: nil,
                     network: nil, default_recurrent_mode: false, **options)
        unless network
          raise ArgumentError, 'Pass input_size and hidden_size or a network' unless input_size && hidden_size

          network = layer_class.new(input_size, hidden_size, batch_first: true, **options)
        end
        raise ArgumentError, 'The network must have batch_first: true' unless network.options.batch_first

        super(network, in_keys: state_names(in_key, in_keys, state_keys) << INIT_KEY,
                       out_keys: state_names(out_key, out_keys, state_keys.map { |key| [:next, key] }))
        @default_recurrent_mode = default_recurrent_mode
      end

      # Czy moduł przetwarza teraz całe sekwencje?
      def recurrent_mode?
        mode = Modules.recurrent_mode
        mode.nil? ? @default_recurrent_mode : mode
      end

      def call(dict)
        write(dict, recurrent_mode? ? sequences(dict) : single_step(dict))
      end
      alias forward call

      # Transformacja, która dodaje do środowiska zerowy stan początkowy.
      def make_tensordict_primer
        inputs = in_keys[1...-1]
        unless out_keys.drop(1) == inputs.map { |key| Keys.next_key(key) }
          raise ArgumentError, "State keys must match: #{inputs.inspect} and #{out_keys.drop(1).inspect}"
        end

        specs = inputs.zip(state_shapes).to_h { |key, shape| [key, Data::Unbounded.new(shape: shape)] }
        Envs::TensorDictPrimer.new(specs)
      end

      private

      def state_names(key, keys, states)
        raise ArgumentError, 'Pass either a single key or the list of keys' unless key.nil? ^ keys.nil?
        return [key, *states] if key

        list = Keys.list(keys)
        list = list[0...-1] if list.last == INIT_KEY
        return list if list.size == states.size + 1

        raise ArgumentError, "Expected #{states.size + 1} keys, got #{list.inspect}"
      end

      # Liczba warstw pomnożona przez liczbę kierunków.
      def layers
        network.options.num_layers * (network.options.bidirectional ? 2 : 1)
      end

      def single_step(dict)
        shape = dict.batch_size
        value = dict.get(in_keys.first)
        states = initial_states(dict, value)
        fresh = init_flags(dict)
        states = states.map { |state| Ops.where_right(fresh, T.zeros_like(state), state) }
        output, states = run(value.reshape([-1, 1, value.size(-1)]), states.map { |state| rows(state, shape) })
        [output, *states].map { |tensor| tensor.reshape(shape + tensor.sizes.drop(tensor.equal?(output) ? 2 : 1)) }
      end

      def sequences(dict)
        raise ArgumentError, 'Recurrent mode expects a time dimension in batch_size' if dict.batch_size.empty?

        shape = [dict.numel / dict.batch_size.last, dict.batch_size.last]
        padding = TrajectoryPadding.new(init_flags(dict).reshape(shape))
        value = dict.get(in_keys.first)
        value, *states = [value, *initial_states(dict, value)].map do |tensor|
          padding.pad(tensor.reshape(shape + tensor.sizes.drop(dict.dim)))
        end
        run_sequences(value, states, padding).map { |tensor| tensor.reshape(dict.batch_size + tensor.sizes.drop(2)) }
      end

      def run_sequences(value, states, padding)
        output, states = run(value, states.map { |state| state.select(1, 0) }, padding)
        [padding.unpad(output), *states.map { |state| padding.place_at_ends(state) }]
      end

      def rows(state, batch)
        state.reshape([batch.inject(1, :*)] + state.sizes.last(2))
      end

      def init_flags(dict)
        flags = dict.get(INIT_KEY) do
          raise KeyError, "#{self.class} needs the entry #{INIT_KEY.inspect}; add the InitTracker transform"
        end
        flags.reshape(dict.batch_size)
      end

      # Stany ze słownika albo zera, gdy słownik ich nie zawiera.
      def initial_states(dict, value)
        found = in_keys[1...-1].map { |key| dict.get(key, nil) }
        return found if found.all?
        raise KeyError, "Only some of the state entries #{in_keys[1...-1].inspect} are present" if found.any?

        state_shapes.map { |shape| T.zeros(dict.batch_size + shape, dtype: value.dtype, device: value.device) }
      end

      # Wykonuje warstwę. Stany mają kształt [wiersze, warstwy, cechy].
      def run(input, states, padding = nil)
        states = join_states(states.map { |state| state.transpose(0, 1).contiguous })
        output, states = if padding.nil? || padding.trivial?
                           network.forward(input, states)
                         else
                           run_packed(input, states, padding)
                         end
        [output, split_states(states).map { |state| state.transpose(0, 1) }]
      end

      def run_packed(input, states, padding)
        rnn = T::Nn::Utils::Rnn
        packed = rnn.pack_padded_sequence(input, T.tensor(padding.lengths, dtype: :int64), batch_first: true,
                                                                                           enforce_sorted: false)
        output, states = network.forward_with_packed_input(packed, states)
        [rnn.pad_packed_sequence(output, batch_first: true).first, states]
      end
    end

    # LSTM pracujący na TensorDict: krok po kroku w środowisku i na całych sekwencjach w funkcji straty.
    #
    #   lstm = LSTMModule.new(input_size: 4, hidden_size: 64, in_key: :observation, out_key: :features)
    #   env = TransformedEnv.new(env, InitTracker.new, lstm.make_tensordict_primer)
    class LSTMModule < RecurrentModule
      private

      def layer_class = T::Nn::LSTMImpl
      def state_keys = %i[recurrent_state_h recurrent_state_c]
      def join_states(states) = states
      def split_states(states) = states

      def state_shapes
        hidden = network.options.hidden_size
        projected = network.options.proj_size
        [[layers, projected.positive? ? projected : hidden], [layers, hidden]]
      end
    end

    # GRU pracujący na TensorDict; działa jak LSTMModule, ale ma jeden stan.
    class GRUModule < RecurrentModule
      private

      def layer_class = T::Nn::GRUImpl
      def state_keys = %i[recurrent_state]
      def join_states(states) = states.first
      def split_states(states) = [states]
      def state_shapes = [[layers, network.options.hidden_size]]
    end
  end
end
