# frozen_string_literal: true

require 'json'

module RbTorchRLAI
  # Pomocnicze operacje na tensorach wspólne dla całego gema.
  module Ops
    module_function

    # Zamienia wartość Ruby na tensor: Float daje float32, Integer int64, true i false bool.
    # device: urządzenie nowego tensora, a dla gotowego tensora urządzenie docelowe.
    def as_tensor(value, dtype: nil, device: nil)
      return T.tensor(value, dtype: dtype || infer_dtype(value), device: device) unless value.is_a?(T::Tensor)

      value = value.to(dtype) if dtype
      device ? move(value, device) : value
    end

    # Tensor na podanym urządzeniu. Bez zmiany urządzenia zwraca ten sam obiekt.
    def move(tensor, device)
      tensor.device == device ? tensor : tensor.to(device: device)
    end

    # Tensor na urządzeniu tensora other.
    def on(tensor, other) = move(tensor, other.device)

    # Czy urządzenie jest kartą graficzną NVIDIA?
    def cuda?(device) = device.to_s.start_with?('cuda')

    # Ziarno z globalnego generatora LibTorch, dzięki czemu RbTorchAI.manual_seed ustala cały przebieg.
    def random_seed
      T.randint(2**31, [1]).item
    end

    # Globalny generator LibTorch, którego ziarno ustala RbTorchAI.manual_seed.
    def default_generator(device = 'cpu')
      T.global_context.default_generator(device)
    end

    # Stan obiektu Random jako tensor bajtów.
    def random_state(random)
      T.tensor(JSON.generate(random.send(:marshal_dump)).bytes, dtype: :uint8)
    end

    # Obiekt Random o stanie zapisanym przez random_state.
    def random_from_state(state)
      Random.allocate.tap { |random| random.send(:marshal_load, JSON.parse(flat_values(state).pack('C*'))) }
    end

    # Typ tensora dla liczby, wartości logicznej lub (zagnieżdżonej) tablicy.
    def infer_dtype(value)
      flat = value.is_a?(Array) ? value.flatten : [value]
      return :float32 if flat.empty?
      return :bool if flat.all? { |item| [true, false].include?(item) }

      flat.all?(Integer) ? :int64 : :float32
    end

    # Zagnieżdżona tablica Ruby z elementami tensora (liczba dla tensora 0-wymiarowego).
    def to_a(tensor)
      return tensor.item if tensor.dim.zero?

      flat = flat_values(tensor)
      tensor.sizes.drop(1).reverse.inject(flat) { |values, size| slices(values, size, tensor) }
    end

    # Elementy tensora jako płaska tablica Ruby.
    def flat_values(tensor)
      tensor = tensor.detach.cpu
      return tensor.to_bytes(dtype: :uint8).unpack('C*').map(&:positive?) if tensor.dtype == :bool
      return tensor.to_bytes(dtype: :float64).unpack('d*') if tensor.is_floating_point

      tensor.to_bytes(dtype: :int64).unpack('q*')
    end

    # Dodaje wymiary z prawej strony i rozszerza tensor do kształtu shape.
    def expand_right(tensor, shape)
      tensor = tensor.unsqueeze(-1) while tensor.dim < shape.size
      tensor.expand(shape)
    end

    # Element wybrany według warunku, z warunkiem rozszerzonym z prawej strony.
    def where_right(condition, on_true, on_false)
      T.where(expand_right(condition, on_false.sizes), on_true, on_false)
    end

    # Tensor int64 z tablicy liczb całkowitych, dla długich tablic kilka razy szybszy niż T.tensor.
    def positions(indices)
      T.from_bytes(indices.pack('q*'), [indices.size], :int64)
    end

    # Pobiera elementy pierwszego wymiaru: Integer usuwa wymiar, pozostałe indeksy go zachowują.
    def index(tensor, idx)
      case idx
      when Integer then tensor.select(0, wrap(idx, tensor.size(0)))
      when Range then tensor.narrow(0, *range_bounds(idx, tensor.size(0)))
      when Array then T.index(tensor, [index_tensor(idx)])
      when T::Tensor then T.index(tensor, [idx])
      else raise TypeError, "Unsupported index: #{idx.class}"
      end
    end

    # Zapisuje wartość pod indeksem pierwszego wymiaru.
    def index_set(tensor, idx, value)
      value = move(value.to(tensor.dtype), tensor.device)
      return index(tensor, idx).copy_(value) if idx.is_a?(Integer) || idx.is_a?(Range)

      idx = index_tensor(idx) if idx.is_a?(Array)
      tensor.index_put_([idx], value)
    end

    # Tensor pozycji albo maska bool z tablicy Ruby.
    def index_tensor(values)
      return positions(values) if values.all?(Integer)

      as_tensor(values, dtype: infer_dtype(values) == :bool ? :bool : :int64)
    end

    # Kształt po zastosowaniu indeksu do pierwszego wymiaru.
    def indexed_shape(shape, idx)
      raise IndexError, 'Cannot index a scalar batch' if shape.empty?

      return idx.sizes + shape.drop(1) if idx.is_a?(T::Tensor) && idx.dtype != :bool

      index(T.empty([shape.first, 0]), idx).sizes[0...-1] + shape.drop(1)
    end

    # Początek i długość zakresu dla wymiaru o rozmiarze size.
    def range_bounds(range, size)
      first = from_end(range.begin || 0, size)
      last = from_end(range.end || -1, size)
      last -= 1 if range.end && range.exclude_end?
      raise IndexError, "Range #{range} is out of bounds for size #{size}" unless (0..size).cover?(first)

      [first, [[last, size - 1].min - first + 1, 0].max]
    end

    # Ujemne wymiary liczone od końca.
    def wrap(position, size)
      wrapped = position.negative? ? position + size : position
      raise IndexError, "Index #{position} is out of bounds for size #{size}" unless (0...size).cover?(wrapped)

      wrapped
    end

    # Suma ostatnich count wymiarów.
    def sum_rightmost(tensor, count)
      count.zero? ? tensor : tensor.flatten(-count, -1).sum([-1])
    end

    def slices(values, size, tensor)
      return Array.new(tensor.size(0)) { [] } if size.zero?

      values.each_slice(size).to_a
    end
    private_class_method :slices

    def from_end(position, size)
      position.negative? ? position + size : position
    end
    private_class_method :from_end
  end
end
