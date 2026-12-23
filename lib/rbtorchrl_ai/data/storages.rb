# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Pamięć bufora powtórek. Klasa bazowa.
    class Storage
      # Nazwy kopii w katalogu zapisanego bufora: archiwum i pliki LazyMemmapStorage.
      ARCHIVE = 'storage.pt'
      FILES = 'storage.memmap'
      private_constant :ARCHIVE, :FILES

      # Największa liczba elementów.
      attr_reader :max_size, :size

      def initialize(max_size)
        raise ArgumentError, "max_size must be positive, got #{max_size}" unless max_size.positive?

        @max_size = max_size
        @size = 0
      end
      alias length size

      # Zapisuje słownik o wsadzie [indeksy.size] pod wskazanymi pozycjami.
      def set(indices, dict)
        return if indices.empty?

        write(indices, dict)
        @size = [size, indices.max + 1].max
        store_size
      end

      # Słownik z elementami spod wskazanych pozycji.
      def get(indices)
        out = indices.grep_v(0...size).first
        raise IndexError, "Index #{out} is out of bounds for storage of size #{size}" if out

        read(indices)
      end

      def empty?
        size.zero?
      end

      def clear
        @size = 0
      end

      # Zapisuje elementy do katalogu.
      def save(directory)
        FileUtils.rm_rf(File.join(directory, FILES))
        get((0...size).to_a).save(File.join(directory, ARCHIVE))
      end

      # Usuwa z katalogu dane wcześniejszego zapisu.
      def self.remove_saved(directory)
        FileUtils.rm_rf([ARCHIVE, FILES].map { |name| File.join(directory, name) })
      end

      # Podaje kolejne części danych zapisanych przez save dowolnego rodzaju pamięci.
      def self.each_saved(directory, rows: 10_000)
        files = File.join(directory, FILES)
        archive = File.join(directory, ARCHIVE)
        unless LazyMemmapStorage.exist?(files)
          yield TensorDict.load(archive) if File.exist?(archive)
          return
        end

        saved = LazyMemmapStorage.open(files)
        (0...saved.size).each_slice(rows) { |indices| yield saved.get(indices) }
      end

      private

      # Miejsce na zapamiętanie nowego rozmiaru poza obiektem.
      def store_size; end
    end

    # Przechowuje osobny TensorDict na element. Kształty elementów przy odczycie muszą być zgodne.
    class ListStorage < Storage
      def initialize(max_size)
        super
        @items = []
      end

      def clear
        super
        @items.clear
      end

      private

      def write(indices, dict)
        indices.each_with_index { |index, position| @items[index] = dict[position].detach.clone }
      end

      def read(indices)
        TensorDict.stack(@items.values_at(*indices))
      end
    end

    # Przechowuje dane w ciągłych tensorach o rozmiarze max_size, tworzonych przy pierwszym zapisie.
    #
    # device: urządzenie danych, np. 'cuda' dla małych buforów; nil oznacza urządzenie pierwszych zapisanych danych.
    class LazyTensorStorage < Storage
      # Urządzenie danych. Bez opcji konstruktora jest znane dopiero po pierwszym zapisie.
      attr_reader :device

      def initialize(max_size, device: nil)
        super(max_size)
        @device = device&.to_s
      end

      private

      def write(indices, dict)
        @data ||= dict.apply(batch_size: [max_size] + dict.batch_size.drop(1)) do |tensor|
          T.zeros([max_size] + tensor.sizes.drop(1), dtype: tensor.dtype, device: device || tensor.device)
        end
        check_keys(dict)
        @data[position(indices)] = dict.detach
      end

      def read(indices)
        @data[Ops.positions(indices)]
      end

      # Ciągły zakres pozycji zapisuje się bez tensora indeksów.
      def position(indices)
        range = indices.first..indices.last
        range.size == indices.size && indices.each_cons(2).all? { |a, b| b == a + 1 } ? range : Ops.positions(indices)
      end

      def check_keys(dict)
        difference = @data.leaf_keys.to_set ^ dict.leaf_keys.to_set
        return if difference.empty?

        raise KeyError, "Written data and the storage differ in keys: #{difference.to_a.inspect}"
      end
    end
  end
end
