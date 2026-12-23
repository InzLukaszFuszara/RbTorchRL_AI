# frozen_string_literal: true

require 'json'
require 'tmpdir'

module RbTorchRLAI
  module Data
    # Przechowuje dane w plikach mapowanych do pamięci, więc bufor może być większy niż RAM.
    #
    #   storage = LazyMemmapStorage.new(1_000_000, directory: 'bufor')
    #   storage = LazyMemmapStorage.open('bufor') # w innym programie
    #
    # Każdy wpis ma osobny plik w surowym formacie, a meta.json zawiera klucze, typy i kształty. System zapisuje zmiany
    # na dysk w tle, a flush od razu. Katalog zajmuje tyle miejsca, ile zapisano danych, jeśli system plików
    # obsługuje pliki rzadkie.
    class LazyMemmapStorage < LazyTensorStorage
      META = 'meta.json'
      SIZE = 'size.bin'
      private_constant :META, :SIZE

      # Katalog z plikami danych.
      attr_reader :directory

      class << self
        # Otwiera istniejący magazyn. Zapisy do niego zmieniają pliki.
        def open(directory)
          meta = JSON.parse(File.read(File.join(directory, META)), symbolize_names: true)
          allocate.tap { |storage| storage.send(:reopen, directory, meta) }
        end

        # Czy w katalogu są już zapisane dane?
        def exist?(directory)
          File.exist?(File.join(directory, META))
        end

        # Proces potomny ma kopię obiektu, ale nie może usunąć plików rodzica.
        def remover(created, owner)
          proc { FileUtils.rm_rf(created) if Process.pid == owner }
        end
        private :remover
      end

      # Bez directory: dane trafiają do katalogu tymczasowego, który znika razem z programem.
      def initialize(max_size, directory: nil)
        super(max_size)
        if directory && self.class.exist?(directory)
          raise ArgumentError, "#{directory} already contains a storage; use LazyMemmapStorage.open"
        end

        @directory = directory ? File.expand_path(directory) : temporary_directory
        FileUtils.mkdir_p(@directory)
      end

      def clear
        super
        store_size
      end

      # Zapisuje zmiany na dysk.
      def flush
        files = [SIZE, *@entries&.map { |entry| entry[:file] }].map { |name| path(name) }
        files.each { |file| File.open(file, 'r+b', &:fsync) if File.exist?(file) }
        self
      end

      # Kopiuje zajętą część plików.
      def save(target)
        files = File.join(target, FILES)
        FileUtils.rm_rf([File.join(target, ARCHIVE), files])
        FileUtils.mkdir_p(files)
        @entries.each { |entry| copy_entry(entry, files) }
        FileUtils.cp([path(SIZE), path(META)], files)
      end

      private

      def write(indices, dict)
        @data ||= create(dict)
        super
      end

      def store_size
        @size_file&.fill_(size)
      end

      def create(dict)
        @entries = dict.each_leaf.with_index.map do |(key, tensor), index|
          { key: Array(key), dtype: tensor.dtype, shape: tensor.sizes.drop(1), file: "#{index}.bin" }
        end
        @batch = dict.batch_size.drop(1)
        File.write(path(META), JSON.generate(max_size: max_size, batch_size: @batch, entries: @entries))
        map_files
      end

      def reopen(directory, meta)
        @directory = File.expand_path(directory)
        @max_size, @batch, @entries = meta.values_at(:max_size, :batch_size, :entries)
        @data = map_files
        @size = @size_file.item
      end

      def map_files
        @size_file = map(SIZE, [1], :int64)
        @entries.each_with_object(TensorDict.new({}, [max_size, *@batch])) do |entry, data|
          data.set(entry[:key].map(&:to_sym), map(entry[:file], [max_size, *entry[:shape]], entry[:dtype].to_sym))
        end
      end

      def map(name, shape, dtype)
        count = shape.inject(:*)
        return T.zeros(shape, dtype: dtype) if count.zero?

        bytes = count * T.empty([1], dtype: dtype).nbytes
        File.open(path(name), 'a+b') { |file| file.truncate(bytes) if file.size != bytes }
        T.from_file(path(name), true, count, dtype: dtype).reshape(shape)
      end

      def copy_entry(entry, target)
        source = path(entry[:file])
        return unless File.exist?(source)

        copy = File.join(target, entry[:file])
        IO.copy_stream(source, copy, File.size(source) / max_size * size)
        File.truncate(copy, File.size(source))
      end

      def path(name) = File.join(directory, name)

      def temporary_directory
        Dir.mktmpdir('rbtorchrl').tap do |created|
          ObjectSpace.define_finalizer(self, self.class.send(:remover, created, Process.pid))
        end
      end
    end
  end
end
