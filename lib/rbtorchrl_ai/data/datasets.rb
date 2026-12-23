# frozen_string_literal: true

require 'open3'

module RbTorchRLAI
  module Data
    # Gotowe zbiory danych do uczenia offline.
    #
    #   storage = Datasets.minari('mujoco/hopper/medium-v0', directory: 'dane/hopper', download: true)
    #   buffer = ReplayBuffer.new(storage: storage, batch_size: 256)
    #
    # Za pierwszym razem osobny proces Pythona zamienia zbiór na pliki LazyMemmapStorage. Kolejne wywołania otwierają
    # gotowy katalog i nie potrzebują Pythona. Każdy krok ma wpisy :observation, :action, :episode i :next, a obserwacje
    # złożone są zagnieżdżone. Liczby float64 stają się float32.
    module Datasets
      # Błąd zamiany zbioru.
      class Error < StandardError; end

      SCRIPT = File.join(__dir__, 'datasets_bridge.py')
      PYTHON = -> { ENV.fetch('RBTORCHRL_PYTHON', 'python3') }
      private_constant :SCRIPT, :PYTHON

      module_function

      # Zbiór Minari. Wymaga w Pythonie pakietu minari z obsługą HDF5. download: pobiera zbiór, jeśli go brakuje.
      def minari(name, directory:, download: false, python: PYTHON.call)
        convert('minari', name, directory, python, *('download' if download))
      end

      # Plik HDF5 w formacie D4RL. Wymaga w Pythonie pakietu h5py.
      #
      # Bez wpisu next_observations plik nie zawiera stanu po ucięciu epizodu. Takie przejścia są pomijane.
      def d4rl(path, directory:, python: PYTHON.call)
        raise ArgumentError, "File #{path} does not exist" unless File.exist?(path)

        convert('d4rl', path, directory, python)
      end

      # Zamiana odbywa się w katalogu obok, więc przerwana nie zostawia niepełnego zbioru.
      def convert(kind, source, directory, python, *options)
        return LazyMemmapStorage.open(directory) if LazyMemmapStorage.exist?(directory)

        FileUtils.mkdir_p(File.dirname(directory))
        Dir.mktmpdir('zbior', File.dirname(directory)) do |partial|
          output, status = Open3.capture2e(python, SCRIPT, kind, source, partial, *options)
          raise Error, "Cannot convert #{source}: #{output.lines.last(5).join.strip}" unless status.success?

          FileUtils.mkdir_p(directory)
          FileUtils.mv(Dir.children(partial).map { |name| File.join(partial, name) }.sort, directory)
        end
        LazyMemmapStorage.open(directory)
      rescue Errno::ENOENT => e
        raise Error, "Cannot run #{python}: #{e.message}"
      end
      private_class_method :convert
    end
  end
end
