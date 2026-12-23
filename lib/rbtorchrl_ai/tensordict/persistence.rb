# frozen_string_literal: true

require 'json'

module RbTorchRLAI
  class TensorDict
    # Zapis do archiwum LibTorch.
    module Persistence
      SCHEMA = '__schema__'
      private_constant :SCHEMA

      # Dodaje metody klasy, w tym load.
      def self.included(base)
        base.extend(ClassMethods)
      end

      # Odczyt archiwum.
      module ClassMethods
        # Wczytuje słownik zapisany przez save. Używaj wyłącznie zaufanych plików.
        def load(path)
          archive = T::Serialize::InputArchive.new.load_from(path)
          schema = JSON.parse(archive.read(SCHEMA, :value))
          schema['keys'].each_with_index.with_object(new({}, schema['batch_size'])) do |(key, index), result|
            result.set(key, archive.read("tensor_#{index}"))
          end
        ensure
          archive&.close
        end
      end

      # Zapisuje wszystkie tensory do pliku.
      def save(path)
        archive = T::Serialize::OutputArchive.new
        entries = each_leaf.to_a
        archive.write(SCHEMA, JSON.generate(batch_size: batch_size, keys: entries.map { |key, _| Array(key) }))
        entries.each_with_index { |(_, tensor), index| archive.write("tensor_#{index}", tensor.detach.cpu.contiguous) }
        archive.save_to(path)
        self
      end
    end
  end
end
