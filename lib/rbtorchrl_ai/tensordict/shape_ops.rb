# frozen_string_literal: true

module RbTorchRLAI
  class TensorDict
    # Zmiany kształtu wsadu. Wymiary cech tensorów pozostają bez zmian.
    module ShapeOps
      # Zmienia kształt wsadu; pozostałe wymiary tensorów zostają.
      def reshape(*shape)
        shape = resolve_shape(shape.flatten)
        batch_apply(shape) { |tensor, features| tensor.reshape(shape + features) }
      end
      alias view reshape

      # Powiela wsad do podanego kształtu bez kopiowania danych.
      def expand(*shape)
        shape = shape.flatten
        batch_apply(shape) { |tensor, features| tensor.expand(shape + features) }
      end

      # Łączy wszystkie wymiary wsadu w jeden.
      def flatten
        reshape(numel)
      end

      # Dodaje do wsadu wymiar 1.
      def unsqueeze(position)
        position = Ops.wrap(position, dim + 1)
        batch_apply(batch_size.dup.insert(position, 1)) { |tensor, _| tensor.unsqueeze(position) }
      end

      # Usuwa z wsadu wymiar 1.
      def squeeze(position)
        position = Ops.wrap(position, dim)
        return self unless batch_size[position] == 1

        shape = batch_size.dup.tap { |sizes| sizes.delete_at(position) }
        batch_apply(shape) { |tensor, _| tensor.squeeze(position) }
      end

      # Zamienia miejscami dwa wymiary wsadu.
      def transpose(first, second)
        first, second = [first, second].map { |position| Ops.wrap(position, dim) }
        shape = batch_size.dup
        shape[first], shape[second] = shape.values_at(second, first)
        batch_apply(shape) { |tensor, _| tensor.transpose(first, second) }
      end

      # Tablica słowników powstałych po usunięciu wymiaru.
      def unbind(position = 0)
        position = Ops.wrap(position, dim)
        shape = batch_size.dup.tap { |sizes| sizes.delete_at(position) }
        Array.new(batch_size[position]) do |index|
          batch_apply(shape) { |tensor, _| tensor.select(position, index) }
        end
      end

      # Tablica słowników o podanym rozmiarze pierwszego wymiaru.
      def split(length)
        (0...size).step(length).map { |start| self[start...(start + length)] }
      end

      # Kroki start...(start + length) wybranego wymiaru wsadu.
      def narrow(position, start, length)
        position = Ops.wrap(position, dim)
        shape = batch_size.dup.tap { |sizes| sizes[position] = length }
        batch_apply(shape) { |tensor, _| tensor.narrow(position, start, length) }
      end

      # Ujednolica układ pamięci wszystkich tensorów.
      def contiguous
        apply(&:contiguous)
      end

      private

      def batch_apply(shape)
        old = dim
        apply(batch_size: shape) { |tensor| yield tensor, tensor.sizes.drop(old) }
      end

      def resolve_shape(shape)
        return shape unless shape.include?(-1)

        known = shape.reject { |size| size == -1 }.inject(1, :*)
        shape.map { |size| size == -1 ? numel / known : size }
      end
    end
  end
end
