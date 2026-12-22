# frozen_string_literal: true

module RbTorchRLAI
  class TensorDict
    # Łączenie słowników o tych samych kluczach.
    module Combining
      # Dodaje nowy wymiar wsadu na pozycji dim.
      def stack(dicts, dim = 0)
        shape = common_batch(dicts).dup.insert(dim, dicts.size)
        combine(dicts, shape) { |tensors| T.stack(tensors, dim) }
      end

      # Łączy wzdłuż istniejącego wymiaru wsadu.
      def cat(dicts, dim = 0)
        shape = dicts.first.batch_size.dup
        shape[dim] = dicts.sum { |dict| dict.batch_size[dim] }
        combine(dicts, shape) { |tensors| T.cat(tensors, dim) }
      end

      private

      def combine(dicts, shape)
        keys = dicts.first.leaf_keys
        unless dicts.all? { |dict| dict.leaf_keys.to_set == keys.to_set }
          raise KeyError, "TensorDicts have different keys: #{dicts.map(&:leaf_keys).uniq.inspect}"
        end

        keys.each_with_object(new({}, shape)) do |key, result|
          result.set(key, yield(dicts.map { |dict| dict.get(key) }))
        end
      end

      def common_batch(dicts)
        raise ArgumentError, 'Expected at least one TensorDict' if dicts.empty?

        shapes = dicts.map(&:batch_size).uniq
        raise ArgumentError, "TensorDicts have different batch sizes: #{shapes.inspect}" if shapes.size > 1

        shapes.first
      end
    end
  end
end
