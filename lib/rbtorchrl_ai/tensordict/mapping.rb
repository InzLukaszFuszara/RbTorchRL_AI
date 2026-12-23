# frozen_string_literal: true

module RbTorchRLAI
  class TensorDict
    # Operacje na wszystkich tensorach słownika.
    module Mapping
      # Nowy słownik z wynikiem bloku dla każdego tensora. batch_size: opisuje kształt wyniku.
      def apply(batch_size: nil, &block)
        named_apply(batch_size: batch_size) { |_, tensor| block.call(tensor) }
      end

      # Jak apply, ale blok otrzymuje też pełny klucz. Wynik nil pomija wpis.
      def named_apply(batch_size: nil, prefix: nil, &block)
        result = TensorDict.new({}, batch_size || self.batch_size)
        @entries.each do |key, value|
          full = Keys.join(prefix, key)
          mapped = if value.is_a?(TensorDict)
                     value.named_apply(batch_size: nested_batch(value, batch_size), prefix: full, &block)
                   else
                     block.call(full, value)
                   end
          result.set(key, mapped) unless mapped.nil?
        end
        result
      end

      # Te same dane bez śledzenia gradientu.
      def detach
        apply(&:detach)
      end

      # Urządzenie pierwszego tensora albo nil w pustym słowniku. Liczby i tablice trafiają na to samo urządzenie.
      def device
        @entries.each_value do |value|
          found = value.device
          return found if found
        end
        nil
      end

      # Przenosi tensory na urządzenie albo zmienia ich typ.
      def to(target = nil, device: nil)
        apply do |tensor|
          tensor = tensor.to(target) if target
          device ? Ops.move(tensor, device) : tensor
        end
      end

      # Zeruje wszystkie tensory w miejscu.
      def zero_
        each_leaf { |_, tensor| tensor.zero_ }
        self
      end
    end
  end
end
