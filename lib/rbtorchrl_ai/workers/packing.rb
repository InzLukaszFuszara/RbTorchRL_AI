# frozen_string_literal: true

module RbTorchRLAI
  module Workers
    # Zamiana danych na postać dla Marshal i z powrotem. Obsługuje tensory, TensorDict i specyfikacje, także
    # zagnieżdżone w tablicach i Hash. Inne obiekty przechodzą bez zmian.
    module Packing
      Packed = Struct.new(:kind, :parts)
      private_constant :Packed

      module_function

      # Zamienia dane na bajty.
      def dump(value) = Marshal.dump(encode(value))
      # Odtwarza dane zapisane przez dump.
      def load(bytes) = decode(Marshal.load(bytes)) # rubocop:disable Security/MarshalLoad -- dane własnych procesów

      # Zamienia tensory, słowniki i specyfikacje na proste obiekty Ruby.
      def encode(value)
        case value
        when Hash then value.transform_values { |item| encode(item) }
        when Array then value.map { |item| encode(item) }
        else encode_object(value)
        end
      end

      # Odwraca encode.
      def decode(value)
        case value
        when Packed then decode_packed(value)
        when Hash then value.transform_values { |item| decode(item) }
        when Array then value.map { |item| decode(item) }
        else value
        end
      end

      def encode_object(value)
        case value
        when T::Tensor then encode_tensor(value)
        when TensorDict then encode_dict(value)
        when Data::TensorSpec, Data::Composite then encode_spec(value)
        else value
        end
      end

      def encode_tensor(tensor)
        tensor = tensor.detach.cpu.contiguous
        Packed.new(:tensor, [tensor.to_bytes, tensor.sizes, tensor.dtype])
      end

      def encode_dict(dict)
        Packed.new(:dict, [dict.each.to_h { |key, value| [key, encode(value)] }, dict.batch_size])
      end

      def encode_spec(spec)
        fields = spec.instance_variables.to_h { |name| [name, encode(spec.instance_variable_get(name))] }
        Packed.new(:spec, [spec.class.name, fields])
      end

      def decode_packed(packed)
        first, second, third = packed.parts
        case packed.kind
        when :tensor then T.from_bytes(first, second, third)
        when :dict then TensorDict.new(decode(first), second)
        else
          Object.const_get(first).allocate.tap do |spec|
            second.each { |name, value| spec.instance_variable_set(name, decode(value)) }
          end
        end
      end
      private_class_method :encode_object, :encode_tensor, :encode_dict, :encode_spec, :decode_packed
    end
  end
end
