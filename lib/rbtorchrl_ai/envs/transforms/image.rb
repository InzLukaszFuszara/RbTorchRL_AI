# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Zamienia obraz [wysokość, szerokość, kanały] na [kanały, wysokość, szerokość] typu zmiennoprzecinkowego.
    class ToTensorImage < ShapeTransform
      # from_int: dzieli wartości przez 255; domyślnie tylko dla obrazów o wartościach całkowitych.
      def initialize(from_int: nil, dtype: :float32, in_keys: [:pixels], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        @from_int = from_int
        @dtype = dtype
      end

      private

      def apply_transform(tensor)
        divide = @from_int.nil? ? !tensor.is_floating_point : @from_int
        image = tensor.movedim(-1, -3).to(@dtype)
        divide ? image / 255 : image
      end

      def output_dtype(_spec) = @dtype
    end

    # Zmienia rozmiar obrazów [..., kanały, wysokość, szerokość] z wygładzaniem, jak torchvision.
    class Resize < ShapeTransform
      MODES = %i[bilinear bicubic nearest].freeze

      def initialize(height, width = height, interpolation: :bilinear, in_keys: [:pixels], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        unless MODES.include?(interpolation)
          raise ArgumentError, "Unknown interpolation #{interpolation.inspect}, expected one of #{MODES.inspect}"
        end

        @size = [height, width]
        @interpolation = interpolation
      end

      private

      def apply_transform(tensor)
        return tensor if tensor.sizes.last(2) == @size

        image = tensor.reshape([-1] + tensor.sizes.last(3))
        image = image.to(:float32) unless tensor.is_floating_point
        image = interpolate(image)
        image = image.round.clamp(0, 255) if tensor.dtype == :uint8
        image.reshape(tensor.sizes[0...-2] + @size).to(tensor.dtype)
      end

      def interpolate(image)
        case @interpolation
        when :nearest then T::Nn::Functional.interpolate(image, size: @size, mode: :nearest)
        when :bilinear then T._upsample_bilinear2d_aa(image, @size, false)
        else T._upsample_bicubic2d_aa(image, @size, false)
        end
      end
    end

    # Wycina prostokąt z obrazów [..., wysokość, szerokość].
    class Crop < ShapeTransform
      def initialize(height, width = height, top: 0, left: 0, in_keys: [:pixels], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        @size = [height, width]
        @corner = [top, left]
      end

      private

      def apply_transform(tensor)
        top, left = corner(tensor.sizes.last(2))
        tensor.narrow(-2, top, @size[0]).narrow(-1, left, @size[1])
      end

      def corner(image)
        return @corner if @corner.zip(@size, image).all? { |start, length, limit| start + length <= limit }

        raise ArgumentError, "Crop #{@size.inspect} at #{@corner.inspect} exceeds the image #{image.inspect}"
      end
    end

    # Wycina środek obrazów [..., wysokość, szerokość].
    class CenterCrop < Crop
      def initialize(height, width = height, in_keys: [:pixels], out_keys: nil)
        super
      end

      private

      def corner(image)
        margins = image.zip(@size).map { |limit, length| limit - length }
        raise ArgumentError, "Crop #{@size.inspect} exceeds the image #{image.inspect}" if margins.any?(&:negative?)

        margins.map { |margin| (margin / 2.0).round(half: :even) }
      end
    end

    # Zamienia obrazy RGB [..., 3, wysokość, szerokość] na jeden kanał jasności.
    class GrayScale < ShapeTransform
      WEIGHTS = [0.2989, 0.587, 0.114].freeze
      private_constant :WEIGHTS

      def initialize(in_keys: [:pixels], out_keys: nil)
        super
      end

      private

      def apply_transform(tensor)
        return tensor if tensor.size(-3) == 1
        raise ArgumentError, "Expected 1 or 3 channels, got #{tensor.size(-3)}" unless tensor.size(-3) == 3

        red, green, blue = tensor.unbind(-3)
        gray = (red * WEIGHTS[0]) + (green * WEIGHTS[1]) + (blue * WEIGHTS[2])
        gray.to(tensor.dtype).unsqueeze(-3)
      end
    end

    # Zmienia kolejność ostatnich wymiarów, np. dims: [-1, -3, -2].
    class PermuteTransform < ShapeTransform
      def initialize(dims, in_keys: [:pixels], out_keys: nil)
        super(in_keys: in_keys, out_keys: out_keys)
        unless dims.sort == (-dims.size..-1).to_a
          raise ArgumentError, "dims must be a permutation of trailing negative dimensions, got #{dims.inspect}"
        end

        @dims = dims
      end

      private

      def apply_transform(tensor)
        tensor.permute((0...(tensor.dim - @dims.size)).to_a + @dims.map { |dim| dim + tensor.dim })
      end
    end
  end
end
