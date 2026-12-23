# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Rysuje odcinki o zaokrąglonych końcach na białym tle. Współrzędne to piksele [x, y] od lewego górnego rogu.
    module Drawing
      # from i to: tensory [*wsad, 2] albo tablice dwóch liczb. width: grubość w pikselach.
      Segment = Struct.new(:from, :to, :width, :color, keyword_init: true)

      module_function

      # Obraz [*wsad, wysokość, szerokość, 3] typu uint8. Kolejne odcinki zasłaniają poprzednie.
      def render(size, batch_size, segments)
        height, width = size
        device = segments.flat_map { |item| [item.from, item.to] }.grep(T::Tensor).first&.device
        rows, columns = [height, width].map { |length| T.arange(length, device: device).to(:float32) + 0.5 }
        points = T.stack([columns.unsqueeze(0).expand([height, width]), rows.unsqueeze(1).expand([height, width])], -1)
        image = T.full([*batch_size, height, width, 3], 255, dtype: :uint8, device: device)
        segments.inject(image) do |result, segment|
          covered = distance(points, segment, batch_size) <= segment.width / 2.0
          T.where(covered.unsqueeze(-1), T.tensor(segment.color, dtype: :uint8, device: device), result)
        end
      end

      # Odległość każdego piksela od odcinka.
      def distance(points, segment, batch_size)
        from, to = [segment.from, segment.to].map do |point|
          Ops.as_tensor(point, dtype: :float32,
                               device: points.device).expand([*batch_size, 2]).unsqueeze(-2).unsqueeze(-2)
        end
        direction = to - from
        offset = points - from
        share = (offset * direction).sum([-1], true) / direction.square.sum([-1], true).clamp_min(1e-6)
        (offset - (direction * share.clamp(0, 1))).square.sum([-1]).sqrt
      end
      private_class_method :distance
    end
  end
end
