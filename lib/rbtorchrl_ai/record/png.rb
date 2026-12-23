# frozen_string_literal: true

require 'zlib'

module RbTorchRLAI
  module Record
    # Zapis obrazów w formacie PNG. Kilka klatek tworzy animację APNG, którą odtwarzają przeglądarki.
    module PNG
      SIGNATURE = "\x89PNG\r\n\x1A\n".b.freeze
      # 8 bitów na kanał, RGB, bez przeplotu.
      FORMAT = [8, 2, 0, 0, 0].freeze
      private_constant :SIGNATURE, :FORMAT

      module_function

      # frames: tensor uint8 [klatki, wysokość, szerokość, 3]. Zwraca bajty pliku.
      def encode(frames, fps: 30)
        count, height, width, = check(frames)
        chunks = [chunk('IHDR', [width, height, *FORMAT].pack('N2C5'))]
        chunks << chunk('acTL', [count, 0].pack('N2')) if count > 1
        sequence = 0
        count.times do |index|
          data = compress(frames.select(0, index), width * 3)
          next chunks << chunk('IDAT', data) if count == 1

          chunks << chunk('fcTL', [sequence, width, height, 0, 0, 1, Integer(fps), 0, 0].pack('N5n2C2'))
          chunks << (index.zero? ? chunk('IDAT', data) : chunk('fdAT', [sequence + 1].pack('N') + data))
          sequence += index.zero? ? 1 : 2
        end
        [SIGNATURE, *chunks, chunk('IEND', '')].join
      end

      def check(frames)
        return frames.sizes if frames.dim == 4 && frames.size(3) == 3 && frames.dtype == :uint8 && !frames.numel.zero?

        raise ArgumentError, "Expected uint8 frames [time, height, width, 3], got #{frames.dtype} #{frames.sizes}"
      end

      # Każdy wiersz obrazu poprzedza bajt filtra; 0 oznacza brak filtra.
      def compress(frame, row_size)
        bytes = frame.cpu.contiguous.to_bytes
        rows = Array.new(bytes.bytesize / row_size) { |row| "\0".b << bytes.byteslice(row * row_size, row_size) }
        Zlib::Deflate.deflate(rows.join)
      end

      def chunk(type, data)
        [data.bytesize].pack('N') + type.b + data.b + [Zlib.crc32(type.b + data.b)].pack('N')
      end
      private_class_method :check, :compress, :chunk
    end
  end
end
