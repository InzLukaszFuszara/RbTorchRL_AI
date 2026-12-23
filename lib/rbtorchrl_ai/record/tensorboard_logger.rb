# frozen_string_literal: true

require 'socket'

module RbTorchRLAI
  module Record
    # Zapisuje miary i obrazy w plikach zdarzeń TensorBoard. Nie wymaga Pythona; potrzebuje go tylko sam TensorBoard.
    #
    #   logger = TensorboardLogger.new('ppo', log_dir: 'logs')
    #   # tensorboard --logdir logs
    class TensorboardLogger
      # Katalog i plik zdarzeń.
      attr_reader :directory, :path

      @count = 0

      class << self
        # Numer kolejnego pliku procesu, aby loggery otwarte w tej samej sekundzie miały osobne pliki.
        def next_number = @count += 1
      end

      # name: nazwa przebiegu, czyli podkatalog log_dir.
      def initialize(name, log_dir: 'logs')
        @directory = File.join(log_dir, name)
        FileUtils.mkdir_p(directory)
        number = self.class.next_number
        @path = File.join(directory,
                          "events.out.tfevents.#{Time.now.to_i}.#{Socket.gethostname}.#{Process.pid}.#{number}")
        @file = File.open(path, 'ab')
        write(Proto.string(3, 'brain.Event:2'))
      end

      # Zapisuje wartość miary.
      def log_scalar(name, value, step:)
        write_summary(name, Proto.float(2, value), step)
      end

      # frames: tensor uint8 [klatki, wysokość, szerokość, 3]. Animacja jest w zakładce Images.
      def log_video(name, frames, step:, fps: 30)
        image = Proto.integer(1, frames.size(1)) + Proto.integer(2, frames.size(2)) + Proto.integer(3, 3) +
                Proto.bytes(4, PNG.encode(frames, fps: fps))
        write_summary(name, Proto.bytes(4, image), step)
      end

      # Zapisuje tekst.
      def log_text(name, text, step: 0)
        shape = Proto.bytes(2, Proto.integer(1, 1))
        tensor = Proto.integer(1, 7) + Proto.bytes(2, shape) + Proto.string(8, text)
        plugin = Proto.bytes(1, Proto.string(1, 'text'))
        write_summary(name, Proto.bytes(9, plugin) + Proto.bytes(8, tensor), step)
      end

      # Hiperparametry są tabelą w zakładce Text.
      def log_hparams(params)
        rows = params.map { |name, value| "| #{name} | #{value} |" }
        log_text('hparams', ['| parametr | wartość |', '| --- | --- |', *rows].join("\n"))
      end

      # Zamyka plik zdarzeń.
      def close
        @file.close
      end

      private

      def write_summary(name, value, step)
        write(Proto.integer(2, step) + Proto.bytes(5, Proto.bytes(1, Proto.string(1, name.to_s) + value)))
      end

      # Rekord TFRecord: długość, dane i ich sumy kontrolne.
      def write(event)
        event = Proto.double(1, Time.now.to_f) + event
        length = [event.bytesize].pack('Q<')
        @file.write(length, checksum(length), event, checksum(event))
        @file.flush
      end

      def checksum(bytes)
        crc = CRC32C.digest(bytes)
        [(((crc >> 15) | (crc << 17)) + 0xa282ead8) & 0xffffffff].pack('L<')
      end

      # Pola komunikatów Protocol Buffers.
      module Proto
        module_function

        def integer(field, value) = varint(field << 3) + varint(value)
        def double(field, value) = varint((field << 3) | 1) + [value].pack('E')
        def float(field, value) = varint((field << 3) | 5) + [value].pack('e')
        def bytes(field, value) = varint((field << 3) | 2) + varint(value.bytesize) + value.b
        def string(field, value) = bytes(field, value.encode('UTF-8'))

        def varint(value)
          raise ArgumentError, "Expected a non-negative integer, got #{value}" if value.negative?

          parts = []
          while value > 0x7f
            parts << ((value & 0x7f) | 0x80)
            value >>= 7
          end
          [*parts, value].pack('C*')
        end
      end

      # Suma kontrolna CRC-32C (Castagnoli).
      module CRC32C
        TABLE = Array.new(256) do |byte|
          8.times.inject(byte) { |crc, _| crc.odd? ? (crc >> 1) ^ 0x82f63b78 : crc >> 1 }
        end.freeze

        def self.digest(bytes)
          crc = 0xffffffff
          bytes.each_byte { |byte| crc = TABLE[(crc ^ byte) & 0xff] ^ (crc >> 8) }
          crc ^ 0xffffffff
        end
      end
      private_constant :Proto, :CRC32C
    end
  end
end
