# frozen_string_literal: true

require 'csv'
require 'fileutils'
require 'json'

require_relative 'record/png'
require_relative 'record/tensorboard_logger'
require_relative 'record/video_recorder'

module RbTorchRLAI
  # Zapis przebiegu uczenia.
  module Record
    # Zapisuje każdą miarę do osobnego pliku CSV z kolumnami step i value, a animacje do plików PNG.
    class CSVLogger
      # Katalog z plikami CSV.
      attr_reader :directory

      # name: nazwa przebiegu, czyli podkatalog log_dir.
      def initialize(name, log_dir: 'logs')
        @directory = File.join(log_dir, name)
        FileUtils.mkdir_p(File.join(directory, 'scalars'))
      end

      # Dopisuje wartość do pliku o nazwie miary.
      def log_scalar(name, value, step:)
        path = File.join(directory, 'scalars', "#{file_name(name)}.csv")
        CSV.open(path, 'a') do |csv|
          csv << %w[step value] if File.empty?(path)
          csv << [step, value]
        end
      end

      # Zapisuje hiperparametry.
      def log_hparams(params)
        File.write(File.join(directory, 'hparams.json'), JSON.pretty_generate(params))
      end

      # Animowany plik PNG, który odtwarza każda przeglądarka. frames: tensor uint8 [klatki, wysokość, szerokość, 3].
      def log_video(name, frames, step:, fps: 30)
        FileUtils.mkdir_p(File.join(directory, 'videos'))
        File.binwrite(File.join(directory, 'videos', "#{file_name(name)}_#{step}.png"), PNG.encode(frames, fps: fps))
      end

      private

      def file_name(name) = name.to_s.gsub(/[^\w.-]/, '_')
    end

    # Wypisuje miary na strumień, domyślnie na standardowe wyjście.
    class ConsoleLogger
      def initialize(output = $stdout)
        @output = output
      end

      # Wypisuje wartość miary.
      def log_scalar(name, value, step:)
        @output.puts "[#{step}] #{name}: #{value.round(4)}"
      end

      # Wypisuje hiperparametry.
      def log_hparams(params)
        params.each { |name, value| @output.puts "#{name}: #{value}" }
      end

      # Strumień tekstowy podaje tylko rozmiar animacji.
      def log_video(name, frames, step:, **)
        @output.puts "[#{step}] #{name}: #{frames.size(0)} frames #{frames.size(2)}x#{frames.size(1)}"
      end
    end
  end
end
