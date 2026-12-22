# frozen_string_literal: true

require 'csv'
require 'fileutils'
require 'json'

module RbTorchRLAI
  # Zapis przebiegu uczenia.
  module Record
    # Zapisuje każdą miarę do osobnego pliku CSV z kolumnami step i value.
    class CSVLogger
      attr_reader :directory

      def initialize(name, log_dir: 'logs')
        @directory = File.join(log_dir, name)
        FileUtils.mkdir_p(File.join(directory, 'scalars'))
      end

      def log_scalar(name, value, step:)
        path = File.join(directory, 'scalars', "#{name.to_s.gsub(/[^\w.-]/, '_')}.csv")
        CSV.open(path, 'a') do |csv|
          csv << %w[step value] if File.empty?(path)
          csv << [step, value]
        end
      end

      def log_hparams(params)
        File.write(File.join(directory, 'hparams.json'), JSON.pretty_generate(params))
      end
    end

    # Wypisuje miary na strumień, domyślnie na standardowe wyjście.
    class ConsoleLogger
      def initialize(output = $stdout)
        @output = output
      end

      def log_scalar(name, value, step:)
        @output.puts "[#{step}] #{name}: #{value.round(4)}"
      end

      def log_hparams(params)
        params.each { |name, value| @output.puts "#{name}: #{value}" }
      end
    end
  end
end
