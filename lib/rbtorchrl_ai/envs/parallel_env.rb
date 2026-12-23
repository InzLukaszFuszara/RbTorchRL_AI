# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Łączy kilka środowisk w jeden wsad; każde działa w osobnym procesie.
    #
    #   env = ParallelEnv.new(4) { |index| GymnasiumEnv.new('Hopper-v5', seed: index) }
    #   env.rollout(100)
    #   env.close
    #
    # Przyspiesza środowiska, których krok trwa ponad 1 ms, bo dane przesyła po każdym kroku. Lżejsze środowiska
    # szybciej liczy SerialEnv albo jedno środowisko z batch_size. MultiSyncCollector i MultiAsyncCollector przesyłają
    # dopiero całe partie. Wymaga funkcji fork, więc nie działa w Windows.
    class ParallelEnv < BatchedEnv
      # Blok tworzy środowisko w procesie potomnym.
      def initialize(count, seed: nil, &factory)
        raise ArgumentError, 'ParallelEnv needs a block that creates one environment' unless factory

        super(seed: seed)
        base = Ops.random_seed
        @workers = Array.new(count) do |index|
          Workers::WorkerProcess.new(seed: base + index) do
            EnvWorker.new(factory.arity.zero? ? factory.call : factory.call(index))
          end
        end
        adopt(@workers.first.call(:describe), count, seed)
      rescue Workers::WorkerError
        close
        raise
      end

      # Kończy procesy. Ponowne wywołanie nic nie robi.
      def close
        @workers&.each(&:close)
        @workers = nil
      end

      private

      def run(name, arguments)
        raise IOError, 'The ParallelEnv is closed' unless @workers

        arguments.each { |index, argument| @workers[index].send_call(name, argument) }
        results = arguments.keys.to_h { |index| [index, outcome(@workers[index])] }
        results.each_value { |result| raise result if result.is_a?(Workers::WorkerError) }
      end

      # Błąd jednego procesu nie może zostawić nieodebranych odpowiedzi pozostałych.
      def outcome(worker)
        worker.receive
      rescue Workers::WorkerError => e
        e
      end
    end
  end
end
