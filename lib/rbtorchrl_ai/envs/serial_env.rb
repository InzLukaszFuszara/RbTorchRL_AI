# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Łączy kilka środowisk w jeden wsad i wykonuje je kolejno w tym samym procesie.
    #
    #   env = SerialEnv.new(4) { |index| GymLikeEnv.new(MyGame.new, seed: index, **specs) }
    class SerialEnv < BatchedEnv
      # Połączone środowiska.
      attr_reader :envs

      def initialize(count, seed: nil, &factory)
        raise ArgumentError, 'SerialEnv needs a block that creates one environment' unless factory

        super(seed: seed)
        @envs = Array.new(count) { |index| factory.arity.zero? ? factory.call : factory.call(index) }
        @workers = envs.map { |env| EnvWorker.new(env) }
        adopt(@workers.first.describe, count, seed)
      end

      def close
        envs.each(&:close)
      end

      private

      def run(name, arguments)
        arguments.to_h { |index, argument| [index, @workers[index].public_send(name, argument)] }
      end
    end
  end
end
