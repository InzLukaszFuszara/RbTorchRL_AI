# frozen_string_literal: true

require 'json'
require 'open3'

module RbTorchRLAI
  module Envs
    # Rozmowa z procesem Pythona, w którym działa środowisko Gymnasium. Ma metody używane przez GymLikeEnv.
    class GymnasiumBridge
      # Błąd zgłoszony przez Pythona.
      class Error < StandardError; end

      SCRIPT = File.join(__dir__, 'gymnasium_bridge.py')
      private_constant :SCRIPT

      def initialize(id, python:, modules:, options:)
        @input, @output, @process = Open3.popen2(python, '-u', SCRIPT)
        request(name: :make, id: id, modules: modules, options: options)
      rescue Errno::ENOENT
        raise Error, "Python interpreter #{python.inspect} not found"
      rescue Error
        close
        raise
      end

      # Opisy przestrzeni obserwacji i akcji jako Hash.
      def spaces
        request(name: :spaces)
      end

      def reset(seed: nil)
        decode(request(name: :reset, seed: seed)[:observation])
      end

      def step(action)
        result = request(name: :step, action: action)
        [decode(result[:observation]), *result.values_at(:reward, :terminated, :truncated), {}]
      end

      # Obraz bieżącego stanu.
      def render = decode(request(name: :render)[:image])

      # Tensor, liczba albo Hash dla wartości zapisanej przez pack w Pythonie.
      def decode(value)
        return value[:dict].transform_values { |item| decode(item) } if value.key?(:dict)
        return value[:value] unless value.key?(:array)

        T.from_bytes(value[:array].unpack1('m0'), value[:shape], value[:dtype].to_sym)
      end

      # Kończy proces Pythona.
      def close
        return unless @input && !@input.closed?

        @input.close
        @process.join(5) || Process.kill(:KILL, @process.pid)
        @output.close
      end

      private

      def request(message)
        @input.puts(JSON.generate(message))
        line = @output.gets || raise(Error, 'The Python process has terminated; see its messages above')
        reply = JSON.parse(line, symbolize_names: true)
        reply.key?(:error) ? raise(Error, reply[:error]) : reply
      rescue Errno::EPIPE
        raise Error, 'The Python process has terminated; see its messages above'
      end
    end

    # Środowisko z biblioteki Gymnasium, uruchomione w osobnym procesie Pythona.
    #
    #   env = GymnasiumEnv.new('Hopper-v5', seed: 0, python: 'venv/bin/python')
    #
    # Gem nie zależy od Pythona. To środowisko wymaga interpretera z pakietem gymnasium, a przestrzeń musi być typu
    # Discrete, Box, MultiDiscrete, MultiBinary albo, dla obserwacji, Dict.
    class GymnasiumEnv < GymLikeEnv
      # Nazwa środowiska w Gymnasium.
      attr_reader :id

      # python: interpreter, domyślnie ze zmiennej RBTORCHRL_PYTHON albo python3. modules: moduły Pythona, które
      # rejestrują środowisko, np. ['ale_py']. Pozostałe opcje otrzymuje gymnasium.make.
      def initialize(id, seed: nil, python: ENV.fetch('RBTORCHRL_PYTHON', 'python3'), modules: [], **options)
        @id = id
        @bridge = GymnasiumBridge.new(id, python: python, modules: modules, options: options)
        spaces = @bridge.spaces
        @render_shape = spaces[:render_shape]
        super(@bridge, observation_spec: spec_for(spaces[:observation]), action_spec: spec_for(spaces[:action]),
                       seed: seed)
      rescue GymnasiumBridge::Error
        @bridge&.close
        raise
      end

      # Wymaga opcji render_mode: 'rgb_array'.
      def render(_dict)
        render_shape
        @bridge.render
      end

      def render_shape
        @render_shape || raise(ArgumentError, "Create #{self} with render_mode: 'rgb_array' to render it")
      end

      def inspect
        "GymnasiumEnv(#{id})"
      end
      alias to_s inspect

      private

      def spec_for(space)
        case space[:type]
        when 'Discrete' then Data::Categorical.new(space[:n])
        when 'MultiDiscrete' then Data::MultiCategorical.new(space[:nvec])
        when 'MultiBinary' then Data::Binary.new(shape: space[:shape], dtype: :int8)
        when 'Dict' then Data::Composite.new(space[:spaces].transform_values { |item| spec_for(item) })
        else box_spec(*space.values_at(:low, :high).map { |bound| @bridge.decode(bound) })
        end
      end

      # Granice, z których choć jedna jest nieskończona albo bliska maksimum typu, dają Unbounded.
      def box_spec(low, high)
        limit = 1e30
        finite = [low, high].all? { |bound| !bound.is_floating_point || (bound.abs < limit).all.item }
        return Data::Bounded.new(low: low, high: high, dtype: low.dtype) if finite

        Data::Unbounded.new(shape: low.sizes, dtype: low.dtype)
      end
    end
  end
end
