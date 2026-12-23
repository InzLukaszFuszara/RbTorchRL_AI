# frozen_string_literal: true

module RbTorchRLAI
  module Modules # :nodoc:
    # Moduły aktywacji według nazwy.
    ACTIVATIONS = {
      tanh: T::Nn::TanhImpl, relu: T::Nn::ReLUImpl, elu: T::Nn::ELUImpl, gelu: T::Nn::GELUImpl,
      silu: T::Nn::SiLUImpl, leaky_relu: T::Nn::LeakyReLUImpl, sigmoid: T::Nn::SigmoidImpl
    }.freeze

    module_function

    # Nowy moduł aktywacji dla nazwy z ACTIVATIONS albo wynik bloku.
    def build_activation(activation)
      return activation.call if activation.respond_to?(:call)

      ACTIVATIONS.fetch(activation) { raise ArgumentError, "Unknown activation #{activation.inspect}" }.new
    end

    # Wykonuje moduły po kolei. Inaczej niż T::Nn::Sequential przyjmuje moduły napisane w Ruby,
    # także te, które zwracają kilka tensorów.
    #
    #   Sequential.new(MLP.new(in_features: 3, out_features: 2), NormalParamExtractor.new)
    class Sequential < T::Nn::Module
      extend Rebuildable

      def initialize(*layers)
        super('Sequential')
        @layers = layers.each_with_index.map { |layer, index| register_module(index.to_s, layer) }
      end

      def forward(*inputs)
        @layers.inject(inputs) { |values, layer| [*layer.forward(*values)] }.then do |outputs|
          outputs.size == 1 ? outputs.first : outputs
        end
      end
      alias call forward
    end

    # Perceptron wielowarstwowy. Kilka wejść łączy wzdłuż ostatniego wymiaru.
    #
    #   MLP.new(in_features: 4, out_features: 2, num_cells: [64, 64], activation: :relu)
    class MLP < T::Nn::Module
      extend Rebuildable

      # Liczba cech wejścia i kształt wyniku.
      attr_reader :in_features, :out_features

      # num_cells to szerokości warstw ukrytych albo jedna szerokość powtórzona depth razy.
      # out_features może być tablicą: wynik otrzymuje wtedy ten kształt. layer_class: zmienia warstwę liniową,
      # a norm_class: dodaje po niej normalizację, np. BatchRenorm1d.
      def initialize(in_features:, out_features:, num_cells: [32, 32, 32], depth: nil, activation: :tanh,
                     activate_last_layer: false, layer_class: T::Nn::LinearImpl, norm_class: nil)
        super('MLP')
        @in_features = in_features
        @out_features = Array(out_features)
        cells = num_cells.is_a?(Integer) ? [num_cells] * (depth || 3) : num_cells
        sizes = [in_features, *cells, @out_features.inject(:*)]
        last = activate_last_layer ? sizes.size : sizes.size - 2
        layers = sizes.each_cons(2).with_index.flat_map do |(from, to), index|
          [layer_class.new(from, to), *([norm_class&.new(to), build(activation)] if index < last)].compact
        end
        @layers = register_module('layers', T::Nn::Sequential.new(*layers))
      end

      def forward(*inputs)
        output = run(inputs.size == 1 ? inputs.first : T.cat(inputs, -1))
        out_features.size > 1 ? output.reshape(output.sizes[0...-1] + out_features) : output
      end
      alias call forward

      private

      def build(activation)
        Modules.build_activation(activation)
      end

      # Podklas Ruby gotowych warstw nie wywoła Sequential z C++.
      def run(input)
        @layers.children.inject(input) { |value, layer| layer.forward(value) }
      end
    end

    # Sieć splotowa 2D zakończona spłaszczeniem. Wejście: [*wsad, kanały, wysokość, szerokość].
    class ConvNet < T::Nn::Module
      extend Rebuildable

      def initialize(in_channels:, num_cells: [32, 64, 64], kernel_sizes: [8, 4, 3], strides: [4, 2, 1],
                     paddings: 0, activation: :elu)
        super('ConvNet')
        channels = [in_channels, *num_cells].each_cons(2).to_a
        kernel_sizes, strides, paddings = [kernel_sizes, strides, paddings].map { |value| per_layer(value, channels) }
        layers = channels.each_with_index.flat_map do |(from, to), index|
          [T::Nn::Conv2dImpl.new(from, to, kernel_sizes[index], stride: strides[index], padding: paddings[index]),
           Modules.build_activation(activation)]
        end
        @layers = register_module('layers', T::Nn::Sequential.new(*layers))
      end

      def forward(input)
        batch = input.sizes[0...-3]
        output = @layers.forward(input.reshape([-1] + input.sizes.last(3)))
        output.reshape(batch + [output.sizes.drop(1).inject(:*)])
      end
      alias call forward

      # Liczba cech wyjściowych dla obrazu o podanym kształcie [kanały, wysokość, szerokość].
      def output_size(shape)
        T::NoGradGuard.new { forward(T.zeros(shape, device: Modules.device_of(self))).size(-1) }
      end

      private

      def per_layer(value, layers)
        value = Array.new(layers.size, value) unless value.is_a?(Array)
        return value if value.size == layers.size

        raise ArgumentError, "Expected #{layers.size} values, one per layer, got #{value.inspect}"
      end
    end

    # Sieć wartości akcji z osobnymi gałęziami wartości stanu i przewagi (Wang i in., Dueling DQN).
    class DuelingMLP < T::Nn::Module
      extend Rebuildable

      def initialize(in_features:, out_features:, num_cells: [64, 64], activation: :relu)
        super('DuelingMLP')
        *shared, width = num_cells
        @features = register_module('features', MLP.new(in_features: in_features, out_features: width,
                                                        num_cells: shared, activation: activation,
                                                        activate_last_layer: true))
        @value = register_module('value', T::Nn::LinearImpl.new(width, 1))
        @advantage = register_module('advantage', T::Nn::LinearImpl.new(width, out_features))
      end

      def forward(input)
        features = @features.forward(input)
        advantage = @advantage.forward(features)
        @value.forward(features) + advantage - advantage.mean([-1], true)
      end
      alias call forward
    end

    # Odwzorowania dowolnej liczby na dodatnie odchylenie.
    module ScaleMapping
      FUNCTIONS = { softplus: ->(value) { T.softplus(value) }, exp: ->(value) { T.exp(value) },
                    relu: ->(value) { T.relu(value) } }.freeze
      MIN_VALUE = 0.01
      private_constant :MIN_VALUE

      module_function

      # mapping: nazwa z FUNCTIONS, Proc albo :biased_softplus, czyli softplus przesunięty tak, by zero dawało bias.
      def build(mapping, bias)
        return mapping if mapping.respond_to?(:call)
        return FUNCTIONS.fetch(mapping) { raise ArgumentError, "Unknown mapping #{mapping.inspect}" } unless
          mapping == :biased_softplus

        shift = Math.log(Math.exp(bias - MIN_VALUE) - 1)
        ->(value) { T.softplus(value + shift) + MIN_VALUE }
      end
    end

    # Dzieli ostatni wymiar na średnią i dodatnie odchylenie.
    class NormalParamExtractor < T::Nn::Module
      extend Rebuildable

      # scale_mapping: opisuje ScaleMapping.build.
      def initialize(scale_mapping: :biased_softplus, bias: 1.0, scale_lb: 1e-4)
        super('NormalParamExtractor')
        @mapping = ScaleMapping.build(scale_mapping, bias)
        @scale_lb = scale_lb
      end

      def forward(input)
        loc, scale = input.chunk(2, -1)
        [loc, @mapping.call(scale).clamp_min(@scale_lb)]
      end
      alias call forward
    end

    # Dodaje do średniej uczone odchylenie niezależne od stanu.
    class StateIndependentScale < T::Nn::Module
      extend Rebuildable

      # size to liczba wymiarów akcji.
      def initialize(size, scale_mapping: :exp, bias: 1.0, scale_lb: 1e-4, init_value: 0.0)
        super('StateIndependentScale')
        @parameter = register_parameter('state_independent_scale', T.full([size], init_value.to_f))
        @mapping = ScaleMapping.build(scale_mapping, bias)
        @scale_lb = scale_lb
      end

      def forward(loc)
        [loc, @mapping.call(@parameter.expand(loc.sizes)).clamp_min(@scale_lb)]
      end
      alias call forward
    end
  end
end
