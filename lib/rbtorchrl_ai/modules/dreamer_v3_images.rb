# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # RMSNorm po kanałach obrazu [wsad, kanały, wysokość, szerokość].
    class ChannelRMSNorm < T::Nn::Module
      extend Rebuildable

      def initialize(channels, eps: 1e-4)
        super('ChannelRMSNorm')
        @weight = register_parameter('weight', T.ones([channels]))
        @eps = eps
      end

      def forward(image)
        image * (image.square.mean([-3], true) + @eps).rsqrt * @weight.reshape([-1, 1, 1])
      end
      alias call forward
    end

    # Koder obrazu Dreamer V3: sploty z krokiem 2, normalizacja RMS i SiLU. Wynik jest wektorem cech.
    #
    # Przyjmuje obrazy [..., kanały, wysokość, szerokość] typu uint8 albo liczby od 0 do 1.
    class DreamerV3ImageEncoder < T::Nn::Module
      extend Rebuildable

      # Liczba cech wyniku.
      attr_reader :out_channels

      # mults: szerokości kolejnych warstw jako wielokrotności depth.
      def initialize(in_channels: 3, depth: 64, mults: [2, 3, 4, 4], kernel_size: 5)
        super('DreamerV3ImageEncoder')
        DreamerV3ImageEncoder.check(mults, kernel_size)
        widths = [in_channels, *mults.map { |mult| depth * mult }]
        layers = widths.each_cons(2).flat_map do |from, size|
          [DreamerV3Layers.convolution(T::Nn::Conv2dImpl, from, size, kernel_size: kernel_size),
           ChannelRMSNorm.new(size, eps: DreamerV3Layers::NORM_EPS), T::Nn::SiLUImpl.new]
        end
        @layers = register_module('layers', Sequential.new(*layers))
        @out_channels = widths.last
        @stages = mults.size
      end

      # Zgłasza błąd, gdy ustawienia splotów nie pasują do obrazu.
      def self.check(mults, kernel_size)
        raise ArgumentError, 'mults must contain at least one stage' if mults.empty?
        return if kernel_size.positive? && kernel_size.odd?

        raise ArgumentError, "kernel_size must be a positive odd integer, got #{kernel_size}"
      end

      # Liczba cech wyniku dla obrazu [kanały, wysokość, szerokość].
      def output_features(image_shape)
        height, width = image_shape.last(2).map { |size| @stages.times.inject(size) { |side, _| (side + 1) / 2 } }
        out_channels * height * width
      end

      def forward(image)
        image = image.to(:float32) / 255.0 unless image.is_floating_point
        features = @layers.forward(image.reshape([-1, *image.sizes.last(3)]) - 0.5)
        features.reshape(image.sizes[0...-3] + [-1])
      end
      alias call forward
    end

    # Dekoder obrazu Dreamer V3: ze stanu i pamięci modelu tworzy obraz [..., kanały, wysokość, szerokość] o wartościach
    # od około 0 do 1. Wysokość i szerokość muszą być podzielne przez 2**mults.size.
    class DreamerV3ImageDecoder < T::Nn::Module
      extend Rebuildable

      # in_features: łączna liczba cech wejść. num_blocks: podział pierwszej warstwy na niezależne bloki.
      def initialize(in_features:, image_shape: [3, 64, 64], depth: 64, mults: [2, 3, 4, 4], kernel_size: 5,
                     num_blocks: 8)
        super('DreamerV3ImageDecoder')
        DreamerV3ImageEncoder.check(mults, kernel_size)
        @initial_shape = initial_shape(image_shape, depth * mults.last, 2**mults.size)
        size = @initial_shape.inject(:*)
        first = DreamerV3Layers.linear(in_features, size)
        first = BlockLinear.new(in_features, size, num_blocks) if num_blocks > 1
        @projection = register_module('projection', first)
        @norm = register_module('projection_norm', ChannelRMSNorm.new(@initial_shape.first,
                                                                      eps: DreamerV3Layers::NORM_EPS))
        widths = [image_shape.first, *mults.map { |mult| depth * mult }].reverse
        @layers = register_module('layers', Sequential.new(*upsampling(widths, kernel_size)))
      end

      def forward(*inputs)
        input = inputs.size == 1 ? inputs.first : T.cat(inputs, -1)
        hidden = @projection.forward(input.reshape([-1, input.size(-1)])).reshape([-1, *@initial_shape])
        image = @layers.forward(T.silu(@norm.forward(hidden))) + 0.5
        image.reshape(input.sizes[0...-1] + image.sizes.last(3))
      end
      alias call forward

      private

      def initial_shape(image_shape, channels, factor)
        sides = image_shape.last(2)
        return [channels, *sides.map { |side| side / factor }] if sides.all? { |side| (side % factor).zero? }

        raise ArgumentError, "Image height and width must be divisible by #{factor}, got #{sides.inspect}"
      end

      # Ostatnia warstwa nie ma normalizacji ani aktywacji.
      def upsampling(widths, kernel_size)
        widths.each_cons(2).flat_map do |from, size|
          [DreamerV3Layers.convolution(T::Nn::ConvTranspose2dImpl, from, size, kernel_size: kernel_size,
                                                                               output_padding: 1),
           ChannelRMSNorm.new(size, eps: DreamerV3Layers::NORM_EPS), T::Nn::SiLUImpl.new]
        end[0...-2]
      end
    end

    # Polityka Dreamer V3 dla akcji dyskretnych: logarytmy prawdopodobieństw każdej akcji.
    #
    # unimix: część prawdopodobieństwa rozłożona po równo między akcje. Używaj z rozkładem OneHotCategorical
    # i DreamerV3ActorLoss z use_reinforce: true.
    class DreamerV3DiscreteActor < T::Nn::Module
      extend Rebuildable

      # in_features: łączna liczba cech stanu i pamięci.
      def initialize(in_features:, out_features:, depth: 3, num_cells: 1024, unimix: 0.01)
        super('DreamerV3DiscreteActor')
        raise ArgumentError, "depth must be positive, got #{depth}" unless depth.positive?

        @unimix = CategoricalState.check_unimix(unimix)
        @network = register_module('network', DreamerV3MLP.new(in_features: in_features, depth: depth,
                                                               out_features: out_features, num_cells: num_cells,
                                                               outscale: 0.01))
      end

      def forward(state, belief)
        CategoricalState.probabilities(@network.forward(belief, state), @unimix).log
      end
      alias call forward
    end
  end
end
