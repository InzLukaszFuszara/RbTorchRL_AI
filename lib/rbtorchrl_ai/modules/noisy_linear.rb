# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Warstwa liniowa z uczonym szumem wag (Fortunato i in., Noisy Networks for Exploration).
    #
    # W trybie treningu dodaje szum, który losuje na nowo reset_noise; w trybie eval używa samych średnich.
    class NoisyLinear < T::Nn::Module
      extend Rebuildable

      # Liczba cech wejścia i wyjścia.
      attr_reader :in_features, :out_features

      def initialize(in_features, out_features, std_init: 0.1)
        super('NoisyLinear')
        @in_features = in_features
        @out_features = out_features
        @std_init = std_init
        @tensors = {}
        { weight: [out_features, in_features], bias: [out_features] }.each do |name, shape|
          %i[mu sigma].each { |part| @tensors[:"#{name}_#{part}"] = parameter("#{name}_#{part}", shape) }
          @tensors[:"#{name}_epsilon"] = register_buffer("#{name}_epsilon", T.zeros(shape))
        end
        reset_parameters
        reset_noise
      end

      def forward(input)
        return T.linear(input, tensor(:weight_mu), tensor(:bias_mu)) unless is_training

        T.linear(input, noisy(:weight), noisy(:bias))
      end
      alias call forward

      # Losuje od nowa wagi i szum.
      def reset_parameters
        bound = 1.0 / Math.sqrt(in_features)
        T::NoGradGuard.new do
          %i[weight_mu bias_mu].each { |name| tensor(name).uniform_(-bound, bound) }
          tensor(:weight_sigma).fill_(@std_init / Math.sqrt(in_features))
          tensor(:bias_sigma).fill_(@std_init / Math.sqrt(out_features))
        end
      end

      # Losuje nowy szum.
      def reset_noise
        T::NoGradGuard.new do
          input, output = [in_features, out_features].map { |size| scaled_noise(size) }
          tensor(:weight_epsilon).copy_(output.outer(input))
          tensor(:bias_epsilon).copy_(output)
        end
      end

      private

      def parameter(name, shape)
        register_parameter(name, T.empty(shape))
      end

      def tensor(name)
        @tensors.fetch(name)
      end

      def noisy(name)
        tensor(:"#{name}_mu") + (tensor(:"#{name}_sigma") * tensor(:"#{name}_epsilon"))
      end

      def scaled_noise(size)
        noise = T.randn([size], device: tensor(:weight_mu).device)
        noise.sign * noise.abs.sqrt
      end
    end
  end
end
