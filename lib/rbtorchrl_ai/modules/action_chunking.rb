# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Transformer przewidujący naraz chunk_size kolejnych akcji (Zhao i in., Action Chunking with Transformers).
    #
    # W czasie uczenia koder CVAE zamienia fragment akcji na zmienną ukrytą o średniej mu i logarytmie wariancji
    # log_var. Bez fragmentu akcji zmienna ukryta jest zerem.
    class ACTModel < T::Nn::Module
      extend Rebuildable

      # Liczba akcji zwracanych naraz.
      attr_reader :chunk_size

      # hidden_dim: szerokość transformera. latent_dim: długość zmiennej ukrytej. dim_feedforward: szerokość warstw
      # między blokami uwagi.
      def initialize(obs_dim, action_dim, chunk_size:, hidden_dim: 256, num_heads: 8, num_encoder_layers: 4,
                     num_decoder_layers: 7, latent_dim: 32, dropout: 0.1, dim_feedforward: 4 * hidden_dim)
        super('ACTModel')
        raise ArgumentError, "hidden_dim must be even, got #{hidden_dim}" if hidden_dim.odd?

        @chunk_size = chunk_size
        @latent_dim = latent_dim
        register_layers(obs_dim, action_dim, hidden_dim)
        layer = { dim_feedforward: dim_feedforward, dropout: dropout }
        @encoder = stack('encoder', num_encoder_layers) do
          T::Nn::TransformerEncoderLayerImpl.new(hidden_dim, num_heads, **layer)
        end
        @decoder = stack('decoder', num_decoder_layers) do
          T::Nn::TransformerDecoderLayerImpl.new(hidden_dim, num_heads, **layer)
        end
        @positions = register_buffer('positions', sinusoids(chunk_size + 2, hidden_dim))
      end

      # observation: [*wsad, obs_dim], action_chunk: [*wsad, chunk_size, action_dim]. Zwraca akcje, mu i log_var.
      def forward(observation, action_chunk = nil)
        batch = observation.sizes[0...-1]
        state = @obs_proj.forward(observation.reshape([-1, observation.size(-1)])).unsqueeze(0)
        mean, log_var = action_chunk ? encode(state, action_chunk) : prior(state)
        latent = action_chunk ? mean + ((log_var * 0.5).exp * T.randn_like(log_var)) : mean
        actions = decode(T.cat([state, @latent_out_proj.forward(latent).unsqueeze(0)], 0))
        [actions.reshape(batch + actions.sizes.drop(1)), mean.reshape(batch + [@latent_dim]),
         log_var.reshape(batch + [@latent_dim])]
      end
      alias call forward

      private

      def register_layers(obs_dim, action_dim, width)
        @obs_proj = register_module('obs_proj', T::Nn::LinearImpl.new(obs_dim, width))
        @cls_embed = register_parameter('cls_embed', T.randn([1, width]))
        @action_proj = register_module('action_proj', T::Nn::LinearImpl.new(action_dim, width))
        @latent_proj = register_module('latent_proj', T::Nn::LinearImpl.new(width, @latent_dim * 2))
        @latent_out_proj = register_module('latent_out_proj', T::Nn::LinearImpl.new(@latent_dim, width))
        @action_queries = register_parameter('action_queries', T.randn([chunk_size, width]))
        @action_head = register_module('action_head', T::Nn::LinearImpl.new(width, action_dim))
      end

      def stack(name, count)
        Array.new(count) { |index| register_module("#{name}#{index}", yield) }
      end

      # Warstwy LibTorch przyjmują dane w układzie [czas, wsad, cechy].
      def encode(state, chunk)
        actions = @action_proj.forward(chunk.reshape([-1, *chunk.sizes.last(2)])).transpose(0, 1)
        input = T.cat([tokens(@cls_embed, state.size(1)), actions, state], 0) + @positions.unsqueeze(1)
        output = @encoder.inject(input) { |value, layer| layer.forward(value) }
        @latent_proj.forward(output.select(0, 0)).chunk(2, -1)
      end

      def prior(state)
        Array.new(2) { T.zeros([state.size(1), @latent_dim], device: state.device) }
      end

      def decode(memory)
        queries = tokens(@action_queries, memory.size(1))
        output = @decoder.inject(queries) { |value, layer| layer.forward(value, memory) }
        @action_head.forward(output.transpose(0, 1))
      end

      def tokens(embedding, batch)
        embedding.unsqueeze(1).expand([-1, batch, -1])
      end

      def sinusoids(length, width)
        position = T.arange(length).to(:float32).unsqueeze(1)
        angles = position * (T.arange(width / 2).to(:float32) * (-2 * Math.log(10_000) / width)).exp
        T.stack([angles.sin, angles.cos], -1).reshape([length, width])
      end
    end
  end
end
