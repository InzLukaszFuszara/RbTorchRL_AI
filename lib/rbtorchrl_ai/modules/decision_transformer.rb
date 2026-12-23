# frozen_string_literal: true

module RbTorchRLAI
  module Modules # :nodoc:
    # Blok transformera GPT-2: uwaga przyczynowa i sieć dwuwarstwowa, z normalizacją na wejściu każdej części.
    class CausalBlock < T::Nn::Module
      extend Rebuildable

      def initialize(width, heads:, inner:, activation:, resid_dropout:, attn_dropout:)
        super('CausalBlock')
        @heads = heads
        @attn_dropout = attn_dropout
        @activation = Modules.build_activation(activation)
        @attn_norm = register_module('attn_norm', T::Nn::LayerNormImpl.new([width]))
        @c_attn = register_module('c_attn', T::Nn::LinearImpl.new(width, 3 * width))
        @attn_proj = register_module('attn_proj', T::Nn::LinearImpl.new(width, width))
        @mlp_norm = register_module('mlp_norm', T::Nn::LayerNormImpl.new([width]))
        @c_fc = register_module('c_fc', T::Nn::LinearImpl.new(width, inner))
        @mlp_proj = register_module('mlp_proj', T::Nn::LinearImpl.new(inner, width))
        @dropout = register_module('dropout', T::Nn::DropoutImpl.new(p: resid_dropout))
      end

      # input: [wsad, czas, width].
      def forward(input)
        hidden = input + @dropout.forward(@attn_proj.forward(attend(@attn_norm.forward(input))))
        inner = @activation.forward(@c_fc.forward(@mlp_norm.forward(hidden)))
        hidden + @dropout.forward(@mlp_proj.forward(inner))
      end

      # Wagi jak w GPT-2: odchylenie 0,02, a w warstwach kończących część zmniejszone o pierwiastek z liczby części.
      def init_weights(layers)
        final = 0.02 / Math.sqrt(2 * layers)
        { @c_attn => 0.02, @c_fc => 0.02, @attn_proj => final, @mlp_proj => final }.each do |layer, deviation|
          Modules.init_linear(layer) { |weight| T::Nn::Init.normal_(weight, 0.0, deviation) }
        end
      end

      private

      def attend(input)
        batch, time, width = input.sizes
        query, key, value = @c_attn.forward(input).chunk(3, -1).map do |part|
          part.reshape([batch, time, @heads, width / @heads]).transpose(1, 2)
        end
        dropout = is_training ? @attn_dropout : 0.0
        output = T.scaled_dot_product_attention(query, key, value, nil, dropout, true)
        output.transpose(1, 2).reshape([batch, time, width])
      end
    end
    private_constant :CausalBlock

    # Transformer przewidujący akcje z ciągu sum przyszłych nagród, stanów i akcji (Chen i in., Decision Transformer).
    #
    #   DecisionTransformer.new(3, 1, hidden_size: 128, num_layers: 3, num_heads: 1)
    #
    # Wejścia mają kształt [*wsad, czas, wartości], a wynik [*wsad, czas, hidden_size]. Wynik kroku zależy od jego sumy
    # nagród i stanu oraz wcześniejszych kroków, ale nie od jego akcji.
    class DecisionTransformer < T::Nn::Module
      extend Rebuildable

      # Liczba cech wewnątrz sieci.
      attr_reader :hidden_size

      # max_positions: największa liczba tokenów, czyli trzy razy liczba kroków.
      def initialize(state_dim, action_dim, hidden_size: 256, num_layers: 4, num_heads: 4, inner_size: 4 * hidden_size,
                     activation: :relu, max_positions: 1024, resid_dropout: 0.1, attn_dropout: 0.1)
        super('DecisionTransformer')
        unless (hidden_size % num_heads).zero?
          raise ArgumentError, "hidden_size #{hidden_size} is not a multiple of num_heads #{num_heads}"
        end

        @hidden_size = hidden_size
        @max_positions = max_positions
        register_embeddings(state_dim, action_dim)
        @dropout = register_module('dropout', T::Nn::DropoutImpl.new(p: 0.1))
        @blocks = Array.new(num_layers) do |index|
          block = CausalBlock.new(hidden_size, heads: num_heads, inner: inner_size, activation: activation,
                                               resid_dropout: resid_dropout, attn_dropout: attn_dropout)
          block.init_weights(num_layers)
          register_module("block#{index}", block)
        end
        @ln_f = register_module('ln_f', T::Nn::LayerNormImpl.new([hidden_size]))
      end

      def forward(observation, action, return_to_go)
        shape = observation.sizes[0...-1]
        tokens = [@embed_return.forward(return_to_go), @embed_state.forward(observation), @embed_action.forward(action)]
        hidden = T.stack(tokens, -2).reshape([-1, 3 * shape.last, hidden_size])
        check_length(hidden.size(1))
        output = transform(@embed_ln.forward(hidden))
        output.reshape([-1, shape.last, 3, hidden_size]).select(2, 1).reshape(shape + [hidden_size])
      end
      alias call forward

      private

      def register_embeddings(state_dim, action_dim)
        @embed_return = register_module('embed_return', T::Nn::LinearImpl.new(1, hidden_size))
        @embed_state = register_module('embed_state', T::Nn::LinearImpl.new(state_dim, hidden_size))
        @embed_action = register_module('embed_action', T::Nn::LinearImpl.new(action_dim, hidden_size))
        @embed_ln = register_module('embed_ln', T::Nn::LayerNormImpl.new([hidden_size]))
        @positions = register_parameter('positions', T.randn([@max_positions, hidden_size]) * 0.02)
      end

      def transform(tokens)
        hidden = @dropout.forward(tokens + @positions.narrow(0, 0, tokens.size(1)))
        @ln_f.forward(@blocks.inject(hidden) { |value, block| block.forward(value) })
      end

      def check_length(tokens)
        return if tokens <= @max_positions

        raise ArgumentError, "#{tokens / 3} steps need #{tokens} positions, but max_positions is #{@max_positions}"
      end
    end

    # Decision Transformer zwracający akcje, dla DTLoss. Opcje opisuje DecisionTransformer.
    class DTActor < T::Nn::Module
      extend Rebuildable

      def initialize(state_dim, action_dim, **options)
        super('DTActor')
        @transformer = register_module('transformer', DecisionTransformer.new(state_dim, action_dim, **options))
        @action_layer = register_module('action_layer', Modules.orthogonal_linear(@transformer.hidden_size, action_dim))
      end

      def forward(observation, action, return_to_go)
        @action_layer.forward(@transformer.forward(observation, action, return_to_go))
      end
      alias call forward
    end

    # Decision Transformer zwracający średnią i odchylenie akcji, dla OnlineDTLoss (Zheng i in.).
    class OnlineDTActor < T::Nn::Module
      extend Rebuildable

      LOG_STD = [-5.0, 2.0].freeze

      def initialize(state_dim, action_dim, **options)
        super('OnlineDTActor')
        @transformer = register_module('transformer', DecisionTransformer.new(state_dim, action_dim, **options))
        width = @transformer.hidden_size
        @mean = register_module('action_layer_mean', Modules.orthogonal_linear(width, action_dim))
        @log_std = register_module('action_layer_logstd', Modules.orthogonal_linear(width, action_dim))
      end

      def forward(observation, action, return_to_go)
        hidden = @transformer.forward(observation, action, return_to_go)
        low, high = LOG_STD
        log_std = low + ((@log_std.forward(hidden).tanh + 1) * (0.5 * (high - low)))
        [@mean.forward(hidden), log_std.exp]
      end
      alias call forward
    end

    # Używa Decision Transformera w środowisku: z historii kroków wyznacza jedną, następną akcję.
    #
    # Wejścia mają kształt [*wsad, czas, wartości], a ostatnie wpisy są najnowsze. Historia akcji obejmuje akcje
    # wcześniejsze: pod numerem t jest akcja kroku t - 1, jak w wyniku CatFrames. Model widzi inference_context
    # ostatnich kroków, a wcześniejsze są zerowane.
    class DecisionTransformerInferenceWrapper
      include ModuleState

      # Polityka i liczba ostatnich kroków, które otrzymuje.
      attr_reader :policy, :inference_context

      # policy: moduł na TensorDict zapisujący out_action, np. Actor albo ProbabilisticActor.
      def initialize(policy, inference_context: 5, observation: :observation, action: :action,
                     return_to_go: :return_to_go, out_action: :action)
        @policy = policy
        @inference_context = inference_context
        @keys = { observation: observation, action: action, return_to_go: return_to_go }
        @out_action = out_action
      end

      def networks = policy.networks
      def explorations = policy.explorations
      def in_keys = @keys.values
      def out_keys = [@out_action]

      # Zapisuje w słowniku tylko akcję.
      def call(dict)
        history = @keys.values.zip(masked(dict)).to_h
        result = policy.call(TensorDict.new(history, dict.batch_size))
        dict.set(@out_action, result.get(@out_action).select(dict.dim, -1))
      end
      alias forward call

      def deep_copy
        dup.tap { |copy| copy.instance_variable_set(:@policy, Modules.deep_copy(policy)) }
      end

      private

      def masked(dict)
        observation, action, returns = @keys.values.map { |key| dict.get(key) }
        following = T.cat([action.narrow(-2, 1, action.size(-2) - 1), T.zeros_like(action.narrow(-2, 0, 1))], -2)
        [observation, following, returns].map { |tensor| recent(tensor) }
      end

      # Zeruje kroki sprzed inference_context.
      def recent(tensor)
        hidden = tensor.size(-2) - inference_context
        return tensor unless hidden.positive?

        T.cat([T.zeros_like(tensor.narrow(-2, 0, hidden)), tensor.narrow(-2, hidden, inference_context)], -2)
      end
    end

    module_function

    # Warstwa liniowa z wagami ortogonalnymi i zerowym przesunięciem.
    def orthogonal_linear(inputs, outputs)
      init_linear(T::Nn::LinearImpl.new(inputs, outputs)) { |weight| T::Nn::Init.orthogonal_(weight) }
    end

    # Zeruje przesunięcie warstwy, a jej wagi ustawia blokiem.
    def init_linear(layer)
      parameters = layer.named_parameters.to_h { |name, parameter| [name.to_s, parameter] }
      yield parameters.fetch('weight')
      T::Nn::Init.zeros_(parameters.fetch('bias'))
      layer
    end
  end
end
