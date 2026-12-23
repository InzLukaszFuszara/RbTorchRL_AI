# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Wspólne elementy sieci Dreamer V3: warstwa liniowa, normalizacja RMS i aktywacja SiLU.
    module DreamerV3Layers
      NORM_EPS = 1e-4

      module_function

      # Wagi z obciętego rozkładu normalnego, jak w Dreamer V3, w miejscu.
      def initialize_weight(weight, in_features)
        limit = Math.erf(Math.sqrt(2))
        noise = ((T.rand(weight.sizes, device: weight.device) * 2) - 1) * limit
        T::NoGradGuard.new { weight.copy_(noise.erfinv * (Math.sqrt(2) * 1.1368 / Math.sqrt(in_features))) }
      end

      # scale: mnożnik początkowych wag. Zero sprawia, że sieć zaczyna od wyniku 0.
      def linear(in_features, out_features, scale: 1.0)
        T::Nn::LinearImpl.new(in_features, out_features).tap do |layer|
          weight, bias = layer.named_parameters.values_at('weight', 'bias')
          initialize_weight(weight, in_features)
          T::NoGradGuard.new do
            weight.mul_(scale)
            bias.zero_
          end
        end
      end

      # Warstwa splotowa albo transponowana o krokach 2 i nieparzystym boku filtra.
      def convolution(type, from, size, **options)
        width = options.delete(:kernel_size)
        type.new(from, size, width, stride: 2, padding: width / 2, **options).tap do |layer|
          weight, bias = layer.named_parameters.values_at('weight', 'bias')
          initialize_weight(weight, from * width * width)
          T::NoGradGuard.new { bias.zero_ }
        end
      end

      # depth bloków o szerokości width.
      def blocks(in_features, width, depth)
        Array.new(depth) do |index|
          [linear(index.zero? ? in_features : width, width), RMSNorm.new(width, eps: NORM_EPS), T::Nn::SiLUImpl.new]
        end.flatten
      end
    end
    private_constant :DreamerV3Layers

    # Dzieli wejście przez pierwiastek średniej kwadratów cech i mnoży przez uczone wagi.
    class RMSNorm < T::Nn::Module
      extend Rebuildable

      def initialize(features, eps: 1e-4)
        super('RMSNorm')
        @weight = register_parameter('weight', T.ones([features]))
        @eps = eps
      end

      def forward(input) = input * (input.square.mean([-1], true) + @eps).rsqrt * @weight
      alias call forward
    end

    # Warstwa liniowa podzielona na niezależne bloki cech.
    class BlockLinear < T::Nn::Module
      extend Rebuildable

      def initialize(in_features, out_features, num_blocks)
        super('BlockLinear')
        unless [in_features, out_features].all? { |size| (size % num_blocks).zero? }
          raise ArgumentError, "Features must be divisible by num_blocks, got #{in_features}, #{out_features} " \
                               "and #{num_blocks}"
        end

        @weight = register_parameter('weight', T.empty([num_blocks, in_features / num_blocks,
                                                        out_features / num_blocks]))
        @bias = register_parameter('bias', T.zeros([out_features]))
        DreamerV3Layers.initialize_weight(@weight, in_features)
      end

      def forward(input)
        output = T.bmm(input.reshape([-1, *@weight.sizes.first(2)]).transpose(0, 1), @weight).transpose(0, 1)
        output.reshape(input.sizes[0...-1] + [@bias.size(0)]) + @bias
      end
      alias call forward
    end

    # Perceptron Dreamer V3 z normalizacją RMS. Kilka wejść łączy wzdłuż ostatniego wymiaru.
    #
    # out_features: nil pomija ostatnią warstwę. outscale: mnożnik jej początkowych wag, 0 dla głowic nagrody i krytyka.
    class DreamerV3MLP < T::Nn::Module
      extend Rebuildable

      def initialize(in_features:, out_features: nil, depth: 3, num_cells: 1024, outscale: 1.0)
        super('DreamerV3MLP')
        layers = DreamerV3Layers.blocks(in_features, num_cells, depth)
        width = depth.zero? ? in_features : num_cells
        layers << DreamerV3Layers.linear(width, out_features, scale: outscale) if out_features
        @model = register_module('model', Sequential.new(*layers))
      end

      def forward(*inputs) = @model.forward(inputs.size == 1 ? inputs.first : T.cat(inputs, -1))
      alias call forward
    end

    # Komórka GRU modelu Dreamer V3: pamięć jest podzielona na bloki, a każdy blok widzi wszystkie wejścia.
    class DreamerV3BlockGRU < T::Nn::Module
      extend Rebuildable

      # belief_dim: długość pamięci, podzielna przez num_blocks. hidden_dim: szerokość warstw wejściowych. num_layers:
      # liczba warstw blokowych.
      def initialize(state_dim:, action_dim:, hidden_dim:, belief_dim:, num_blocks: 8, num_layers: 1)
        super('DreamerV3BlockGRU')
        @num_blocks = num_blocks
        @projections = { belief: belief_dim, state: state_dim, action: action_dim }.map do |name, size|
          register_module("#{name}_projection", Sequential.new(*DreamerV3Layers.blocks(size, hidden_dim, 1)))
        end
        layers = Array.new(num_layers) do |index|
          size = index.zero? ? belief_dim + (3 * hidden_dim * num_blocks) : belief_dim
          [BlockLinear.new(size, belief_dim, num_blocks), RMSNorm.new(belief_dim), T::Nn::SiLUImpl.new]
        end
        @hidden_layers = register_module('hidden_layers', Sequential.new(*layers.flatten))
        @gates = register_module('gates', BlockLinear.new(belief_dim, 3 * belief_dim, num_blocks))
      end

      def forward(state, belief, action)
        action = action.to(belief.dtype)
        action /= action.detach.abs.clamp_min(1)
        features = T.cat(@projections.zip([belief, state, action]).map { |layer, input| layer.forward(input) }, -1)
        reset, candidate, update = gates(features, belief)
        candidate = (reset.sigmoid * candidate).tanh
        update = (update - 1).sigmoid
        (update * candidate) + ((1 - update) * belief)
      end
      alias call forward

      private

      def gates(features, belief)
        batch = belief.sizes[0...-1]
        repeated = features.unsqueeze(-2).expand(batch + [@num_blocks, features.size(-1)])
        hidden = T.cat([belief.reshape(batch + [@num_blocks, -1]), repeated], -1).flatten(-2)
        values = @gates.forward(@hidden_layers.forward(hidden)).reshape(batch + [@num_blocks, 3, -1])
        values.unbind(-2).map { |gate| gate.flatten(-2) }
      end
    end

    # Zwykła komórka GRU poprzedzona warstwą łączącą stan z akcją.
    class ProjectedGRU < T::Nn::Module
      extend Rebuildable

      def initialize(state_dim:, action_dim:, hidden_dim:, belief_dim:)
        super('ProjectedGRU')
        @rnn = register_module('rnn', T::Nn::GRUCellImpl.new(hidden_dim, belief_dim))
        @projector = register_module('projector', T::Nn::LinearImpl.new(state_dim + action_dim, hidden_dim))
      end

      def forward(state, belief, action)
        input = T.silu(@projector.forward(T.cat([state, action], -1)))
        flat = @rnn.forward(input.reshape([-1, input.size(-1)]), belief.reshape([-1, belief.size(-1)]))
        flat.reshape(belief.sizes)
      end
      alias call forward
    end
    private_constant :ProjectedGRU

    # Stan złożony z num_categoricals zmiennych, z których każda przyjmuje jedną z num_classes wartości.
    module CategoricalState
      # Rozkład z domieszką unimix rozkładu jednostajnego, dzięki której żadne prawdopodobieństwo nie jest zerem.
      def self.probabilities(logits, unimix)
        probabilities = T.softmax(logits, -1)
        unimix.zero? ? probabilities : (probabilities * (1 - unimix)) + (unimix / logits.size(-1))
      end

      # Próbka one-hot, przez którą gradient przechodzi jak przez prawdopodobieństwa.
      def self.sample(logits, unimix)
        probabilities = probabilities(logits, unimix)
        drawn = T.rand(probabilities.sizes[0...-1],
                       device: probabilities.device).unsqueeze(-1).gt(probabilities.detach.cumsum(-1))
        index = drawn.to(:int64).sum([-1], true).clamp_max(logits.size(-1) - 1)
        one_hot = T.zeros_like(probabilities).scatter(-1, index, 1.0)
        probabilities + (one_hot - probabilities).detach
      end

      # Zwraca unimix albo zgłasza błąd, gdy nie mieści się w [0, 1).
      def self.check_unimix(unimix)
        return unimix if unimix >= 0 && unimix < 1

        raise ArgumentError, "unimix must be in [0, 1), got #{unimix}"
      end

      private

      def categorical(flat) = flat.reshape(flat.sizes[0...-1] + @shape)
      def draw(logits) = CategoricalState.sample(logits, @unimix).flatten(-2)
    end

    # Krok modelu Dreamer V3 bez obserwacji: ze stanu, pamięci i akcji przewiduje rozkład następnego stanu.
    #
    # Wyniki: logity [num_categoricals, num_classes], wylosowany stan o num_categoricals * num_classes cechach
    # i nowa pamięć (belief).
    class RSSMPriorV3 < T::Nn::Module
      extend Rebuildable
      include CategoricalState

      # recurrent_model: :gru albo :block_gru, czyli komórka z artykułu, której dotyczą num_blocks, num_layers
      # i prior_num_layers.
      def initialize(action_dim:, hidden_dim: 512, rnn_hidden_dim: 512, num_categoricals: 32, num_classes: 32,
                     recurrent_model: :gru, num_blocks: 8, num_layers: 1, prior_num_layers: 2, unimix: 0.0)
        super('RSSMPriorV3')
        @shape = [num_categoricals, num_classes]
        @unimix = CategoricalState.check_unimix(unimix)
        sizes = { state_dim: num_categoricals * num_classes, action_dim: action_dim, hidden_dim: hidden_dim,
                  belief_dim: rnn_hidden_dim }
        rnn, layers = case recurrent_model
                      when :gru then plain_layers(**sizes)
                      when :block_gru then block_layers(num_blocks, num_layers, prior_num_layers, **sizes)
                      else raise ArgumentError, "Unknown recurrent model #{recurrent_model.inspect}"
                      end
        @rnn = register_module('rnn', rnn)
        @projector = register_module('rnn_to_prior_projector', Sequential.new(*layers))
      end

      def forward(state, belief, action)
        belief = update_belief(state, belief, action)
        logits = categorical(@projector.forward(belief))
        [logits, draw(logits), belief]
      end
      alias call forward

      # Sama nowa pamięć, bez przewidywania stanu.
      def update_belief(state, belief, action) = @rnn.forward(state, belief, action.to(belief.dtype))

      private

      # Komórka i warstwy, które z pamięci wyznaczają logity.
      def plain_layers(**sizes)
        width, belief, state = sizes.values_at(:hidden_dim, :belief_dim, :state_dim)
        [ProjectedGRU.new(**sizes),
         [T::Nn::LinearImpl.new(belief, width), T::Nn::SiLUImpl.new, T::Nn::LinearImpl.new(width, state)]]
      end

      def block_layers(num_blocks, num_layers, depth, **sizes)
        [DreamerV3BlockGRU.new(num_blocks: num_blocks, num_layers: num_layers, **sizes),
         [DreamerV3MLP.new(in_features: sizes[:belief_dim], out_features: sizes[:state_dim], depth: depth,
                           num_cells: sizes[:hidden_dim])]]
      end
    end

    # Rozkład stanu Dreamer V3 na podstawie pamięci i zakodowanej obserwacji. Wyniki: logity i wylosowany stan.
    class RSSMPosteriorV3 < T::Nn::Module
      extend Rebuildable
      include CategoricalState

      # use_rms_norm: num_layers warstw z normalizacją RMS, jak w artykule, zamiast jednej zwykłej.
      def initialize(obs_embed_dim:, hidden_dim: 512, rnn_hidden_dim: 512, num_categoricals: 32, num_classes: 32,
                     use_rms_norm: false, num_layers: 1, unimix: 0.0)
        super('RSSMPosteriorV3')
        @shape = [num_categoricals, num_classes]
        @unimix = CategoricalState.check_unimix(unimix)
        sizes = { in_features: rnn_hidden_dim + obs_embed_dim, out_features: num_categoricals * num_classes }
        network = if use_rms_norm
                    DreamerV3MLP.new(**sizes, depth: num_layers, num_cells: hidden_dim)
                  else
                    MLP.new(**sizes, num_cells: [hidden_dim], activation: :silu)
                  end
        @projector = register_module('obs_rnn_to_post_projector', network)
      end

      def forward(belief, obs_embedding)
        logits = categorical(@projector.forward(T.cat([belief, obs_embedding], -1)))
        [logits, draw(logits)]
      end
      alias call forward
    end

    # Przechodzi model Dreamer V3 po sekwencji obserwacji, która może zawierać granice epizodów.
    #
    # Tam, gdzie reset_key ma wartość true, stan, pamięć i akcja są zerowane. Akcja z takiego kroku nie jest więc
    # używana: krok powinien opisywać dotarcie do obserwacji [:next, ...] za pomocą poprzedniej akcji, a pierwsza
    # obserwacja epizodu jest wtedy w kroku z is_init. Układ danych pokazuje examples/dreamer_pendulum.rb.
    # Bez wpisu reset_key działa jak RSSMRollout.
    class RSSMRolloutV3 < RSSMRollout
      def initialize(*modules, reset_key: :is_init, action_key: :action)
        super(*modules)
        @reset_key = reset_key
        @action_key = action_key
      end

      private

      def prepare(step)
        reset = step.get(@reset_key, nil)
        return step unless reset

        [:state, :belief, @action_key].each do |key|
          value = step.get(key)
          step.set(key, value * ~reset.reshape(step.batch_size + [1]))
        end
        step
      end
    end

    # Stan modelu Dreamer V3 w czasie działania w środowisku: łączy poprzedni stan i akcję z bieżącą obserwacją.
    #
    # Umieszcza się go w polityce między koderem obserwacji a aktorem. Wpisy :state, :belief i :previous_action
    # dodaje na początku epizodu TensorDictPrimer, a polityka przekazuje je dalej w :next.
    class RSSMStateEstimatorV3
      include ModuleState

      attr_reader :networks, :in_keys, :out_keys

      def initialize(prior, posterior, in_keys: %i[state belief previous_action encoded_latents is_init],
                     out_keys: %i[state belief])
        unless in_keys.size == 5 && out_keys.size == 2
          raise ArgumentError, 'RSSMStateEstimatorV3 needs five in_keys and two out_keys'
        end

        @networks = [prior, posterior]
        @in_keys = Keys.list(in_keys)
        @out_keys = Keys.list(out_keys)
      end

      def call(dict)
        *carried, embedding, reset = in_keys.map { |key| dict.get(key) }
        keep = ~reset.reshape(dict.batch_size + [1])
        prior, posterior = networks
        belief = prior.update_belief(*carried.map { |value| value * keep })
        _, state = posterior.forward(belief, embedding)
        out_keys.zip([state, belief]) { |key, value| dict.set(key, value) }
        dict
      end
      alias forward call
    end

    # Polityka Dreamer V3 dla akcji ciągłych z [-1, 1]: średnia i odchylenie rozkładu normalnego.
    class DreamerV3Actor < T::Nn::Module
      extend Rebuildable

      # in_features: łączna liczba cech stanu i pamięci.
      def initialize(in_features:, out_features:, depth: 3, num_cells: 1024, min_std: 0.1, max_std: 1.0)
        super('DreamerV3Actor')
        @network = register_module('network', DreamerV3MLP.new(in_features: in_features, depth: depth,
                                                               out_features: 2 * out_features, num_cells: num_cells,
                                                               outscale: 0.01))
        @range = [min_std, max_std - min_std]
      end

      def forward(state, belief)
        mean, raw = @network.forward(state, belief).chunk(2, -1)
        [mean.tanh, ((raw + 2).sigmoid * @range.last) + @range.first]
      end
      alias call forward
    end
  end
end
