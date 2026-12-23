# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Model świata z osobnymi częściami: koder obserwacji, przejście między stanami i nagroda.
    #
    # Części to moduły na TensorDict. call wykonuje wszystkie, encode samo kodowanie, a step krok bez kodowania.
    class WorldModel < TensorDictSequential
      # Części modelu; done_head i decoder mogą być nil.
      attr_reader :encoder, :dynamics, :reward_head, :done_head, :decoder

      # done_head: przewiduje koniec epizodu, a decoder odtwarza obserwację; obie części są opcjonalne.
      def initialize(encoder, dynamics, reward_head, done_head: nil, decoder: nil)
        super([encoder, dynamics, reward_head, done_head, decoder].compact)
        @encoder = encoder
        @dynamics = dynamics
        @reward_head = reward_head
        @done_head = done_head
        @decoder = decoder
      end

      # Zapisuje stan ukryty obserwacji.
      def encode(dict) = encoder.call(dict)
      def step(dict) = modules.drop(1).inject(dict) { |result, item| item.call(result) }

      # Odtwarza obserwację ze stanu ukrytego.
      def decode(dict)
        raise ArgumentError, 'This world model has no decoder' unless decoder

        decoder.call(dict)
      end

      def deep_copy
        encoder, dynamics, reward_head, done_head, decoder =
          [self.encoder, self.dynamics, self.reward_head, self.done_head, self.decoder].map do |part|
            part && Modules.deep_copy(part)
          end
        self.class.new(encoder, dynamics, reward_head, done_head: done_head, decoder: decoder)
      end
    end

    # Dzieli cechy na grupy po dim i w każdej stosuje softmax, dzięki czemu stan TD-MPC2 nie rośnie bez ograniczeń.
    class SimplicialNormalization < T::Nn::Module
      extend Rebuildable

      def initialize(dim)
        super('SimplicialNormalization')
        raise ArgumentError, "dim must be positive, got #{dim}" unless dim.positive?

        @dim = dim
      end

      def forward(input)
        unless (input.size(-1) % @dim).zero?
          raise ArgumentError, "The last dimension must be divisible by #{@dim}, got #{input.size(-1)}"
        end

        T.softmax(input.reshape(input.sizes[0...-1] + [-1, @dim]), -1).flatten(-2)
      end
      alias call forward
    end

    # Polityka TD-MPC2: z logarytmem odchylenia ograniczonym do log_std_range i akcją przekształconą przez tanh.
    #
    # Wyniki: akcja, średnia, logarytm odchylenia, entropia i entropia przeskalowana liczbą wymiarów akcji.
    class TdMpc2Policy < T::Nn::Module
      extend Rebuildable

      HALF_LOG_TWO_PI = Math.log(2 * Math::PI) / 2
      private_constant :HALF_LOG_TWO_PI

      # network zwraca dla każdego wymiaru akcji średnią i odchylenie przed ograniczeniem.
      def initialize(network, log_std_range: [-10.0, 2.0])
        super('TdMpc2Policy')
        @network = register_module('network', network)
        @low, high = log_std_range
        @span = high - @low
      end

      def forward(latent)
        mean, raw = @network.forward(latent).chunk(2, -1)
        log_std = ((raw.tanh + 1) * 0.5 * @span) + @low
        noise = T.randn_like(mean)
        log_prob = ((noise.square * -0.5) - log_std - HALF_LOG_TWO_PI).sum([-1], true)
        action = (mean + (noise * log_std.exp)).tanh
        correction = (T.relu(1 - action.square) + 1e-6).log.sum([-1], true)
        [action, mean.tanh, log_std, correction - log_prob, log_prob * -mean.size(-1)]
      end
      alias call forward
    end

    # Zespół sieci wartości akcji TD-MPC2 z sieciami docelowymi. Każda sieć zwraca logity dla SymlogTwoHot.
    #
    # Metody logits i value mają opcję source: :online liczy gradient wag, :detached tylko gradient wejść,
    # a :target używa sieci docelowych.
    class TdMpc2QEnsemble
      include ModuleState

      # Sieci docelowe zawsze pracują w trybie eval.
      class TargetNetworks
        include ModuleState

        attr_reader :networks

        def initialize(networks)
          @networks = networks.map { |network| Modules.deep_copy(network) }
          parameters.each { |parameter| parameter.set_requires_grad(false) }
          self.eval
        end
      end
      private_constant :TargetNetworks

      # Sieci docelowe i zapis wartości dwoma punktami.
      attr_reader :networks, :target, :codec

      # codec: SymlogTwoHot, z którego punktami związane są logity.
      def initialize(networks, codec: SymlogTwoHot.new)
        raise ArgumentError, 'TdMpc2QEnsemble needs at least two networks' if networks.size < 2

        @networks = networks
        @codec = codec
        @target = TargetNetworks.new(networks)
      end

      # Przenosi też sieci docelowe.
      def to(device)
        target.to(device)
        super
      end

      def in_keys = %i[latent action]
      def out_keys = [:q_logits]

      # Zapisuje logity wszystkich sieci: [*wsad, liczba sieci, num_bins].
      def call(dict) = dict.set(:q_logits, logits(dict.get(:latent), dict.get(:action)))
      alias forward call

      # Logity wartości akcji, o kształcie [*wsad, liczba sieci, num_bins].
      def logits(latent, action, source: :online)
        input = T.cat([latent, action], -1)
        T.stack(evaluate(networks_of(source), source, input), -2)
      end

      # Mniejsza (:min) albo średnia (:mean) z wartości dwóch losowo wybranych sieci, o kształcie [*wsad, 1].
      def value(latent, action, reduction:, source: :online)
        unless %i[min mean].include?(reduction)
          raise ArgumentError, "Unknown reduction #{reduction.inspect}, expected :min or :mean"
        end

        chosen = networks_of(source).values_at(*Ops.to_a(T.randperm(networks.size)).first(2))
        first, second = evaluate(chosen, source, T.cat([latent, action], -1)).map { |item| codec.decode(item) }
        reduction == :min ? T.minimum(first, second) : (first + second) / 2
      end

      private

      def networks_of(source)
        case source
        when :online, :detached then networks
        when :target then target.networks
        else raise ArgumentError, "Unknown source #{source.inspect}, expected :online, :detached or :target"
        end
      end

      def evaluate(chosen, source, input)
        run = -> { chosen.map { |network| network.forward(input) } }
        source == :detached ? Modules.hold_out(chosen.flat_map(&:parameters), &run) : run.call
      end
    end

    # Warstwy sieci TD-MPC2. Kilka wejść łączy wzdłuż ostatniego wymiaru.
    class JoinedSequential < Sequential
      def forward(*inputs) = super(inputs.size == 1 ? inputs.first : T.cat(inputs, -1))
      alias call forward
    end
    private_constant :JoinedSequential

    # Buduje sieci TD-MPC2 (Hansen i in.) o wielkościach z artykułu.
    #
    #   sizes = { latent_dim: 128, mlp_dim: 256 }
    #   world_model = TdMpc2.world_model(observation_dim: 3, action_dim: 1, **sizes)
    #   policy = TdMpc2.policy(action_dim: 1, **sizes)
    #   q_ensemble = TdMpc2.q_ensemble(action_dim: 1, **sizes)
    module TdMpc2
      module_function

      # encoder_dim i encoder_depth: szerokość i liczba warstw ukrytych kodera. simnorm_dim dzieli latent_dim.
      def world_model(observation_dim:, action_dim:, latent_dim: 512, mlp_dim: 512, encoder_dim: 256,
                      encoder_depth: 1, simnorm_dim: 8, num_bins: 101)
        joint = latent_dim + action_dim
        encoder = network(observation_dim, [encoder_dim] * encoder_depth, latent_dim, simnorm_dim: simnorm_dim)
        dynamics = network(joint, [mlp_dim] * 2, latent_dim, simnorm_dim: simnorm_dim)
        reward = network(joint, [mlp_dim] * 2, num_bins, zero_output: true)
        inputs = %i[latent action]
        WorldModel.new(TensorDictModule.new(encoder, in_keys: [:observation], out_keys: [:latent]),
                       TensorDictModule.new(dynamics, in_keys: inputs, out_keys: [%i[next latent]]),
                       TensorDictModule.new(reward, in_keys: inputs, out_keys: [%i[next reward_logits]]))
      end

      # Sieć polityki dla stanu o latent_dim cechach.
      def policy(action_dim:, latent_dim: 512, mlp_dim: 512, log_std_range: [-10.0, 2.0])
        net = TdMpc2Policy.new(network(latent_dim, [mlp_dim] * 2, 2 * action_dim), log_std_range: log_std_range)
        TensorDictModule.new(net, in_keys: [:latent], out_keys: %i[action mean log_std entropy scaled_entropy])
      end

      # Zespół num_q sieci wartości akcji.
      def q_ensemble(action_dim:, latent_dim: 512, mlp_dim: 512, num_q: 5, num_bins: 101, vmin: -10.0, vmax: 10.0,
                     dropout: 0.01)
        networks = Array.new(num_q) do
          network(latent_dim + action_dim, [mlp_dim] * 2, num_bins, dropout: dropout, zero_output: true)
        end
        TdMpc2QEnsemble.new(networks, codec: SymlogTwoHot.new(num_bins: num_bins, vmin: vmin, vmax: vmax))
      end

      # Perceptron z LayerNorm i aktywacją Mish. simnorm_dim: normalizuje wynik. dropout działa po pierwszej warstwie.
      def network(in_features, hidden, out_features, simnorm_dim: nil, dropout: 0.0, zero_output: false)
        layers = [in_features, *hidden].each_cons(2).with_index.flat_map do |(from, to), index|
          [linear(from, to), (T::Nn::DropoutImpl.new(p: dropout) if index.zero? && dropout.positive?),
           T::Nn::LayerNormImpl.new([to]), T::Nn::MishImpl.new]
        end
        layers << linear(hidden.last || in_features, out_features, std: zero_output ? 0.0 : 0.02)
        layers.push(T::Nn::LayerNormImpl.new([out_features]), SimplicialNormalization.new(simnorm_dim)) if simnorm_dim
        JoinedSequential.new(*layers.compact)
      end

      def linear(in_features, out_features, std: 0.02)
        T::Nn::LinearImpl.new(in_features, out_features).tap do |layer|
          weight, bias = layer.named_parameters.values_at('weight', 'bias')
          T::NoGradGuard.new do
            weight.copy_(T.randn(weight.sizes, device: weight.device) * std)
            bias.zero_
          end
        end
      end
      private_class_method :linear
    end
  end
end
