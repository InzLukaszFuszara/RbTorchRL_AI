# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Koder obrazu dla modelu Dreamer: sploty 4x4 z krokiem 2 i podwajaną liczbą kanałów.
    class ObsEncoder < ConvNet
      # channels: liczba kanałów po pierwszym splocie. num_layers: liczba splotów.
      def initialize(in_channels:, channels: 32, num_layers: 4)
        super(in_channels: in_channels, num_cells: Array.new(num_layers) { |index| channels * (2**index) },
              kernel_sizes: 4, strides: 2, activation: :relu)
      end
    end

    # Dekoder obrazu dla modelu Dreamer: sploty transponowane z krokiem 2. Wejścia to stan i pamięć modelu.
    #
    # Przy domyślnych ustawieniach wynik ma wymiary [out_channels, 64, 64]. latent_dim to łączna liczba cech wejść.
    class ObsDecoder < T::Nn::Module
      extend Rebuildable

      # channels: liczba kanałów przed ostatnim splotem. kernel_sizes: boki filtrów kolejnych splotów.
      def initialize(latent_dim:, channels: 32, out_channels: 3, kernel_sizes: [5, 5, 6, 6])
        super('ObsDecoder')
        width = channels * 32
        @state_to_latent = register_module('state_to_latent', T::Nn::LinearImpl.new(latent_dim, width))
        hidden = Array.new(kernel_sizes.size - 1) { |index| channels * (2**index) }.reverse
        layers = [width, *hidden, out_channels].each_cons(2).zip(kernel_sizes).flat_map do |(from, to), size|
          [T::Nn::ConvTranspose2dImpl.new(from, to, size, stride: 2), T::Nn::ReLUImpl.new]
        end
        @decoder = register_module('decoder', T::Nn::Sequential.new(*layers[0...-1]))
      end

      def forward(state, belief)
        latent = @state_to_latent.forward(T.cat([state, belief], -1)).relu
        image = @decoder.forward(latent.reshape([-1, latent.size(-1), 1, 1]))
        image.reshape(latent.sizes[0...-1] + image.sizes.last(3))
      end
      alias call forward
    end

    # Krok modelu RSSM bez obserwacji: ze stanu, pamięci i akcji przewiduje rozkład następnego stanu.
    #
    # Wyniki: średnia, odchylenie, wylosowany stan i nowa pamięć (belief).
    class RSSMPrior < T::Nn::Module
      extend Rebuildable

      # state_dim: długość stanu. rnn_hidden_dim: długość pamięci. scale_lb: najmniejsze odchylenie.
      def initialize(action_dim:, state_dim: 30, hidden_dim: 200, rnn_hidden_dim: 200, scale_lb: 0.1)
        super('RSSMPrior')
        @rnn = register_module('rnn', T::Nn::GRUCellImpl.new(hidden_dim, rnn_hidden_dim))
        @projector = register_module('action_state_projector',
                                     T::Nn::LinearImpl.new(state_dim + action_dim, hidden_dim))
        @prior = register_module('rnn_to_prior_projector',
                                 GaussianHead.new(rnn_hidden_dim, hidden_dim, state_dim, scale_lb))
      end

      def forward(state, belief, action)
        input = T.elu(@projector.forward(T.cat([state, action], -1)))
        batch = input.sizes[0...-1]
        belief = @rnn.forward(input.reshape([-1, input.size(-1)]), belief.reshape([-1, belief.size(-1)]))
        belief = belief.reshape(batch + [belief.size(-1)])
        [*@prior.forward(belief), belief]
      end
      alias call forward
    end

    # Poprawia stan przewidziany przez RSSMPrior na podstawie pamięci i zakodowanej obserwacji.
    #
    # Wyniki: średnia, odchylenie i wylosowany stan.
    class RSSMPosterior < T::Nn::Module
      extend Rebuildable

      # obs_embed_dim: liczba cech zakodowanej obserwacji. Pozostałe opcje jak w RSSMPrior.
      def initialize(obs_embed_dim:, state_dim: 30, hidden_dim: 200, rnn_hidden_dim: 200, scale_lb: 0.1)
        super('RSSMPosterior')
        @posterior = register_module('obs_rnn_to_post_projector',
                                     GaussianHead.new(rnn_hidden_dim + obs_embed_dim, hidden_dim, state_dim, scale_lb))
      end

      def forward(belief, obs_embedding) = @posterior.forward(T.cat([belief, obs_embedding], -1))
      alias call forward
    end

    # Dwie warstwy zwracające średnią, odchylenie i próbkę rozkładu normalnego.
    class GaussianHead < T::Nn::Module
      extend Rebuildable

      def initialize(in_features, hidden_dim, out_features, scale_lb)
        super('GaussianHead')
        @layers = register_module('layers', MLP.new(in_features: in_features, out_features: 2 * out_features,
                                                    num_cells: [hidden_dim], activation: :elu))
        @extractor = NormalParamExtractor.new(scale_mapping: :softplus, scale_lb: scale_lb)
      end

      def forward(input)
        mean, std = @extractor.forward(@layers.forward(input))
        [mean, std, mean + (T.randn_like(std) * std)]
      end
      alias call forward
    end
    private_constant :GaussianHead

    # Przechodzi model RSSM po sekwencji obserwacji. Czas jest ostatnim wymiarem wsadu.
    #
    # rssm_prior i rssm_posterior to moduły na TensorDict, które zapisują m.in. [:next, :belief] i [:next, :state].
    # Każdy krok zaczyna od stanu i pamięci poprzedniego, a pierwszy od wpisów :state i :belief słownika.
    # Tak jak TorchRL nie uwzględnia granic epizodów, więc podawaj fragmenty jednej trajektorii.
    class RSSMRollout < TensorDictSequential
      def call(dict)
        time = dict.dim - 1
        carried = nil
        steps = dict.unbind(time).map do |step|
          step.update(carried) if carried
          result = super(prepare(step))
          carried = result.get(:next).select(:state, :belief)
          result
        end
        TensorDict.stack(steps, time)
      end
      alias forward call

      private

      # Zmienia słownik kroku przed wywołaniem modułów.
      def prepare(step) = step
    end

    # Model świata z dwóch części: WorldModelWrapper.new(przejście między stanami, nagroda).
    class WorldModelWrapper < TensorDictSequential
      # Przejście między stanami.
      def transition_model = modules.first
      # Moduł nagrody.
      def reward_model = modules.last
    end

    # Polityka modelu Dreamer: parametry rozkładu akcji na podstawie stanu i pamięci modelu.
    class DreamerActor < T::Nn::Module
      extend Rebuildable

      # in_features: łączna liczba cech stanu i pamięci. std_bias: odchylenie na początku uczenia.
      def initialize(in_features:, out_features:, depth: 4, num_cells: 200, activation: :elu, std_bias: 5.0,
                     std_min_val: 1e-4)
        super('DreamerActor')
        @backbone = register_module('backbone', MLP.new(in_features: in_features, out_features: 2 * out_features,
                                                        num_cells: num_cells, depth: depth, activation: activation))
        shift = Math.log(Math.exp(std_bias - std_min_val) - 1)
        @extractor = NormalParamExtractor.new(scale_mapping: ->(raw) { T.softplus(raw + shift) + std_min_val })
      end

      def forward(state, belief) = @extractor.forward(@backbone.forward(state, belief))
      alias call forward
    end
  end
end
