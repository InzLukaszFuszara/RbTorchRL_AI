# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Wszystkie sieci Dreamer V3 dla podanego środowiska: model świata, polityka i krytyk.
    #
    #   agent = DreamerV3Agent.new(env, observation_key: :pixels, hidden_dim: 128, belief_dim: 256)
    #   env = agent.prepare_env(env)
    #   env.rollout(100, policy: agent.policy)
    #
    # Obserwacja jest wektorem albo obrazem [kanały, wysokość, szerokość], akcja ciągłym wektorem (Bounded) albo numerem
    # (Categorical, OneHot). Obrazy typu uint8 są skalowane w koderze.
    class DreamerV3Agent
      LATENT = %i[state belief].freeze
      NEXT_LATENT = [%i[next state], %i[next belief]].freeze
      private_constant :LATENT, :NEXT_LATENT

      # Części agenta: model świata, polityka, krytyk, sieć trwania epizodu, polityka dla środowiska i środowisko
      # wyobrażone oraz liczba punktów nagrody i wpis obserwacji.
      attr_reader :observation_key, :world_model, :actor, :critic, :continuation, :dream_env, :policy, :num_bins

      # hidden_dim: szerokość warstw. belief_dim: pamięć GRU, podzielna przez num_blocks. depth: liczba warstw głowic.
      # num_bins: punkty, którymi zapisane są nagrody i wartości.
      # image: opcje depth, mults i kernel_size sieci obrazowych.
      def initialize(env, observation_key: :observation, hidden_dim: 256, belief_dim: 512, num_categoricals: 32,
                     num_classes: 32, num_blocks: 8, depth: 2, num_bins: 255, unimix: 0.01, image: {})
        @observation_key = Keys.unravel(observation_key)
        @observation_shape = env.observation_spec[*Array(observation_key)].shape.drop(env.batch_size.size)
        @action = describe_action(env.action_spec, env.batch_size)
        @sizes = { hidden: hidden_dim, belief: belief_dim, state: num_categoricals * num_classes, depth: depth }
        @num_bins = num_bins
        @image = { depth: 16, mults: [2, 3, 4, 4], kernel_size: 5 }.merge(image)
        @num_blocks = num_blocks
        rssm = { hidden_dim: hidden_dim, rnn_hidden_dim: belief_dim, num_categoricals: num_categoricals,
                 num_classes: num_classes, unimix: unimix }
        build_world_model(rssm)
        build_behaviour
      end

      # Dodaje do środowiska stan modelu, a w razie potrzeby zamianę akcji na zakres polityki.
      def prepare_env(env)
        adapter = { index: Envs::OneHotAction, continuous: Envs::ActionScaling }[@action[:type]]
        specs = { state: @sizes[:state], belief: @sizes[:belief], previous_action: @action[:size] }
        primer = Envs::TensorDictPrimer.new(specs.transform_values { |size| Data::Unbounded.new(shape: [size]) })
        Envs::TransformedEnv.new(env, *adapter&.new, Envs::InitTracker.new, primer)
      end

      # Przenosi wszystkie sieci na podane urządzenie, np. 'cuda'.
      def to(device)
        Modules.place(device, world_model, actor, critic)
        self
      end

      # Czy akcja jest dyskretna?
      def discrete? = @action[:type] != :continuous
      # Czy obserwacja jest obrazem?
      def image? = @observation_shape.size == 3

      # Rozmiary wektorów stanu i pamięci.
      def state_dim = @sizes[:state]
      # Liczba cech pamięci modelu.
      def belief_dim = @sizes[:belief]

      private

      def describe_action(spec, batch)
        case spec
        when Data::Bounded then { type: :continuous, size: spec.shape.drop(batch.size).inject(1, :*) }
        when Data::Categorical then { type: :index, size: spec.n }
        when Data::OneHot then { type: :one_hot, size: spec.shape.last }
        else raise ArgumentError, "DreamerV3Agent does not support the action spec #{spec.inspect}"
        end
      end

      def features = @sizes[:state] + @sizes[:belief]
      def wrap(network, inputs, outputs) = TensorDictModule.new(network, in_keys: inputs, out_keys: outputs)

      def head(outputs, **options)
        DreamerV3MLP.new(in_features: features, out_features: outputs, depth: @sizes[:depth],
                         num_cells: @sizes[:hidden], **options)
      end

      def build_world_model(rssm)
        @encoder, encoded = encoder
        @prior = RSSMPriorV3.new(action_dim: @action[:size], recurrent_model: :block_gru, num_blocks: @num_blocks,
                                 **rssm)
        @posterior = RSSMPosteriorV3.new(obs_embed_dim: encoded, use_rms_norm: true, **rssm)
        @reward = head(num_bins, outscale: 0.0)
        ongoing = head(1)
        @world_model = TensorDictSequential.new(
          wrap(@encoder, [Keys.next_key(observation_key)], [%i[next encoded]]), rollout,
          wrap(decoder, NEXT_LATENT, [%i[next reconstruction]]), wrap(@reward, NEXT_LATENT, [%i[next reward_logits]]),
          wrap(ongoing, NEXT_LATENT, [%i[next continue_pred]])
        )
        @continuation = TensorDictSequential.new(wrap(ongoing, LATENT, [:continue_logits]),
                                                 wrap(lambda(&:sigmoid), [:continue_logits], [:continuation]))
      end

      def rollout
        RSSMRolloutV3.new(
          wrap(@prior, [*LATENT, :action], [%i[next prior_logits], *NEXT_LATENT]),
          wrap(@posterior, [%i[next belief], %i[next encoded]], [%i[next posterior_logits], %i[next state]])
        )
      end

      # Koder i liczba cech jego wyniku.
      def encoder
        unless image?
          return [DreamerV3MLP.new(in_features: @observation_shape.last, depth: @sizes[:depth],
                                   num_cells: @sizes[:hidden]), @sizes[:hidden]]
        end

        network = DreamerV3ImageEncoder.new(in_channels: @observation_shape.first, **@image)
        [network, network.output_features(@observation_shape)]
      end

      def decoder
        return head(@observation_shape.last) unless image?

        DreamerV3ImageDecoder.new(in_features: features, image_shape: @observation_shape, num_blocks: 1, **@image)
      end

      def build_behaviour
        @actor = discrete? ? discrete_actor : continuous_actor
        @critic = scalar(head(num_bins, outscale: 0.0), :state_value)
        @dream_env = make_dream_env
        # Stan modelu powstaje z obserwacji i poprzedniej akcji, a do następnego kroku przechodzi we wpisie :next.
        carry = ->(state, belief, action) { [state, belief, action.to(belief.dtype)] }
        @policy = TensorDictSequential.new(
          wrap(@encoder, [observation_key], [:encoded_latents]), RSSMStateEstimatorV3.new(@prior, @posterior), actor,
          wrap(carry, [*LATENT, :action], [*NEXT_LATENT, %i[next previous_action]])
        )
      end

      def network_options
        { in_features: features, out_features: @action[:size], depth: @sizes[:depth], num_cells: @sizes[:hidden] }
      end

      def discrete_actor
        ProbabilisticActor.new(wrap(DreamerV3DiscreteActor.new(**network_options), LATENT, [:logits]),
                               in_keys: [:logits], distribution_class: Distributions::OneHotCategorical)
      end

      def continuous_actor
        ProbabilisticActor.new(wrap(DreamerV3Actor.new(**network_options), LATENT, %i[loc scale]),
                               in_keys: %i[loc scale], distribution_class: Distributions::IndependentNormal)
      end

      # Wartość zapisana logitami i odczytana jako liczba.
      def scalar(network, name)
        logits = :"#{name}_logits"
        TensorDictSequential.new(wrap(network, LATENT, [logits]), wrap(SymExpTwoHot.new(num_bins), [logits], [name]))
      end

      def make_dream_env
        latent = Data::Composite.new(LATENT.to_h { |key| [key, Data::Unbounded.new(shape: [@sizes[key]])] })
        transition = wrap(@prior, [*LATENT, :action], [:prior_logits, *LATENT])
        Envs::ModelBasedEnv.new(WorldModelWrapper.new(transition, scalar(@reward, :reward)),
                                observation_spec: latent, action_spec: Data::Unbounded.new(shape: [@action[:size]]))
      end
    end
  end
end
