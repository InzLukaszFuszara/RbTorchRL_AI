# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Podstawowa strata PPO: przewaga ważona ilorazem prawdopodobieństw nowej i starej polityki.
    #
    # Słownik musi zawierać :action_log_prob (ProbabilisticActor z return_log_prob: true).
    class PPOLoss < PolicyGradientLoss
      # normalize_advantage: standaryzuje przewagę w partii, osobno dla wymiarów normalize_advantage_exclude_dims.
      def initialize(actor_network, critic_network, normalize_advantage: false, normalize_advantage_exclude_dims: [],
                     **options)
        super(actor_network, critic_network, **options)
        @normalize_advantage = normalize_advantage
        @exclude_dims = normalize_advantage_exclude_dims
      end

      def call(dict)
        dict = with_advantage(dict)
        distribution, log_prob = evaluate_actions(dict)
        log_weight = log_prob - dict.get(tensor_keys[:sample_log_prob]).unsqueeze(-1)
        entries = { kl_approx: -log_weight.detach.mean, **entropy_entries(distribution), **critic_entries(dict) }
        output(**objective_entries(dict, distribution, log_weight), **entries)
      end

      private

      # Wpis :loss_objective i miary danego wariantu.
      def objective_entries(dict, _distribution, log_weight)
        { loss_objective: reduce(-log_weight.exp * advantage(dict)) }
      end

      def advantage(dict)
        value = dict.get(tensor_keys[:advantage])
        return value unless @normalize_advantage && value.numel > 1

        Objectives.standardize(value, exclude_dims: @exclude_dims)
      end
    end

    # PPO z obcinaniem ilorazu do przedziału [1 - clip_epsilon, 1 + clip_epsilon].
    class ClipPPOLoss < PPOLoss
      # Największa zmiana ilorazu prawdopodobieństw.
      attr_accessor :clip_epsilon

      def initialize(actor_network, critic_network, clip_epsilon: 0.2, **options)
        super(actor_network, critic_network, **options)
        @clip_epsilon = clip_epsilon
      end

      private

      def objective_entries(dict, _distribution, log_weight)
        clipped = log_weight.clamp(Math.log(1 - clip_epsilon), Math.log(1 + clip_epsilon))
        advantage = advantage(dict)
        gain = T.minimum(log_weight.exp * advantage, clipped.exp * advantage)
        { loss_objective: reduce(-gain), clip_fraction: clipped.detach.ne(log_weight.detach).to(gain.dtype).mean,
          ESS: effective_sample_size(log_weight.detach.flatten) }
      end

      # Efektywna liczba próbek podzielona przez rozmiar partii.
      def effective_sample_size(log_weight)
        ((T.logsumexp(log_weight, [0]) * 2) - T.logsumexp(log_weight * 2, [0])).exp / log_weight.numel
      end
    end

    # PPO z karą za rozbieżność KL. Waga beta dopasowuje się do rozbieżności docelowej dtarg.
    #
    # Słownik musi zawierać parametry rozkładu starej polityki, które zapisuje ProbabilisticActor.
    class KLPENPPOLoss < PPOLoss
      # Bieżąca waga kary KL.
      attr_reader :beta

      def initialize(actor_network, critic_network, dtarg: 0.01, beta: 1.0, increment: 2.0, decrement: 0.5,
                     samples_mc_kl: 1, **options)
        super(actor_network, critic_network, **options)
        raise ArgumentError, "increment must be at least 1, got #{increment}" if increment < 1
        raise ArgumentError, "decrement must be at most 1, got #{decrement}" if decrement > 1

        @dtarg = dtarg
        @beta = beta
        @increment = increment
        @decrement = decrement
        @samples_mc_kl = samples_mc_kl
      end

      # Oprócz wag zawiera bieżącą wagę kary.
      def state_dict = super.set(:beta, T.tensor(beta.to_f, dtype: :float64))

      def load_state_dict(state)
        @beta = state.get(:beta).item if state.key?(:beta)
        super
      end

      private

      def objective_entries(dict, distribution, log_weight)
        previous = actor_network.dist_from_params(dict)
        kl = Modules::Distributions.kl_divergence(previous, distribution, samples: @samples_mc_kl).unsqueeze(-1)
        gain = (log_weight.exp * advantage(dict)) - (kl * beta)
        adapt(kl.detach.mean.item)
        { loss_objective: reduce(-gain), kl: kl.detach.mean }
      end

      def adapt(divergence)
        if divergence > @dtarg * 1.5
          @beta *= @increment
        elsif divergence < @dtarg / 1.5
          @beta *= @decrement
        end
      end
    end
  end
end
