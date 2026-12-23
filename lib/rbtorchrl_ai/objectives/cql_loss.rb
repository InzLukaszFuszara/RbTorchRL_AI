# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Strata CQL do uczenia offline (Kumar i in., Conservative Q-Learning).
    #
    # Do straty SAC dodaje :loss_cql, która obniża wartości akcji spoza zbioru danych. :loss_actor_bc uczy
    # aktora naśladować zbiór danych i na początku uczenia zastępuje :loss_actor (behavior_cloning).
    class CQLLoss < ActorCriticLoss
      include EntropyTuning

      # Czy total używa :loss_actor_bc zamiast :loss_actor.
      attr_accessor :behavior_cloning
      # Logarytm mnożnika kary CQL przy with_lagrange: true.
      attr_reader :log_alpha_prime

      # num_random: liczba akcji losowanych na stan. deterministic_backup: pomija entropię w celu.
      # max_q_backup: cel z najlepszej z num_random akcji. with_lagrange: uczy wagę kary, by osiągnęła lagrange_thresh.
      # Granice losowanych akcji pochodzą z action_spec, a bez niego wynoszą -1 i 1.
      def initialize(actor_network, qvalue_network, alpha_init: 1.0, target_entropy: :auto, action_spec: nil,
                     fixed_alpha: false, temperature: 1.0, min_q_weight: 1.0, num_random: 10, max_q_backup: false,
                     deterministic_backup: true, with_lagrange: false, lagrange_thresh: 0.0, **options)
        super(actor_network, qvalue_network, **options)
        setup_alpha(alpha_init, continuous_target_entropy(target_entropy, action_spec), fixed_alpha)
        @bounds = action_spec.is_a?(Data::Bounded) ? Objectives.action_bounds(action_spec) : [-1.0, 1.0]
        @penalty = { temperature: temperature, weight: min_q_weight, samples: num_random }.freeze
        @max_q_backup = max_q_backup
        @deterministic_backup = deterministic_backup
        @lagrange_thresh = lagrange_thresh
        @log_alpha_prime = T.zeros([], device: device).set_requires_grad(true) if with_lagrange
      end

      def parameters = [*super, log_alpha_prime].compact

      def call(dict)
        predicted = state_action_values(qvalue_networks, dict)
        penalty = penalty(dict, predicted)
        action, log_prob = actor_network.dist(dict).rsample_and_log_prob
        output(loss_actor: reduce((log_prob * alpha) - frozen_values(dict, action).amin([0]), dict),
               loss_actor_bc: cloning_loss(dict, log_prob), loss_qvalue: qvalue_loss(dict, predicted),
               **penalty_entries(dict, penalty), loss_alpha: alpha_loss(log_prob, dict), alpha: alpha,
               entropy: -log_prob.detach.mean)
      end

      def total(losses)
        super(losses.exclude(behavior_cloning ? :loss_actor : :loss_actor_bc))
      end

      def state_dict
        log_alpha_prime ? super.set(:log_alpha_prime, log_alpha_prime.detach.clone) : super
      end

      def load_state_dict(state)
        T::NoGradGuard.new { log_alpha_prime.copy_(state.get(:log_alpha_prime)) } if log_alpha_prime
        super
      end

      private

      def cloning_loss(dict, log_prob)
        reduce((log_prob * alpha) - actor_network.dist(dict).log_prob(dict.get(tensor_keys[:action])), dict)
      end

      def qvalue_loss(dict, predicted)
        target = bootstrap(dict, T::NoGradGuard.new { next_value(dict) })
        store_priority(dict, (predicted - target).square)
        reduce(ensemble_loss(predicted, target), dict)
      end

      def next_value(dict)
        following = Objectives.next_states(dict)
        distribution = actor_network.dist(following)
        if @max_q_backup
          action = distribution.sample([@penalty[:samples]])
          return state_action_values(target_qvalue_networks, repeated(following), action).amax([1]).amin([0])
        end

        action, log_prob = distribution.rsample_and_log_prob
        value = state_action_values(target_qvalue_networks, following, action).amin([0])
        @deterministic_backup ? value : value - (log_prob * alpha)
      end

      # Kara każdej sieci: [liczba sieci, *wsad].
      def penalty(dict, predicted)
        states = repeated(dict)
        values = sampled_actions(dict).map do |action, log_prob|
          state_action_values(qvalue_networks, states, action) - log_prob
        end
        scale = @penalty[:temperature]
        spread = T.logsumexp(T.cat(values, 1) / scale, [1]) * scale
        (spread - predicted) * @penalty[:weight]
      end

      # Akcje losowe oraz akcje polityki w bieżącym i następnym stanie, z logarytmami gęstości.
      def sampled_actions(dict)
        T::NoGradGuard.new do
          policy = [dict, Objectives.next_states(dict)].map do |states|
            actor_network.dist(states).rsample_and_log_prob([@penalty[:samples]])
          end
          [uniform_actions(dict.get(tensor_keys[:action])), *policy]
        end
      end

      def uniform_actions(example)
        low, high = @bounds.map { |bound| Ops.as_tensor(bound, device: example.device).expand(example.sizes) }
        width = high - low
        action = low + (T.rand([@penalty[:samples]] + example.sizes, dtype: example.dtype,
                                                                     device: example.device) * width)
        [action, -width.log.sum([-1])]
      end

      # Stany z dodatkowym pierwszym wymiarem dla próbek akcji.
      def repeated(dict)
        dict.select(*qvalue_networks.first.in_keys, strict: false).expand(@penalty[:samples], *dict.batch_size)
      end

      def penalty_entries(dict, penalty)
        return { loss_cql: reduce(penalty.sum([0]), dict) } unless log_alpha_prime

        weight = log_alpha_prime.exp.clamp_max(1e6)
        excess = (penalty.sum([0]) - (2 * @lagrange_thresh)) * weight.detach
        gap = (penalty.detach.mean([0]) - @lagrange_thresh) * -weight
        { loss_cql: reduce(excess, dict), loss_alpha_prime: reduce(gap, dict) }
      end
    end

    # CQL dla akcji dyskretnych: strata DQN z karą logsumexp(Q) - Q(akcja ze zbioru danych).
    class DiscreteCQLLoss < DQNLoss
      def call(dict)
        values = action_values(dict)
        predicted = Objectives.select_action_value(action_space, dict.get(tensor_keys[:action]), values)
        penalty = T.logsumexp(values, [-1]) - predicted
        output(loss_qvalue: value_loss(dict, predicted) * 0.5, loss_cql: reduce(penalty, dict),
               pred_value: values.detach.mean)
      end
    end
  end
end
