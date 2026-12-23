# frozen_string_literal: true

require_relative 'test_helper'

# Metody z wersji 0.2.0: zespoły sieci, rozkłady wartości i kary offline.
class OffPolicyObjectivesTest < TorchTest
  D = RbTorchRLAI::Data

  def mlp(inputs, outputs, **options)
    Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [8], **options)
  end

  def actor
    network = Modules::Sequential.new(mlp(3, 2), Modules::NormalParamExtractor.new)
    parameters = Modules::TensorDictModule.new(network, in_keys: [:observation], out_keys: %i[loc scale])
    Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale], distribution_class: Distributions::TanhNormal,
                                                distribution_options: { low: -2.0, high: 2.0 })
  end

  def qvalue(outputs = 1, **options)
    Modules::ValueOperator.new(mlp(4, outputs, **options), in_keys: %i[observation action])
  end

  def pendulum
    @pendulum ||= Envs::PendulumEnv.new(batch_size: [4], seed: 0)
  end

  def batch
    pendulum.rollout(5)
  end

  def check_step(loss, data)
    losses = loss.call(data)
    loss.total(losses).backward
    assert_predicate loss.total(losses).item, :finite?
    assert(loss.parameters.any? { |parameter| parameter.grad && parameter.grad.abs.sum.item.positive? })
    losses
  end

  def test_redq_uses_a_large_ensemble
    loss = Objectives::REDQLoss.new(actor, qvalue, action_spec: pendulum.action_spec)
    assert_equal 10, loss.qvalue_networks.size
    data = batch
    check_step(loss, data)
    assert_equal [4, 5, 1], data[:td_error].sizes
    T::NoGradGuard.new { loss.log_alpha.fill_(100.0) }
    assert_in_delta 10.0, loss.alpha.item, 1e-4
  end

  # Opis akcji pochodzi ze środowiska z wsadem [4], a próbka z bufora ma inny rozmiar.
  def test_td3_accepts_the_spec_of_a_batched_environment
    policy = Modules::Actor.new(mlp(3, 1))
    check_step(Objectives::TD3Loss.new(policy, qvalue, action_spec: pendulum.action_spec), batch.flatten[0..6])
  end

  def test_crossq_has_no_targets
    network = qvalue(norm_class: Modules::BatchRenorm1d)
    loss = Objectives::CrossQLoss.new(actor, network, action_spec: pendulum.action_spec)
    assert_empty loss.target_pairs
    check_step(loss, batch.flatten)
    assert_raises(ArgumentError) { loss.call(batch) }
    assert(loss.qvalue_networks.all? { |item| item.network.is_training })
  end

  def test_tqc_arguments
    options = { action_spec: pendulum.action_spec, num_qvalue_nets: 2 }
    check_step(Objectives::TQCLoss.new(actor, qvalue(5), **options), batch)
    all = Objectives::TQCLoss.new(actor, qvalue(5), top_quantiles_to_drop_per_net: 5, **options)
    assert_raises(ArgumentError) { all.call(batch) }
    assert_raises(ArgumentError) { Objectives::TQCLoss.new(actor, qvalue(5), top_quantiles_to_drop_per_net: -1, **options) }
  end

  def test_cql_selects_the_actor_loss
    loss = Objectives::CQLLoss.new(actor, qvalue, action_spec: pendulum.action_spec, with_lagrange: true)
    losses = check_step(loss, batch)
    others = %i[loss_qvalue loss_cql loss_alpha loss_alpha_prime].sum { |key| losses[key].item }
    assert_in_delta others + losses[:loss_actor].item, loss.total(losses).item, 1e-4
    loss.behavior_cloning = true
    assert_in_delta others + losses[:loss_actor_bc].item, loss.total(losses).item, 1e-4
    T::NoGradGuard.new { loss.log_alpha_prime.fill_(0.5) }
    copy = Objectives::CQLLoss.new(actor, qvalue, action_spec: pendulum.action_spec, with_lagrange: true)
    assert_in_delta 0.5, copy.load_state_dict(loss.state_dict).log_alpha_prime.item
  end

  # Kara maleje, gdy sieć wyżej ocenia akcje ze zbioru danych niż pozostałe.
  def test_cql_penalizes_unseen_actions
    data = batch.set(:action, T.zeros([4, 5, 1]))
    values = [-1.0, 1.0].map do |sign|
      network = Modules::ValueOperator.new(->(_, action) { action.square * sign * 5 }, in_keys: %i[observation action])
      Objectives::CQLLoss.new(actor, [network, network], action_spec: pendulum.action_spec).call(data)[:loss_cql].item
    end
    assert_operator values.first, :<, values.last
  end

  def distributional_actor(network = mlp(4, [5, 2]), **options)
    Modules::DistributionalQValueActor.new(network, support: T.linspace(0.0, 4.0, 5), action_space: :categorical,
                                                    **options)
  end

  def test_distributional_actor
    logits = T.tensor([[[9.0, 0.0], [0.0, 0.0], [0.0, 9.0]]])
    network = ->(_) { logits }
    options = { support: [0.0, 1.0, 2.0], action_space: :one_hot }
    dict = TensorDict.new({ observation: [[0.0]], mask: [[true, false]] }, [1])
    actor = Modules::DistributionalQValueActor.new(network, **options)
    assert_equal [[false, true]], to_a(actor.call(dict)[:action])
    assert_close T.ones([1, 2]), dict[:action_value].exp.sum([-2])
    masked = Modules::DistributionalQValueActor.new(network, action_mask_key: :mask, **options)
    assert_equal [[true, false]], to_a(masked.call(dict)[:action])
  end

  def test_distributional_loss
    loss = Objectives::DistributionalDQNLoss.new(distributional_actor)
    data = Envs::CartPoleEnv.new(batch_size: [3], seed: 0).rollout(6, break_when_any_done: false)
    check_step(loss, D::MultiStep.new(gamma: 0.99, n_steps: 2).call(data))
    assert_raises(ArgumentError) { loss.make_value_estimator(:td1) }
  end

  # Nagroda 1.25 na końcu epizodu dzieli się między atomy 1 i 2 w stosunku 3 do 1.
  def test_distributional_projection
    loss = Objectives::DistributionalDQNLoss.new(distributional_actor(->(_) { T.zeros([1, 5, 2]) }))
    flags = T.ones([1, 1], dtype: :bool)
    data = TensorDict.new({ observation: [[0.0]], action: [0],
                            next: { observation: [[0.0]], reward: [[1.25]], done: flags, terminated: flags } }, [1])
    assert_close [[0.0, 0.75, 0.25, 0.0, 0.0]], loss.send(:target_probs, data)
  end
end

class LongTrajectoryTest < TorchTest
  F = Objectives::ValueFunctional

  # Rekurencja liczona krok po kroku, bez działań na całych trajektoriach.
  def scan(time, carry)
    Array.new(time) { |index| carry = yield(time - 1 - index, carry) }.reverse
  end

  def test_estimators_equal_step_by_step_recursion
    [1, 2, 37].each do |time|
      value, next_value, reward, gamma = Array.new(4) { T.rand([3, time, 1], dtype: :float64) }
      done = T.rand([3, time, 1]) < 0.2
      terminated = done & (T.rand([3, time, 1]) < 0.5)
      advantage, = F.generalized_advantage_estimate(gamma, 0.9, value, next_value, reward, done, terminated)
      returns = F.td_lambda_return_estimate(gamma, 0.7, next_value, reward, done, terminated)
      3.times do |row|
        v, n, r, g, d, e = [value, next_value, reward, gamma, done, terminated].map do |item|
          to_a(item[row].squeeze(-1))
        end
        future = n.zip(e).map { |number, ended| ended ? 0.0 : number }
        gae = scan(time, 0.0) { |t, carry| r[t] + (g[t] * future[t]) - v[t] + (d[t] ? 0.0 : g[t] * 0.9 * carry) }
        lambda_returns = scan(time, future.last) do |t, carry|
          r[t] + (g[t] * ((0.3 * future[t]) + (0.7 * (d[t] ? future[t] : carry))))
        end
        assert_close T.tensor(gae, dtype: :float64), advantage[row].squeeze(-1), time, tolerance: 1e-9
        assert_close T.tensor(lambda_returns, dtype: :float64), returns[row].squeeze(-1), time, tolerance: 1e-9
      end
    end
  end
end

class ExtraDistributionsTest < TorchTest
  def test_truncated_normal_samples
    options = { loc: T.full([5000, 1], 1.5), scale: T.full([5000, 1], 1.0), low: -1.0, high: 2.0 }
    distribution = Distributions::TruncatedNormal.new(**options)
    sample = distribution.sample
    assert_operator sample.max.item, :<=, 2.0
    assert_operator sample.min.item, :>=, -1.0
    assert_in_delta distribution.mean[0].item, sample.mean.item, 0.05
    assert_in_delta distribution.entropy[0].item, -distribution.log_prob(sample).mean.item, 0.05
    assert_equal(-Float::INFINITY, distribution.log_prob(T.full([5000, 1], 3.0))[0].item)
  end

  def test_ordinal
    ordinal = Distributions::Ordinal.new(scores: T.tensor([5.0, 5.0, -5.0, -5.0]))
    assert_equal 1, ordinal.mode.item
    assert_in_delta 1.0, ordinal.probs.sum.item, 1e-5
    assert_equal [[4]], [Distributions::OneHotOrdinal.new(scores: T.zeros([4])).sample.sizes]
  end

  def test_state_independent_scale
    layer = Modules::StateIndependentScale.new(2, init_value: Math.log(0.5))
    loc, scale = layer.forward(T.zeros([3, 2]))
    assert_equal [3, 2], loc.sizes
    assert_close T.full([3, 2], 0.5), scale
    assert_equal 1, layer.parameters.size
    assert_raises(ArgumentError) { Modules::NormalParamExtractor.new(scale_mapping: :magic) }
  end

  def test_batch_renorm_warmup
    layer = Modules::BatchRenorm1d.new(2, warmup_steps: 2, smooth: true)
    3.times { layer.forward(T.randn([6, 2, 4])) }
    assert_in_delta 1.0, layer.send(:warmup_factor)
    assert_raises(ArgumentError) { layer.forward(T.zeros([2])) }
  end

  def composite_actor
    network = Modules::MLP.new(in_features: 4, out_features: 4, num_cells: [8])
    split = lambda do |observation|
      loc, scale, logits = network.forward(observation).split([1, 1, 2], -1)
      [loc, scale.exp, logits]
    end
    parameters = Modules::TensorDictModule.new(split, in_keys: [:observation],
                                                      out_keys: [%i[params move loc], %i[params move scale],
                                                                 %i[params gear logits]])
    kinds = { move: Distributions::IndependentNormal, gear: Distributions::Categorical }
    Modules::ProbabilisticActor.new(parameters, in_keys: [:params], distribution_class: Distributions::Composite,
                                                distribution_options: { distributions: kinds }, return_log_prob: true)
  end

  def test_composite_distribution
    actor = composite_actor
    dict = actor.call(TensorDict.new({ observation: T.randn([6, 4]) }, [6]))
    assert_equal [[6, 1], [6], [6]],
                 [dict[:action, :move].sizes, dict[:action, :gear].sizes, dict[:action_log_prob].sizes]
    distribution = actor.dist(dict)
    parts = %i[move gear].sum { |name| distribution[name].log_prob(dict[:action, name]) }
    assert_close parts.detach, dict[:action_log_prob].detach
    assert_close (distribution[:move].entropy + distribution[:gear].entropy).detach, distribution.entropy
    assert_close T.zeros([6]), Distributions.kl_divergence(distribution, distribution)
    refute_predicate distribution, :rsample?
    assert_equal [3, 6], distribution.sample([3]).batch_size
    Modules.with_exploration_type(:deterministic) do
      assert_close distribution[:move].loc.detach, actor.call(dict)[:action, :move]
    end
  end

  def test_ppo_with_two_actions
    critic = Modules::ValueOperator.new(Modules::MLP.new(in_features: 4, out_features: 1, num_cells: [8]))
    loss = Objectives::ClipPPOLoss.new(composite_actor, critic)
    dict = loss.actor_network.call(TensorDict.new({ observation: T.randn([6, 4]) }, [6]))
    dict.set(:advantage, T.randn([6, 1])).set(:value_target, T.randn([6, 1]))
    losses = loss.call(dict)
    assert_in_delta 0.0, losses[:kl_approx].item, 1e-6
    assert losses.key?(:loss_entropy)
  end
end
