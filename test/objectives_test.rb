# frozen_string_literal: true

require_relative 'test_helper'

class ObjectivesTest < TorchTest
  def mlp(inputs, outputs)
    Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [8])
  end

  def dqn(**options)
    actor = Modules::QValueActor.new(mlp(4, 2), action_space: :categorical)
    Objectives::DQNLoss.new(actor, **options)
  end

  def ppo(**options)
    parameters = Modules::TensorDictModule.new(mlp(4, 2), in_keys: [:observation], out_keys: [:logits])
    actor = Modules::ProbabilisticActor.new(parameters, in_keys: [:logits], return_log_prob: true,
                                                        distribution_class: Distributions::Categorical)
    Objectives::ClipPPOLoss.new(actor, Modules::ValueOperator.new(mlp(4, 1)), **options)
  end

  def cart_pole(policy = nil, steps: 6)
    T::NoGradGuard.new do
      Envs::CartPoleEnv.new(batch_size: [3], seed: 1).rollout(steps, policy: policy, break_when_any_done: false)
    end
  end

  def test_targets_start_as_frozen_copies
    loss = dqn
    source, target = loss.target_pairs.first
    source.parameters.zip(target.parameters) do |trained, frozen|
      assert_close trained.detach, frozen
      refute frozen.requires_grad
    end
    assert_equal source.parameters.size, loss.parameters.size
  end

  def test_gradient_does_not_reach_targets
    loss = dqn
    loss.total(loss.call(cart_pole)).backward
    assert(loss.parameters.all? { |parameter| parameter.grad.abs.sum.item.positive? })
    assert(loss.target_network.parameters.none?(&:requires_grad))
  end

  def test_soft_and_hard_updates
    loss = dqn
    source, target = loss.target_pairs.first.map { |network| network.parameters.first }
    T::NoGradGuard.new { source.fill_(1.0) && target.fill_(0.0) }
    Objectives::SoftUpdate.new(loss, tau: 0.25).step
    assert_in_delta 0.25, target[0].mean.item
    Objectives::SoftUpdate.new(loss, eps: 0.5).step
    assert_in_delta 0.625, target[0].mean.item
    updater = Objectives::HardUpdate.new(loss, interval: 2)
    updater.step
    assert_in_delta 0.625, target[0].mean.item
    updater.step
    assert_in_delta 1.0, target[0].mean.item
  end

  def test_updater_arguments
    assert_raises(ArgumentError) { Objectives::SoftUpdate.new(dqn) }
    assert_raises(ArgumentError) { Objectives::SoftUpdate.new(dqn, tau: 2.0) }
    assert_raises(ArgumentError) { Objectives::HardUpdate.new(dqn, interval: 0) }
    assert_raises(ArgumentError) { Objectives::HardUpdate.new(ppo) }
  end

  def test_reductions
    batch = cart_pole
    values = %i[none sum mean].to_h do |reduction|
      loss = dqn(reduction: reduction, delay_value: false)
      T::NoGradGuard.new { loss.parameters.each { |parameter| parameter.fill_(0.1) } }
      [reduction, loss.call(batch.clone)[:loss]]
    end
    assert_equal [3, 6], values[:none].sizes
    assert_close values[:none].sum, values[:sum], tolerance: 1e-3
    assert_close values[:none].mean, values[:mean]
    assert_raises(ArgumentError) { dqn(reduction: :max) }
  end

  def test_custom_keys
    loss = dqn.set_keys(reward: :shaped, priority: :error)
    batch = cart_pole
    batch[:next, :shaped] = batch[:next, :reward] * 2
    loss.call(batch)
    assert batch.key?(:error)
    assert_raises(ArgumentError) { loss.set_keys(unknown: :a) }
  end

  def test_estimator_selection
    batch = cart_pole
    [:td0, :td1, :td_lambda, Objectives::TD0Estimator].each do |type|
      loss = dqn.make_value_estimator(type, gamma: 0.5)
      assert_predicate loss.call(batch.clone)[:loss].item, :finite?
      assert_in_delta 0.5, loss.value_estimator.gamma
    end
    assert_raises(ArgumentError) { dqn.make_value_estimator(:magic) }
  end

  def test_n_step_rewards_use_the_right_discount
    batch = RbTorchRLAI::Data::MultiStep.new(gamma: 0.9, n_steps: 3).call(cart_pole)
    following = T.ones(batch[:next, :reward].sizes)
    estimator = Objectives::TD0Estimator.new(gamma: 0.9)
    expected = batch[:next, :reward] + T.pow(0.9, batch[:steps_to_next_obs].to(:float32))
    assert_close expected, estimator.value_estimate(batch, next_value: following)
  end

  def test_ppo_from_rollout
    loss = ppo(normalize_advantage: true)
    batch = cart_pole(loss.actor_network)
    losses = loss.call(batch)
    assert_in_delta 0.0, losses[:kl_approx].item, 1e-5
    assert_in_delta 1.0, losses[:ESS].item, 1e-5
    refute batch.key?(:advantage), 'the loss must not change its input'
    loss.total(losses).backward
    assert(loss.parameters.all? { |parameter| parameter.grad.isfinite.all.item })
  end

  def test_ppo_entries_can_be_disabled
    loss = ppo(entropy_bonus: false, critic_coeff: nil)
    keys = loss.call(cart_pole(loss.actor_network)).keys.map(&:to_s)
    assert_equal %w[loss_objective], keys.grep(/^loss/)
  end

  def test_explained_variance
    loss = ppo
    batch = cart_pole(loss.actor_network).flatten
    value = loss.critic_network.call(batch.clone)[:state_value].detach
    batch.set(:advantage, T.zeros([18, 1])).set(:value_target, value)
    assert_in_delta 1.0, loss.call(batch)[:explained_variance].item, 1e-3
  end

  def test_kl_penalty_adapts
    actor = ppo.actor_network
    loss = Objectives::KLPENPPOLoss.new(actor, Modules::ValueOperator.new(mlp(4, 1)), beta: 1.0)
    batch = cart_pole(actor)
    loss.call(batch)
    assert_in_delta 0.5, loss.beta
    loss.call(batch.set(:logits, batch[:logits] + (T.randn([3, 6, 2]) * 3)))
    assert_in_delta 1.0, loss.beta
  end

  def test_fixed_alpha
    parameters = Modules::TensorDictModule.new(Modules::Sequential.new(mlp(3, 2), Modules::NormalParamExtractor.new),
                                               in_keys: [:observation], out_keys: %i[loc scale])
    actor = Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale],
                                                        distribution_class: Distributions::TanhNormal)
    qvalue = Modules::ValueOperator.new(mlp(4, 1), in_keys: %i[observation action])
    spec = Envs::PendulumEnv.new.action_spec
    fixed = Objectives::SACLoss.new(actor, qvalue, action_spec: spec, alpha_init: 0.2, fixed_alpha: true)
    learned = Objectives::SACLoss.new(actor, qvalue, action_spec: spec)
    assert_equal 1, learned.parameters.size - fixed.parameters.size
    assert_in_delta(-1.0, learned.target_entropy)
    assert_in_delta 0.2, fixed.alpha.item, 1e-6
    assert_raises(ArgumentError) { Objectives::SACLoss.new(actor, qvalue) }
    first, second = learned.qvalue_networks.map { |network| network.parameters.first }
    refute T.equal(first, second), 'ensemble members must have different weights'
  end

  def test_vtrace_equals_td_lambda_on_policy
    loss = ppo
    batch = cart_pole(loss.actor_network)
    vtrace = Objectives::VTrace.new(gamma: 0.9, actor: loss.actor_network, value_network: loss.critic_network)
    returns = Objectives::TDLambdaEstimator.new(gamma: 0.9, lmbda: 1.0, value_network: loss.critic_network)
    assert_close returns.value_estimate(batch), vtrace.value_estimate(batch), tolerance: 1e-4
  end

  def test_estimators_write_entries
    critic = Modules::ValueOperator.new(mlp(4, 1))
    batch = cart_pole
    Objectives::GAE.new(gamma: 0.9, lmbda: 0.9, value_network: critic, average: true).call(batch)
    assert_in_delta 0.0, batch[:advantage].mean.item, 1e-5
    refute batch[:value_target].requires_grad
    differentiable = Objectives::TD0Estimator.new(gamma: 0.9, value_network: critic, differentiable: true)
    assert differentiable.value_estimate(batch).requires_grad
  end

  def test_shape_errors
    functional = Objectives::ValueFunctional
    done = T.zeros([4, 1], dtype: :bool)
    assert_raises(ArgumentError) { functional.td0_return_estimate(0.9, T.zeros([4]), T.zeros([4, 1]), done) }
    assert_raises(ArgumentError) { Objectives.distance_loss(T.zeros([2]), T.zeros([3]), :l2) }
    assert_raises(ArgumentError) { Objectives.distance_loss(T.zeros([2]), T.zeros([2]), :l3) }
  end

  def test_state_dict
    source = dqn
    copy = dqn
    T::NoGradGuard.new { source.target_network.parameters.each { |parameter| parameter.mul_(2) } }
    copy.load_state_dict(source.state_dict)
    [%i[value_network], %i[target_network]].flatten.each do |name|
      source.public_send(name).parameters.zip(copy.public_send(name).parameters) do |expected, actual|
        assert_close expected.detach, actual
      end
    end
  end
end
