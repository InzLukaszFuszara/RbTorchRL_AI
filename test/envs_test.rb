# frozen_string_literal: true

require_relative 'test_helper'

class EnvsTest < TorchTest
  # Licznik z interfejsem Gymnasium: epizod trwa limit kroków.
  class Counter
    attr_reader :seeds, :closed

    def initialize(limit)
      @limit = limit
      @seeds = []
    end

    def reset(seed: nil)
      @seeds << seed
      @count = 0
      [[0.0], {}]
    end

    def step(action)
      @count += 1
      [[@count.to_f], action, @count == @limit, false, {}]
    end

    def close
      @closed = true
    end
  end

  def counter_env(limit, seed: nil)
    Envs::GymLikeEnv.new(Counter.new(limit), observation_spec: RbTorchRLAI::Data::Unbounded.new(shape: [1]),
                                             action_spec: RbTorchRLAI::Data::Categorical.new(3), seed: seed)
  end

  def test_specs_describe_every_environment
    [Envs::PendulumEnv.new, Envs::PendulumEnv.new(batch_size: [2, 3]), Envs::CartPoleEnv.new,
     Envs::CartPoleEnv.new(batch_size: [3], one_hot: true), counter_env(2),
     Envs::SerialEnv.new(3) { |index| counter_env(index + 2) },
     Envs::SerialEnv.new(2) { Envs::CartPoleEnv.new(batch_size: [3]) }].each do |env|
      assert Envs.check_env_specs(env, steps: 5), env.inspect
    end
  end

  def test_pendulum_step_matches_torchrl
    expected = Reference::DATA.dig('data', 'pendulum')
    env = Envs::PendulumEnv.new
    state = env.reset.set(:th, 2.5).set(:thdot, -0.7).set(:action, [1.3])
    following = env.step(state)[:next]
    assert_in_delta expected['th'], following[:th].item, 1e-5
    assert_in_delta expected['thdot'], following[:thdot].item, 1e-5
    assert_in_delta expected['reward'], following[:reward].item, 1e-5
  end

  # Wartości z równań CartPole-v1 w Gymnasium policzone dla float64.
  def test_cart_pole_step
    env = Envs::CartPoleEnv.new
    state = env.reset.set(:state, [0.1, 0.2, 0.05, -0.1]).set(:action, 1)
    following = env.step(state)[:next]
    assert_close gymnasium_step([0.1, 0.2, 0.05, -0.1], 10.0), following[:observation]
    refute following[:terminated].item
    fallen = env.step(state.set(:state, [0.0, 0.0, 0.3, 0.0]))[:next]
    assert fallen[:done].item && fallen[:terminated].item
  end

  def gymnasium_step(state, force)
    x, v, angle, spin = state
    push = (force + (0.05 * (spin**2) * Math.sin(angle))) / 1.1
    angular = ((9.8 * Math.sin(angle)) - (Math.cos(angle) * push)) /
              (0.5 * ((4.0 / 3.0) - (0.1 * (Math.cos(angle)**2) / 1.1)))
    linear = push - (0.05 * angular * Math.cos(angle) / 1.1)
    [x + (0.02 * v), v + (0.02 * linear), angle + (0.02 * spin), spin + (0.02 * angular)]
  end

  def test_seed_makes_rollouts_reproducible
    policy = ->(dict) { dict.set(:action, T.zeros([1])) }
    first, second, other = [7, 7, 8].map { |seed| Envs::PendulumEnv.new(seed: seed).rollout(5, policy: policy) }
    assert_equal first, second
    refute_equal first, other
  end

  def test_rollout_stops_or_resets
    env = counter_env(3)
    assert_equal [3], env.rollout(10).batch_size
    data = env.rollout(7, break_when_any_done: false)
    assert_equal [0, 1, 2, 0, 1, 2, 0], to_a(data[:observation].squeeze(-1))
    assert_equal [1, 2, 3, 1, 2, 3, 1], to_a(data[:next, :observation].squeeze(-1))
  end

  def test_partial_reset_keeps_running_environments
    env = Envs::SerialEnv.new(2) { |index| counter_env(index + 2) }
    data = env.rollout(4, break_when_any_done: false)
    assert_equal [[0, 1, 0, 1], [0, 1, 2, 0]], to_a(data[:observation].squeeze(-1))
  end

  def test_step_mdp
    env = Envs::PendulumEnv.new(batch_size: [2])
    data = env.rand_step.set(:hidden, T.ones([2]))
    following = Envs.step_mdp(data)
    assert_same data[:next, :th], following[:th]
    assert following.key?(:hidden)
    %i[action reward next].each { |key| refute following.key?(key) }
    assert Envs.step_mdp(data, exclude_action: false, exclude_reward: false).key?(:action)
    refute Envs.step_mdp(data, keep_other: false).key?(:hidden)
    refute Envs.step_mdp(data, exclude_done: true).key?(:done)
  end

  def test_gym_like_env
    env = counter_env(2, seed: 5)
    env.reset
    env.reset
    assert_equal [5, nil], env.source.seeds
    step = env.step(env.reset.set(:action, 2))
    assert_in_delta 2.0, step[:next, :reward].item
    env.close
    assert env.source.closed
  end

  def test_check_env_specs_reports_mismatch
    env = Envs::CartPoleEnv.new
    env.observation_spec[:observation] = RbTorchRLAI::Data::Unbounded.new(shape: [5])
    assert_raises(ArgumentError) { Envs.check_env_specs(env) }
    env.observation_spec[:missing] = RbTorchRLAI::Data::Unbounded.new
    assert_raises(ArgumentError) { Envs.check_env_specs(env) }
  end
end
