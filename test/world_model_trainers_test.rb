# frozen_string_literal: true

require_relative 'test_helper'

# Agent Dreamer V3 oraz trenery Dreamer V3 i TD-MPC2.
class WorldModelTrainersTest < TorchTest
  D = RbTorchRLAI::Data
  Trainers = RbTorchRLAI::Trainers
  SMALL = { hidden_dim: 8, belief_dim: 8, num_categoricals: 2, num_classes: 4, num_blocks: 2, depth: 1,
            num_bins: 11 }.freeze
  IMAGE = { depth: 2, mults: [1, 2], kernel_size: 3 }.freeze

  def pendulum(count = 2)
    Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [count], seed: 0), Envs::StepCounter.new(max_steps: 10))
  end

  def catch_env
    env = Envs::CatchEnv.new(rows: 4, columns: 4, cell: 2, batch_size: [2], seed: 0)
    Envs::TransformedEnv.new(env, Envs::PermuteTransform.new([-1, -3, -2]))
  end

  def dreamer(env, frames: 48, **agent)
    agent = Modules::DreamerV3Agent.new(env, **SMALL, **agent)
    Trainers::DreamerV3Trainer.from_env(env, agent: agent, total_frames: frames, frames_per_batch: 24, batch_size: 2,
                                             slice_len: 8, replay_ratio: 1.3, warmup_steps: 1, learning_rate: 1e-2,
                                             imagination_horizon: 3)
  end

  def image_dreamer(frames: 48) = dreamer(catch_env, frames: frames, observation_key: :pixels, image: IMAGE)

  def td_mpc2(frames: 48, **options)
    sizes = { action_dim: 1, latent_dim: 8, mlp_dim: 8 }
    planner = Modules::TdMpc2Planner.new(
      Modules::TdMpc2.world_model(observation_dim: 3, encoder_dim: 8, **sizes), Modules::TdMpc2.policy(**sizes),
      Modules::TdMpc2.q_ensemble(num_q: 2, **sizes), action_dim: 1, horizon: 3, num_samples: 8, num_elites: 4,
                                                     num_pi_trajs: 2, iterations: 2
    )
    Trainers::TdMpc2Trainer.from_env(pendulum, planner: planner, total_frames: frames, frames_per_batch: 24,
                                               batch_size: 4, utd_ratio: 0.1, learning_starts: 24, **options)
  end

  # Uczenie przerwane po pierwszej porcji i dokończone w nowym trenerze daje te same wagi.
  def assert_resumes
    Dir.mktmpdir do |directory|
      whole = yield.attach(Trainers::Checkpointer.new(directory, interval: 24, keep: nil)).train
      T.manual_seed(99)
      resumed = yield.load(Trainers::Checkpointer.all(directory).first)
      assert_equal 24, resumed.collector.frames
      resumed.attach(Trainers::Checkpointer.new(File.join(directory, 'other'), interval: 24)).train
      assert_equal whole.optim_count, resumed.optim_count
      whole.loss.state_dict.each_leaf do |key, tensor|
        assert_close tensor, resumed.loss.state_dict.get(key), key, tolerance: 0
      end
    end
  end

  def test_dreamer_resumes_exactly
    assert_resumes { dreamer(pendulum, frames: 72) }
  end

  def test_image_dreamer_resumes_exactly
    assert_resumes { image_dreamer(frames: 72) }
  end

  def test_td_mpc2_resumes_exactly
    assert_resumes { td_mpc2(frames: 72) }
  end

  # Każda sieć agenta zmienia się w uczeniu.
  def test_dreamer_trains_every_network
    trainer = image_dreamer(frames: 72)
    before = trainer.loss.state_dict.clone
    trainer.train
    assert_equal trainer.batch_count * 2, trainer.optim_count
    after = trainer.loss.state_dict
    unchanged = []
    before.each_leaf { |key, tensor| unchanged << key if tensor.equal(after.get(key)) }
    assert_empty unchanged
    assert(trainer.metrics.values.grep(Float).all?(&:finite?))
  end

  def test_td_mpc2_trains_every_network
    trainer = td_mpc2(frames: 72)
    before = trainer.optimizer.parameters.map { |parameter| parameter.detach.clone }
    trainer.train
    changed = before.zip(trainer.optimizer.parameters).map { |old, new| !old.equal(new.detach) }
    assert changed.all?, changed.inspect
    assert_operator trainer.metrics[:loss_actor], :finite?
  end

  def test_encoder_uses_its_own_learning_rate
    rates = td_mpc2(learning_rate: 1e-3, encoder_lr_scale: 0.5).optimizer.param_groups.map { |group| group.options.lr }
    assert_equal [5e-4, 1e-3, 1e-3], rates
  end

  def test_agent_carries_its_state_between_steps
    env = pendulum
    agent = Modules::DreamerV3Agent.new(env, **SMALL)
    refute_predicate agent, :discrete?
    refute_predicate agent, :image?
    batch = agent.prepare_env(env).rollout(4, policy: agent.policy)
    assert_equal [2, 4, 8], batch[:belief].sizes
    assert_close batch[:action].narrow(1, 0, 3), batch[:previous_action].narrow(1, 1, 3)
    assert_equal 0, batch[:previous_action].select(1, 0).abs.sum.item
  end

  def test_discrete_image_agent
    env = catch_env
    agent = Modules::DreamerV3Agent.new(env, observation_key: :pixels, image: IMAGE, **SMALL)
    assert_predicate agent, :discrete?
    assert_predicate agent, :image?
    batch = agent.prepare_env(env).rollout(3, policy: agent.policy)
    assert_equal [2, 3, 3], batch[:action].sizes
    assert batch[:action].to(:int64).sum([-1]).eq(1).all.item
  end

  def test_agent_rejects_unknown_actions
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(seed: 0), Envs::ActionDiscretizer.new(3))
    assert_raises(ArgumentError) { Modules::DreamerV3Agent.new(env, **SMALL) }
  end

  def test_one_hot_action
    env = Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: [2], seed: 0), Envs::OneHotAction.new)
    assert_instance_of D::OneHot, env.action_spec
    plain = Envs::CartPoleEnv.new(batch_size: [2], seed: 0)
    step = env.step(env.reset.set(:action, T.tensor([[0, 1], [1, 0]])))
    expected = plain.step(plain.reset.set(:action, T.tensor([1, 0])))
    assert_close expected[:next, :observation], step[:next, :observation]
    assert_raises(ArgumentError) { Envs::TransformedEnv.new(pendulum, Envs::OneHotAction.new).action_spec }
  end

  def test_too_short_batches
    env = pendulum(4)
    agent = Modules::DreamerV3Agent.new(env, **SMALL)
    error = assert_raises(ArgumentError) do
      Trainers::DreamerV3Trainer.from_env(env, agent: agent, total_frames: 64, frames_per_batch: 32, slice_len: 16)
    end
    assert_match(/slice_len/, error.message)
  end
end
