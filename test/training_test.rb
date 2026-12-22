# frozen_string_literal: true

require_relative 'test_helper'
require 'csv'
require 'stringio'

# Kolektor, zapis miar i trener.
class TrainingTest < TorchTest
  D = RbTorchRLAI::Data

  def cart_pole(batch_size: [2], max_steps: 5)
    Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: batch_size, seed: 3), Envs::RewardSum.new,
                             Envs::StepCounter.new(max_steps: max_steps))
  end

  def collector(env, policy = nil, **options)
    RbTorchRLAI::Collectors::Collector.new(env, policy, **options)
  end

  def test_collector_continues_episodes
    batches = collector(cart_pole, frames_per_batch: 6, total_frames: 24).to_a
    assert_equal [[2, 3]] * 4, batches.map(&:batch_size)
    counts = batches.flat_map { |batch| to_a(batch[:next, :step_count][0].squeeze(-1)) }
    assert_equal [1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 1, 2], counts
    ids = batches.flat_map { |batch| to_a(batch[:collector, :traj_ids][0]) }
    assert_equal ([0] * 5) + ([2] * 5) + ([4] * 2), ids
  end

  def test_collector_options
    env = cart_pole(batch_size: [])
    policy = ->(dict) { dict.set(:action, T.tensor(1)).set(:extra, T.tensor(5.0)) }
    source = collector(env, policy, frames_per_batch: 8, init_random_frames: 8,
                                    postproc: ->(batch) { batch.set(:marked, T.ones([8])) })
    random = source.collect
    assert_includes to_a(random[:action]), 0
    assert_equal [0.0] * 8, to_a(random[:extra])
    batch = source.collect
    assert_equal [1] * 8, to_a(batch[:action])
    assert batch.key?(:marked)
    assert_equal 16, source.frames
    assert_equal 2, source.first(2).size
    source.reset
    assert_equal 1, source.collect[:next, :step_count][0].item
    assert_raises(ArgumentError) { collector(cart_pole, frames_per_batch: 5) }
  end

  def test_loggers
    Dir.mktmpdir do |dir|
      logger = RbTorchRLAI::Record::CSVLogger.new('run', log_dir: dir)
      logger.log_scalar('loss/actor', 0.5, step: 1)
      logger.log_scalar('loss/actor', 0.25, step: 2)
      logger.log_hparams({ lr: 0.1 })
      assert_equal [%w[step value], %w[1 0.5], %w[2 0.25]],
                   CSV.read(File.join(dir, 'run', 'scalars', 'loss_actor.csv'))
      assert_equal({ 'lr' => 0.1 }, JSON.parse(File.read(File.join(dir, 'run', 'hparams.json'))))
    end
    output = StringIO.new
    RbTorchRLAI::Record::ConsoleLogger.new(output).log_scalar(:reward, 1.23456, step: 3)
    assert_equal "[3] reward: 1.2346\n", output.string
  end

  def dqn_trainer(**options)
    env = cart_pole
    network = Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [8])
    loss = Objectives::DQNLoss.new(Modules::QValueActor.new(network, spec: env.action_spec))
    buffer = D::PrioritizedReplayBuffer.new(storage: D::LazyTensorStorage.new(100), batch_size: 8)
    RbTorchRLAI::Trainers::Trainer.new(
      collector: collector(env, loss.value_network, frames_per_batch: 10, total_frames: 40), loss: loss,
      optimizer: T::Optim::Adam.new(loss.parameters, lr: 1e-2), replay_buffer: buffer, optim_steps: 2,
      target_updater: Objectives::SoftUpdate.new(loss, tau: 0.1), clip_grad_norm: 1.0, **options
    )
  end

  def test_trainer
    events = []
    output = StringIO.new
    trainer = dqn_trainer(learning_starts: 20, logger: RbTorchRLAI::Record::ConsoleLogger.new(output))
    %i[batch_collected after_loss after_optim batch_done].each { |event| trainer.on(event) { events << event } }
    before = trainer.loss.parameters.first.detach.clone
    assert_same trainer, trainer.train
    assert_equal({ batch_collected: 4, after_loss: 6, after_optim: 6, batch_done: 4 }, events.tally)
    assert_equal [6, 40], [trainer.optim_count, trainer.replay_buffer.size]
    refute T.equal(before, trainer.loss.parameters.first)
    assert_match(/^\[40\] loss: /, output.string)
    assert_match(/episode_reward: 5/, output.string)
    assert_raises(ArgumentError) { trainer.on(:magic) { nil } }
  end

  def test_manual_seed_makes_training_reproducible
    first, second = Array.new(2) do
      T.manual_seed(5)
      dqn_trainer.train.loss.parameters.first.detach.clone
    end
    assert_close first, second
  end

  def test_trainer_clears_the_buffer
    trainer = dqn_trainer(clear_buffer: true)
    trainer.train
    assert_empty trainer.replay_buffer
  end

  def test_trainer_save_and_load
    Dir.mktmpdir do |dir|
      trainer = dqn_trainer.train.save(dir)
      copy = dqn_trainer.load(dir)
      assert_equal trainer.optim_count, copy.optim_count
      sample = trainer.replay_buffer.sample
      assert_close trainer.loss.call(sample.clone)[:loss].detach, copy.loss.call(sample.clone)[:loss]
    end
  end

  # Zadanie, w którym nagradzana jest akcja zgodna ze znakiem obserwacji.
  class SignEnv < Envs::EnvBase
    def initialize
      super(batch_size: [16], seed: 0)
      self.observation_spec = D::Composite.new({ observation: D::Unbounded.new(shape: [16, 1]) }, shape: [16])
      self.action_spec = D::Categorical.new(2, shape: [16])
    end

    def reset_env(_dict)
      TensorDict.new({ observation: T.randn([16, 1], generator: generator) }, [16])
    end

    def step_env(dict)
      reward = dict[:observation].squeeze(-1).gt(0).to(:int64).eq(dict[:action]).to(:float32)
      reset_env(dict).set(:reward, reward.unsqueeze(-1)).set(:terminated, T.ones([16, 1], dtype: :bool))
    end
  end

  def test_ppo_learns_a_simple_task
    env = SignEnv.new
    assert Envs.check_env_specs(env)
    parameters = Modules::TensorDictModule.new(Modules::MLP.new(in_features: 1, out_features: 2, num_cells: [16]),
                                               in_keys: [:observation], out_keys: [:logits])
    actor = Modules::ProbabilisticActor.new(parameters, in_keys: [:logits], return_log_prob: true,
                                                        distribution_class: Distributions::Categorical)
    critic = Modules::ValueOperator.new(Modules::MLP.new(in_features: 1, out_features: 1, num_cells: [16]))
    loss = Objectives::ClipPPOLoss.new(actor, critic)
    buffer = D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(128), batch_size: 32,
                                 sampler: D::SamplerWithoutReplacement.new)
    RbTorchRLAI::Trainers::Trainer.new(
      collector: collector(env, actor, frames_per_batch: 128, total_frames: 128 * 20), loss: loss,
      optimizer: T::Optim::Adam.new(loss.parameters, lr: 1e-2), replay_buffer: buffer, optim_steps: 16,
      preprocess: Objectives::GAE.new(gamma: 0.9, lmbda: 0.9, value_network: critic), clear_buffer: true
    ).train
    reward = Modules.with_exploration_type(:deterministic) do
      T::NoGradGuard.new { env.rollout(20, policy: actor, break_when_any_done: false)[:next, :reward].mean.item }
    end
    assert_operator reward, :>, 0.95
  end
end
