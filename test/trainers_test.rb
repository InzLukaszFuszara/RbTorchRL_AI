# frozen_string_literal: true

require_relative 'test_helper'

# Gotowe trenery, składniki uczenia i wznawianie.
class TrainersTest < TorchTest
  D = RbTorchRLAI::Data
  Trainers = RbTorchRLAI::Trainers
  Collectors = RbTorchRLAI::Collectors

  # Gra poza słownikiem, jak środowiska Gymnasium: stan jest w obiekcie.
  class Counter
    attr_reader :seeds

    def initialize
      @seeds = []
    end

    def reset(seed: nil)
      @seeds << seed if seed
      @steps = 0
      [[0.0], {}]
    end

    def step(_action)
      @steps += 1
      [[@steps.to_f], 1.0, @steps == 5, false, {}]
    end
  end

  def cart_pole(batch_size: [2], extra: [])
    Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: batch_size, seed: 3),
                             Envs::StepCounter.new(max_steps: 7), Envs::RewardSum.new, *extra)
  end

  def counter_env
    Envs::GymLikeEnv.new(Counter.new, observation_spec: D::Unbounded.new(shape: [1]),
                                      action_spec: D::Categorical.new(2), seed: 1)
  end

  def mlp(inputs, outputs) = Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [8])

  def ppo(frames: 96, env: cart_pole, **options)
    logits = Modules::TensorDictModule.new(mlp(4, 2), in_keys: [:observation], out_keys: [:logits])
    actor = Modules::ProbabilisticActor.new(logits, in_keys: [:logits], return_log_prob: true,
                                                    distribution_class: Distributions::Categorical)
    Trainers::PPOTrainer.from_env(env, actor: actor, critic: Modules::ValueOperator.new(mlp(4, 1)),
                                       total_frames: frames, frames_per_batch: 24, minibatch_size: 8, num_epochs: 2,
                                       **options)
  end

  def dqn(frames: 96, env: cart_pole, **options)
    Trainers::DQNTrainer.from_env(env, network: mlp(4, 2), total_frames: frames, frames_per_batch: 12, batch_size: 8,
                                       learning_starts: 24, **options)
  end

  def sac(frames: 48, **options)
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [2], seed: 0), Envs::StepCounter.new(max_steps: 6))
    network = Modules::Sequential.new(mlp(3, 2), Modules::NormalParamExtractor.new)
    parameters = Modules::TensorDictModule.new(network, in_keys: [:observation], out_keys: %i[loc scale])
    actor = Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale],
                                                        distribution_class: Distributions::TanhNormal,
                                                        distribution_options: { low: -2.0, high: 2.0 })
    qvalue = Modules::ValueOperator.new(mlp(4, 1), in_keys: %i[observation action])
    Trainers::SACTrainer.from_env(env, actor: actor, qvalue: qvalue, total_frames: frames, batch_size: 8,
                                       init_random_frames: 16, **options)
  end

  def weights(trainer) = trainer.loss.state_dict

  # Uczenie przerwane po interval krokach i dokończone w nowym trenerze daje te same wagi co uczenie bez przerwy.
  def assert_resumes(interval:, &factory)
    Dir.mktmpdir do |directory|
      whole = factory.call.attach(Trainers::Checkpointer.new(directory, interval: interval, keep: nil)).train
      T.manual_seed(99)
      resumed = factory.call.attach(Trainers::Checkpointer.new(File.join(directory, 'other'), interval: interval))
      resumed.load(Trainers::Checkpointer.all(directory).first)
      assert_equal interval, resumed.collector.frames
      resumed.train
      assert_equal whole.optim_count, resumed.optim_count
      assert_equal whole.batch_count, resumed.batch_count
      weights(whole).each_leaf { |key, tensor| assert_close tensor, weights(resumed).get(key), key, tolerance: 0 }
      assert_same_buffers(whole, resumed)
    end
  end

  def assert_same_buffers(whole, resumed)
    return assert_empty resumed.replay_buffer if whole.replay_buffer.empty?

    assert_equal whole.replay_buffer[0..], resumed.replay_buffer[0..]
  end

  def test_ppo_resumes_exactly
    assert_resumes(interval: 48) { ppo(target_kl: 0.01, max_kl: 0.05, env: cart_pole(extra: [Envs::VecNorm.new])) }
  end

  def test_dqn_resumes_exactly
    assert_resumes(interval: 48) { dqn(prioritized: true, n_steps: 3) }
  end

  def test_sac_resumes_exactly
    assert_resumes(interval: 24) { sac }
  end

  def test_training_with_batched_environments_resumes_exactly
    assert_resumes(interval: 48) do
      dqn(env: Envs::SerialEnv.new(2, seed: 5) { cart_pole(batch_size: []) })
    end
  end

  def test_hard_update_and_random_truncation_resume_exactly
    assert_resumes(interval: 48) do
      horizon = Envs::RandomTruncationTransform.new(2, 6, prob: 0.5)
      env = cart_pole(extra: [horizon])
      actor = Modules::QValueActor.new(mlp(4, 2), spec: env.action_spec)
      loss = Objectives::DQNLoss.new(actor)
      Trainers::Trainer.new(
        collector: Collectors::Collector.new(env, actor, frames_per_batch: 12, total_frames: 96), loss: loss,
        optimizer: T::Optim::Adam.new(loss.parameters, lr: 1e-2), optim_steps: 3,
        target_updater: Objectives::HardUpdate.new(loss, interval: 5),
        replay_buffer: D::ReplayBuffer.new(storage: D::ListStorage.new(50), batch_size: 8)
      )
    end
  end

  def test_multi_sync_collector_resumes_exactly
    first = multi_collector(Collectors::MultiSyncCollector)
    first.collect
    state = first.state_dict
    expected = first.collect
    second = multi_collector(Collectors::MultiSyncCollector).load_state_dict(state)
    assert_equal 16, second.frames
    assert_equal expected, second.collect
    assert_raises(ArgumentError) { multi_collector(Collectors::MultiSyncCollector, 2).load_state_dict(state) }
  ensure
    @opened.each(&:close)
  end

  def test_multi_async_collector_continues_counting
    first = multi_collector(Collectors::MultiAsyncCollector)
    first.collect
    second = multi_collector(Collectors::MultiAsyncCollector)
    second.collect
    second.load_state_dict(first.state_dict)
    assert_equal 16, second.frames
    assert_equal 2, second.to_a.size
    assert_equal 48, second.frames
  ensure
    @opened.each(&:close)
  end

  def multi_collector(type, count = 4)
    env = cart_pole(batch_size: [])
    policy = Modules::TensorDictSequential.new(Modules::QValueActor.new(mlp(4, 2), spec: env.action_spec),
                                               Modules::EGreedyModule.new(spec: env.action_spec))
    type.new(count, policy, frames_per_batch: 16, total_frames: 48) { cart_pole(batch_size: []) }
        .tap { |collector| (@opened ||= []) << collector }
  end

  def test_environments_without_saved_state_start_new_episodes
    collector = Collectors::Collector.new(counter_env, frames_per_batch: 3)
    collector.collect
    state = collector.state_dict
    refute state.key?(:current)
    env = counter_env
    resumed = Collectors::Collector.new(env, frames_per_batch: 3).load_state_dict(state)
    batch = resumed.collect
    assert_equal 6, resumed.frames
    assert_equal [[1.0], [2.0], [3.0]], to_a(batch[:next, :observation])
    assert_equal [1, 1, 1], to_a(batch[:collector, :traj_ids])
    refute_includes env.source.seeds, 1
  end

  def test_parallel_environments_keep_their_state
    envs = Array.new(2) { Envs::ParallelEnv.new(2, seed: 4) { cart_pole(batch_size: []) } }
    first, second = envs.map { |env| Collectors::Collector.new(env, ->(dict) { env.rand_action(dict) }, frames_per_batch: 20) }
    first.collect
    second.load_state_dict(first.state_dict)
    expected, actual = [first, second].map do |collector|
      T.manual_seed(1)
      collector.collect
    end
    refute_nil expected
    assert_equal expected, actual
  ensure
    envs.each(&:close)
  end

  def test_collector_reset_starts_new_trajectories
    collector = Collectors::Collector.new(cart_pole, frames_per_batch: 4)
    assert_equal [[0, 0], [1, 1]], to_a(collector.collect[:collector, :traj_ids])
    assert_equal [[2, 2], [3, 3]], to_a(collector.reset.collect[:collector, :traj_ids])
  end

  def test_checkpointer_keeps_the_newest_copies
    Dir.mktmpdir do |directory|
      assert_nil Trainers::Checkpointer.latest(File.join(directory, 'missing'))
      File.write(File.join(directory, 'notes.txt'), 'x')
      dqn.attach(Trainers::Checkpointer.new(directory, interval: 20, keep: 2, buffer: false)).train
      assert_equal %w[notes.txt step_60 step_84], Dir.children(directory).sort
      latest = Trainers::Checkpointer.latest(directory)
      assert_equal 'step_84', File.basename(latest)
      refute Dir.exist?(File.join(latest, 'buffer'))
    end
    assert_raises(ArgumentError) { Trainers::Checkpointer.new('x', interval: 0) }
    assert_raises(ArgumentError) { Trainers::Checkpointer.new('x', interval: 1, keep: 0) }
  end

  def test_load_accepts_checkpoints_without_the_full_state
    Dir.mktmpdir do |directory|
      trainer = dqn.train.save(directory)
      FileUtils.rm_rf(%w[state.pt buffer].map { |name| File.join(directory, name) })
      File.write(File.join(directory, 'trainer.json'), JSON.generate(optim_count: 5))
      copy = dqn.load(directory)
      assert_equal [5, 0, 0], [copy.optim_count, copy.batch_count, copy.collector.frames]
      assert_equal weights(trainer), weights(copy)
    end
  end

  def test_kl_penalty_weight_is_part_of_the_loss_state
    actor = Modules::ProbabilisticActor.new(
      Modules::TensorDictModule.new(mlp(4, 2), in_keys: [:observation], out_keys: [:logits]),
      in_keys: [:logits], return_log_prob: true, distribution_class: Distributions::Categorical
    )
    critic = Modules::ValueOperator.new(mlp(4, 1))
    source, target = [3.0, 1.0].map { |beta| Objectives::KLPENPPOLoss.new(actor, critic, beta: beta) }
    assert_in_delta 3.0, target.load_state_dict(source.state_dict).beta
  end

  def test_random_network_distillation_state
    first, second = Array.new(2) do
      Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [2], seed: 0),
                               Envs::RNDTransform.new(mlp(3, 4), mlp(3, 4), observation_size: 3))
    end
    first.rollout(5)
    second.load_state_dict(first.state_dict)
    dict = first.reset.set(:action, T.zeros([2, 1]))
    assert_equal first.step(dict.clone)[:next, :intrinsic_reward].sizes, [2, 1]
    second.load_state_dict(first.state_dict)
    assert_close first.step(dict.clone)[:next, :intrinsic_reward], second.step(dict.clone)[:next, :intrinsic_reward]
  end

  def test_vec_norm_state_with_nested_keys
    norm = -> { Envs::VecNorm.new(in_keys: [%i[agents observation]]) }
    source = Envs::TransformedEnv.new(Envs::SpreadEnv.new(seed: 0), norm.call)
    source.rollout(3)
    copy = norm.call.load_state_dict(source.transform.transforms.first.state_dict)
    assert_equal [%i[agents observation]], copy.stats.keys
  end

  def test_replay_buffer_ensemble_save_and_load
    make = -> { Array.new(2) { D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(10), batch_size: 4) } }
    data = ->(offset) { TensorDict.new({ value: T.arange(6) + offset }, [6]) }
    source = D::ReplayBufferEnsemble.new(*make.call, batch_size: 4, probabilities: [0.5, 0.5])
    source.buffers.each_with_index { |buffer, index| buffer.extend(data.call(index * 10)) }
    Dir.mktmpdir do |directory|
      source.save(directory)
      copy = D::ReplayBufferEnsemble.new(*make.call, batch_size: 4, probabilities: [0.5, 0.5]).load(directory)
      3.times { assert_equal source.sample, copy.sample }
      assert_empty copy.clear
    end
  end

  def test_empty_buffer_replaces_an_older_copy
    Dir.mktmpdir do |directory|
      buffer = D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(4), batch_size: 2)
      buffer.extend(TensorDict.new({ value: T.arange(3) }, [3]))
      buffer.save(directory)
      buffer.clear.save(directory)
      buffer.extend(TensorDict.new({ value: T.arange(3) }, [3]))
      assert_empty buffer.load(directory)
    end
  end

  def test_sampler_without_replacement_continues_the_epoch
    make = -> { D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(6), batch_size: 2, sampler: D::SamplerWithoutReplacement.new) }
    source = make.call
    source.extend(TensorDict.new({ value: T.arange(6) }, [6]))
    seen = to_a(source.sample[:value])
    Dir.mktmpdir do |directory|
      copy = make.call.load(source.save(directory) && directory)
      rest = Array.new(2) { to_a(copy.sample[:value]) }.flatten
      assert_equal (0..5).to_a, (seen + rest).sort
      assert copy.sampler.ran_out?
      assert_equal rest, Array.new(2) { to_a(source.sample[:value]) }.flatten
    end
  end

  def test_kl_adaptive_lr_matches_torchrl
    reference = Reference::DATA.fetch('kl_adaptive_lr')
    optimizer = T::Optim::Adam.new([T.zeros([1]).set_requires_grad(true)], lr: reference['lr'])
    schedule = Trainers::KLAdaptiveLR.new(optimizer, target_kl: 0.01, factor: 2.0, min_lr: 1e-4, max_lr: 5e-3)
    rates = reference['kl'].map { |value| schedule.step(value).last_lr.first }
    reference['rates'].zip(rates) { |expected, actual| assert_in_delta expected, actual, 1e-12 }
    assert_in_delta reference['kl'].last, schedule.last_kl
    assert_raises(ArgumentError) { schedule.step(Float::NAN) }
    [{ target_kl: 0 }, { target_kl: 1, factor: 1 }, { target_kl: 1, min_lr: 1, max_lr: 0.1 }].each do |options|
      assert_raises(ArgumentError) { Trainers::KLAdaptiveLR.new(optimizer, **options) }
    end
  end

  def test_kl_limits_in_ppo
    trainer = ppo(max_kl: 1e-12, learning_rate: 0.05).train
    assert_operator trainer.optim_count, :<, 4 * 6
    assert_equal 4 * 6, ppo.train.optim_count
    trainer = ppo(target_kl: 1e-9).train
    assert_operator trainer.optimizer.param_groups.first.options.lr, :<, 3e-4
    assert_raises(ArgumentError) { Trainers::KLStopping.new(0) }
  end

  # Środowisko, w którym element o numerze i kończy epizod po i + 1 krokach.
  class StaircaseEnv < Envs::EnvBase
    def initialize
      super(batch_size: [3], seed: 0)
      self.observation_spec = D::Composite.new({ time: D::Unbounded.new(shape: [3]) }, shape: [3])
      self.action_spec = D::Categorical.new(2, shape: [3])
    end

    def reset_env(_dict) = TensorDict.new({ time: T.zeros([3]) }, [3])

    def step_env(dict)
      time = dict[:time] + 1
      terminated = (time >= T.tensor([1.0, 2.0, 3.0])).unsqueeze(-1)
      TensorDict.new({ time: time, reward: T.ones([3, 1]), terminated: terminated }, [3])
    end
  end

  def test_evaluator_counts_only_first_episodes
    policy = ->(dict) { dict.set(:action, T.zeros([3], dtype: :int64)) }
    evaluator = Trainers::Evaluator.new(StaircaseEnv.new, policy, interval: 30)
    assert_in_delta 2.0, evaluator.evaluate
    assert_in_delta 5 / 3.0, Trainers::Evaluator.new(StaircaseEnv.new, policy, interval: 1, max_steps: 2).evaluate
    logger = Minitest::Mock.new
    trainer = dqn(logger: nil).attach(evaluator)
    steps = []
    trainer.on(:batch_done) { steps << trainer.collector.frames if trainer.metrics.delete(:evaluation_reward) }
    trainer.train
    assert_equal [36, 60, 96], steps
    logger.verify
    assert_raises(ArgumentError) { Trainers::Evaluator.new(StaircaseEnv.new, policy, interval: 0) }
  end

  def test_early_stopping
    scores = [1.0, 2.0, 2.05, 1.0, 1.0, 9.0]
    trainer = dqn
    trainer.on(:batch_done) { trainer.record(:score, scores.shift) }
    stopping = Trainers::EarlyStopping.new(monitor: :score, min_delta: 0.1, patience: 24)
    trainer.attach(stopping).train
    assert_equal 48, trainer.collector.frames
    assert_match(/did not improve for 24 frames/, trainer.stop_reason)
    assert_in_delta 2.0, stopping.best_score
    copy = Trainers::EarlyStopping.new.load_state_dict(stopping.state_dict)
    assert_in_delta 2.0, copy.best_score
    assert_nil copy.load_state_dict(Trainers::EarlyStopping.new.state_dict).best_score
  end

  def test_early_stopping_modes
    trainer = dqn
    trainer.on(:batch_done) { trainer.record(:score, Float::NAN) }
    trainer.attach(Trainers::EarlyStopping.new(monitor: :score, wait_for: 30)).train
    assert_equal 36, trainer.collector.frames
    assert_match(/non-finite/, trainer.stop_reason)
    trainer = dqn
    trainer.on(:batch_done) { trainer.record(:score, trainer.collector.frames.to_f) }
    trainer.attach(Trainers::EarlyStopping.new(monitor: :score, mode: :min, patience: 0)).train
    assert_equal 24, trainer.collector.frames
    assert_raises(ArgumentError) { Trainers::EarlyStopping.new(mode: :best) }
    assert_raises(ArgumentError) { Trainers::EarlyStopping.new(patience: -1) }
  end

  def test_dqn_trainer_anneals_exploration
    trainer = dqn(annealing_num_steps: 48, eps_end: 0.1).train
    assert_in_delta 0.1, trainer.collector.policy.explorations.first.eps
    assert_instance_of Modules::QValueActor, trainer.actor
    assert_equal 96, trainer.replay_buffer.size
  end
end
