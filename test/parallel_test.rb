# frozen_string_literal: true

require_relative 'test_helper'

# Procesy potomne, ParallelEnv, kolektory wieloprocesowe i most do Gymnasium.
class ParallelTest < TorchTest
  D = RbTorchRLAI::Data
  Workers = RbTorchRLAI::Workers
  Collectors = RbTorchRLAI::Collectors

  # Obiekt wykonywany w procesie potomnym.
  class Probe
    def echo(value) = value
    def pid = Process.pid
    def random = T.rand([1]).item
    def fail = raise(ArgumentError, 'broken')
    def leave = exit!(1)
  end

  def teardown
    @resources&.each(&:close)
  end

  def test_packing_round_trip
    dtypes = %i[bool uint8 int64 float32 float64]
    dict = TensorDict.new({ next: TensorDict.new({ x: T.rand([2, 3, 1]) }, [2, 3]), empty: T.zeros([2, 0]),
                            **dtypes.to_h { |dtype| [dtype, T.ones([2], dtype: dtype)] } }, [2])
    specs = [D::Bounded.new(low: [0, 1], high: 2), D::MultiOneHot.new([2, 3]), D::Unbounded.new,
             D::Composite.new({ a: { b: D::Categorical.new(3, shape: [2]) } }, shape: [2])]
    copy = Workers::Packing.load(Workers::Packing.dump({ list: [dict, specs, nil, :symbol, 1.5] }))[:list]
    assert_equal dict, copy[0]
    assert_equal [2, 3], copy[0].get(:next).batch_size
    dtypes.each { |dtype| assert_equal dtype, copy[0].get(dtype).dtype }
    assert_equal specs, copy[1]
    assert_equal [nil, :symbol, 1.5], copy[2..]
    assert copy[1][3].include?(copy[1][3].rand)
  end

  def test_worker_process_lifecycle
    first, second = Array.new(2) { |index| keep(Workers::WorkerProcess.new(seed: index) { Probe.new }) }
    assert_close T.ones([2]), first.call(:echo, T.ones([2]))
    assert_equal first.pid, first.call(:pid)
    refute_equal first.call(:random), second.call(:random)
    error = assert_raises(Workers::WorkerError) { first.call(:fail) }
    assert_match(/ArgumentError: broken/, error.message)
    assert_equal 1, first.call(:echo, 1), 'an error must not end the process'
    first.close
    refute_predicate first, :alive?
    assert_equal 2, second.call(:echo, 2), 'closing one worker must not affect the others'
    assert_raises(Workers::WorkerError) { second.call(:leave) }
    @resources.delete(first)
  end

  def test_parallel_env_equals_serial_env
    factory = ->(index) { Envs::TransformedEnv.new(Envs::CartPoleEnv.new(seed: index), Envs::StepCounter.new(max_steps: 4)) }
    envs = [Envs::SerialEnv.new(3, seed: 7, &factory), keep(Envs::ParallelEnv.new(3, seed: 7, &factory))]
    rollouts = envs.map do |env|
      T.manual_seed(1)
      env.rollout(15, break_when_any_done: false)
    end
    assert_equal(*rollouts)
    assert_equal envs[0].observation_spec, envs[1].observation_spec
    assert Envs.check_env_specs(envs[1])
  end

  def test_parallel_env_with_batched_games_and_masks
    env = keep(Envs::ParallelEnv.new(2) { Envs::TicTacToeEnv.new(batch_size: [3]) })
    assert_equal [2, 3], env.batch_size
    data = env.rollout(20, break_when_any_done: false)
    assert data.get(:mask).gather(-1, data.get(:action).unsqueeze(-1)).all.item
  end

  def test_parallel_env_errors
    env = keep(Envs::ParallelEnv.new(2) { Envs::CartPoleEnv.new })
    state = env.reset
    assert_raises(Workers::WorkerError) { env.step(state) }
    assert_equal [2, 1], env.rand_step(env.reset).get(%i[next reward]).sizes, 'the environment works after an error'
    env.close
    assert_raises(IOError) { env.reset }
    assert_raises(Workers::WorkerError) { Envs::ParallelEnv.new(1) { raise 'no game' } }
    assert_raises(ArgumentError) { Envs::ParallelEnv.new(1) }
  end

  def test_sync_collector
    collector = keep(Collectors::MultiSyncCollector.new(2, policy, frames_per_batch: 40, total_frames: 80) do |index|
      Envs::CartPoleEnv.new(batch_size: [2], seed: index)
    end)
    batches = collector.to_a
    assert_equal [[4, 10]] * 2, batches.map(&:batch_size)
    assert_equal 80, collector.frames
    ids = to_a(batches.last.get(%i[collector traj_ids])).map(&:uniq)
    assert_equal ids.flatten.uniq, ids.flatten
    refute T.equal(batches[0].get(:observation), batches[1].get(:observation))
    assert_equal [2, 20], keep(Collectors::MultiSyncCollector.new(2, frames_per_batch: 40) {
      Envs::PendulumEnv.new
    }).collect.batch_size
    assert_raises(ArgumentError) { Collectors::MultiSyncCollector.new(3, frames_per_batch: 40) { Envs::PendulumEnv.new } }
  end

  def test_weights_and_exploration_reach_workers
    [true, false].each do |automatic|
      actor = policy
      collector = keep(Collectors::MultiSyncCollector.new(2, actor, frames_per_batch: 20, update_weights: automatic) do
        Envs::CartPoleEnv.new
      end)
      collector.collect
      T::NoGradGuard.new { actor.parameters.each(&:zero_) }
      actor.explorations.first.step(1000)
      stale = collector.collect
      assert_equal automatic, stale.get(:action_value).eq(0).all.item
      fresh = collector.update_policy_weights.collect
      assert fresh.get(:action_value).eq(0).all.item
      assert_equal 0, fresh.get(:action).sum.item, 'with eps = 0 the greedy action is the first one'
    end
  end

  def test_async_collector_returns_ready_batches
    collector = keep(Collectors::MultiAsyncCollector.new(2, policy, frames_per_batch: 10, total_frames: 60) do |index|
      Envs::CartPoleEnv.new.tap { |env| env.define_singleton_method(:step_env) { |dict| sleep(0.02 * index) && super(dict) } }
    end)
    workers = collector.map { |batch| batch.get(%i[collector traj_ids])[0].item % 2 }
    assert_equal 6, workers.size
    assert_equal 60, collector.frames
    assert_operator workers.count(0), :>, workers.count(1), 'the faster worker delivers more batches'
    collector.close
    assert_raises(IOError) { collector.collect }
  end

  def test_worker_error_closes_collector
    [Collectors::MultiSyncCollector, Collectors::MultiAsyncCollector].each do |type|
      collector = keep(type.new(2, ->(_) { raise 'bad policy' }, frames_per_batch: 4) { Envs::CartPoleEnv.new })
      error = assert_raises(Workers::WorkerError) { collector.collect }
      assert_match(/bad policy/, error.message)
      assert_raises(IOError) { collector.collect }
    end
  end

  def test_trainer_with_async_collector
    actor = policy
    loss = Objectives::DQNLoss.new(actor.modules.first)
    collector = keep(Collectors::MultiAsyncCollector.new(2, actor, frames_per_batch: 20, total_frames: 100,
                                                                   init_random_frames: 10) { Envs::CartPoleEnv.new })
    trainer = RbTorchRLAI::Trainers::Trainer.new(
      collector: collector, loss: loss, optimizer: T::Optim::Adam.new(loss.parameters, lr: 0.01),
      replay_buffer: D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(100), batch_size: 8)
    ).train
    assert_equal 5, trainer.optim_count
  end

  def test_gymnasium_bridge
    with_python do
      env = keep(Envs::GymnasiumEnv.new('Discrete', seed: 5, limit: 2))
      assert_equal D::Categorical.new(3), env.action_spec
      assert_equal D::Unbounded.new(shape: [2]), env.observation_spec[:state, :position]
      state = env.reset
      assert_close [5.0, 0.5], state.get(%i[state position])
      following = env.step(state.set(:action, 2)).get(:next)
      assert_equal [12.0, 1, :uint8, false],
                   [following[:reward].item, following[:state, :level].item, following[:image].dtype,
                    following[:done].item]
      last = env.step(Envs.step_mdp(state).set(:action, 0))
      assert last.get(%i[next terminated]).item
      assert_raises(Envs::GymnasiumBridge::Error) { env.step(last) }
      assert_close [-1.0, 0.5], env.reset.get(%i[state position])
      assert Envs.check_env_specs(env)
    end
  end

  def test_gymnasium_rendering
    with_python do
      env = keep(Envs::TransformedEnv.new(Envs::GymnasiumEnv.new('Discrete', render_mode: 'rgb_array'),
                                          Envs::PixelRenderTransform.new))
      data = env.rollout(3)
      assert_equal [3, 4, 6, 3], data[:pixels].sizes
      assert_equal [1, 2, 3], to_a(data[:next, :pixels].amax([1, 2, 3]))
      plain = keep(Envs::GymnasiumEnv.new('Box'))
      assert_match(/rgb_array/, assert_raises(ArgumentError) { plain.render(nil) }.message)
    end
  end

  def test_gymnasium_action_spaces_and_errors
    with_python do
      %w[Box Multi].each do |name|
        env = keep(Envs::ParallelEnv.new(2) { Envs::GymnasiumEnv.new(name) })
        data = env.rollout(3)
        assert_close data.get(:action).to(:float32).sum([-1]), data.get(%i[next reward]).squeeze(-1)
      end
      error = assert_raises(Envs::GymnasiumBridge::Error) { Envs::GymnasiumEnv.new('Other') }
      assert_match(/unknown environment Other/, error.message)
    end
    assert_raises(Envs::GymnasiumBridge::Error) { Envs::GymnasiumEnv.new('Box', python: 'missing-python') }
  end

  private

  def keep(resource)
    (@resources ||= []) << resource
    resource
  end

  def policy
    spec = D::Categorical.new(2)
    actor = Modules::QValueActor.new(Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [8]), spec: spec)
    greedy = Modules::EGreedyModule.new(spec: spec, eps_end: 0.0, annealing_num_steps: 1000)
    Modules::TensorDictSequential.new(actor, greedy)
  end

  # Uruchamia blok z atrapą pakietu gymnasium. Atrapa korzysta z numpy.
  def with_python(&)
    skip 'python3 with numpy is required' unless system('python3', '-c', 'import numpy', err: File::NULL)

    previous = ENV.fetch('PYTHONPATH', nil)
    ENV['PYTHONPATH'] = File.join(__dir__, 'fixtures', 'python')
    capture_subprocess_io(&)
  ensure
    ENV['PYTHONPATH'] = previous
  end
end
