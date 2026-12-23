# frozen_string_literal: true

require_relative 'device_case'

# Specyfikacje, bufory, środowiska, straty z porównania z TorchRL i trenery na zastępczym urządzeniu.
class DeviceTest < DeviceCase
  def test_fake_device_finds_tensors_left_on_the_cpu
    network = Modules::MLP.new(in_features: 3, out_features: 1, num_cells: [4])
    assert_raises(RuntimeError) { network.forward(fake(T.zeros([2, 3]))) }
    network.to(FAKE)
    assert_equal FAKE, network.forward(fake(T.zeros([2, 3]))).device
    assert_raises(RuntimeError) { fake(T.zeros([2])) + T.zeros([2]) }
    assert_raises(RuntimeError) { T.stack([fake(T.zeros([2])), T.zeros([2])], 0) }
  end

  ReferenceTest::CASES.each do |name, (type, networks, options)|
    define_method(:"test_loss_#{name}") do
      builder = ReferenceTest.new(name)
      parts = networks.map { |network| builder.send(network).to(FAKE) }
      loss = Objectives.const_get(type).new(*parts, **options)
      input = Reference.tensors(Reference::DATA['losses'][name.to_s]['input'])
      batch = fake(TensorDict.new(input, input[:observation].sizes[0...-1]))
      losses = loss.call(batch)
      assert_device losses
      loss.total(losses).backward
      optimizer = T::Optim::Adam.new(loss.parameters, lr: 1e-3)
      optimizer.step
      Objectives::SoftUpdate.new(loss, tau: 0.1).step if loss.target_pairs.any?
      assert_equal FAKE, loss.device
      # Współczynnik beta jest liczbą Ruby.
      assert_device loss.state_dict.exclude(:beta)
    end
  end

  # Środowiska: nazwa i blok tworzący środowisko na procesorze.
  ENVS = {
    pendulum: -> { Envs::PendulumEnv.new(batch_size: [2]) },
    pendulum_transforms: lambda {
      Envs::TransformedEnv.new(
        Envs::PendulumEnv.new(batch_size: [2]), Envs::ActionScaling.new, Envs::StepCounter.new(max_steps: 9),
        Envs::InitTracker.new, Envs::RewardSum.new, Envs::VecNorm.new, Envs::TargetReturn.new(1.0),
        Envs::TrajCounter.new, Envs::RandomTruncationTransform.new(2, 5, prob: 0.5),
        Envs::ObservationNorm.new(loc: [0.0, 0.0, 0.0], scale: [1.0, 1.0, 1.0]),
        Envs::TensorDictPrimer.new({ state: D::Unbounded.new(shape: [4]) }), Envs::PixelRenderTransform.new
      )
    },
    pendulum_discretized: lambda {
      Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [2]),
                               Envs::ActionDiscretizer.new(3, sampling: :random, one_hot: true))
    },
    cart_pole: -> { Envs::CartPoleEnv.new(batch_size: [2], one_hot: true) },
    catch: lambda {
      Envs::TransformedEnv.new(Envs::CatchEnv.new(batch_size: [2]), Envs::ToTensorImage.new, Envs::GrayScale.new,
                               Envs::OneHotAction.new)
    },
    tic_tac_toe: -> { Envs::TicTacToeEnv.new(batch_size: [2], single_player: true) },
    spread: -> { Envs::SpreadEnv.new(batch_size: [2]) },
    serial: -> { Envs::SerialEnv.new(2) { Envs::PendulumEnv.new } }
  }.freeze

  ENVS.each do |name, factory|
    define_method(:"test_env_#{name}") do
      env = factory.call.to(FAKE)
      assert_equal FAKE, env.device
      assert_device env.reset
      assert_device env.rollout(3, break_when_any_done: false)
      assert(env.output_specs.values.all? { |spec| spec.each_leaf.all? { |_, leaf| leaf.device == FAKE } })
      assert_device env.output_specs[nil].zero
      env.load_state_dict(env.state_dict.to(device: 'cpu'))
      assert_device env.rollout(2, break_when_any_done: false)
    end
  end

  def test_specs
    specs = [D::Bounded.new(low: [-1.0, 0.0], high: 1.0), D::Unbounded.new(shape: [2]), D::Categorical.new(3),
             D::OneHot.new(3), D::MultiCategorical.new([2, 3]), D::MultiOneHot.new([2, 3]), D::Binary.new(shape: [2]),
             D::Bounded.new(low: 0, high: 4, dtype: :int64)]
    specs.each do |spec|
      moved = spec.to(FAKE)
      assert_equal 'cpu', spec.device
      [moved.rand([2]), moved.zero, moved.one, moved.project(moved.rand), moved.expand([2]).rand].each do |tensor|
        assert_equal FAKE, tensor.device, spec.inspect
      end
    end
  end

  def test_tensordict
    dict = TensorDict.new({ obs: T.zeros([2, 3]), next: { done: [[true], [false]] } }, [2])
    moved = fake(dict)
    assert_equal ['cpu', FAKE], [dict.device, moved.device]
    moved.set(:number, 1.0).set(:list, [1, 2])
    assert_device moved
    assert_nil TensorDict.new.device
    moved[[0, 1]].each_leaf { |_, tensor| assert_equal FAKE, tensor.device }
    moved[0..0] = dict[0..0].set(:number, 0.0).set(:list, [0])
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'dict.pt')
      assert_device TensorDict.load(moved.save(path) && path), 'cpu'
    end
  end

  def transitions = Envs::PendulumEnv.new(batch_size: [4]).rollout(8).flatten

  def test_storages_and_samplers
    data = transitions
    ends = { end_key: %i[next done] }
    [D::RandomSampler.new, D::SamplerWithoutReplacement.new, D::PrioritizedSampler.new(50, alpha: 0.6, beta: 0.4),
     D::SliceSampler.new(slice_len: 2, **ends)].each do |sampler|
      buffer = D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(50, device: FAKE), sampler: sampler, batch_size: 4)
      buffer.extend(data)
      assert_device buffer.sample
      buffer.update_tensordict_priority(buffer.sample.set(:td_error, T.ones([4], device: FAKE)))
    end
    buffer = D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(50), batch_size: 4)
    buffer.extend(fake(data))
    assert_device buffer.sample
  end

  def test_cpu_storage_accepts_data_from_the_device
    memmap = D::ReplayBuffer.new(storage: D::LazyMemmapStorage.new(50), batch_size: 4)
    memmap.extend(fake(transitions))
    assert_device memmap.sample, 'cpu'
  end

  def test_data_transforms
    batch = fake(Envs::PendulumEnv.new(batch_size: [2]).rollout(6))
    assert_device D::MultiStep.new(gamma: 0.9, n_steps: 3).call(batch.clone)
    assert_device D::ActionChunkTransform.new(3).call(batch.clone)
    assert_device Collectors.split_trajectories(batch)
    assert_device Objectives::GAE.new(gamma: 0.9, lmbda: 0.9, value_network: critic(3).to(FAKE)).call(batch)
  end

  def mlp(inputs, outputs) = Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [4])
  def critic(size) = Modules::ValueOperator.new(mlp(size, 1))

  def test_distributions
    loc = T.zeros([2, 3], device: FAKE)
    [Distributions::IndependentNormal.new(loc: loc, scale: 1.0),
     Distributions::TanhNormal.new(loc: loc, scale: loc.exp, low: -2.0, high: 2.0),
     Distributions::Categorical.new(logits: loc), Distributions::OneHotCategorical.new(logits: loc),
     Distributions::Delta.new(param: loc)].each do |distribution|
      sample = distribution.sample([2])
      assert_equal [FAKE] * 3, [sample, distribution.log_prob(sample), distribution.deterministic_sample].map(&:device)
    end
  end

  def test_exploration
    spec = D::Bounded.new(low: [-1.0], high: [1.0])
    discrete = D::Categorical.new(3)
    modules = [Modules::EGreedyModule.new(spec: discrete), Modules::AdditiveGaussianModule.new(spec: spec),
               Modules::OrnsteinUhlenbeckModule.new(spec: spec)]
    actions = [T.zeros([2], dtype: :int64), T.zeros([2, 1]), T.zeros([2, 1])]
    modules.zip(actions) { |item, action| assert_device item.call(fake(TensorDict.new({ action: action }, [2]))) }
    actor = Modules::Actor.new(mlp(3, 1), spec: spec).to(FAKE)
    assert_device actor.call(fake(TensorDict.new({ observation: T.zeros([2, 3]) }, [2])))
  end

  def test_value_norms_follow_the_data
    [Modules::PopArtValueNorm, Modules::RunningValueNorm, Modules::PercentileValueNorm].each do |type|
      norm = type.new
      value = T.ones([4, 1], device: FAKE)
      assert_equal [FAKE] * 2, [norm.normalize(value), norm.update(value).denormalize(value)].map(&:device)
      assert_device norm.state_dict
      norm.load_state_dict(norm.state_dict.to(device: 'cpu'))
      assert_equal FAKE, norm.normalize(value).device
    end
  end

  def test_recurrent_modules
    [Modules::LSTMModule, Modules::GRUModule].each do |type|
      layer = type.new(input_size: 3, hidden_size: 4, in_key: :observation, out_key: :features)
      env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [2]), Envs::InitTracker.new,
                                     layer.make_tensordict_primer).to(FAKE)
      layer.to(FAKE)
      policy = Modules::TensorDictSequential.new(layer, Modules::Actor.new(mlp(4, 1), in_keys: [:features]).to(FAKE))
      assert_device env.rollout(3, policy: policy)
    end
  end

  def test_planners
    model = Modules::TensorDictModule.new(->(state, action) { [state + action, state] }, in_keys: %i[state action],
                                                                                         out_keys: %i[state reward])
    spec = D::Composite.new({ state: D::Unbounded.new(shape: [1]) })
    env = Envs::ModelBasedEnv.new(model, observation_spec: spec, action_spec: D::Bounded.new(low: [-1.0], high: [1.0]))
    advantage = Objectives::TDLambdaEstimator.new(
      gamma: 0.9, lmbda: 0.9, value_network: Modules::ValueOperator.new(mlp(1, 1), in_keys: [:state]).to(FAKE)
    )
    options = { planning_horizon: 2, optim_steps: 2, num_candidates: 5, top_k: 2 }
    dict = fake(TensorDict.new({ state: T.zeros([2, 1]) }, [2]))
    planners = [Modules::CEMPlanner.new(env, **options),
                Modules::MPPIPlanner.new(env, advantage_module: advantage, **options)]
    planners.each { |planner| assert_device planner.call(dict.clone) }
  end

  # Trener na urządzeniu; środowisko na procesorze albo na tym samym urządzeniu.
  def assert_trains(trainer, env_device)
    trainer.attach(Trainers::Evaluator.new(trainer.collector.env, trainer.collector.policy, interval: 1, max_steps: 2))
    before = trainer.optim_count
    trainer.train
    assert_operator trainer.optim_count, :>, before
    assert_equal [FAKE, env_device], [trainer.loss.device, trainer.collector.env.device]
    assert_device trainer.loss.state_dict
    Dir.mktmpdir { |directory| trainer.save(directory).load(directory) }
  end

  ['cpu', FAKE].each do |place|
    { ppo: :mlp_ppo, dqn: :mlp_dqn, sac: :mlp_sac }.each do |name, builder|
      define_method(:"test_#{name}_trainer_with_env_on_#{place}") { assert_trains(send(builder, place), place) }
    end

    define_method(:"test_dreamer_trainer_with_env_on_#{place}") do
      builder = WorldModelTrainersTest
      [[:pendulum, {}], [:catch_env, { observation_key: :pixels, image: builder::IMAGE }]].each do |factory, options|
        env = builder.new('x').send(factory).to(place)
        agent = Modules::DreamerV3Agent.new(env, **builder::SMALL, **options)
        assert_trains(Trainers::DreamerV3Trainer.from_env(env, agent: agent, total_frames: 48, frames_per_batch: 24,
                                                               batch_size: 2, slice_len: 8, replay_ratio: 1.3,
                                                               imagination_horizon: 3, device: FAKE), place)
      end
    end

    define_method(:"test_td_mpc2_trainer_with_env_on_#{place}") do
      builder = WorldModelTrainersTest.new('x')
      env = builder.pendulum.to(place)
      builder.define_singleton_method(:pendulum) { env }
      assert_trains(builder.td_mpc2(device: FAKE), place)
    end
  end

  def builder = TrainersTest.new('x')

  def mlp_ppo(place)
    env = builder.cart_pole(extra: [Envs::VecNorm.new]).to(place)
    builder.ppo(env: env, device: FAKE, target_kl: 0.01)
  end

  def mlp_dqn(place)
    builder.dqn(env: builder.cart_pole.to(place), device: FAKE, prioritized: true, n_steps: 3)
  end

  def mlp_sac(place)
    source = builder
    trainer = source.sac(device: FAKE)
    trainer.collector.env.to(place)
    trainer
  end
end
