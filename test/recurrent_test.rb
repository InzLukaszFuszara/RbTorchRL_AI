# frozen_string_literal: true

require_relative 'test_helper'

# Porównanie sieci rekurencyjnych z wynikami oryginalnej biblioteki TorchRL.
class RecurrentReferenceTest < TorchTest
  DATA = Reference::DATA.fetch('recurrent')
  EPS = 1e-5
  MODULES = { lstm: [:LSTMModule, { num_layers: 2 }], gru: [:GRUModule, { num_layers: 2 }],
              gru_bidirectional: [:GRUModule, { bidirectional: true }] }.freeze

  MODULES.each do |name, (type, options)|
    define_method(:"test_#{name}_matches_torchrl") do
      layer = Modules.const_get(type).new(input_size: 3, hidden_size: 5, in_key: :observation, out_key: :features,
                                          **options)
      load_weights(layer.parameters, DATA.dig(name.to_s, 'weights'))
      input = dict(DATA.dig(name.to_s, 'input'))
      { true => 'sequence', false => 'steps' }.each do |mode, expected|
        output = Modules.with_recurrent_mode(mode) { layer.call(input.clone(recurse: false)) }
        assert_entries DATA.dig(name.to_s, expected), output
      end
      burned = RbTorchRLAI::Data::BurnInTransform.new(layer, burn_in: 2).call(input)
      check_burn_in(input, dict(DATA.dig(name.to_s, 'burn_in'), [2, 4]), burned)
    end
  end

  def test_recurrent_ppo_matches_torchrl
    reference = DATA.fetch('ppo')
    loss = ppo_loss
    load_weights(loss.parameters, reference['weights'].values)
    input = dict(reference['input'])
    assert_close Reference.tensor(reference['advantage']),
                 loss.value_estimator.call(input.clone(recurse: false)).get(:advantage), tolerance: EPS
    losses = loss.call(input)
    assert_entries reference['losses'], losses, tolerance: 1e-4
    loss.total(losses).backward
    reference['grads'].values.zip(loss.parameters) do |expected, parameter|
      assert_close Reference.tensor(expected), parameter.grad, tolerance: 1e-4
    end
  end

  def test_split_trajectories_matches_torchrl
    output = RbTorchRLAI::Collectors.split_trajectories(dict(DATA.dig('split', 'input')))
    assert_equal [5, 4], output.batch_size
    assert_entries DATA.dig('split', 'output'), output
  end

  private

  def ppo_loss
    lstm = Modules::LSTMModule.new(input_size: 3, hidden_size: 5, in_keys: %i[observation actor_h actor_c],
                                   out_keys: [:features, %i[next actor_h], %i[next actor_c]])
    params = Modules::TensorDictModule.new(Modules::Sequential.new(T::Nn::LinearImpl.new(5, 4), Modules::NormalParamExtractor.new),
                                           in_keys: [:features], out_keys: %i[loc scale])
    actor = Modules::ProbabilisticActor.new(Modules::TensorDictSequential.new(lstm, params), in_keys: %i[loc scale],
                                                                                             distribution_class: Distributions::IndependentNormal)
    gru = Modules::GRUModule.new(input_size: 3, hidden_size: 5, in_keys: %i[observation critic_state],
                                 out_keys: [:critic_features, %i[next critic_state]])
    value = Modules::ValueOperator.new(T::Nn::LinearImpl.new(5, 1), in_keys: [:critic_features])
    Objectives::ClipPPOLoss.new(actor, Modules::TensorDictSequential.new(gru, value), clip_epsilon: 0.1)
                           .make_value_estimator(:gae, gamma: 0.9, lmbda: 0.8)
  end

  # TorchRL wpisuje stan rozgrzewki także w pierwszym kroku nowego epizodu; tu taki krok zachowuje własny stan.
  def check_burn_in(input, expected, actual)
    assert_equal [2, 4], actual.batch_size
    assert_equal [[true], [false]], to_a(actual.get(:is_init).select(1, 0))
    expected.each_leaf do |key, value|
      assert_close value.select(0, 1), actual.get(key).select(0, 1), key, tolerance: EPS
      assert_close input.get(key).select(0, 0).narrow(0, 2, 4), actual.get(key).select(0, 0), key
    end
  end

  def dict(entry, shape = [2, 6])
    TensorDict.new(Reference.tensors(entry), shape)
  end

  def load_weights(parameters, values)
    assert_equal values.size, parameters.size
    T::NoGradGuard.new { parameters.zip(values) { |parameter, value| parameter.copy_(Reference.tensor(value)) } }
  end

  def assert_entries(expected, actual, tolerance: EPS)
    TensorDict.new(Reference.tensors(expected)).each_leaf do |key, value|
      assert_close value, actual.get(key), key, tolerance: tolerance
    end
  end
end

# Zachowanie modułów rekurencyjnych i narzędzi do trajektorii.
class RecurrentTest < TorchTest
  D = RbTorchRLAI::Data
  Collectors = RbTorchRLAI::Collectors

  def test_steps_in_environment_equal_sequence_mode
    [Modules::LSTMModule, Modules::GRUModule].each do |type|
      layer = type.new(input_size: 4, hidden_size: 6, in_key: :observation, out_key: :features)
      env = recurrent_env(layer)
      collector = Collectors::Collector.new(env, policy(layer), frames_per_batch: 60)
      collector.collect
      batch = collector.collect
      assert batch.get(:is_init).any.item, 'expected episode boundaries inside the batch'
      recomputed = Modules.with_recurrent_mode(true) { layer.call(batch.clone(recurse: false)) }
      assert_close batch.get(:features), recomputed.get(:features)
    end
  end

  def test_primer_passes_environment_checks
    layer = Modules::LSTMModule.new(input_size: 4, hidden_size: 6, num_layers: 2, in_key: :observation, out_key: :f)
    env = recurrent_env(layer)
    assert Envs.check_env_specs(env)
    assert_equal [3, 2, 6], env.reset.get(:recurrent_state_h).sizes
  end

  def test_policy_state_reaches_serial_and_base_environments
    layer = Modules::GRUModule.new(input_size: 4, hidden_size: 2, in_key: :observation, out_key: :f)
    serial = Envs::SerialEnv.new(2) do
      Envs::TransformedEnv.new(Envs::CartPoleEnv.new, Envs::StepCounter.new(max_steps: 3), Envs::InitTracker.new,
                               layer.make_tensordict_primer)
    end
    [serial, Envs::TransformedEnv.new(serial, Envs::RewardSum.new)].each do |env|
      data = env.rollout(8, policy: policy(layer), break_when_any_done: false)
      state = data.get(:recurrent_state)
      assert_close data.get(%i[next recurrent_state]).narrow(1, 0, 2), state.narrow(1, 1, 2)
      assert_operator state.narrow(1, 1, 2).abs.sum.item, :>, 0
      assert_close T.zeros([2, 1, 2]), state.select(1, 3)
    end
  end

  def test_primer_values
    spec = { a: D::Unbounded.new(shape: [2]), b: D::Bounded.new(low: 1.0, high: 2.0, shape: [1]) }
    dict = TensorDict.new({}, [3])
    fixed = Envs::TensorDictPrimer.new(spec, default_value: { a: 4.0, b: -> { T.full([3, 1], 1.5) } }).call(dict)
    assert_close T.full([3, 2], 4.0), fixed.get(:a)
    assert_close T.full([3, 1], 1.5), fixed.get(:b)
    random = Envs::TensorDictPrimer.new(spec, random: true).call(dict).get(:b)
    assert random.ge(1.0).all.item && random.le(2.0).all.item
    assert_raises(ArgumentError) { Envs::TensorDictPrimer.new(spec, default_value: { a: 1.0 }) }
    assert_raises(ArgumentError) { Envs::TensorDictPrimer.new(spec, default_value: -> { T.zeros([1]) }).call(dict) }
  end

  def test_recurrent_mode_is_restored_and_overrides_the_module
    layer = Modules::GRUModule.new(input_size: 1, hidden_size: 1, in_key: :x, out_key: :y,
                                   default_recurrent_mode: true)
    assert_predicate layer, :recurrent_mode?
    assert_raises(RuntimeError) do
      Modules.with_recurrent_mode(false) do
        refute_predicate layer, :recurrent_mode?
        raise 'stop'
      end
    end
    assert_nil Modules.recurrent_mode
  end

  def test_missing_states_start_from_zero
    layer = Modules::GRUModule.new(input_size: 2, hidden_size: 3, in_key: :x, out_key: :y)
    dict = TensorDict.new({ x: T.rand([2]), is_init: T.tensor([false]) })
    zero = dict.clone(recurse: false).set(:recurrent_state, T.zeros([1, 3]))
    assert_close layer.call(zero).get(:y), layer.call(dict).get(:y)
    assert_equal [3], dict.get(:y).sizes
  end

  def test_invalid_recurrent_arguments
    type = Modules::LSTMModule
    assert_raises(ArgumentError) { type.new(in_key: :x, out_key: :y) }
    assert_raises(ArgumentError) { type.new(input_size: 1, hidden_size: 1, in_key: :x) }
    assert_raises(ArgumentError) { type.new(input_size: 1, hidden_size: 1, in_keys: %i[x h], out_key: :y) }
    layer = type.new(input_size: 1, hidden_size: 1, in_key: :x, out_keys: [:y, :h, %i[next recurrent_state_c]])
    assert_raises(ArgumentError) { layer.make_tensordict_primer }
    assert_raises(KeyError) { layer.call(TensorDict.new({ x: T.zeros([1]) })) }
    partial = TensorDict.new({ x: T.zeros([1]), is_init: T.tensor([true]), recurrent_state_h: T.zeros([1, 1]) })
    assert_raises(KeyError) { layer.call(partial) }
    assert_raises(ArgumentError) { Modules.with_recurrent_mode(true) { layer.call(partial) } }
  end

  def test_copied_module_has_independent_weights
    layer = Modules::GRUModule.new(input_size: 2, hidden_size: 3, in_key: :x, out_key: :y)
    copy = Modules.deep_copy(layer)
    T::NoGradGuard.new { copy.parameters.each(&:zero_) }
    assert_operator layer.parameters.first.abs.sum.item, :>, 0
  end

  def test_double_dqn_with_recurrent_network_on_slices
    loss, buffer = recurrent_dqn
    batch = buffer.sample
    losses = loss.call(batch)
    loss.total(losses).backward
    assert(loss.parameters.all? { |parameter| parameter.grad.abs.sum.item.positive? })
    buffer.update_tensordict_priority(batch)
    assert_equal [12], buffer.sample.batch_size
  end

  def test_trainer_with_shared_encoder_and_whole_sequences
    layer = Modules::GRUModule.new(input_size: 4, hidden_size: 6, in_key: :observation, out_key: :features)
    loss = shared_ppo(layer)
    assert_equal 4 + 2 + 2, loss.parameters.size
    buffer = D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(3), batch_size: 2)
    collector = Collectors::Collector.new(recurrent_env(layer), loss.actor_network, frames_per_batch: 30,
                                                                                    total_frames: 60)
    before = layer.parameters.first.detach.clone
    RbTorchRLAI::Trainers::Trainer.new(collector: collector, loss: loss, replay_buffer: buffer, flatten: false,
                                       optimizer: T::Optim::Adam.new(loss.parameters, lr: 0.01), optim_steps: 2,
                                       preprocess: Objectives::GAE.new(gamma: 0.9, lmbda: 0.9,
                                                                       value_network: loss.critic_network)).train
    assert_equal [2, 10], buffer.sample.batch_size
    assert_equal [2, 10], buffer.sample.get(:index).sizes
    refute T.equal(before, layer.parameters.first)
  end

  def test_slices_mark_their_first_step
    _, buffer = recurrent_dqn
    starts = buffer.sample.get(:is_init).reshape([3, 4])
    assert starts.select(1, 0).all.item
  end

  def test_split_trajectories_by_collector_ids
    env = Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: [2], seed: 0), Envs::StepCounter.new(max_steps: 4))
    batch = Collectors::Collector.new(env, frames_per_batch: 20).collect
    split = Collectors.split_trajectories(batch)
    mask = split.get(%i[collector mask])
    assert_equal 20, mask.sum.item
    assert_equal split.batch_size, mask.sizes
    assert_close batch.get(:observation).reshape([20, 4]), T.index(split.get(:observation), [mask])
    refute batch.key?(%i[collector mask]), 'the input must stay unchanged'
  end

  def test_burn_in_edge_cases
    layer = Modules::GRUModule.new(input_size: 2, hidden_size: 3, in_key: :x, out_key: :y)
    dict = TensorDict.new({ x: T.rand([1, 4, 2]), is_init: T.zeros([1, 4, 1], dtype: :bool) }, [1, 4])
    assert_same dict, D::BurnInTransform.new(layer, burn_in: 0).call(dict)
    assert_raises(ArgumentError) { D::BurnInTransform.new(layer, burn_in: 4).call(dict) }
    assert_raises(ArgumentError) { D::BurnInTransform.new(layer, burn_in: -1) }

    whole = Modules.with_recurrent_mode(true) { layer.call(dict.clone(recurse: false)) }.get(:y)
    rest = D::BurnInTransform.new(layer, burn_in: 3).call(dict)
    assert_equal %i[is_init recurrent_state x], rest.keys.sort
    assert_close whole.select(1, 3), layer.call(rest).get(:y).select(1, 0)
  end

  private

  def recurrent_env(layer)
    Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: [3], seed: 0), Envs::StepCounter.new(max_steps: 7),
                             Envs::InitTracker.new, layer.make_tensordict_primer)
  end

  # Krok sieci rekurencyjnej i losowa akcja.
  def policy(layer)
    spec = D::Categorical.new(2)
    lambda do |dict|
      T::NoGradGuard.new { layer.call(dict) }
      dict.set(:action, spec.rand(dict.batch_size))
    end
  end

  def shared_ppo(layer)
    logits = Modules::TensorDictModule.new(T::Nn::LinearImpl.new(6, 2), in_keys: [:features], out_keys: [:logits])
    policy = Modules::TensorDictSequential.new(layer, logits)
    actor = Modules::ProbabilisticActor.new(policy, in_keys: [:logits], return_log_prob: true,
                                                    distribution_class: Distributions::Categorical)
    value = Modules::ValueOperator.new(T::Nn::LinearImpl.new(6, 1), in_keys: [:features])
    Objectives::ClipPPOLoss.new(actor, Modules::TensorDictSequential.new(layer, value))
  end

  def recurrent_dqn
    layer = Modules::GRUModule.new(input_size: 4, hidden_size: 6, in_key: :observation, out_key: :features)
    values = Modules::QValueActor.new(T::Nn::LinearImpl.new(6, 2), in_keys: [:features], action_space: :categorical)
    sampler = D::PrioritizedSliceSampler.new(200, slice_len: 4, alpha: 0.7, beta: 0.5,
                                                  traj_key: %i[collector traj_ids], seed: 0)
    buffer = D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(200), sampler: sampler, batch_size: 12)
    buffer.extend(Collectors::Collector.new(recurrent_env(layer), policy(layer), frames_per_batch: 60).collect.flatten)
    network = Modules::TensorDictSequential.new(layer, values)
    [Objectives::DQNLoss.new(network, double_dqn: true), buffer]
  end
end
