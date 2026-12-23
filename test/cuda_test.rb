# frozen_string_literal: true

require_relative 'test_helper'
require_relative 'reference_test'
require_relative 'world_model_trainers_test'
require_relative 'trainers_test'

# Obliczenia na karcie graficznej NVIDIA. Bez niej testy są pomijane.
#
# RBTORCHRL_DEVICE wybiera inne urządzenie, np. cuda:1. Wartość cpu sprawdza same testy bez karty.
class CudaTest < TorchTest
  DEVICE = ENV.fetch('RBTORCHRL_DEVICE', 'cuda')
  D = RbTorchRLAI::Data
  Trainers = RbTorchRLAI::Trainers

  def setup
    skip 'needs an NVIDIA GPU' if DEVICE.start_with?('cuda') && !T::Cuda.is_available
    super
  end

  def assert_moved(dict)
    dict.each_leaf { |key, tensor| assert_operator tensor.device, :start_with?, DEVICE, key.inspect }
  end

  # Straty i gradienty z tych samych wag i danych są takie same jak na procesorze. Losowe straty są pominięte.
  %i[dqn double_dqn ddpg iql a2c ppo clip_ppo kl_ppo reinforce bc discrete_sac discrete_cql discrete_iql
     distributional_dqn].each do |name|
    define_method(:"test_#{name}_equals_the_cpu_result") do
      type, networks, options = ReferenceTest::CASES.fetch(name)
      parts = networks.map { |network| ReferenceTest.new('x').send(network) }
      input = Reference.tensors(Reference::DATA['losses'][name.to_s]['input'])
      batch = TensorDict.new(input, input[:observation].sizes[0...-1])
      losses = ['cpu', DEVICE].map do |device|
        copies = parts.map { |part| Modules.deep_copy(part) }
        Modules.place(device, *copies)
        Objectives.const_get(type).new(*copies, **options)
      end
      # Drugi krytyk ma losowe wagi, więc trzeba je przenieść.
      losses.last.load_state_dict(losses.first.state_dict)
      expected, actual = losses.map { |loss| results(loss, batch.to(device: loss.device)) }
      expected.zip(actual) { |first, second| assert_close first, second.cpu, tolerance: 1e-3 * [1, largest(first)].max }
    end
  end

  def largest(tensor) = tensor.abs.max.item

  # Wartości strat i gradienty.
  def results(loss, batch)
    losses = loss.call(batch)
    loss.total(losses).backward
    [*losses.keys.sort.grep(/^loss/).map { |key| losses[key].detach }, *loss.parameters.filter_map(&:grad)]
  end

  def test_episodes_do_not_depend_on_the_device
    [Envs::PendulumEnv, Envs::CartPoleEnv].each do |type|
      expected, actual = ['cpu', DEVICE].map do |device|
        env = type.new(batch_size: [3], seed: 0).to(device)
        env.rollout(5, policy: ->(dict) { dict.set(:action, env.action_spec.zero) })
      end
      assert_moved actual
      expected.each_leaf { |key, tensor| assert_close tensor.to(:float32), actual[key].cpu.to(:float32), key }
    end
  end

  def test_buffer_on_the_device
    data = Envs::PendulumEnv.new(batch_size: [4]).rollout(8).flatten
    buffer = D::PrioritizedReplayBuffer.new(storage: D::LazyTensorStorage.new(50, device: DEVICE), batch_size: 4)
    buffer.extend(data)
    assert_moved buffer.sample
    assert_equal data, buffer[0...32].to(device: 'cpu')
  end

  def test_worker_processes_use_a_cpu_copy_of_the_policy
    policy = Modules::Actor.new(Modules::MLP.new(in_features: 3, out_features: 1, num_cells: [4])).to(DEVICE)
    collector = RbTorchRLAI::Collectors::MultiSyncCollector.new(2, policy, frames_per_batch: 8, total_frames: 16) do
      Envs::PendulumEnv.new(batch_size: [2])
    end
    collector.each { |batch| assert_equal 'cpu', batch.device }
    assert_equal 16, collector.frames
  ensure
    collector&.close
  end

  # Uczenie przerwane i dokończone w nowym trenerze daje te same wagi.
  def assert_resumes(interval)
    Dir.mktmpdir do |directory|
      whole = yield.attach(Trainers::Checkpointer.new(directory, interval: interval, keep: nil)).train
      T.manual_seed(99)
      resumed = yield.load(Trainers::Checkpointer.all(directory).first).train
      assert_moved whole.loss.state_dict
      whole.loss.state_dict.each_leaf do |key, tensor|
        assert_close tensor.cpu, resumed.loss.state_dict.get(key).cpu, key, tolerance: 1e-4
      end
    end
  end

  def builder = TrainersTest.new('x')
  def test_ppo_resumes = assert_resumes(48) { builder.ppo(env: builder.cart_pole.to(DEVICE), device: DEVICE) }
  def test_dqn_resumes = assert_resumes(48) { builder.dqn(device: DEVICE, prioritized: true, n_steps: 3) }
  def test_sac_resumes = assert_resumes(24) { builder.sac(device: DEVICE) }
  def test_td_mpc2_resumes = assert_resumes(24) { WorldModelTrainersTest.new('x').td_mpc2(device: DEVICE) }

  def test_dreamer_resumes
    source = WorldModelTrainersTest
    assert_resumes(24) do
      env = source.new('x').catch_env.to(DEVICE)
      agent = Modules::DreamerV3Agent.new(env, observation_key: :pixels, image: source::IMAGE, **source::SMALL)
      Trainers::DreamerV3Trainer.from_env(env, agent: agent, total_frames: 72, frames_per_batch: 24, batch_size: 2,
                                               slice_len: 8, replay_ratio: 1.3, imagination_horizon: 3, device: DEVICE)
    end
  end
end
