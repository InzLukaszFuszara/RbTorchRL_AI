# frozen_string_literal: true

# Liczba kroków na sekundę przy zbieraniu danych w jednym i w kilku procesach:
#   OMP_NUM_THREADS=1 ruby -Ilib tools/bench_parallel.rb cartpole
#   OMP_NUM_THREADS=1 RBTORCHRL_PYTHON=venv/bin/python ruby -Ilib tools/bench_parallel.rb Hopper-v5
require 'rbtorchrl_ai'

RL = RbTorchRLAI
ID = ARGV.fetch(0, 'cartpole')
COUNT = Integer(ARGV.fetch(1, 4))
STEPS = Integer(ARGV.fetch(2, 1000))

FACTORY = lambda do |index|
  next RL::Envs::CartPoleEnv.new(seed: index) if ID == 'cartpole'

  RL::Envs::TransformedEnv.new(RL::Envs::GymnasiumEnv.new(ID, seed: index), RL::Envs::DoubleToFloat.new)
end

# Mierzy blok po krótkim rozruchu i zwraca liczbę kroków na sekundę.
def measure(name)
  yield 50
  start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  yield STEPS
  elapsed = Process.clock_gettime(Process::CLOCK_MONOTONIC) - start
  puts format('%<name>-20s %<speed>8d kroków/s', name: name, speed: COUNT * STEPS / elapsed)
end

probe = FACTORY.call(0)
spec = probe.action_spec
discrete = spec.is_a?(RL::Data::Categorical)
network = RL::Modules::MLP.new(in_features: probe.observation_spec[:observation].shape.last,
                               out_features: discrete ? spec.n : spec.shape.last, num_cells: [64, 64])
policy = (discrete ? RL::Modules::QValueActor : RL::Modules::Actor).new(network, spec: spec)
probe.close

RbTorchAI::NoGradGuard.new do
  [RL::Envs::SerialEnv, RL::Envs::ParallelEnv].each do |type|
    env = type.new(COUNT, seed: 0, &FACTORY)
    measure(type.name.split('::').last) { |steps| env.rollout(steps, policy: policy, break_when_any_done: false) }
    env.close
  end
end

[RL::Collectors::MultiSyncCollector, RL::Collectors::MultiAsyncCollector].each do |type|
  size = type == RL::Collectors::MultiSyncCollector ? 100 * COUNT : 100
  collector = type.new(COUNT, policy, frames_per_batch: size, &FACTORY)
  measure(type.name.split('::').last) { |steps| (steps * COUNT).fdiv(size).ceil.times { collector.collect } }
  collector.close
end
