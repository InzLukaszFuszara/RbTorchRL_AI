# frozen_string_literal: true

# Planowanie na uczonym modelu: sieć uczy się ruchu wahadła i nagrody na losowych danych, a CEM wybiera akcje,
# sprawdzając ich skutki w tym modelu. Nie ma tu uczonej polityki.
#   ruby -Ilib examples/planning_pendulum.rb [liczba_kroków_danych]
require 'rbtorchrl_ai'

RL = RbTorchRLAI
T = RbTorchAI

FRAMES = Integer(ARGV.fetch(0, 20_000))
EPISODE = 200

T.manual_seed(0)
started = Process.clock_gettime(Process::CLOCK_MONOTONIC)

# Losowe trajektorie z wielu stanów początkowych.
env = RL::Envs::PendulumEnv.new(batch_size: [FRAMES / 50], seed: 0)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(FRAMES), batch_size: 256)
buffer.extend(env.rollout(50).flatten)

# Model przewiduje zmianę obserwacji i nagrodę. Prędkość i nagroda są dzielone, żeby cechy miały podobną skalę.
SCALE = T.tensor([1.0, 1.0, 8.0])
REWARD_SCALE = 10.0
network = RL::Modules::MLP.new(in_features: 4, out_features: 4, num_cells: [128, 128], activation: :silu)
predict = lambda do |observation, action|
  change, reward = network.forward(T.cat([observation / SCALE, action / 2.0], -1)).split_with_sizes([3, 1], -1)
  [observation + (change * SCALE), reward * REWARD_SCALE]
end

optimizer = T::Optim::Adam.new(network.parameters, lr: 1e-3)
4000.times do |step|
  optimizer = T::Optim::Adam.new(network.parameters, lr: 1e-4) if step == 3000
  batch = buffer.sample
  observation, reward = predict.call(batch[:observation], batch[:action])
  loss = ((observation - batch[:next, :observation]) / SCALE).square.mean +
         ((reward - batch[:next, :reward]) / REWARD_SCALE).square.mean
  optimizer.zero_grad
  loss.backward
  optimizer.step
end

test_env = RL::Envs::PendulumEnv.new(batch_size: [10], seed: 1)
observation_spec = RL::Data::Composite.new({ observation: RL::Data::Unbounded.new(shape: [3]) })
model = RL::Modules::TensorDictModule.new(predict, in_keys: %i[observation action], out_keys: %i[observation reward])
model_env = RL::Envs::ModelBasedEnv.new(model, observation_spec: observation_spec,
                                               action_spec: RL::Data::Bounded.new(low: -2.0, high: 2.0, shape: [1]))
planner = RL::Modules::CEMPlanner.new(model_env, planning_horizon: 15, optim_steps: 3, num_candidates: 100, top_k: 10)

random, planned = [nil, planner].map do |policy|
  test_env.rollout(EPISODE, policy: policy)[:next, :reward].sum([1]).mean.item
end
seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
puts "Średnia suma nagród: #{random.round} przy losowych akcjach, #{planned.round} przy planowaniu (#{seconds.round} s)"
