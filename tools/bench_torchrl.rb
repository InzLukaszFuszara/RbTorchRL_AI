# frozen_string_literal: true

# Czas typowych operacji uczenia. Te same operacje w oryginalnym TorchRL mierzy tools/bench_torchrl.py:
#   OMP_NUM_THREADS=1 ruby -Ilib tools/bench_torchrl.rb
#   OMP_NUM_THREADS=1 venv/bin/python tools/bench_torchrl.py
require 'rbtorchrl_ai'

RL = RbTorchRLAI
M = RL::Modules
T = RbTorchAI
SECONDS = Float(ARGV.fetch(0, 2))

# Mediana czasu jednego wywołania w milisekundach, po rozruchu.
def measure(name, &)
  5.times(&)
  times = []
  start = Process.clock_gettime(Process::CLOCK_MONOTONIC)
  while (now = Process.clock_gettime(Process::CLOCK_MONOTONIC)) - start < SECONDS
    yield
    times << (Process.clock_gettime(Process::CLOCK_MONOTONIC) - now)
  end
  puts format('%<name>-22s %<time>9.3f ms', name: name, time: times.sort[times.size / 2] * 1000)
end

def mlp(inputs, outputs, cells = 64) = M::MLP.new(in_features: inputs, out_features: outputs, num_cells: [cells] * 2)

def gaussian(cells = 64)
  network = M::Sequential.new(mlp(3, 2, cells), M::NormalParamExtractor.new)
  M::ProbabilisticActor.new(M::TensorDictModule.new(network, in_keys: [:observation], out_keys: %i[loc scale]),
                            in_keys: %i[loc scale], distribution_class: M::Distributions::TanhNormal,
                            distribution_options: { low: -2.0, high: 2.0 }, return_log_prob: true)
end

def optimize(loss, optimizer, data)
  optimizer.zero_grad
  loss.total(loss.call(data)).backward
  optimizer.step
end

T.manual_seed(0)
actor = gaussian
env = RL::Envs::PendulumEnv.new(batch_size: [16])
measure('rollout, 16 x 50') { T::NoGradGuard.new { env.rollout(50, policy: actor) } }

data = T::NoGradGuard.new { env.rollout(128, policy: actor) }
critic = M::ValueOperator.new(mlp(3, 1))
gae = RL::Objectives::GAE.new(gamma: 0.99, lmbda: 0.95, value_network: critic)
measure('GAE, 16 x 128') { gae.call(data) }

ppo = RL::Objectives::ClipPPOLoss.new(actor, critic)
ppo_optimizer = T::Optim::Adam.new(ppo.parameters, lr: 1e-4)
minibatch = data.reshape(-1)[0...256]
measure('PPO, krok, 256') { optimize(ppo, ppo_optimizer, minibatch) }

buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(100_000), batch_size: 256)
transitions = data.reshape(-1).select(:observation, :action, :next)
measure('bufor, zapis 2048') { buffer.extend(transitions) }
measure('bufor, próbka 256') { buffer.sample }

qvalue = M::ValueOperator.new(mlp(4, 1, 256), in_keys: %i[observation action])
sac = RL::Objectives::SACLoss.new(gaussian(256), qvalue, action_spec: env.action_spec)
sac_optimizer = T::Optim::Adam.new(sac.parameters, lr: 1e-4)
updater = RL::Objectives::SoftUpdate.new(sac, tau: 0.005)
sample = buffer.sample
measure('SAC, krok, 256') do
  optimize(sac, sac_optimizer, sample)
  updater.step
end
