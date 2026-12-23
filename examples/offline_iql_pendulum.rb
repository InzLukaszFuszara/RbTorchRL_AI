# frozen_string_literal: true

# IQL uczy się sterować wahadłem wyłącznie z gotowego zbioru danych na dysku:
# ruby -Ilib examples/offline_iql_pendulum.rb [liczba_kroków_optymalizacji] [katalog_zbioru]
#
# Jeśli katalog nie istnieje, przykład tworzy w nim zbiór: regulator, który w części kroków obraca wahadło w złą stronę.
require 'rbtorchrl_ai'

RL = RbTorchRLAI

STEPS = Integer(ARGV.fetch(0, 5000))
DIRECTORY = ARGV.fetch(1, 'tmp/pendulum_dataset')
EPISODES = 200
LENGTH = 200

RbTorchAI.manual_seed(0)

# Rozpędza wahadło, a w pobliżu pionu je stabilizuje. mistakes: udział kroków
# z momentem siły w złą stronę, osobny dla każdego środowiska.
def controller(mistakes)
  lambda do |dict|
    cosine, sine, speed = dict[:observation].unbind(-1)
    energy = (speed.square / 6) + (cosine * 5)
    swing = speed.sign * (5 - energy) * 2
    torque = RbTorchAI.where(cosine.gt(0.8), (sine * -10) - (speed * 2), swing).clamp(-2, 2)
    sign = RbTorchAI.where(RbTorchAI.rand(torque.sizes).lt(mistakes), -1.0, 1.0)
    dict.set(:action, (torque * sign).unsqueeze(-1))
  end
end

def mean_return(data)
  data[:next, :reward].sum([1]).mean.item.round
end

unless RL::Data::LazyMemmapStorage.exist?(DIRECTORY)
  storage = RL::Data::LazyMemmapStorage.new(EPISODES * LENGTH, directory: DIRECTORY)
  env = RL::Envs::PendulumEnv.new(batch_size: [EPISODES], seed: 0)
  data = env.rollout(LENGTH, policy: controller(RbTorchAI.linspace(0.2, 0.8, EPISODES)))
  RL::Data::ReplayBuffer.new(storage: storage).extend(data.flatten)
  storage.flush
end

storage = RL::Data::LazyMemmapStorage.open(DIRECTORY)
buffer = RL::Data::ReplayBuffer.new(storage: storage, batch_size: 256)
puts "Zbiór: #{storage.size} kroków, średnia suma nagród #{mean_return(buffer[0..].reshape(-1, LENGTH))}"

mlp = lambda do |inputs, outputs|
  RL::Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [128, 128], activation: :relu)
end

def gaussian_actor(network)
  extractor = RL::Modules::NormalParamExtractor.new
  parameters = RL::Modules::TensorDictModule.new(RL::Modules::Sequential.new(network, extractor),
                                                 in_keys: [:observation], out_keys: %i[loc scale])
  RL::Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale],
                                                  distribution_class: RL::Modules::Distributions::TanhNormal,
                                                  distribution_options: { low: -2.0, high: 2.0, tanh_loc: true })
end

def train(loss, buffer, updater = nil)
  optimizer = RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3)
  STEPS.times do
    losses = loss.call(buffer.sample)
    optimizer.zero_grad
    loss.total(losses).backward
    optimizer.step
    updater&.step
  end
end

def evaluate(name, actor)
  RbTorchAI::NoGradGuard.new do
    RL::Modules.with_exploration_type(:deterministic) do
      env = RL::Envs::PendulumEnv.new(batch_size: [64], seed: 1)
      puts "#{name}: średnia suma nagród #{mean_return(env.rollout(LENGTH, policy: actor))}"
    end
  end
end

# Klonowanie zachowania naśladuje cały zbiór, także złe akcje.
cloned = gaussian_actor(mlp.call(3, 2))
train(RL::Objectives::BCLoss.new(cloned), buffer)
evaluate('Klonowanie zachowania', cloned)

actor = gaussian_actor(mlp.call(3, 2))
qvalue = RL::Modules::ValueOperator.new(mlp.call(4, 1), in_keys: %i[observation action])
value = RL::Modules::ValueOperator.new(mlp.call(3, 1))
loss = RL::Objectives::IQLLoss.new(actor, qvalue, value, expectile: 0.8, temperature: 3.0)
loss.make_value_estimator(:td0, gamma: 0.98)
train(loss, buffer, RL::Objectives::SoftUpdate.new(loss, tau: 0.005))
evaluate('IQL', actor)
