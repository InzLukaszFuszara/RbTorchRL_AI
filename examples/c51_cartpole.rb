# frozen_string_literal: true

# Rozkładowe DQN (C51) z celem trzykrokowym i buforem priorytetowym dla CartPole:
# ruby -Ilib examples/c51_cartpole.rb [liczba_kroków]
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 40_000))
GAMMA = 0.98
ATOMS = 51

RbTorchAI.manual_seed(0)

env = RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [4], seed: 0),
                                   RL::Envs::StepCounter.new(max_steps: 500), RL::Envs::RewardSum.new)
network = RL::Modules::MLP.new(in_features: 4, out_features: [ATOMS, 2], num_cells: [128, 128], activation: :relu)
# Suma nagród po 1 na krok z dyskontem 0,98 nie przekracza 50.
actor = RL::Modules::DistributionalQValueActor.new(network, spec: env.action_spec,
                                                            support: RbTorchAI.linspace(0.0, 50.0, ATOMS))
exploration = RL::Modules::EGreedyModule.new(spec: env.action_spec, eps_end: 0.05, annealing_num_steps: FRAMES / 4)
policy = RL::Modules::TensorDictSequential.new(actor, exploration)

loss = RL::Objectives::DistributionalDQNLoss.new(actor, gamma: GAMMA)
buffer = RL::Data::PrioritizedReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(20_000), batch_size: 64)

RL::Trainers::Trainer.new(
  collector: RL::Collectors::Collector.new(env, policy, frames_per_batch: 64, total_frames: FRAMES,
                                                        postproc: RL::Data::MultiStep.new(gamma: GAMMA, n_steps: 3)),
  loss: loss, replay_buffer: buffer, optim_steps: 16, learning_starts: 1000, clip_grad_norm: 10.0,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 5e-4),
  target_updater: RL::Objectives::SoftUpdate.new(loss, tau: 0.005),
  logger: RL::Record::ConsoleLogger.new, log_interval: 60
).on(:batch_done) { |_, batch| exploration.step(batch.numel) }.train

# Średnia długość pierwszego epizodu w 16 nowych środowiskach.
RbTorchAI::NoGradGuard.new do
  test_env = RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [16], seed: 1),
                                          RL::Envs::StepCounter.new(max_steps: 500))
  done = test_env.rollout(500, policy: actor, break_when_any_done: false).get(%i[next done]).squeeze(-1)
  steps = done.to(:int64).cumsum(1).eq(0).sum([1]) + 1
  puts "Średnia długość epizodu po uczeniu: #{steps.to(:float32).mean.item.round(1)} z 500 kroków"
end
