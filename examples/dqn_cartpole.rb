# frozen_string_literal: true

# Double DQN z buforem priorytetowym dla CartPole: ruby -Ilib examples/dqn_cartpole.rb [liczba_kroków]
require 'rbtorchrl_ai'

include RbTorchRLAI # rubocop:disable Style/MixinUsage

FRAMES = Integer(ARGV.fetch(0, 40_000))

RbTorchAI.manual_seed(0)

env = Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: [4], seed: 0),
                               Envs::StepCounter.new(max_steps: 500), Envs::RewardSum.new)
network = Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [128, 128], activation: :relu)
actor = Modules::QValueActor.new(network, spec: env.action_spec)
exploration = Modules::EGreedyModule.new(spec: env.action_spec, eps_end: 0.05, annealing_num_steps: FRAMES / 4)
policy = Modules::TensorDictSequential.new(actor, exploration)

loss = Objectives::DQNLoss.new(actor, double_dqn: true, loss_function: :smooth_l1)
buffer = Data::PrioritizedReplayBuffer.new(storage: Data::LazyTensorStorage.new(20_000), batch_size: 128)

Trainers::Trainer.new(
  collector: Collectors::Collector.new(env, policy, frames_per_batch: 16, total_frames: FRAMES),
  loss: loss, replay_buffer: buffer, optim_steps: 4, learning_starts: 1000, clip_grad_norm: 10.0,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 5e-4),
  target_updater: Objectives::SoftUpdate.new(loss, tau: 0.005),
  logger: Record::ConsoleLogger.new, log_interval: 250
).on(:batch_done) { |_, batch| exploration.step(batch.numel) }.train

RbTorchAI::NoGradGuard.new do
  steps = env.rollout(500, policy: actor, break_when_any_done: false).get(%i[next step_count])
  puts "Najdłuższy epizod po uczeniu: #{steps.max.item} z 500 kroków"
end
