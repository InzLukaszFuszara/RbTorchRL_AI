# frozen_string_literal: true

# Double DQN uczący się gry Catch z obrazu: ruby -Ilib examples/dqn_pixels_catch.rb [liczba_kroków]
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 20_000))
GAMMA = 0.95

RbTorchAI.manual_seed(0)

make_env = lambda do |count, seed|
  RL::Envs::TransformedEnv.new(RL::Envs::CatchEnv.new(cell: 2, batch_size: [count], seed: seed),
                               RL::Envs::ToTensorImage.new, RL::Envs::GrayScale.new, RL::Envs::RewardSum.new)
end
env = make_env.call(8, 0)

# Obraz [1, 20, 10]: sieć splotowa i warstwa wartości akcji.
features = RL::Modules::ConvNet.new(in_channels: 1, num_cells: [16, 32], kernel_sizes: [4, 3], strides: [2, 1],
                                    activation: :relu)
head = RL::Modules::MLP.new(in_features: features.output_size([1, 20, 10]), out_features: 3, num_cells: [64],
                            activation: :relu)
network = RL::Modules::Sequential.new(features, head)
actor = RL::Modules::QValueActor.new(network, in_keys: [:pixels], spec: env.action_spec)
exploration = RL::Modules::EGreedyModule.new(spec: env.action_spec, eps_end: 0.05, annealing_num_steps: FRAMES / 2)
policy = RL::Modules::TensorDictSequential.new(actor, exploration)

loss = RL::Objectives::DQNLoss.new(actor, double_dqn: true, loss_function: :smooth_l1)
loss.make_value_estimator(:td0, gamma: GAMMA)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(10_000), batch_size: 64)

RL::Trainers::Trainer.new(
  collector: RL::Collectors::Collector.new(env, policy, frames_per_batch: 64, total_frames: FRAMES),
  loss: loss, replay_buffer: buffer, optim_steps: 8, learning_starts: 1000, clip_grad_norm: 10.0,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3),
  target_updater: RL::Objectives::SoftUpdate.new(loss, tau: 0.01),
  logger: RL::Record::ConsoleLogger.new, log_interval: 60
).on(:batch_done) { |_, batch| exploration.step(batch.numel) }.train

# Udział złapanych piłek w 500 epizodach; losowa polityka łapie około jednej piątej.
rate = lambda do |tested|
  rewards = RbTorchAI::NoGradGuard.new { make_env.call(500, 1).rollout(9, policy: tested).get(%i[next reward]) }
  (rewards.eq(1).sum.item / 5.0).round(1)
end
puts "Złapane piłki: #{rate.call(actor)}% po uczeniu, #{rate.call(nil)}% przy losowych akcjach"
