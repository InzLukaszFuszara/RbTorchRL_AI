# frozen_string_literal: true

# PPO dla CartPole: ruby -Ilib examples/ppo_cartpole.rb [liczba_kroków]
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 100_000))
ENVS = 16
PER_BATCH = 2048

RbTorchAI.manual_seed(0)

env = RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [ENVS], seed: 0),
                                   RL::Envs::StepCounter.new(max_steps: 500), RL::Envs::RewardSum.new)
mlp = ->(outputs) { RL::Modules::MLP.new(in_features: 4, out_features: outputs, num_cells: [64, 64]) }
logits = RL::Modules::TensorDictModule.new(mlp.call(2), in_keys: [:observation], out_keys: [:logits])
actor = RL::Modules::ProbabilisticActor.new(logits, in_keys: [:logits], return_log_prob: true,
                                                    distribution_class: RL::Modules::Distributions::Categorical)
critic = RL::Modules::ValueOperator.new(mlp.call(1))

loss = RL::Objectives::ClipPPOLoss.new(actor, critic, normalize_advantage: true)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(PER_BATCH), batch_size: 256,
                                    sampler: RL::Data::SamplerWithoutReplacement.new)

RL::Trainers::Trainer.new(
  collector: RL::Collectors::Collector.new(env, actor, frames_per_batch: PER_BATCH, total_frames: FRAMES),
  loss: loss, replay_buffer: buffer, optim_steps: 80, clear_buffer: true, clip_grad_norm: 0.5,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3),
  preprocess: RL::Objectives::GAE.new(gamma: 0.99, lmbda: 0.95, value_network: critic),
  logger: RL::Record::ConsoleLogger.new, log_interval: 10
).train

greedy = ->(dict) { RL::Modules.with_exploration_type(:deterministic) { actor.call(dict) } }

# Średnia długość pierwszego epizodu w 16 nowych środowiskach.
RbTorchAI::NoGradGuard.new do
  test_env = RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [16], seed: 1),
                                          RL::Envs::StepCounter.new(max_steps: 500))
  done = test_env.rollout(500, policy: greedy, break_when_any_done: false).get(%i[next done]).squeeze(-1)
  steps = done.to(:int64).cumsum(1).eq(0).sum([1]) + 1
  puts "Średnia długość epizodu po uczeniu: #{steps.to(:float32).mean.item.round(1)} z 500 kroków"
end
