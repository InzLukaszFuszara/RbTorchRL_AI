# frozen_string_literal: true

# PPO dla CartPole: ruby -Ilib examples/ppo_cartpole.rb [liczba_kroków]
require 'rbtorchrl_ai'

include RbTorchRLAI # rubocop:disable Style/MixinUsage

FRAMES = Integer(ARGV.fetch(0, 100_000))
ENVS = 16
PER_BATCH = 2048

RbTorchAI.manual_seed(0)

env = Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: [ENVS], seed: 0),
                               Envs::StepCounter.new(max_steps: 500), Envs::RewardSum.new)
mlp = ->(outputs) { Modules::MLP.new(in_features: 4, out_features: outputs, num_cells: [64, 64]) }
logits = Modules::TensorDictModule.new(mlp.call(2), in_keys: [:observation], out_keys: [:logits])
actor = Modules::ProbabilisticActor.new(logits, in_keys: [:logits], return_log_prob: true,
                                                distribution_class: Modules::Distributions::Categorical)
critic = Modules::ValueOperator.new(mlp.call(1))

loss = Objectives::ClipPPOLoss.new(actor, critic, normalize_advantage: true)
buffer = Data::ReplayBuffer.new(storage: Data::LazyTensorStorage.new(PER_BATCH), batch_size: 256,
                                sampler: Data::SamplerWithoutReplacement.new)

Trainers::Trainer.new(
  collector: Collectors::Collector.new(env, actor, frames_per_batch: PER_BATCH, total_frames: FRAMES),
  loss: loss, replay_buffer: buffer, optim_steps: 80, clear_buffer: true, clip_grad_norm: 0.5,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 3e-4),
  preprocess: Objectives::GAE.new(gamma: 0.99, lmbda: 0.95, value_network: critic),
  logger: Record::ConsoleLogger.new, log_interval: 10
).train

RbTorchAI::NoGradGuard.new do
  Modules.with_exploration_type(:deterministic) do
    steps = env.rollout(500, policy: actor, break_when_any_done: false).get(%i[next step_count])
    puts "Najdłuższy epizod po uczeniu: #{steps.max.item} z 500 kroków"
  end
end
