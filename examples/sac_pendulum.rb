# frozen_string_literal: true

# SAC dla wahadła: ruby -Ilib examples/sac_pendulum.rb [liczba_kroków]
require 'rbtorchrl_ai'

include RbTorchRLAI # rubocop:disable Style/MixinUsage

FRAMES = Integer(ARGV.fetch(0, 20_000))

RbTorchAI.manual_seed(0)

env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [4], seed: 0),
                               Envs::StepCounter.new(max_steps: 200), Envs::RewardSum.new)
mlp = lambda do |inputs, outputs|
  Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [128, 128], activation: :relu)
end
parameters = Modules::TensorDictModule.new(Modules::Sequential.new(mlp.call(3, 2), Modules::NormalParamExtractor.new),
                                           in_keys: [:observation], out_keys: %i[loc scale])
actor = Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale],
                                                    distribution_class: Modules::Distributions::TanhNormal,
                                                    distribution_options: { low: -2.0, high: 2.0 })
qvalue = Modules::ValueOperator.new(mlp.call(4, 1), in_keys: %i[observation action])

loss = Objectives::SACLoss.new(actor, qvalue, action_spec: env.action_spec)
buffer = Data::ReplayBuffer.new(storage: Data::LazyTensorStorage.new(FRAMES), batch_size: 256)

Trainers::Trainer.new(
  collector: Collectors::Collector.new(env, actor, frames_per_batch: 8, total_frames: FRAMES,
                                                   init_random_frames: 1000),
  loss: loss, replay_buffer: buffer, optim_steps: 4, learning_starts: 1000,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3),
  target_updater: Objectives::SoftUpdate.new(loss, tau: 0.005),
  logger: Record::ConsoleLogger.new, log_interval: 250
).train

RbTorchAI::NoGradGuard.new do
  Modules.with_exploration_type(:deterministic) do
    rewards = Envs::PendulumEnv.new(batch_size: [32], seed: 1).rollout(200, policy: actor).get(%i[next reward])
    puts "Średnia suma nagród po uczeniu: #{rewards.sum([1]).mean.item.round(1)}"
  end
end
