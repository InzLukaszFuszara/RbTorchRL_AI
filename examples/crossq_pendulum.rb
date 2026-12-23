# frozen_string_literal: true

# CrossQ (SAC bez sieci docelowych) dla wahadła: ruby -Ilib examples/crossq_pendulum.rb [liczba_kroków]
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 10_000))

RbTorchAI.manual_seed(0)

env = RL::Envs::TransformedEnv.new(RL::Envs::PendulumEnv.new(batch_size: [4], seed: 0),
                                   RL::Envs::StepCounter.new(max_steps: 200), RL::Envs::RewardSum.new)
mlp = lambda do |inputs, outputs|
  RL::Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [128, 128], activation: :relu)
end
parameters = RL::Modules::TensorDictModule.new(RL::Modules::Sequential.new(mlp.call(3, 2), RL::Modules::NormalParamExtractor.new),
                                               in_keys: [:observation], out_keys: %i[loc scale])
actor = RL::Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale],
                                                        distribution_class: RL::Modules::Distributions::TanhNormal,
                                                        distribution_options: { low: -2.0, high: 2.0 })
critic = RL::Modules::MLP.new(in_features: 4, out_features: 1, num_cells: [128, 128], activation: :relu,
                              norm_class: RL::Modules::BatchRenorm1d)
qvalue = RL::Modules::ValueOperator.new(critic, in_keys: %i[observation action])

loss = RL::Objectives::CrossQLoss.new(actor, qvalue, action_spec: env.action_spec)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(FRAMES), batch_size: 256)

RL::Trainers::Trainer.new(
  collector: RL::Collectors::Collector.new(env, actor, frames_per_batch: 8, total_frames: FRAMES,
                                                       init_random_frames: 1000),
  loss: loss, replay_buffer: buffer, optim_steps: 4, learning_starts: 1000,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3, betas: [0.5, 0.999]),
  logger: RL::Record::ConsoleLogger.new, log_interval: 250
).train

RbTorchAI::NoGradGuard.new do
  RL::Modules.with_exploration_type(:deterministic) do
    rewards = RL::Envs::PendulumEnv.new(batch_size: [32], seed: 1).rollout(200, policy: actor).get(%i[next reward])
    puts "Średnia suma nagród po uczeniu: #{rewards.sum([1]).mean.item.round(1)}"
  end
end
