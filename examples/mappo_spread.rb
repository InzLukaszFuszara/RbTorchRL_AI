# frozen_string_literal: true

# MAPPO w grze zespołowej: trzej agenci mają zająć trzy różne cele. Każdy wybiera ruch na podstawie własnych obserwacji,
# a krytyk w czasie uczenia widzi obserwacje wszystkich.
#   ruby -Ilib examples/mappo_spread.rb [liczba_kroków]
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 600_000))
AGENTS = 3
ENVS = 64
STEPS = 25
PER_BATCH = ENVS * STEPS * 2

RbTorchAI.manual_seed(0)

env = RL::Envs::TransformedEnv.new(RL::Envs::SpreadEnv.new(n_agents: AGENTS, batch_size: [ENVS], seed: 0),
                                   RL::Envs::StepCounter.new(max_steps: STEPS))
group = env.observation_spec[:agents]
inputs = group[:observation].shape.last

# Agenci mają wspólne wagi, więc uczą się na doświadczeniach całego zespołu.
network = lambda do |outputs, centralized|
  RL::Modules::MultiAgentMLP.new(in_features: inputs, out_features: outputs, n_agents: AGENTS, num_cells: [64, 64],
                                 centralized: centralized, share_params: true)
end
logits = RL::Modules::TensorDictModule.new(network.call(5, false), in_keys: [%i[agents observation]],
                                                                   out_keys: [%i[agents logits]])
actor = RL::Modules::ProbabilisticActor.new(logits, in_keys: [%i[agents logits]], out_key: %i[agents action],
                                                    distribution_class: RL::Modules::Distributions::Categorical,
                                                    return_log_prob: true)
critic = RL::Modules::TensorDictModule.new(network.call(1, true), in_keys: [%i[agents observation]],
                                                                  out_keys: [%i[agents state_value]])

loss = RL::Objectives::MAPPOLoss.new(actor, critic, value_norm: RL::Modules::PopArtValueNorm.new(beta: 0.99))
loss.make_value_estimator(gamma: 0.95, lmbda: 0.95)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(PER_BATCH), batch_size: 800,
                                    sampler: RL::Data::SamplerWithoutReplacement.new)

# Średnia suma nagród w epizodzie.
evaluate = lambda do |policy|
  RbTorchAI::NoGradGuard.new do
    env.rollout(STEPS, policy: policy).get(%i[next reward]).sum([1]).mean.item
  end
end
random = evaluate.call(nil)
started = Process.clock_gettime(Process::CLOCK_MONOTONIC)

RL::Trainers::Trainer.new(
  collector: RL::Collectors::Collector.new(env, actor, frames_per_batch: PER_BATCH, total_frames: FRAMES),
  loss: loss, replay_buffer: buffer, optim_steps: 40, clear_buffer: true, clip_grad_norm: 0.5,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3), preprocess: loss.value_estimator,
  logger: RL::Record::ConsoleLogger.new, log_interval: 20
).train

seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
puts format('Średnia suma nagród: %<random>.1f przy losowych ruchach, %<trained>.1f po uczeniu (%<seconds>d s)',
            random: random, trained: evaluate.call(actor), seconds: seconds)
