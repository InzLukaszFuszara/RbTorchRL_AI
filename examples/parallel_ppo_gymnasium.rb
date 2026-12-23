# frozen_string_literal: true

# PPO dla środowiska Gymnasium o ciągłych akcjach, z danymi zbieranymi w kilku procesach.
# Wymaga Pythona z pakietami gymnasium, mujoco i imageio:
#   RBTORCHRL_PYTHON=venv/bin/python ruby -Ilib examples/parallel_ppo_gymnasium.rb [liczba_kroków] [procesy] [id]
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 200_000))
WORKERS = Integer(ARGV.fetch(1, 4))
ID = ARGV.fetch(2, 'Hopper-v5')
PER_BATCH = 2048

RbTorchAI.manual_seed(0)

# MuJoCo podaje obserwacje jako float64, a sieć ma wagi float32.
make_env = lambda do |index|
  RL::Envs::TransformedEnv.new(RL::Envs::GymnasiumEnv.new(ID, seed: index), RL::Envs::DoubleToFloat.new,
                               RL::Envs::RewardSum.new)
end

test_env = make_env.call(1000)
inputs = test_env.observation_spec[:observation].shape.last
action_spec = test_env.action_spec
mlp = ->(outputs) { RL::Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [64, 64]) }
network = RL::Modules::Sequential.new(mlp.call(2 * action_spec.shape.last), RL::Modules::NormalParamExtractor.new)
actor = RL::Modules::ProbabilisticActor.new(
  RL::Modules::TensorDictModule.new(network, in_keys: [:observation], out_keys: %i[loc scale]),
  in_keys: %i[loc scale], return_log_prob: true, distribution_class: RL::Modules::Distributions::TanhNormal,
  distribution_options: { low: action_spec.low, high: action_spec.high }
)
critic = RL::Modules::ValueOperator.new(mlp.call(1))

loss = RL::Objectives::ClipPPOLoss.new(actor, critic, normalize_advantage: true, entropy_coeff: 0.0)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(PER_BATCH), batch_size: 128,
                                    sampler: RL::Data::SamplerWithoutReplacement.new)

# Średnia suma nagród w pięciu epizodach bez losowania akcji.
evaluate = lambda do
  RL::Modules.with_exploration_type(:deterministic) do
    Array.new(5) { test_env.rollout(1000, policy: actor).get(%i[next reward]).sum.item }.sum / 5
  end
end
before = RbTorchAI::NoGradGuard.new { evaluate.call }

# Każdy proces ma kopię polityki i przed kolejną partią otrzymuje jej bieżące wagi.
collector = RL::Collectors::MultiSyncCollector.new(WORKERS, actor, frames_per_batch: PER_BATCH, total_frames: FRAMES,
                                                   &make_env)
RL::Trainers::Trainer.new(
  collector: collector, loss: loss, replay_buffer: buffer, optim_steps: 160, clear_buffer: true, clip_grad_norm: 0.5,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 3e-4),
  preprocess: RL::Objectives::GAE.new(gamma: 0.99, lmbda: 0.95, value_network: critic),
  logger: RL::Record::ConsoleLogger.new, log_interval: 10
).train
collector.close

after = RbTorchAI::NoGradGuard.new { evaluate.call }
puts "Średnia suma nagród w #{ID}: #{before.round} przed uczeniem, #{after.round} po uczeniu"
test_env.close
