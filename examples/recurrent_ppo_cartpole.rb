# frozen_string_literal: true

# Rekurencyjne PPO dla CartPole bez prędkości w obserwacji:
#   ruby -Ilib examples/recurrent_ppo_cartpole.rb [liczba_kroków] [gru|mlp]
#
# Polityka widzi tylko położenie wózka i kąt drążka. Sieć GRU odtwarza prędkości z historii, a wariant mlp
# pokazuje wynik sieci bez pamięci.
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 100_000))
MEMORY = ARGV.fetch(1, 'gru') == 'gru'
ENVS = 32
PER_BATCH = 2048
SIZE = 64

# Zostawia w obserwacji położenie (0) i kąt (2).
class PositionsOnly < RL::Envs::Transform
  def initialize
    super(in_keys: [:observation], out_keys: [:positions])
  end

  private

  def apply_transform(tensor)
    tensor.index_select(-1, RbTorchAI.tensor([0, 2]))
  end

  def transform_spec(spec)
    unbounded_like(spec, shape: spec.shape[0...-1] + [2])
  end
end

RbTorchAI.manual_seed(0)

encoder = if MEMORY
            RL::Modules::GRUModule.new(input_size: 2, hidden_size: SIZE, in_key: :positions, out_key: :features)
          else
            mlp = RL::Modules::MLP.new(in_features: 2, out_features: SIZE, num_cells: [SIZE])
            RL::Modules::TensorDictModule.new(mlp, in_keys: [:positions], out_keys: [:features])
          end

make_env = lambda do |seed|
  # Koder jest wspólny, więc duże błędy sieci wartości zagłuszałyby gradient polityki. Zapobiega temu mniejsza nagroda.
  transforms = [RL::Envs::StepCounter.new(max_steps: 500), RL::Envs::RewardSum.new,
                RL::Envs::RewardScaling.new(loc: 0.0, scale: 0.05), RL::Envs::InitTracker.new, PositionsOnly.new]
  transforms << encoder.make_tensordict_primer if MEMORY
  RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [ENVS], seed: seed), *transforms)
end

# Aktor i krytyk korzystają ze wspólnego kodera.
head = ->(outputs) { RL::Modules::MLP.new(in_features: SIZE, out_features: outputs, num_cells: [SIZE]) }
logits = RL::Modules::TensorDictModule.new(head.call(2), in_keys: [:features], out_keys: [:logits])
actor = RL::Modules::ProbabilisticActor.new(RL::Modules::TensorDictSequential.new(encoder, logits),
                                            in_keys: [:logits], return_log_prob: true,
                                            distribution_class: RL::Modules::Distributions::Categorical)
critic = RL::Modules::TensorDictSequential.new(encoder, RL::Modules::ValueOperator.new(head.call(1),
                                                                                       in_keys: [:features]))

loss = RL::Objectives::ClipPPOLoss.new(actor, critic, normalize_advantage: true)
# Elementami bufora są sekwencje kolejnych kroków jednego środowiska.
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(ENVS), batch_size: 8,
                                    sampler: RL::Data::SamplerWithoutReplacement.new)

RL::Trainers::Trainer.new(
  collector: RL::Collectors::Collector.new(make_env.call(0), actor, frames_per_batch: PER_BATCH, total_frames: FRAMES),
  loss: loss, replay_buffer: buffer, optim_steps: 20, clear_buffer: true, flatten: false, clip_grad_norm: 0.5,
  optimizer: RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3),
  preprocess: RL::Objectives::GAE.new(gamma: 0.99, lmbda: 0.95, value_network: critic),
  logger: RL::Record::ConsoleLogger.new, log_interval: 10
).train

greedy = ->(dict) { RL::Modules.with_exploration_type(:deterministic) { actor.call(dict) } }

# Średnia długość pierwszego epizodu w nowych środowiskach.
RbTorchAI::NoGradGuard.new do
  done = make_env.call(1).rollout(500, policy: greedy, break_when_any_done: false).get(%i[next done]).squeeze(-1)
  steps = done.to(:int64).cumsum(1).eq(0).sum([1]) + 1
  puts "Średnia długość epizodu po uczeniu: #{steps.to(:float32).mean.item.round(1)} z 500 kroków"
end
