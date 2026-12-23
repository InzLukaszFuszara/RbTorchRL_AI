# frozen_string_literal: true

# Dreamer V3 dla wahadła: model świata uczy się na zebranych danych, a polityka tylko na trajektoriach
# wyobrażonych przez ten model.
#   ruby -Ilib examples/dreamer_pendulum.rb [liczba_kroków]
require 'rbtorchrl_ai'

RL = RbTorchRLAI
M = RL::Modules
T = RbTorchAI

FRAMES = Integer(ARGV.fetch(0, 12_000))
ENVS = 4
EPISODE = 200
UPDATES = 60 # po każdej partii ENVS * EPISODE kroków
BATCH = 8
LENGTH = 32
HIDDEN = 64
BELIEF = 64
BINS = 63
STATE = 8 * 8 # osiem zmiennych po osiem wartości

T.manual_seed(0)
started = Process.clock_gettime(Process::CLOCK_MONOTONIC)

def dict_module(network, in_keys, out_keys)
  M::TensorDictModule.new(network, in_keys: in_keys, out_keys: out_keys)
end

def mlp(outputs, depth: 1, inputs: STATE + BELIEF, **options)
  M::DreamerV3MLP.new(in_features: inputs, out_features: outputs, depth: depth, num_cells: HIDDEN, **options)
end

# Wartość zapisana logitami i odczytana jako liczba.
def scalar(network, name)
  logits = :"#{name}_logits"
  M::TensorDictSequential.new(dict_module(network, %i[state belief], [logits]),
                              dict_module(M::SymExpTwoHot.new(BINS), [logits], [name]))
end

# Model świata.
sizes = { hidden_dim: HIDDEN, rnn_hidden_dim: BELIEF, num_categoricals: 8, num_classes: 8, unimix: 0.01 }
encoder = mlp(nil, inputs: 3, depth: 2)
prior = M::RSSMPriorV3.new(action_dim: 1, recurrent_model: :block_gru, num_blocks: 4, prior_num_layers: 1, **sizes)
posterior = M::RSSMPosteriorV3.new(obs_embed_dim: HIDDEN, use_rms_norm: true, **sizes)
reward_net = mlp(BINS, outscale: 0.0)
latent = [%i[next state], %i[next belief]]
world_model = M::TensorDictSequential.new(
  dict_module(encoder, [%i[next observation]], [%i[next encoded]]),
  M::RSSMRolloutV3.new(
    dict_module(prior, %i[state belief action], [%i[next prior_logits], *latent]),
    dict_module(posterior, [%i[next belief], %i[next encoded]], [%i[next posterior_logits], %i[next state]])
  ),
  dict_module(mlp(3, depth: 2), latent, [%i[next reco]]),
  dict_module(reward_net, latent, [%i[next reward_logits]])
)

# Polityka i krytyk działają na stanie modelu.
actor_net = M::DreamerV3Actor.new(in_features: STATE + BELIEF, out_features: 1, depth: 2, num_cells: HIDDEN)
actor = M::ProbabilisticActor.new(dict_module(actor_net, %i[state belief], %i[loc scale]), in_keys: %i[loc scale],
                                                                                           distribution_class: M::Distributions::IndependentNormal)
critic = scalar(mlp(BINS, depth: 2, outscale: 0.0), :state_value)

# Wyobraźnia: ten sam model bez obserwacji.
latent_spec = RL::Data::Composite.new({ state: RL::Data::Unbounded.new(shape: [STATE]),
                                        belief: RL::Data::Unbounded.new(shape: [BELIEF]) })
dream = RL::Envs::ModelBasedEnv.new(
  M::WorldModelWrapper.new(dict_module(prior, %i[state belief action], %i[prior_logits state belief]),
                           scalar(reward_net, :reward)),
  observation_spec: latent_spec, action_spec: RL::Data::Unbounded.new(shape: [1])
)
model_loss = RL::Objectives::DreamerV3ModelLoss.new(
  world_model, reconstructions: { observation: :reco }, reco_symlog: false, num_reward_bins: BINS,
               kl_mode: :separate, unimix: 0.01, detach_output: false
)
actor_loss = RL::Objectives::DreamerV3ActorLoss.new(actor, critic, dream, use_reinforce: true,
                                                                          imagination_horizon: 10, entropy_bonus: 3e-3)
actor_loss.make_value_estimator(gamma: 0.99, lmbda: 0.95)
value_loss = RL::Objectives::DreamerV3ValueLoss.new(critic, value_loss: :two_hot, num_value_bins: BINS,
                                                            slow_critic_regularization: 1.0)
loss = RL::Objectives::DreamerV3Loss.new(model_loss, actor_loss, value_loss, continuation_horizon: 100)
target_updater = RL::Objectives::SoftUpdate.new(loss, tau: 0.02)
model_optimizer = T::Optim::Adam.new(world_model.parameters, lr: 1e-3)
behaviour = actor.parameters + critic.parameters
behaviour_optimizer = T::Optim::Adam.new(behaviour, lr: 1e-3)

# W prawdziwym środowisku stan modelu powstaje z obserwacji i poprzedniej akcji.
policy = M::TensorDictSequential.new(
  dict_module(encoder, [:observation], [:encoded_latents]), M::RSSMStateEstimatorV3.new(prior, posterior), actor,
  dict_module(->(*values) { values }, %i[state belief action],
              [*latent, %i[next previous_action]])
)
specs = { state: STATE, belief: BELIEF, previous_action: 1 }.transform_values do |size|
  RL::Data::Unbounded.new(shape: [size])
end
make_env = lambda do |count, seed|
  RL::Envs::TransformedEnv.new(RL::Envs::PendulumEnv.new(batch_size: [count], seed: seed),
                               RL::Envs::ActionScaling.new, RL::Envs::InitTracker.new,
                               RL::Envs::TensorDictPrimer.new(specs))
end
evaluate = lambda do |tested|
  T::NoGradGuard.new do
    M.with_exploration_type(:mode) do
      make_env.call(10, 1).rollout(EPISODE, policy: tested)[:next, :reward].sum([1]).mean.item
    end
  end
end

env = make_env.call(ENVS, 0)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(FRAMES * 2),
                                    sampler: RL::Data::SliceSampler.new(slice_len: LENGTH), batch_size: BATCH * LENGTH)
rounds = FRAMES / (ENVS * EPISODE)
random = evaluate.call(nil)
rounds.times do |round|
  data = T::NoGradGuard.new { env.rollout(EPISODE, policy: round.zero? ? nil : policy) }
  buffer.extend(RL::Data.arrival_records(data))
  UPDATES.times do
    batch = buffer.sample.reshape(BATCH, LENGTH)
    batch.set(:state, T.zeros([BATCH, LENGTH, STATE])).set(:belief, T.zeros([BATCH, LENGTH, BELIEF]))
    [model_optimizer, behaviour_optimizer].each(&:zero_grad)
    loss.total(loss.call(batch)).backward
    T::Nn::Utils.clip_grad_norm_(world_model.parameters, 100.0)
    T::Nn::Utils.clip_grad_norm_(behaviour, 100.0)
    [model_optimizer, behaviour_optimizer].each(&:step)
    target_updater.step
  end
  seconds = Process.clock_gettime(Process::CLOCK_MONOTONIC) - started
  puts format('%<frames>6d kroków, średnia suma nagród %<reward>.0f (%<seconds>.0f s)',
              frames: (round + 1) * ENVS * EPISODE, reward: data[:next, :reward].sum([1]).mean.item, seconds: seconds)
  $stdout.flush
end
puts "Średnia suma nagród: #{random.round} przy losowych akcjach, #{evaluate.call(policy).round} po uczeniu"
