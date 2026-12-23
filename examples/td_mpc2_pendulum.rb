# frozen_string_literal: true

# TD-MPC2 dla wahadła: planowanie w przestrzeni stanów uczonego modelu, z polityką i wartością ostatniego stanu.
#   ruby -Ilib examples/td_mpc2_pendulum.rb [liczba_kroków]
require 'rbtorchrl_ai'

RL = RbTorchRLAI
T = RbTorchAI

FRAMES = Integer(ARGV.fetch(0, 8000))
ENVS = 4
EPISODE = 200
HORIZON = 3
SIZES = { action_dim: 1, latent_dim: 64, mlp_dim: 64 }.freeze

T.manual_seed(0)
started = Process.clock_gettime(Process::CLOCK_MONOTONIC)

world_model = RL::Modules::TdMpc2.world_model(observation_dim: 3, encoder_dim: 64, **SIZES)
policy = RL::Modules::TdMpc2.policy(**SIZES)
q_ensemble = RL::Modules::TdMpc2.q_ensemble(num_q: 3, **SIZES)
planner = RL::Modules::TdMpc2Planner.new(world_model, policy, q_ensemble, action_dim: 1, horizon: HORIZON,
                                                                          num_samples: 128, num_elites: 16,
                                                                          num_pi_trajs: 8, iterations: 4)

make_env = lambda do |count, seed|
  RL::Envs::TransformedEnv.new(RL::Envs::PendulumEnv.new(batch_size: [count], seed: seed),
                               RL::Envs::ActionScaling.new, RL::Envs::InitTracker.new, planner.make_tensordict_primer)
end
evaluate = lambda do |tested|
  RL::Modules.with_exploration_type(:deterministic) do
    make_env.call(10, 1).rollout(EPISODE, policy: tested)[:next, :reward].sum([1]).mean.item
  end
end

loss = RL::Objectives::TdMpc2Loss.new(world_model, policy, q_ensemble, horizon: HORIZON)
target_updater = RL::Objectives::SoftUpdate.new(loss, tau: 0.01)
# Koder uczy się wolniej niż reszta modelu, a polityka ma osobny optymalizator.
encoder, *others = world_model.modules
optimizers = [[encoder.parameters, 3e-4], [others.flat_map(&:parameters) + q_ensemble.parameters, 1e-3],
              [loss.policy_parameters, 1e-3]].map { |weights, rate| T::Optim::Adam.new(weights, lr: rate) }

# Najpierw model i sieci Q, a potem polityka na stanach przewidzianych w tym samym kroku.
update = lambda do |batch|
  optimizers.each(&:zero_grad)
  loss.total(loss.call(batch)).backward
  T::Nn::Utils.clip_grad_norm_(loss.model_parameters, 20.0)
  optimizers.first(2).each(&:step)
  loss.total(loss.actor_loss).backward
  T::Nn::Utils.clip_grad_norm_(loss.policy_parameters, 20.0)
  optimizers.last.step
  target_updater.step
end

env = make_env.call(ENVS, 0)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(FRAMES),
                                    sampler: RL::Data::SliceSampler.new(slice_len: HORIZON), batch_size: 128 * HORIZON)
random = evaluate.call(nil)
(FRAMES / (ENVS * EPISODE)).times do |round|
  data = env.rollout(EPISODE, policy: round.zero? ? nil : planner)
  reward = data[:next, :reward].sum([1]).mean.item
  # Koniec wiersza oddziela w buforze trajektorie kolejnych środowisk.
  data[:next, :done].select(1, -1).fill_(true)
  buffer.extend(data.select(:observation, :action, :next).flatten)
  (EPISODE * 2).times { update.call(buffer.sample.reshape(128, HORIZON)) }
  puts format('%<frames>6d kroków, średnia suma nagród %<reward>.0f (%<seconds>.0f s)',
              frames: (round + 1) * ENVS * EPISODE, reward: reward,
              seconds: Process.clock_gettime(Process::CLOCK_MONOTONIC) - started)
  $stdout.flush
end
puts "Średnia suma nagród: #{random.round} przy losowych akcjach, #{evaluate.call(planner).round} po uczeniu"
