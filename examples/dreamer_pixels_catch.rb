# frozen_string_literal: true

# Dreamer V3 z gotowym trenerem: gra w łapanie piłki, w której obserwacją jest obraz, a akcja jest dyskretna.
#   ruby -Ilib examples/dreamer_pixels_catch.rb [liczba_kroków] [ziarno]
require 'rbtorchrl_ai'

RL = RbTorchRLAI

FRAMES = Integer(ARGV.fetch(0, 16_000))
SEED = Integer(ARGV.fetch(1, 0))

RbTorchAI.manual_seed(SEED)

# Obraz 16 x 16 w układzie kanały, wysokość, szerokość.
make_env = lambda do |count, seed|
  RL::Envs::TransformedEnv.new(RL::Envs::CatchEnv.new(rows: 8, columns: 8, cell: 2, batch_size: [count], seed: seed),
                               RL::Envs::PermuteTransform.new([-1, -3, -2]))
end

env = make_env.call(16, SEED)
agent = RL::Modules::DreamerV3Agent.new(env, observation_key: :pixels, hidden_dim: 64, belief_dim: 64,
                                             num_categoricals: 8, num_classes: 8, num_blocks: 4, num_bins: 63,
                                             image: { depth: 16, mults: [1, 2], kernel_size: 3 })
trainer = RL::Trainers::DreamerV3Trainer.from_env(env, agent: agent, total_frames: FRAMES, frames_per_batch: 512,
                                                       batch_size: 8, slice_len: 8, replay_ratio: 16,
                                                       learning_rate: 1e-3, warmup_steps: 100, horizon: 20.0,
                                                       imagination_horizon: 8, entropy_bonus: 0.03)
test_env = agent.prepare_env(make_env.call(200, 1000 + SEED))
trainer.attach(RL::Trainers::Evaluator.new(test_env, agent.policy, interval: 2000, max_steps: 10))
trainer.on(:batch_done) do
  score = trainer.metrics.delete(:evaluation_reward)
  # Nagroda to 1 za złapaną piłkę i -1 za upuszczoną.
  puts "#{trainer.collector.frames} kroków: #{((score + 1) * 50).round}% złapanych piłek" if score
end
trainer.train
