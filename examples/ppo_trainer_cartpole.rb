# frozen_string_literal: true

# PPO dla CartPole z gotowym trenerem: miary i filmy w TensorBoard, ocena polityki i wznawianie po przerwaniu.
#   ruby -Ilib examples/ppo_trainer_cartpole.rb [liczba_kroków] [katalog]
# Ponowne uruchomienie z tym samym katalogiem uczy dalej od ostatniej kopii. Wykresy: tensorboard --logdir katalog
require 'rbtorchrl_ai'

RL = RbTorchRLAI
M = RL::Modules

FRAMES = Integer(ARGV.fetch(0, 60_000))
DIRECTORY = ARGV.fetch(1, 'ppo_cartpole')

RbTorchAI.manual_seed(0)
logger = RL::Record::TensorboardLogger.new('miary', log_dir: DIRECTORY)
recorder = RL::Record::VideoRecorder.new(logger, 'ocena', skip: 4, fps: 12)

make_env = lambda do |count, seed, *transforms|
  RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [count], seed: seed),
                               RL::Envs::StepCounter.new(max_steps: 500), RL::Envs::RewardSum.new, *transforms)
end
mlp = ->(outputs) { M::MLP.new(in_features: 4, out_features: outputs, num_cells: [64, 64]) }
logits = M::TensorDictModule.new(mlp.call(2), in_keys: [:observation], out_keys: [:logits])
actor = M::ProbabilisticActor.new(logits, in_keys: [:logits], return_log_prob: true,
                                          distribution_class: M::Distributions::Categorical)
critic = M::ValueOperator.new(mlp.call(1))

trainer = RL::Trainers::PPOTrainer.from_env(make_env.call(16, 0), actor: actor, critic: critic, total_frames: FRAMES,
                                                                  frames_per_batch: 2048, num_epochs: 10,
                                                                  target_kl: 0.01, logger: logger)
test_env = make_env.call(4, 1, RL::Envs::PixelRenderTransform.new, recorder)
trainer.attach(RL::Trainers::Evaluator.new(test_env, actor, interval: 10_000, max_steps: 500, recorder: recorder))
trainer.attach(RL::Trainers::Checkpointer.new(File.join(DIRECTORY, 'kopie'), interval: 10_000))
trainer.on(:batch_done) do
  score = trainer.metrics.delete(:evaluation_reward)
  puts "#{trainer.collector.frames} kroków: średnia suma nagród #{score.round(1)} z 500" if score
end

latest = RL::Trainers::Checkpointer.latest(File.join(DIRECTORY, 'kopie'))
trainer.load(latest) if latest
puts "Wznowienie od kroku #{trainer.collector.frames}" if latest
trainer.train
logger.close
