# frozen_string_literal: true

require 'test_helper'

# Zgodność z obsługiwanymi wersjami Ruby. Działanie zainstalowanego gema sprawdza tools/check_installed.rb.
class RubyCompatibilityTest < Minitest::Test
  RL = RbTorchRLAI
  ROOT = File.expand_path('..', __dir__)
  # Kopia zapisana przez wersję 1.0.0 na Ruby 3.1.6:
  # RBENV_VERSION=3.1.6 ruby -Ilib -Itest -e 'require "ruby_compatibility_test"; RubyCompatibilityTest.write_checkpoint'
  CHECKPOINT = File.join(__dir__, 'fixtures', 'checkpoint-1.0.0-ruby-3.1')

  def self.trainer(total_frames:)
    T.manual_seed(0)
    env = Envs::CartPoleEnv.new(batch_size: [2], seed: 0)
    network = Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [8])
    actor = Modules::QValueActor.new(network, spec: env.action_spec)
    loss = Objectives::DQNLoss.new(actor)
    RL::Trainers::Trainer.new(
      collector: RL::Collectors::Collector.new(env, actor, frames_per_batch: 16, total_frames: total_frames),
      loss: loss, optimizer: T::Optim::Adam.new(loss.parameters, lr: 1e-3), optim_steps: 2,
      replay_buffer: RL::Data::PrioritizedReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(64), batch_size: 8)
    )
  end

  def self.write_checkpoint
    trainer = trainer(total_frames: 64)
    trainer.train
    trainer.save(CHECKPOINT)
    File.write(File.join(CHECKPOINT, 'weights.json'), JSON.generate(weights(trainer)))
  end

  def self.weights(trainer) = trainer.loss.state_dict.each_leaf.map { |_, value| value.to(:float64).sum.item }

  def test_a_checkpoint_from_ruby31_can_be_resumed
    trainer = self.class.trainer(total_frames: 128)
    trainer.load(CHECKPOINT)

    assert_equal 64, trainer.collector.frames
    assert_equal 64, trainer.replay_buffer.size
    expected = JSON.parse(File.read(File.join(CHECKPOINT, 'weights.json')))
    expected.zip(self.class.weights(trainer)) { |saved, loaded| assert_in_delta saved, loaded, 1e-12 }
    trainer.train

    assert_equal 128, trainer.collector.frames
    refute_equal expected, self.class.weights(trainer)
  end

  def test_ci_covers_every_supported_ruby
    workflow = File.read(File.join(ROOT, '.github', 'workflows', 'ci.yml'), encoding: 'UTF-8')
    versions = workflow[/ruby: \[(.*)\]/, 1].scan(/[\d.]+/)
    specification = Gem::Specification.load(File.join(ROOT, 'rbtorchrl_ai.gemspec'))

    assert_equal %w[3.1 3.2 3.3 3.4 4.0], versions
    versions.each { |version| assert specification.required_ruby_version.satisfied_by?(Gem::Version.new(version)) }
    refute specification.required_ruby_version.satisfied_by?(Gem::Version.new('3.0.7'))
  end
end
