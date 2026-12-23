# frozen_string_literal: true

module RbTorchRLAI
  module Trainers
    # Trener PPO z obcinaniem ilorazu prawdopodobieństw. from_env tworzy stratę, GAE, optymalizator, bufor i kolektor.
    #
    #   trainer = PPOTrainer.from_env(env, actor: actor, critic: critic, total_frames: 100_000)
    #   trainer.train
    class PPOTrainer < Trainer
      # num_epochs: liczba przejść przez każdą partię danych.
      # target_kl: włącza KLAdaptiveLR. max_kl: przerywa kroki optymalizacji na partii, której :kl_approx go przekroczy.
      # loss_options, gae_options i collector_options trafiają do ClipPPOLoss, GAE i Collector, a pozostałe do Trainer.
      def self.from_env(env, actor:, critic:, total_frames:, frames_per_batch: 1024, minibatch_size: 256,
                        num_epochs: 4, learning_rate: 3e-4, gamma: 0.99, lmbda: 0.95, target_kl: nil, max_kl: nil,
                        loss_options: {}, gae_options: {}, collector_options: {}, device: nil, **options)
        Modules.place(device, actor, critic)
        loss = Objectives::ClipPPOLoss.new(actor, critic, normalize_advantage: true, **loss_options)
        optimizer = T::Optim::Adam.new(loss.parameters, lr: learning_rate)
        minibatch = [minibatch_size, frames_per_batch].min
        frames = { frames_per_batch: frames_per_batch, total_frames: total_frames }
        trainer = new(
          collector: Collectors::Collector.new(env, actor, policy_device: device, **frames, **collector_options),
          loss: loss, optimizer: optimizer, replay_buffer: epoch_buffer(frames_per_batch, minibatch),
          preprocess: Objectives::GAE.new(gamma: gamma, lmbda: lmbda, value_network: critic, **gae_options),
          optim_steps: num_epochs * frames_per_batch.fdiv(minibatch).ceil,
          clear_buffer: true, clip_grad_norm: 1.0, device: device, **options
        )
        trainer.attach(KLAdaptiveLR.new(optimizer, target_kl: target_kl)) if target_kl
        trainer.attach(KLStopping.new(max_kl)) if max_kl
        trainer
      end

      def self.epoch_buffer(size, batch_size)
        Data::ReplayBuffer.new(storage: Data::LazyTensorStorage.new(size), batch_size: batch_size,
                               sampler: Data::SamplerWithoutReplacement.new)
      end
      private_class_method :epoch_buffer
    end

    # Wspólna część trenerów, które uczą się z bufora doświadczeń.
    class OffPolicyTrainer < Trainer
      # Opcje Trainer wspólne dla metod off-policy. utd_ratio: liczba kroków optymalizacji na krok środowiska.
      def self.assemble(loss, collector, learning_rate:, tau:, utd_ratio:, buffer_size:, batch_size:, prioritized:,
                        **options)
        storage = Data::LazyTensorStorage.new([buffer_size, collector.total_frames].compact.min)
        buffer_class = prioritized ? Data::PrioritizedReplayBuffer : Data::ReplayBuffer
        new(collector: collector, loss: loss, optimizer: T::Optim::Adam.new(loss.parameters, lr: learning_rate),
            replay_buffer: buffer_class.new(storage: storage, batch_size: batch_size),
            optim_steps: [(collector.frames_per_batch * utd_ratio).round, 1].max,
            target_updater: Objectives::SoftUpdate.new(loss, tau: tau), **options)
      end
      private_class_method :assemble
    end

    # Trener DQN z eksploracją epsilon-zachłanną i siecią docelową, domyślnie Double DQN.
    #
    #   trainer = DQNTrainer.from_env(env, network: MLP.new(in_features: 4, out_features: 2), total_frames: 50_000)
    #   trainer.train
    #   trainer.actor # polityka zachłanna
    class DQNTrainer < OffPolicyTrainer
      # Polityka bez eksploracji.
      def actor = loss.value_network

      # network: sieć zwracająca wartość każdej akcji albo gotowy QValueActor.
      # n_steps: liczba kroków, z których nagrody sumuje cel. annealing_num_steps: kroki, w których epsilon maleje
      # z eps_init do eps_end, domyślnie jedna czwarta total_frames.
      def self.from_env(env, network:, total_frames:, frames_per_batch: 64, batch_size: 64, buffer_size: 100_000,
                        learning_rate: 5e-4, gamma: 0.99, n_steps: 1, tau: 0.005, utd_ratio: 0.25,
                        eps_init: 1.0, eps_end: 0.05, annealing_num_steps: total_frames / 4, prioritized: false,
                        learning_starts: 1000, loss_options: {}, collector_options: {}, device: nil, **options)
        actor = network.is_a?(Modules::QValueActor) ? network : Modules::QValueActor.new(network, spec: env.action_spec)
        Modules.place(device, actor)
        loss = Objectives::DQNLoss.new(actor, double_dqn: true, loss_function: :smooth_l1, **loss_options)
        loss.make_value_estimator(:td0, gamma: gamma)
        exploration = Modules::EGreedyModule.new(spec: env.action_spec, eps_init: eps_init, eps_end: eps_end,
                                                 annealing_num_steps: annealing_num_steps)
        steps = n_steps > 1 ? { postproc: Data::MultiStep.new(gamma: gamma, n_steps: n_steps) } : {}
        collector = Collectors::Collector.new(env, Modules::TensorDictSequential.new(actor, exploration),
                                              frames_per_batch: frames_per_batch, total_frames: total_frames,
                                              policy_device: device, **steps, **collector_options)
        assemble(loss, collector, learning_rate: learning_rate, tau: tau, utd_ratio: utd_ratio,
                                  buffer_size: buffer_size, batch_size: batch_size, prioritized: prioritized,
                                  learning_starts: learning_starts, clip_grad_norm: 10.0, device: device, **options)
          .on(:batch_done) { |_, batch| exploration.step(batch.numel) }
      end
    end

    # Trener SAC z uczonym współczynnikiem entropii.
    #
    #   trainer = SACTrainer.from_env(env, actor: actor, qvalue: qvalue, total_frames: 20_000)
    #   trainer.train
    class SACTrainer < OffPolicyTrainer
      # init_random_frames: początkowe kroki z losowymi akcjami, po których zaczyna się też optymalizacja.
      def self.from_env(env, actor:, qvalue:, total_frames:, frames_per_batch: 8, batch_size: 256,
                        buffer_size: 1_000_000, learning_rate: 3e-4, gamma: 0.99, tau: 0.005, utd_ratio: 1.0,
                        init_random_frames: 1000, prioritized: false, loss_options: {}, collector_options: {},
                        device: nil, **options)
        Modules.place(device, actor, qvalue)
        loss = Objectives::SACLoss.new(actor, qvalue, action_spec: env.action_spec, **loss_options)
        loss.make_value_estimator(:td0, gamma: gamma)
        collector = Collectors::Collector.new(env, actor, frames_per_batch: frames_per_batch,
                                                          total_frames: total_frames,
                                                          init_random_frames: init_random_frames, policy_device: device,
                                                          **collector_options)
        assemble(loss, collector, learning_rate: learning_rate, tau: tau, utd_ratio: utd_ratio,
                                  buffer_size: buffer_size, batch_size: batch_size, prioritized: prioritized,
                                  learning_starts: init_random_frames, device: device, **options)
      end
    end
  end
end
