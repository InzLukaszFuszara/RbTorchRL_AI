# frozen_string_literal: true

module RbTorchRLAI
  module Trainers
    # Wspólna część trenerów, które uczą się na fragmentach trajektorii o stałej długości.
    class SequenceTrainer < Trainer
      # Bufor i liczba kroków optymalizacji. replay_ratio: ile zapisanych kroków przypada na krok środowiska.
      def self.replay(collector, buffer_size:, batch_size:, slice_len:, replay_ratio:, **sampler)
        sampler = Data::SliceSampler.new(slice_len: slice_len, **sampler)
        count = batch_size * slice_len
        { replay_buffer: Data::ReplayBuffer.new(storage: Data::LazyTensorStorage.new(buffer_size), sampler: sampler,
                                                batch_size: count),
          optim_steps: [(collector.frames_per_batch * replay_ratio).fdiv(count).round, 1].max }
      end
      private_class_method :replay

      private

      # Próbka z osobnym wymiarem czasu.
      def sequences(sample) = sample.reshape(-1, replay_buffer.sampler.slice_len)
    end

    # Trener Dreamer V3: model świata uczy się na zebranych danych, a polityka i krytyk na trajektoriach wyobrażonych.
    #
    #   agent = Modules::DreamerV3Agent.new(env)
    #   trainer = DreamerV3Trainer.from_env(env, agent: agent, total_frames: 100_000)
    #   trainer.train
    class DreamerV3Trainer < SequenceTrainer
      # Agent, którego sieci uczy trener.
      attr_accessor :agent

      # env: środowisko, dla którego powstał agent, jeszcze bez agent.prepare_env.
      # frames_per_batch: na każde środowisko musi przypadać co najmniej slice_len kroków.
      # horizon: liczba kroków, na jaką patrzy polityka; gamma = 1 - 1/horizon. learning_starts: kroki losowe przed
      # pierwszą optymalizacją. model_options, actor_options i value_options trafiają do odpowiednich strat.
      def self.from_env(env, agent:, total_frames:, frames_per_batch: 1024, batch_size: 16, slice_len: 64,
                        replay_ratio: 32, buffer_size: 2 * total_frames, learning_rate: 4e-5, warmup_steps: 1000,
                        horizon: 333.0, imagination_horizon: 15, entropy_bonus: 3e-4, tau: 0.02,
                        learning_starts: frames_per_batch, model_options: {}, actor_options: {}, value_options: {},
                        device: nil, **options)
        agent.to(device) if device
        check_length(frames_per_batch / env.batch_size.inject(1, :*), slice_len)
        loss = build_loss(agent, horizon, model_options,
                          { imagination_horizon: imagination_horizon, entropy_bonus: entropy_bonus, **actor_options },
                          value_options)
        collector = Collectors::Collector.new(agent.prepare_env(env), agent.policy,
                                              frames_per_batch: frames_per_batch, total_frames: total_frames,
                                              init_random_frames: learning_starts, policy_device: device)
        new(collector: collector, loss: loss, learning_starts: learning_starts, device: device,
            optimizer: DreamerV3Optimizer.new(loss.parameters, lr: learning_rate, warmup_steps: warmup_steps),
            target_updater: Objectives::SoftUpdate.new(loss, tau: tau),
            **replay(collector, buffer_size: buffer_size, batch_size: batch_size, slice_len: slice_len,
                                replay_ratio: replay_ratio, end_key: :sequence_end), **options)
          .tap { |trainer| trainer.agent = agent }
      end

      def self.check_length(length, slice_len)
        return if length >= slice_len

        raise ArgumentError, "Each environment collects #{length} steps per batch, fewer than slice_len #{slice_len}"
      end

      def self.build_loss(agent, horizon, model_options, actor_options, value_options)
        model = Objectives::DreamerV3ModelLoss.new(
          agent.world_model, reconstructions: { agent.observation_key => :reconstruction }, detach_output: false,
                             reco_symlog: !agent.image?, num_reward_bins: agent.num_bins,
                             kl_mode: :separate, unimix: 0.01,
                             lambda_continue: 1.0, continue_target_scale: 1 - (1 / horizon), **model_options
        )
        actor = Objectives::DreamerV3ActorLoss.new(agent.actor, agent.critic, agent.dream_env,
                                                   continuation_model: agent.continuation, use_reinforce: true,
                                                   **actor_options)
        # Dyskontowanie zawiera już przewidywane prawdopodobieństwo trwania epizodu.
        actor.make_value_estimator(gamma: 1.0, lmbda: 0.95)
        value = Objectives::DreamerV3ValueLoss.new(agent.critic, value_loss: :two_hot, num_value_bins: agent.num_bins,
                                                                 slow_critic_regularization: 1.0, **value_options)
        Objectives::DreamerV3Loss.new(model, actor, value, continuation_horizon: horizon)
      end
      private_class_method :check_length, :build_loss

      private

      # Bufor zawiera zapisy dotarcia do obserwacji, więc każda obserwacja jest zapisana raz.
      def store(batch)
        replay_buffer.extend(Data.arrival_records(batch, observation_keys: [agent.observation_key]))
      end

      # Fragmenty zaczynają się od pustej pamięci modelu.
      def update(sample)
        sample = sequences(sample)
        { state: agent.state_dim, belief: agent.belief_dim }.each do |key, size|
          sample.set(key, T.zeros(sample.batch_size + [size], device: sample.device))
        end
        super
      end
    end

    # Trener TD-MPC2: uczy model i sieci Q, a potem politykę na stanach przewidzianych w tym samym kroku.
    #
    #   planner = Modules::TdMpc2Planner.new(world_model, policy, q_ensemble, action_dim: 1)
    #   trainer = TdMpc2Trainer.from_env(env, planner: planner, total_frames: 8000)
    #   trainer.train
    class TdMpc2Trainer < SequenceTrainer
      # env: środowisko z akcjami Bounded, jeszcze bez planner.prepare_env.
      # utd_ratio: liczba kroków optymalizacji na krok środowiska.
      # encoder_lr_scale: krok uczenia kodera względem reszty modelu.
      # loss_options trafiają do TdMpc2Loss.
      def self.from_env(env, planner:, total_frames:, frames_per_batch: 256, batch_size: 256, utd_ratio: 1.0,
                        buffer_size: total_frames, learning_rate: 3e-4, encoder_lr_scale: 0.3, tau: 0.01,
                        learning_starts: 1000, loss_options: {}, device: nil, **options)
        Modules.place(device, planner)
        horizon = planner.horizon
        loss = Objectives::TdMpc2Loss.new(planner.world_model, planner.policy_prior, planner.q_ensemble,
                                          horizon: horizon, discount: planner.discount, **loss_options)
        collector = Collectors::Collector.new(planner.prepare_env(env), planner,
                                              frames_per_batch: frames_per_batch, total_frames: total_frames,
                                              init_random_frames: learning_starts, policy_device: device)
        new(collector: collector, loss: loss, learning_starts: learning_starts, clip_grad_norm: 20.0, device: device,
            optimizer: optimizers(planner, loss, learning_rate, encoder_lr_scale),
            target_updater: Objectives::SoftUpdate.new(loss, tau: tau),
            **replay(collector, buffer_size: buffer_size, batch_size: batch_size, slice_len: horizon,
                                replay_ratio: utd_ratio * batch_size * horizon, traj_key: %i[collector traj_ids]),
            **options)
      end

      def self.optimizers(planner, loss, rate, scale)
        encoder = planner.world_model.encoder.parameters
        others = loss.model_parameters.drop(encoder.size)
        OptimizerGroup.new(
          OptimizerGroup.new(T::Optim::Adam.new(encoder, lr: rate * scale), T::Optim::Adam.new(others, lr: rate)),
          T::Optim::Adam.new(loss.policy_parameters, lr: rate)
        )
      end
      private_class_method :optimizers

      private

      def update(sample)
        losses = loss.call(sequences(sample))
        optimizer.zero_grad
        loss.total(losses).backward
        clip_gradients(loss.model_parameters)
        optimizer[0].step
        actor = loss.actor_loss
        loss.total(actor).backward
        emit(:after_loss, losses.update(actor))
        clip_gradients(loss.policy_parameters)
        optimizer[1].step
        losses
      end
    end
  end
end
