# frozen_string_literal: true

require 'fileutils'
require 'json'

module RbTorchRLAI
  # Pętle uczenia.
  module Trainers
    # Łączy kolektor, bufor, funkcję straty i optymalizator.
    #
    # Dla każdej partii danych wykonuje: preprocess, zapis do bufora i optim_steps kroków optymalizacji.
    # Uczenie off-policy trzyma dane między partiami; on-policy używa clear_buffer: true.
    class Trainer
      # Zdarzenia: batch_collected przed zapisem partii, after_loss po policzeniu gradientu, after_optim po kroku
      # optymalizatora, batch_done po obsłużeniu partii.
      EVENTS = %i[batch_collected after_loss after_optim batch_done].freeze

      attr_reader :collector, :loss, :optimizer, :replay_buffer, :optim_count

      # preprocess: obiekt z metodą call, np. estymator GAE.
      # learning_starts: liczba kroków przed pierwszą optymalizacją.
      # reward_key: wpis nagrody do dziennika, np. [:agents, :reward].
      # flatten: false zapisuje w buforze całe sekwencje [czas] zamiast kroków, np. dla sieci rekurencyjnych.
      def initialize(collector:, loss:, optimizer:, replay_buffer:, optim_steps: 1, preprocess: nil,
                     target_updater: nil, clip_grad_norm: nil, clear_buffer: false, learning_starts: 0,
                     logger: nil, log_interval: 1, flatten: true, reward_key: :reward)
        @collector = collector
        @loss = loss
        @optimizer = optimizer
        @replay_buffer = replay_buffer
        @optim_steps = optim_steps
        @preprocess = preprocess
        @target_updater = target_updater
        @clip_grad_norm = clip_grad_norm
        @clear_buffer = clear_buffer
        @learning_starts = learning_starts
        @logger = logger
        @log_options = { interval: log_interval, reward: Keys.join(:next, reward_key) }
        @flatten = flatten
        @hooks = EVENTS.to_h { |event| [event, []] }
        @optim_count = @batch_count = 0
      end

      # Rejestruje blok wywoływany z trenerem i danymi zdarzenia.
      def on(event, &block)
        @hooks.fetch(event) do
          raise ArgumentError, "Unknown event #{event.inspect}, expected #{EVENTS.inspect}"
        end << block
        self
      end

      # Uczy do wyczerpania kolektora. Zwraca self.
      def train
        collector.each { |batch| train_on(batch) }
        self
      end

      # Przetwarza jedną partię danych i zwraca miary ostatniego kroku optymalizacji albo nil.
      def train_on(batch)
        emit(:batch_collected, batch)
        store(batch)
        losses = optimize if collector.frames >= @learning_starts
        replay_buffer.clear if @clear_buffer && losses
        @batch_count += 1
        log(batch, losses) if @logger && (@batch_count % @log_options[:interval]).zero?
        emit(:batch_done, batch)
        losses
      end

      # Zapisuje wagi, stan optymalizatora i licznik kroków do katalogu.
      def save(directory)
        FileUtils.mkdir_p(directory)
        loss.state_dict.save(File.join(directory, 'loss.pt'))
        optimizer.save(File.join(directory, 'optimizer.pt'))
        File.write(File.join(directory, 'trainer.json'), JSON.generate(optim_count: optim_count))
        self
      end

      # Odtwarza stan zapisany przez save. Używaj wyłącznie zaufanych plików.
      def load(directory)
        loss.load_state_dict(TensorDict.load(File.join(directory, 'loss.pt')))
        optimizer.load(File.join(directory, 'optimizer.pt'))
        @optim_count = JSON.parse(File.read(File.join(directory, 'trainer.json'))).fetch('optim_count')
        self
      end

      private

      def emit(event, data)
        @hooks[event].each { |hook| hook.call(self, data) }
      end

      def store(batch)
        batch = @preprocess.call(batch) if @preprocess
        replay_buffer.extend(@flatten ? batch.flatten : batch)
      end

      def optimize
        Array.new(@optim_steps) { optimization_step(replay_buffer.sample) }.last
      end

      def optimization_step(sample)
        losses = loss.call(sample)
        optimizer.zero_grad
        loss.total(losses).backward
        emit(:after_loss, losses)
        T::Nn::Utils.clip_grad_norm_(loss.parameters, @clip_grad_norm) if @clip_grad_norm
        optimizer.step
        @optim_count += 1
        @target_updater&.step
        replay_buffer.update_tensordict_priority(sample) if sample.key?(:td_error)
        emit(:after_optim, losses)
        losses.detach
      end

      def log(batch, losses)
        step = collector.frames
        @logger.log_scalar('reward', batch.get(@log_options[:reward]).mean.item, step: step)
        finished_returns(batch)&.then { |value| @logger.log_scalar('episode_reward', value, step: step) }
        losses&.each_leaf { |key, tensor| @logger.log_scalar(key, tensor.item, step: step) if tensor.numel == 1 }
      end

      # Średnia suma nagród zakończonych epizodów, gdy środowisko ma transformację RewardSum.
      def finished_returns(batch)
        returns = batch.get(%i[next episode_reward], nil)
        done = batch.get(%i[next done])
        returns.masked_select(done).mean.item if returns && done.any.item
      end
    end
  end
end
