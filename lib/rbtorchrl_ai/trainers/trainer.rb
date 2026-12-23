# frozen_string_literal: true

require 'fileutils'
require 'json'
require_relative 'checkpoint_files'

module RbTorchRLAI
  # Pętle uczenia.
  module Trainers
    # Łączy kolektor, bufor, funkcję straty i optymalizator.
    #
    # Dla każdej partii danych wykonuje: preprocess, zapis do bufora i optim_steps kroków optymalizacji.
    # Uczenie off-policy trzyma dane między partiami; on-policy używa clear_buffer: true.
    class Trainer
      # Zdarzenia: batch_collected przed zapisem partii, after_loss po policzeniu gradientu, after_optim po kroku
      # optymalizatora, batch_done po obsłużeniu partii, checkpoint na końcu, gdy stan jest gotowy do zapisu.
      EVENTS = %i[batch_collected after_loss after_optim batch_done checkpoint].freeze

      # Części trenera oraz liczby wykonanych kroków optymalizacji i odebranych partii.
      attr_reader :collector, :loss, :optimizer, :replay_buffer, :logger, :optim_count, :batch_count
      # Ostatnie wartości miar i powód zatrzymania podany w request_stop.
      attr_reader :metrics, :stop_reason
      # Urządzenie, na którym odbywa się optymalizacja; nil oznacza urządzenie danych.
      attr_reader :device

      # preprocess: obiekt z metodą call, np. estymator GAE.
      # learning_starts: liczba kroków przed pierwszą optymalizacją.
      # reward_key: wpis nagrody do dziennika, np. [:agents, :reward].
      # flatten: false zapisuje w buforze całe sekwencje [czas] zamiast kroków, np. dla sieci rekurencyjnych.
      def initialize(collector:, loss:, optimizer:, replay_buffer:, optim_steps: 1, preprocess: nil,
                     target_updater: nil, clip_grad_norm: nil, clear_buffer: false, learning_starts: 0,
                     logger: nil, log_interval: 1, flatten: true, reward_key: :reward,
                     device: nil)
        @device = device&.to_s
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
        prepare
      end

      # Rejestruje blok wywoływany z trenerem i danymi zdarzenia.
      def on(event, &block)
        @hooks.fetch(event) do
          raise ArgumentError, "Unknown event #{event.inspect}, expected #{EVENTS.inspect}"
        end << block
        self
      end

      # Uczy do wyczerpania kolektora albo wywołania request_stop. Zwraca self.
      def train
        @stop_reason = nil
        collector.each do |batch|
          train_on(batch)
          break if stop_reason
        end
        self
      end

      # Przetwarza jedną partię danych i zwraca miary ostatniego kroku optymalizacji albo nil.
      def train_on(batch)
        emit(:batch_collected, batch)
        store(batch)
        losses = optimize if collector.frames >= @learning_starts
        replay_buffer.clear if @clear_buffer && losses
        @batch_count += 1
        log(batch, losses) if (@batch_count % @log_options[:interval]).zero?
        emit(:batch_done, batch)
        emit(:checkpoint, batch)
        losses
      end

      # Dołącza składnik uczenia, np. Evaluator, Checkpointer, EarlyStopping albo KLAdaptiveLR.
      #
      # Składnik rejestruje swoje zdarzenia w metodzie attach_to(trainer). Jeśli ma state_dict i load_state_dict, jego
      # stan jest częścią zapisu trenera. Po wznowieniu składniki trzeba dołączyć w tej samej kolejności.
      def attach(component)
        component.attach_to(self)
        @components << component
        self
      end

      # Zapamiętuje ostatnią wartość miary i przekazuje ją do dziennika.
      def record(name, value, step: collector.frames)
        metrics[name.to_sym] = value
        logger&.log_scalar(name, value, step: step)
        self
      end

      # Kończy uczenie po obsłużeniu bieżącej partii.
      def request_stop(reason)
        @stop_reason ||= reason
        self
      end

      # Pomija pozostałe kroki optymalizacji na bieżącej partii.
      def skip_updates
        @skip_updates = true
        self
      end

      # Zapisuje cały stan uczenia do katalogu: wagi, optymalizator, bufor, kolektor, składniki i generatory liczb
      # losowych. buffer: false pomija dane bufora.
      def save(directory, buffer: true)
        CheckpointFiles.new(self, @components, @target_updater).save(directory, buffer: buffer)
        self
      end

      # Odtwarza stan zapisany przez save w trenerze zbudowanym z takich samych części. Kolejne train uczy dalej.
      # Używaj wyłącznie zaufanych plików.
      def load(directory)
        state = CheckpointFiles.new(self, @components, @target_updater).load(directory)
        @optim_count, @batch_count = state.values_at(:optim_count, :batch_count)
        @stop_reason = nil
        self
      end

      private

      def prepare
        @hooks = EVENTS.to_h { |event| [event, []] }
        @components = []
        @metrics = {}
        @optim_count = @batch_count = 0
      end

      def emit(event, data)
        @hooks[event].each { |hook| hook.call(self, data) }
      end

      def store(batch)
        batch = @preprocess.call(on_device(batch)) if @preprocess
        replay_buffer.extend(@flatten ? batch.flatten : batch)
      end

      def on_device(dict) = device ? dict.to(device: device) : dict

      def optimize
        @skip_updates = false
        losses = nil
        @optim_steps.times do
          losses = optimization_step(on_device(replay_buffer.sample))
          break if @skip_updates
        end
        losses
      end

      def optimization_step(sample)
        losses = update(sample)
        @optim_count += 1
        @target_updater&.step
        replay_buffer.update_tensordict_priority(sample) if sample.key?(:td_error)
        emit(:after_optim, losses)
        losses.detach
      end

      # Zmienia wagi na podstawie próbki i zwraca wpisy straty.
      def update(sample)
        losses = loss.call(sample)
        optimizer.zero_grad
        loss.total(losses).backward
        emit(:after_loss, losses)
        clip_gradients(loss.parameters)
        optimizer.step
        losses
      end

      def clip_gradients(parameters)
        T::Nn::Utils.clip_grad_norm_(parameters, @clip_grad_norm) if @clip_grad_norm
      end

      def log(batch, losses)
        record(:reward, batch.get(@log_options[:reward]).mean.item)
        finished_returns(batch)&.then { |value| record(:episode_reward, value) }
        losses&.each_leaf { |key, tensor| record(Array(key).join('/'), tensor.item) if tensor.numel == 1 }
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
