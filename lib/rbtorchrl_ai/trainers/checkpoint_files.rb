# frozen_string_literal: true

module RbTorchRLAI
  module Trainers
    # Pliki z całym stanem trenera.
    class CheckpointFiles
      def initialize(trainer, components, target_updater)
        @trainer = trainer
        @components = components
        @target_updater = target_updater
      end

      def save(directory, buffer:)
        FileUtils.mkdir_p(directory)
        @trainer.loss.state_dict.save(File.join(directory, 'loss.pt'))
        @trainer.optimizer.save(File.join(directory, 'optimizer.pt'))
        save_buffer(File.join(directory, 'buffer'), buffer)
        state.save(File.join(directory, 'state.pt'))
        File.write(File.join(directory, 'trainer.json'), JSON.generate(counters))
      end

      # Zwraca liczniki trenera. Katalog zapisany przed wersją 0.10.0 zawiera tylko wagi i optymalizator.
      def load(directory)
        @trainer.loss.load_state_dict(TensorDict.load(File.join(directory, 'loss.pt')))
        @trainer.optimizer.load(File.join(directory, 'optimizer.pt'))
        buffer = File.join(directory, 'buffer')
        @trainer.replay_buffer.load(buffer) if Dir.exist?(buffer)
        path = File.join(directory, 'state.pt')
        load_state(TensorDict.load(path)) if File.exist?(path)
        { batch_count: 0, **JSON.parse(File.read(File.join(directory, 'trainer.json')), symbolize_names: true) }
      end

      private

      def counters
        { optim_count: @trainer.optim_count, batch_count: @trainer.batch_count, frames: @trainer.collector.frames }
      end

      # Bez bufora w katalogu nie może zostać kopia z wcześniejszego zapisu.
      def save_buffer(directory, enabled)
        FileUtils.rm_rf(directory)
        @trainer.replay_buffer.save(directory) if enabled && @trainer.replay_buffer.respond_to?(:save)
      end

      # Generator jest zapisywany przed resztą, a wczytywany po niej, bo tworzenie stanu może losować.
      def state
        result = TensorDict.new({ generator: Ops.default_generator.get_state })
        generators.each { |name, generator| result.set(name, generator.get_state) }
        parts.each { |name, part| result.set(name, part.state_dict) }
        result
      end

      def load_state(state)
        parts.each { |name, part| part.load_state_dict(state.get(name)) if state.key?(name) }
        Ops.default_generator.set_state(state.get(:generator))
        generators.each { |name, generator| generator.set_state(state.get(name)) if state.key?(name) }
      end

      # Generatory kart graficznych, na których są wagi albo środowiska.
      def generators
        devices = [@trainer.device, @trainer.loss.device].compact.uniq.select { |device| Ops.cuda?(device) }
        devices.to_h { |device| [:"generator_#{device.tr(':', '_')}", Ops.default_generator(device)] }
      end

      # Składniki o stanie, każdy pod stałą nazwą.
      def parts
        extra = @components.each_with_index.to_h { |component, index| [:"component#{index}", component] }
        { collector: @trainer.collector, target_updater: @target_updater, **extra }
          .select { |_, part| part.respond_to?(:state_dict) && part.respond_to?(:load_state_dict) }
      end
    end
    private_constant :CheckpointFiles
  end
end
