# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Wybór urządzenia, na którym środowisko tworzy i zwraca tensory.
    module Placement
      SPECS = %i[observation_spec action_spec reward_spec done_spec].freeze
      private_constant :SPECS

      def device = @device || 'cpu'

      # Przenosi obliczenia środowiska na podane urządzenie, np. 'cuda'. Zmienia ten obiekt.
      def to(target)
        @device = target.to_s
        SPECS.each { |name| send(:"#{name}=", public_send(name)) }
        self
      end

      private

      SPECS.each do |name|
        define_method(:"#{name}=") { |spec| instance_variable_set(:"@#{name}", spec&.to(device)) }
      end

      # Liczby losowe z przedziału [0, 1). Generator działa na procesorze, więc to samo ziarno daje te same epizody
      # na każdym urządzeniu.
      def uniform_numbers(shape) = Ops.move(T.rand(shape, generator: generator), device)
    end
    private_constant :Placement
  end
end
