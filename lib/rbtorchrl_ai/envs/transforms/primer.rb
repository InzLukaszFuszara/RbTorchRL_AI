# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Dodaje wpisy początkowe przy resecie, np. zerowy stan sieci rekurencyjnej.
    #
    #   TensorDictPrimer.new({ recurrent_state: Data::Unbounded.new(shape: [1, 64]) })
    #
    # Wartość z :next zapisana przez politykę przechodzi do następnego kroku; gdy jej brak, pozostaje poprzednia.
    class TensorDictPrimer < Transform
      # Specyfikacja dodawanych wpisów.
      attr_reader :primers

      # primers: Hash { klucz => specyfikacja } z kształtem bez wsadu środowiska.
      # default_value: liczba, Proc zwracający tensor o kształcie z wsadem albo Hash takich wartości.
      # random: losuje wartości ze specyfikacji.
      def initialize(primers, default_value: 0.0, random: false)
        super()
        @primers = primers.transform_keys { |key| Keys.unravel(key) }
        @random = random
        @defaults = default_value.is_a?(Hash) ? named(default_value) : @primers.transform_values { default_value }
      end

      def call(dict)
        primers.each do |key, spec|
          dict.set(key, initial(key, spec.to(dict.device || device || 'cpu'), dict.batch_size))
        end
        dict
      end

      def reset(_dict, fresh) = call(fresh)

      def step(dict, following)
        primers.each_key { |key| following.set(key, dict.get(key)) unless following.key?(key) }
        following
      end

      def transform_observation_spec(spec)
        primers.each { |key, primer| spec[*Array(key)] = primer.expand(parent.batch_size) }
        spec
      end

      private

      def named(values)
        values = values.transform_keys { |key| Keys.unravel(key) }
        return values if values.size == primers.size && primers.each_key.all? { |key| values.key?(key) }

        raise ArgumentError, "default_value keys #{values.keys.inspect} do not match #{primers.keys.inspect}"
      end

      def initial(key, spec, batch)
        return spec.rand(batch) if @random

        value = @defaults.fetch(key)
        return T.full(batch + spec.shape, value, dtype: spec.dtype, device: spec.device) unless value.respond_to?(:call)

        value = Ops.move(value.call, spec.device)
        return value if value.sizes == batch + spec.shape && spec.include?(value)

        raise ArgumentError, "Initial value of #{key.inspect} with shape #{value.sizes.inspect} does not match " \
                             "#{spec.inspect} for batch_size #{batch.inspect}"
      end
    end
  end
end
