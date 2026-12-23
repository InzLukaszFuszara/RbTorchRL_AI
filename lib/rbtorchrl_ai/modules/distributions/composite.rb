# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    module Distributions
      # Niezależne rozkłady kilku akcji w jednej polityce. Próbka jest słownikiem TensorDict.
      #
      #   options = { distributions: { move: Distributions::IndependentNormal, gear: Distributions::Categorical } }
      #   ProbabilisticActor.new(net, in_keys: [:params], distribution_class: Distributions::Composite,
      #                          distribution_options: options)
      #
      # Wpis [:params, :move] zawiera parametry rozkładu akcji :move, a akcja trafia do [:action, :move].
      class Composite < Distribution
        # Rozkłady poszczególnych akcji i kształt wsadu.
        attr_reader :parts, :batch_size

        # options: { nazwa => dodatkowe argumenty rozkładu }.
        def initialize(params:, distributions:, options: {})
          super()
          @batch_size = params.batch_size
          @parts = distributions.to_h do |name, type|
            [name, type.new(**params.get(name).to_h, **options.fetch(name, {}))]
          end
        end

        # Rozkład jednej akcji.
        def [](name)
          parts.fetch(name)
        end

        def rsample? = parts.values.all?(&:rsample?)

        def sample(shape = []) = collect(shape) { |part| part.sample(shape) }
        def rsample(shape = []) = collect(shape) { |part| part.rsample(shape) }

        def rsample_and_log_prob(shape = [])
          pairs = parts.transform_values { |part| part.rsample_and_log_prob(shape) }
          [TensorDict.new(pairs.transform_values(&:first), shape + batch_size), pairs.values.map(&:last).inject(:+)]
        end

        # Suma logarytmów prawdopodobieństw wszystkich akcji.
        def log_prob(value)
          parts.map { |name, part| part.log_prob(value.get(name)) }.inject(:+)
        end

        def entropy
          values = parts.values.map(&:entropy)
          values.inject(:+) if values.all?
        end

        def entropy_estimate(samples = 1)
          parts.values.map { |part| part.entropy_estimate(samples) }.inject(:+)
        end

        def mode = collect(&:mode)
        def mean = collect(&:mean)
        def deterministic_sample = collect(&:deterministic_sample)

        def kl_to(other)
          values = parts.map { |name, part| part.kl_to(other[name]) if part.instance_of?(other[name].class) }
          values.inject(:+) if values.all?
        end

        private

        def collect(shape = [], &)
          TensorDict.new(parts.transform_values(&), shape + batch_size)
        end
      end
    end
  end
end
