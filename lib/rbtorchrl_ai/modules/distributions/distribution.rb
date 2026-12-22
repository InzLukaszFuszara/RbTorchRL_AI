# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Rozkłady prawdopodobieństwa akcji. Ostatni wymiar parametrów opisuje jedną akcję.
    module Distributions
      # Klasa bazowa rozkładów.
      class Distribution
        # Próbka bez gradientu. shape dodaje wymiary z lewej strony.
        def sample(shape = [])
          T::NoGradGuard.new { rsample(shape) }
        end

        # Próbka różniczkowalna względem parametrów, o ile rozkład ją ma.
        def rsample(_shape = [])
          raise NotImplementedError, "#{self.class} has no reparameterized sample"
        end

        def rsample? = true

        # Para: próbka różniczkowalna i logarytm jej gęstości.
        def rsample_and_log_prob(shape = [])
          value = rsample(shape)
          [value, log_prob(value)]
        end

        def log_prob(_value)
          raise NotImplementedError, "#{self.class} must define log_prob"
        end

        # Entropia ze wzoru albo nil, gdy rozkład go nie ma.
        def entropy = nil

        # Entropia ze wzoru, a gdy go brak – oszacowana z próbek.
        def entropy_estimate(samples = 1)
          entropy || -(rsample? ? rsample_and_log_prob([samples]).last : log_prob(sample([samples]))).mean([0])
        end

        # Wartość wybrana zgodnie ze sposobem eksploracji.
        def sample_as(type)
          case type
          when :random then sample
          when :mode then mode
          when :mean then mean
          when :deterministic then deterministic_sample
          else raise ArgumentError, "Unknown exploration type #{type.inspect}"
          end
        end

        def mode
          raise NotImplementedError, "#{self.class} has no closed-form mode"
        end

        def mean
          raise NotImplementedError, "#{self.class} has no closed-form mean"
        end

        def deterministic_sample = mode

        # Rozbieżność KL do rozkładu tej samej klasy albo nil, gdy brak wzoru.
        def kl_to(_other) = nil
      end

      module_function

      # Rozbieżność KL(first || second); bez wzoru szacowana z samples próbek.
      def kl_divergence(first, second, samples: 1)
        exact = first.kl_to(second) if first.instance_of?(second.class)
        return exact if exact

        value = first.sample([samples])
        (first.log_prob(value) - second.log_prob(value)).mean([0])
      end
    end
  end
end
