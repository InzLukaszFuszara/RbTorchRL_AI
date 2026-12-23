# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    module Distributions
      # Logity rozkładu na uporządkowanych możliwościach (Tang i Agrawal, 2020, wzór 4).
      module OrdinalLogits
        module_function

        def from_scores(scores)
          below = T::Nn::Functional.logsigmoid(-scores)
          smaller = below.flip([-1]).cumsum(-1).flip([-1]) - below
          T::Nn::Functional.logsigmoid(scores).cumsum(-1) + smaller
        end
      end
      private_constant :OrdinalLogits

      # Rozkład na uporządkowanych możliwościach, np. poziomach dyskretyzowanej akcji ciągłej.
      class Ordinal < Categorical
        def initialize(scores:)
          super(logits: OrdinalLogits.from_scores(scores))
        end
      end

      # Ordinal z wynikiem w postaci wektora one-hot.
      class OneHotOrdinal < OneHotCategorical
        def initialize(scores:)
          super(logits: OrdinalLogits.from_scores(scores))
        end
      end
    end
  end
end
