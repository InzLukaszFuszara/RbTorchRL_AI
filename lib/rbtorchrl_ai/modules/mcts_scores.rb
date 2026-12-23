# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Oceny gałęzi w przeszukiwaniu drzewa. Większa ocena oznacza gałąź do sprawdzenia.
    #
    # Wejściem jest słownik z wpisami o ostatnim wymiarze akcji: :win_count (suma wyników), :visits oraz :total_visits
    # (liczba odwiedzin węzła). call dodaje wpis :score.
    class MCTSScore
      def call(dict)
        total = dict.get(:total_visits)
        visits = dict.get(:visits)
        total = total.unsqueeze(-1) if total.dim.positive? && total.dim < visits.dim
        dict.set(:score, score(dict, dict.get(:win_count), visits, total))
      end
      alias forward call
    end

    # Ocena z AlphaZero. Wpis :prior_prob to prawdopodobieństwa akcji przed przeszukiwaniem.
    class PUCTScore < MCTSScore
      # coefficient: waga premii za rzadkie odwiedziny.
      def initialize(coefficient: 5.0)
        super()
        @coefficient = coefficient
      end

      private

      def score(dict, wins, visits, total)
        (wins / visits) + (dict.get(:prior_prob) * total.sqrt * @coefficient / (visits + 1))
      end
    end

    # Średni wynik powiększony o premię za rzadkie odwiedziny.
    class UCBScore < MCTSScore
      # coefficient: waga premii za rzadkie odwiedziny.
      def initialize(coefficient: Math.sqrt(2))
        super()
        @coefficient = coefficient
      end

      private

      def score(_dict, wins, visits, total)
        (wins / visits) + (total.sqrt * @coefficient / (visits + 1))
      end
    end

    # UCB1-Tuned: premia zależy od zmienności wyników, więc potrzebny jest wpis :sum_squared_rewards.
    class UCB1TunedScore < MCTSScore
      # Ocena nieodwiedzonych gałęzi.
      UNVISITED = 3.4028234663852886e37
      private_constant :UNVISITED

      # exploration_constant: waga premii za rzadkie odwiedziny.
      def initialize(exploration_constant: 2.0)
        super()
        @exploration = exploration_constant
      end

      private

      def score(dict, wins, visits, total)
        count = visits.clamp_min(1)
        ratio = total.clamp_min(1).log / count
        mean = wins / count
        variance = (dict.get(:sum_squared_rewards) / count) - mean.square + (ratio * @exploration).sqrt
        result = mean + (ratio * variance.clamp(0, 0.25)).sqrt
        T.where(visits.gt(0), result, T.full_like(result, UNVISITED))
      end
    end
  end
end
