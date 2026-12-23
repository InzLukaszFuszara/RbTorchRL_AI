# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Przeszukiwanie drzewa Monte Carlo dla gier jednego lub dwóch graczy o skończonej liczbie akcji.
    #
    # env musi odczytywać pełny stan ze słownika i działać bez losowości, np. TicTacToeEnv. Każda symulacja schodzi po
    # gałęziach o najlepszej ocenie, dodaje jeden stan i ocenia go losową grą do końca albo funkcją evaluator.
    #
    #   env = TicTacToeEnv.new
    #   policy = MCTSPlanner.new(env, simulations: 200, observation_keys: %i[board turn], player_key: :turn)
    #   env.rollout(9, policy: policy)
    class MCTSPlanner
      include ModuleState

      # Stan w drzewie. actions: dozwolone akcje, wins i squares: sumy wyników i ich kwadratów z punktu widzenia gracza,
      # który ma ruch.
      Node = Struct.new(:dict, :sign, :actions, :prior, :visits, :wins, :squares, :children)
      private_constant :Node

      # Środowisko i graf odwiedzonych przejść (MCTSForest).
      attr_reader :env, :forest

      # player_key: wpis z numerem gracza 0 albo 1; nagroda środowiska należy do gracza 0. Bez niego gra jedna osoba.
      # evaluator: dla słownika stanu zwraca [wartość dla gracza, który ma ruch, prawdopodobieństwa wszystkich akcji].
      # observation_keys: wpisy odróżniające stany w forest, czyli grafie odwiedzonych przejść.
      def initialize(env, simulations: 100, score: UCBScore.new, player_key: nil, evaluator: nil,
                     observation_keys: [:observation])
        raise ArgumentError, 'MCTSPlanner needs an environment with an empty batch size' unless env.batch_size.empty?
        unless env.action_spec.is_a?(Data::Categorical)
          raise ArgumentError, 'MCTSPlanner needs a Categorical action spec'
        end

        @env = env
        @simulations = simulations
        @score = score
        @player_key = player_key
        @evaluator = evaluator
        @observation_keys = observation_keys
        clear
      end

      def in_keys = env.observation_spec.keys(nested: true, leaves: true)
      def out_keys = %i[action action_visits]

      # Usuwa zapisany graf przejść.
      def clear
        @forest = Data::MCTSForest.new(observation_keys: @observation_keys)
        self
      end

      # Zapisuje najczęściej sprawdzaną akcję i liczbę sprawdzeń każdej akcji.
      def call(dict)
        T::NoGradGuard.new do
          root = expand(dict.select(*in_keys)).first
          @simulations.times { simulate(root) }
          counts = Array.new(env.action_spec.n, 0)
          root.actions.zip(root.visits) { |action, count| counts[action] = count }
          dict.set(:action, T.tensor(counts.index(counts.max), device: dict.device))
              .set(:action_visits, T.tensor(counts, device: dict.device))
        end
      end
      alias forward call

      private

      # Wynik symulacji z punktu widzenia gracza 0.
      def simulate(node)
        index = select(node)
        child, reward, value = node.children[index] || explore(node, index)
        # Nowy stan ma już ocenę, a w znanym trzeba zejść głębiej.
        value = child ? simulate(child) : 0.0 if node.visits[index].positive?
        result = reward + value
        node.visits[index] += 1
        node.wins[index] += result * node.sign
        node.squares[index] += result**2
        result
      end

      def select(node)
        fresh = node.prior ? nil : node.visits.index(0)
        return fresh if fresh

        # Bez oceny polityki każda gałąź jest najpierw sprawdzona raz.
        entries = { win_count: node.wins, visits: node.visits.map { |count| count.zero? ? 1e-8 : count.to_f },
                    sum_squared_rewards: node.squares, total_visits: [1, node.visits.sum].max.to_f }
        entries[:prior_prob] = node.prior || Array.new(node.actions.size, 1.0 / node.actions.size)
        @score.call(TensorDict.new(entries)).get(:score).argmax.item
      end

      # Wykonuje akcję. Zapamiętuje następny węzeł, nagrodę i jego pierwszą ocenę.
      def explore(node, index)
        step = env.step(node.dict.clone(recurse: false).set(:action, T.tensor(node.actions[index], device: env.device)))
        forest.add(step)
        reward = step.get(%i[next reward]).item
        child, value = expand(Envs.step_mdp(step)) unless step.get(%i[next done]).item
        node.children[index] = [child, reward, value || 0.0]
      end

      # Nowy węzeł i jego ocena z punktu widzenia gracza 0.
      def expand(dict)
        actions = allowed_actions(dict)
        sign = @player_key && dict.get(@player_key).item == 1 ? -1 : 1
        value, prior = @evaluator ? @evaluator.call(dict) : [playout(dict) * sign, nil]
        prior &&= allowed_prior(prior, actions)
        [Node.new(dict, sign, actions, prior, [0] * actions.size,
                  *Array.new(2) { [0.0] * actions.size }, []), value.to_f * sign]
      end

      def allowed_actions(dict)
        actions = (0...env.action_spec.n).to_a
        mask = dict.get(env.action_mask_key, nil) if env.action_mask_key
        mask ? actions.zip(Ops.to_a(mask)).filter_map { |action, allowed| action if allowed } : actions
      end

      def allowed_prior(prior, actions)
        chosen = Ops.to_a(Ops.as_tensor(prior)).values_at(*actions)
        total = chosen.sum
        total.positive? ? chosen.map { |value| value / total } : Array.new(actions.size, 1.0 / actions.size)
      end

      # Suma nagród losowej gry od podanego stanu.
      def playout(dict)
        total = 0.0
        loop do
          step = env.rand_step(dict.clone(recurse: false))
          total += step.get(%i[next reward]).item
          return total if step.get(%i[next done]).item

          dict = Envs.step_mdp(step)
        end
      end
    end
  end
end
