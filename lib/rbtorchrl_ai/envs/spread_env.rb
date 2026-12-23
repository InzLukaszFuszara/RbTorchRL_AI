# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Gra zespołowa: agenci na płaszczyźnie mają zająć różne cele, nie zderzając się ze sobą.
    #
    # Zasady są takie jak w simple_spread z Multi-Agent Particle Environment. Wspólna nagroda [*wsad, 1] to minus suma
    # odległości każdego celu od najbliższego agenta, pomniejszona o 1 za każdą parę zderzonych agentów.
    #
    # Grupa :agents ma :observation [agenci, 4 * agenci + 2] (prędkość, położenie, wektory do celów i do innych
    # agentów) oraz :action: 0 bez ruchu, 1 w lewo, 2 w prawo, 3 w dół, 4 w górę. Wpis :state [6 * agenci] to położenia
    # i prędkości wszystkich agentów oraz położenia celów, np. dla QMixer. Gra nie ma końca, więc dodaj StepCounter.
    class SpreadEnv < EnvBase
      DIRECTIONS = [[0.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]].freeze
      TIME_STEP = 0.1
      DAMPING = 0.25
      ACCELERATION = 5.0
      private_constant :DIRECTIONS, :TIME_STEP, :DAMPING, :ACCELERATION

      # Liczba agentów oraz promień agenta i celu.
      attr_reader :n_agents, :radius

      # radius: promień agenta; zderzenie następuje przy odległości mniejszej niż dwa promienie.
      def initialize(n_agents: 3, radius: 0.15, batch_size: [], seed: nil)
        super(batch_size: batch_size, seed: seed)
        raise ArgumentError, "n_agents must be at least 2, got #{n_agents}" if n_agents < 2

        @n_agents = n_agents
        @radius = radius
        @directions = T.tensor(DIRECTIONS)
        @others = Array.new(n_agents) { |agent| (0...n_agents).to_a - [agent] }
        make_specs
      end

      def reset_env(_dict)
        agents, goals = Array.new(2) { (uniform_numbers(group_shape(2)) * 2) - 1 }
        observe(agents, T.zeros_like(agents), goals)
      end

      def step_env(dict)
        agents, speed, goals = dict.get(:state).reshape(batch_size + [3, n_agents, 2]).unbind(-3)
        force = Ops.index(Ops.move(@directions, device), dict.get(%i[agents action]).flatten).reshape(group_shape(2))
        speed = (speed * (1 - DAMPING)) + (force * ACCELERATION * TIME_STEP)
        agents += speed * TIME_STEP
        observe(agents, speed, goals).set(:reward, reward(agents, goals)).set(:terminated, flags)
      end

      private

      def make_specs
        shape = batch_size + [n_agents]
        self.observation_spec = Data::Composite.new(
          { agents: Data::Composite.new({ observation: Data::Unbounded.new(shape: group_shape((4 * n_agents) + 2)) },
                                        shape: shape),
            state: Data::Unbounded.new(shape: batch_size + [6 * n_agents]) }, shape: batch_size
        )
        action = Data::Categorical.new(DIRECTIONS.size, shape: shape)
        self.action_spec = Data::Composite.new({ agents: Data::Composite.new({ action: action }, shape: shape) },
                                               shape: batch_size)
      end

      def group_shape(size) = batch_size + [n_agents, size]

      def observe(agents, speed, goals)
        to_goals = differences(goals, agents).flatten(-2, -1)
        between = differences(agents, agents)
        to_others = @others.each_with_index.map do |others, agent|
          Ops.index(between.select(-3, agent).movedim(-2, 0), others).movedim(0, -2).flatten(-2, -1)
        end
        observation = T.cat([speed, agents, to_goals, T.stack(to_others, -2)], -1)
        group = TensorDict.new({ observation: observation }, batch_size + [n_agents])
        TensorDict.new({ agents: group, state: T.stack([agents, speed, goals], -3).flatten(-3, -1) }, batch_size)
      end

      # Wektory [*wsad, agenci, punkty, 2] od każdego agenta do każdego punktu.
      def differences(points, agents)
        points.unsqueeze(-3) - agents.unsqueeze(-2)
      end

      def reward(agents, goals)
        distances = differences(goals, agents).square.sum([-1]).sqrt
        between = differences(agents, agents).square.sum([-1]).sqrt
        # Każda para jest liczona dwa razy, a agent zawsze styka się sam ze sobą.
        collisions = (between.lt(2 * radius).to(:float32).sum([-2, -1]) - n_agents) / 2
        (-distances.amin([-2]).sum([-1]) - collisions).unsqueeze(-1)
      end
    end
  end
end
