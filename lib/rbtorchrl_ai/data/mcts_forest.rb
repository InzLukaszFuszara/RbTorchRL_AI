# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Graf odwiedzonych stanów zbudowany z trajektorii. Jednakowe stany z różnych trajektorii są jednym węzłem.
    #
    #   forest = MCTSForest.new(observation_keys: %i[board turn])
    #   forest.extend(env.rollout(9))
    #   puts forest.to_string(env.reset)
    class MCTSForest
      # Stan: wpisy obserwacji, liczba odwiedzin i gałęzie według akcji.
      Node = Struct.new(:data, :visits, :edges)
      # Gałąź: krok ze słownikiem :next, liczba przejść (visits) i następny węzeł.
      Edge = Struct.new(:step, :visits, :child)

      # Wpisy, które odróżniają stany i akcje.
      attr_reader :observation_keys, :action_keys

      # observation_keys i action_keys: wpisy, które odróżniają stany i akcje.
      def initialize(observation_keys: [:observation], action_keys: [:action])
        @observation_keys = Keys.list(observation_keys)
        @action_keys = Keys.list(action_keys)
        @nodes = {}
      end

      # Dodaje kroki słownika o dowolnym wsadzie, np. wynik rollout.
      def extend(rollout)
        rollout.flatten.unbind.each { |step| add(step) }
        self
      end

      # Dodaje jeden krok, czyli słownik bez wymiarów wsadu, i zwraca jego gałąź.
      def add(step)
        source = fetch(step)
        source.visits += 1
        edge = source.edges[identity(step, action_keys)] ||= Edge.new(step, 0, fetch(step.get(:next)))
        edge.visits += 1
        edge
      end

      # Węzeł stanu ze słownika albo nil.
      def [](dict) = @nodes[identity(dict, observation_keys)]

      # Czy stan ze słownika jest w grafie?
      def key?(dict) = @nodes.key?(identity(dict, observation_keys))

      # Liczba różnych przejść.
      def size = @nodes.each_value.sum { |node| node.edges.size }

      # Kolejne ścieżki od stanu root do stanów bez dalszych kroków, jako słowniki z wymiarem czasu.
      # Ścieżka kończy się też przed stanem, który już zawiera.
      def valid_paths(root, max_depth: nil)
        return enum_for(:valid_paths, root, max_depth: max_depth) unless block_given?

        walk(node!(root)) do |edges, last|
          yield TensorDict.stack(edges.map(&:step), 0) if last || edges.size == max_depth
          edges.size != max_depth
        end
      end

      # Tekst drzewa: wiersz dla każdej gałęzi. Blok opisuje gałąź.
      def to_string(root, max_depth: nil)
        lines = []
        walk(node!(root)) do |edges, _|
          text = block_given? ? yield(edges.last) : describe(edges.last)
          lines << "#{'  ' * (edges.size - 1)}#{text}"
          edges.size != max_depth
        end
        lines.join("\n")
      end

      private

      def fetch(dict)
        @nodes[identity(dict, observation_keys)] ||= Node.new(dict.select(*observation_keys), 0, {})
      end

      def node!(dict)
        self[dict] || raise(KeyError, 'The root state is not in the forest')
      end

      def identity(dict, keys) = keys.map { |key| Ops.flat_values(dict.get(key)) }

      # Podaje blokowi ścieżkę gałęzi i czy jest ostatnia; wartość bloku decyduje o przejściu dalej.
      def walk(node, edges = [], seen = [node], &block)
        node.edges.each_value do |edge|
          path = [*edges, edge]
          last = edge.child.edges.empty? || seen.any? { |other| other.equal?(edge.child) }
          deeper = block.call(path, last)
          walk(edge.child, path, [*seen, edge.child], &block) if deeper && !last
        end
      end

      def describe(edge)
        actions = action_keys.map { |key| Ops.to_a(edge.step.get(key)).inspect }.join(', ')
        "#{actions} (#{edge.visits})"
      end
    end
  end
end
