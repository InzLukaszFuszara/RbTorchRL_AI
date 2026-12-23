# frozen_string_literal: true

module RbTorchRLAI
  module Data
    # Nazwany zbiór opisów odpowiadający TensorDict. shape to kształt wsadu wspólny dla wszystkich wpisów.
    #
    #   spec = Composite.new({ obs: Unbounded.new(shape: [3]), action: Categorical.new(2) })
    #   spec.rand[:obs].sizes # => [3]
    class Composite
      # Kształt wsadu wspólny dla wszystkich wpisów.
      attr_reader :shape

      def initialize(specs = {}, shape: [])
        @shape = Array(shape).freeze
        @specs = {}
        specs.each { |key, spec| self[key] = spec }
      end

      # Specyfikacja wpisu; zagnieżdżone klucze podaje się po przecinku.
      def [](*key)
        Keys.path(key).inject(self) do |node, part|
          (node.is_a?(Composite) && node.entry(part)) || raise(KeyError, "Spec #{Keys.unravel(key).inspect} not found")
        end
      end

      # Zapisuje specyfikację wpisu, tworząc brakujące poziomy.
      def []=(*key, spec)
        *parents, leaf = Keys.path(key)
        if parents.empty?
          store(leaf, spec)
        else
          node = @specs[parents.first] ||= Composite.new({}, shape: shape)
          node[*parents.drop(1), leaf] = spec
        end
      end

      # Czy jest wpis o podanym kluczu?
      def key?(key)
        self[*Array(key)] && true
      rescue KeyError
        false
      end

      # Klucze wpisów. nested: dodaje zagnieżdżone, leaves: pomija wpisy złożone.
      def keys(nested: false, leaves: false)
        @specs.flat_map do |key, spec|
          next [key] unless spec.is_a?(Composite)

          inner = nested ? spec.keys(nested: true, leaves: leaves).map { |sub| Keys.join(key, sub) } : []
          leaves ? inner : [key, *inner]
        end
      end

      # Odwiedza pary klucz i opis najniższego poziomu.
      def each_leaf
        return enum_for(:each_leaf) unless block_given?

        keys(nested: true, leaves: true).each { |key| yield key, self[*Array(key)] }
      end

      # Usuwa wpis.
      def delete(key)
        *parents, leaf = Keys.path(key)
        parents.empty? ? @specs.delete(leaf) : (self[*parents].delete(leaf) if key?(parents))
      end

      def empty?
        @specs.empty?
      end

      # Słownik losowych wartości. batch dodaje wymiary z lewej strony.
      def rand(batch = [])
        build(batch) { |spec| spec.rand(batch) }
      end
      alias sample rand

      # Słownik zer. batch dodaje wymiary z lewej strony.
      def zero(batch = [])
        build(batch) { |spec| spec.zero(batch) }
      end

      # Czy słownik zawiera wszystkie wpisy i należą one do dziedzin? Dodatkowe klucze są dozwolone.
      def include?(dict)
        each_leaf.all? { |key, spec| dict.key?(key) && spec.include?(dict.get(key)) }
      end

      # Kopia słownika z wpisami sprowadzonymi do dziedzin.
      def project(dict)
        each_leaf.with_object(dict.clone(recurse: false)) do |(key, spec), result|
          result.set(key, spec.project(dict.get(key)))
        end
      end

      # Ten sam zbiór z wymiarami wsadu dodanymi z lewej strony.
      def expand(batch)
        Composite.new(@specs.transform_values { |spec| spec.expand(batch) }, shape: Array(batch) + shape)
      end

      # Kopia struktury ze współdzielonymi opisami.
      # Specyfikacje dla tensorów na podanym urządzeniu.
      def to(target)
        Composite.new(@specs.transform_values { |spec| spec.to(target) }, shape: shape)
      end

      # Kopia struktury ze współdzielonymi opisami.
      def clone
        Composite.new(@specs.transform_values { |spec| spec.is_a?(Composite) ? spec.clone : spec }, shape: shape)
      end
      alias dup clone

      # Dopisuje wpisy innej specyfikacji albo Hash.
      def update(other)
        other.each_leaf { |key, spec| self[*Array(key)] = spec }
        self
      end

      # Porównuje kształt i wszystkie wpisy.
      def ==(other)
        other.is_a?(Composite) && shape == other.shape && to_h == other.to_h
      end

      # Wpisy pierwszego poziomu jako Hash.
      def to_h
        @specs.dup
      end

      def inspect
        "Composite({#{@specs.map { |key, spec| "#{key}: #{spec.inspect}" }.join(', ')}}, shape=#{shape.inspect})"
      end
      alias to_s inspect

      private

      def store(key, spec)
        spec = Composite.new(spec, shape: shape) if spec.is_a?(Hash)
        unless spec.shape.first(shape.size) == shape
          raise ArgumentError, "Spec #{key.inspect} has shape #{spec.shape.inspect}, incompatible with #{shape.inspect}"
        end

        @specs[key] = spec
      end

      def build(batch)
        @specs.each_with_object(TensorDict.new({}, Array(batch) + shape)) do |(key, spec), result|
          result.set(key, yield(spec))
        end
      end

      protected

      def entry(key)
        @specs[key]
      end
    end
  end
end
