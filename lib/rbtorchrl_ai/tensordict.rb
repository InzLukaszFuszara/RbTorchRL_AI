# frozen_string_literal: true

require 'set'

require_relative 'tensordict/keys'
require_relative 'tensordict/shape_ops'
require_relative 'tensordict/indexing'
require_relative 'tensordict/combining'
require_relative 'tensordict/persistence'
require_relative 'tensordict/selection'
require_relative 'tensordict/mapping'

module RbTorchRLAI
  # Słownik tensorów o wspólnych pierwszych wymiarach (batch_size), odpowiednik tensordict.TensorDict.
  #
  #   td = RbTorchRLAI::TensorDict.new({ obs: RbTorchAI.zeros([4, 3]), next: { reward: RbTorchAI.ones([4, 1]) } }, [4])
  #   td[:next, :reward].sizes # => [4, 1]
  #   td[0].batch_size         # => []
  class TensorDict
    include ShapeOps
    include Indexing
    include Persistence
    include Selection
    include Mapping
    extend Combining

    # Kształt wsadu: pierwsze wymiary wspólne dla wszystkich tensorów.
    attr_reader :batch_size

    # Wartościami mogą być tensory, liczby, tablice, TensorDict i Hash (wpis zagnieżdżony).
    def initialize(source = {}, batch_size = [])
      @batch_size = Array(batch_size).map { |size| Integer(size) }.freeze
      @entries = {}
      source.each { |key, value| set(key, value) }
    end

    # Zapisuje wartość. Brakujące wpisy zagnieżdżone powstają automatycznie.
    def set(key, value)
      *parents, leaf = Keys.path(key)
      return child(parents.first).set([*parents.drop(1), leaf], value) && self if parents.any?

      @entries[leaf] = convert(leaf, value)
      self
    end

    # Pobiera wpis albo wartość domyślną; bez niej brak klucza zgłasza KeyError.
    def get(key, *default)
      value = lookup(key)
      return value unless value.nil?
      return default.first unless default.empty?
      return yield if block_given?

      raise KeyError, "Key #{Keys.unravel(key).inspect} not found, available keys: #{keys(nested: true).inspect}"
    end

    # Zmienia istniejące dane w miejscu, a brakujący wpis dodaje.
    def set_(key, value)
      current = lookup(key)
      return set(key, value) if current.nil?

      current.is_a?(TensorDict) ? current.update_(value) : current.copy_(Ops.as_tensor(value))
      self
    end

    # Czy jest wpis o podanym kluczu?
    def key?(key)
      !lookup(key).nil?
    end
    alias include? key?

    # Klucze. nested: dodaje klucze zagnieżdżone, leaves: pomija wpisy będące TensorDict.
    def keys(nested: false, leaves: false)
      @entries.flat_map do |key, value|
        next [key] unless value.is_a?(TensorDict)

        inner = nested ? value.keys(nested: true, leaves: leaves).map { |sub| Keys.join(key, sub) } : []
        leaves ? inner : [key, *inner]
      end
    end

    # Wszystkie klucze tensorów, także zagnieżdżone.
    def leaf_keys
      keys(nested: true, leaves: true)
    end

    # Wartości pierwszego poziomu.
    def values
      @entries.values
    end

    # Odwiedza pary klucz i wartość pierwszego poziomu.
    def each(&block)
      return enum_for(:each) unless block

      @entries.each(&block)
      self
    end

    # Odwiedza pary klucz i tensor na wszystkich poziomach.
    def each_leaf
      return enum_for(:each_leaf) unless block_given?

      leaf_keys.each { |key| yield key, get(key) }
      self
    end

    # Te same tensory w słowniku o innym wsadzie, także na zagnieżdżonych poziomach.
    def rebatch(size)
      each_leaf.with_object(TensorDict.new({}, size)) { |(key, tensor), result| result.set(key, tensor) }
    end

    def empty?
      @entries.empty?
    end

    # Usuwa wpis i zwraca jego wartość albo nil.
    def delete(key)
      *parents, leaf = Keys.path(key)
      return @entries.delete(leaf) if parents.empty?

      parent = lookup(parents)
      parent.delete(leaf) if parent.is_a?(TensorDict)
    end

    # Dopisuje wpisy z innego słownika. Wpisy zagnieżdżone są łączone.
    def update(other)
      other.each do |key, value|
        current = @entries[key.to_sym]
        nested = current.is_a?(TensorDict) && (value.is_a?(TensorDict) || value.is_a?(Hash))
        nested ? current.update(value) : set(key, value)
      end
      self
    end

    # Kopiuje dane innego słownika do istniejących tensorów.
    def update_(other)
      other.each { |key, value| set_(key, value) }
      self
    end

    # Kopia. recurse: false kopiuje strukturę i współdzieli tensory.
    def clone(recurse: true)
      apply { |tensor| recurse ? tensor.clone : tensor }
    end
    alias dup clone

    # Hash z wpisami zagnieżdżonymi jako Hash.
    def to_h
      @entries.transform_values { |value| value.is_a?(TensorDict) ? value.to_h : value }
    end

    # Porównuje klucze, kształty i wartości.
    def ==(other)
      other.is_a?(TensorDict) && batch_size == other.batch_size && leaf_keys.sort_by(&:to_s) ==
        other.leaf_keys.sort_by(&:to_s) && each_leaf.all? { |key, tensor| T.equal(tensor, other.get(key)) }
    end

    def inspect
      fields = @entries.map do |key, value|
        "#{key}: #{value.is_a?(TensorDict) ? value.inspect : "Tensor(#{value.sizes.inspect}, #{value.dtype})"}"
      end
      "TensorDict({#{fields.join(', ')}}, batch_size=#{batch_size.inspect})"
    end
    alias to_s inspect

    private

    def lookup(key)
      Keys.path(key).inject(self) do |node, part|
        return nil unless node.is_a?(TensorDict)

        node.entry(part)
      end
    end

    def child(key)
      node = @entries[key] ||= TensorDict.new({}, batch_size)
      return node if node.is_a?(TensorDict)

      raise KeyError, "Entry #{key.inspect} is a tensor and cannot hold nested keys"
    end

    def convert(key, value)
      value = case value
              when TensorDict, T::Tensor then value
              when Hash then TensorDict.new(value, batch_size)
              when Numeric, true, false then T.full(batch_size, value, dtype: Ops.infer_dtype(value), device: device)
              else Ops.as_tensor(value, device: device)
              end
      check_batch(key, value)
      value
    end

    def check_batch(key, value)
      shape = value.is_a?(TensorDict) ? value.batch_size : value.sizes
      return if shape.first(batch_size.size) == batch_size

      raise ArgumentError, "Entry #{key.inspect} has shape #{shape.inspect}, incompatible with batch_size " \
                           "#{batch_size.inspect}"
    end

    # Wpis zagnieżdżony może mieć więcej wymiarów wsadu niż rodzic.
    def nested_batch(value, new_batch)
      new_batch && (new_batch + value.batch_size.drop(batch_size.size))
    end

    protected

    def entry(key)
      @entries[key]
    end
  end
end
