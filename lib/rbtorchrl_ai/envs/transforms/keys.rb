# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Zmienia nazwy wpisów obserwacji. create_copy: zachowuje też stare nazwy.
    class RenameTransform < Transform
      def initialize(in_keys:, out_keys:, create_copy: false)
        super(in_keys: in_keys, out_keys: out_keys)
        @create_copy = create_copy
      end

      # Środowisko otrzymuje wpisy pod pierwotnymi nazwami.
      def inverse(dict)
        each_pair { |from, to| dict.set(from, dict.get(to)) if dict.key?(to) && !dict.key?(from) }
        dict
      end

      def transform_observation_spec(spec)
        super
        in_keys.each { |key| spec.delete(key) } unless @create_copy
        spec
      end

      private

      def transform_entries(dict)
        super
        in_keys.each { |key| dict.delete(key) } unless @create_copy
        dict
      end
    end

    # Usuwa wpisy obserwacji. Nie usuwaj wpisów, z których korzysta samo środowisko.
    class ExcludeTransform < Transform
      def initialize(*excluded)
        super()
        @excluded = Keys.list(excluded)
      end

      def transform_observation_spec(spec)
        @excluded.each { |key| spec.delete(key) }
        spec
      end

      private

      def transform_entries(dict)
        @excluded.each { |key| dict.delete(key) }
        dict
      end
    end
  end
end
