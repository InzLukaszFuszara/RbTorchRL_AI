# frozen_string_literal: true

module RbTorchRLAI
  class TensorDict
    # Wybór, pomijanie i zmiana nazw wpisów.
    module Selection
      # Zmienia nazwę wpisu.
      def rename_key(old, new)
        value = get(old)
        delete(old)
        set(new, value)
      end

      # Nowy słownik z wybranymi kluczami. strict: true zgłasza brakujące klucze.
      def select(*selected, strict: true)
        selected.each_with_object(TensorDict.new({}, batch_size)) do |key, result|
          value = strict ? get(key) : get(key, nil)
          result.set(key, value.is_a?(TensorDict) ? value.clone(recurse: false) : value) unless value.nil?
        end
      end

      # Nowy słownik bez wskazanych kluczy.
      def exclude(*excluded)
        excluded.each_with_object(clone(recurse: false)) { |key, result| result.delete(key) }
      end
    end
  end
end
