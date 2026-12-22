# frozen_string_literal: true

module RbTorchRLAI
  # Klucze TensorDict: symbol albo tablica symboli dla wpisu zagnieżdżonego.
  module Keys
    module_function

    # Postać kanoniczna klucza: tablica symboli.
    def path(key)
      parts = Array(key).flatten.map { |part| part.is_a?(String) ? part.to_sym : part }
      unless parts.any? && parts.all?(Symbol)
        raise TypeError, "Expected a Symbol, a String or an Array of them, got #{key.inspect}"
      end

      parts
    end

    # Symbol dla klucza prostego, tablica symboli dla zagnieżdżonego.
    def unravel(key)
      parts = path(key)
      parts.size == 1 ? parts.first : parts
    end

    # Klucz key we wpisie prefix.
    def join(prefix, key)
      unravel([*Array(prefix), *Array(key)])
    end

    # Klucz wpisu następnego kroku.
    def next_key(key)
      join(:next, key)
    end

    # Lista kluczy. Tablica symboli oznacza kilka kluczy, a nie jeden zagnieżdżony.
    def list(keys)
      (keys.is_a?(Array) ? keys : [keys]).map { |key| unravel(key) }
    end
  end
end
