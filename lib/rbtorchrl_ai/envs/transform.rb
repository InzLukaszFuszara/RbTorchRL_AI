# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Transformacja danych środowiska albo próbek z bufora powtórek.
    #
    # Prosta transformacja definiuje apply_transform(tensor) i, gdy zmienia dziedzinę, transform_spec(spec).
    # Transformacja ze stanem epizodu nadpisuje reset i step.
    class Transform
      attr_reader :in_keys, :out_keys
      # Środowisko TransformedEnv, do którego należy transformacja.
      attr_accessor :parent

      # Urządzenie środowiska, do którego należy transformacja.
      def device = parent&.device

      # in_keys: przekształcane wpisy. out_keys: wpisy wyniku, domyślnie te same.
      def initialize(in_keys: [], out_keys: nil)
        @in_keys = Keys.list(in_keys)
        @out_keys = out_keys ? Keys.list(out_keys) : @in_keys
        return if @in_keys.size == @out_keys.size

        raise ArgumentError, "in_keys and out_keys differ in size: #{@in_keys.inspect}, #{@out_keys.inspect}"
      end

      # Wpis z maską dozwolonych akcji, z którego korzysta EnvBase#rand_action.
      def action_mask_key = nil

      # Przekształca słownik (np. próbkę z bufora) i zwraca ten sam obiekt.
      def call(dict)
        transform_entries(dict)
      end

      # Przekształca wynik resetu środowiska.
      def reset(_dict, fresh)
        transform_entries(fresh)
      end

      # Przekształca wynik kroku. dict jest słownikiem wejściowym kroku.
      def step(_dict, following)
        transform_entries(following)
      end

      # Przekształca słownik przekazywany do środowiska, np. akcję.
      def inverse(dict)
        dict
      end

      # Stan potrzebny do wznowienia uczenia, np. statystyki normalizacji.
      def state_dict = TensorDict.new
      def load_state_dict(_state) = self

      def transform_observation_spec(spec)
        transform_specs(spec, in_keys.zip(out_keys))
      end

      def transform_reward_spec(spec)
        replaced = in_keys.zip(out_keys).select { |from, to| from == to }
        return transform_specs(spec.clone, replaced) if spec.is_a?(Data::Composite)

        replaced.include?(%i[reward reward]) ? transform_spec(spec) : spec
      end

      def transform_action_spec(spec)
        spec
      end

      private

      def transform_specs(spec, pairs)
        pairs.each { |from, to| spec[*Array(to)] = transform_spec(spec[*Array(from)]) if spec.key?(from) }
        spec
      end

      def transform_entries(dict)
        each_pair { |from, to| dict.set(to, apply_transform(dict.get(from))) if dict.key?(from) }
        dict
      end

      def each_pair(&)
        in_keys.zip(out_keys).each(&)
      end

      # Nowa wartość wpisu. Definiuje podklasa.
      def apply_transform(tensor) = tensor

      # Opis wyniku apply_transform.
      def transform_spec(spec) = spec

      def unbounded_like(spec, shape: spec.shape, dtype: spec.dtype)
        Data::Unbounded.new(shape: shape, dtype: dtype)
      end
    end

    # Ciąg transformacji wykonywanych po kolei (odwrotnych: od końca).
    class Compose < Transform
      # Połączone transformacje w kolejności działania.
      attr_reader :transforms

      def initialize(*transforms)
        super()
        @transforms = transforms.flatten
      end

      def parent=(env)
        super
        transforms.each { |transform| transform.parent = env }
      end

      # Dodaje transformację na końcu.
      def append(transform)
        transform.parent = parent
        transforms << transform
        self
      end

      def action_mask_key = transforms.filter_map(&:action_mask_key).last

      def call(dict) = transforms.inject(dict) { |result, transform| transform.call(result) }
      def reset(dict, fresh) = transforms.inject(fresh) { |result, transform| transform.reset(dict, result) }
      def step(dict, following) = transforms.inject(following) { |result, transform| transform.step(dict, result) }
      def inverse(dict) = transforms.reverse.inject(dict) { |result, transform| transform.inverse(result) }

      def state_dict
        TensorDict.new(transforms.each_with_index.to_h do |transform, index|
          [:"transform#{index}", transform.state_dict]
        end)
      end

      # Transformacje bez stanu nie mają wpisu, bo zapis na dysk pomija puste słowniki.
      def load_state_dict(state)
        transforms.each_with_index do |transform, index|
          part = state.get(:"transform#{index}", nil)
          transform.load_state_dict(part) if part && !part.leaf_keys.empty?
        end
        self
      end

      %i[transform_observation_spec transform_reward_spec transform_action_spec].each do |name|
        define_method(name) do |spec|
          transforms.inject(spec) do |result, transform|
            transform.public_send(name, result)
          end
        end
      end
    end
  end
end
