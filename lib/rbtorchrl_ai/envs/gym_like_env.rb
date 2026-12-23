# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Adapter dowolnego obiektu Ruby z metodami w stylu Gymnasium:
    # * reset(seed: nil) zwraca [obserwacja, info] albo samą obserwację,
    # * step(akcja) zwraca [obserwacja, nagroda, terminated, truncated, info].
    #
    # Obserwacja jest tablicą, tensorem albo Hash. Akcja jest liczbą lub tablicą Ruby.
    class GymLikeEnv < EnvBase
      # Obiekt o metodach reset i step z interfejsem Gymnasium.
      attr_reader :source

      # observation_spec: opis wpisu :observation albo Composite z kluczami obserwacji typu Hash.
      def initialize(source, observation_spec:, action_spec:, seed: nil)
        super(seed: seed)
        @source = source
        @pending_seed = seed
        unless observation_spec.is_a?(Data::Composite)
          observation_spec = Data::Composite.new({ observation: observation_spec })
        end
        self.observation_spec = observation_spec
        self.action_spec = action_spec
      end

      def seed=(value)
        super
        @pending_seed = value
      end

      def reset_env(_dict)
        result = @pending_seed ? source.reset(seed: @pending_seed) : source.reset
        @pending_seed = nil
        result = result.first if result.is_a?(Array) && result.size == 2 && result.last.is_a?(Hash)
        read_observation(result)
      end

      def step_env(dict)
        observation, reward, terminated, truncated, = source.step(ruby_action(dict.get(:action)))
        read_observation(observation).update(reward: [Float(reward)], terminated: [terminated ? true : false],
                                             truncated: [truncated ? true : false])
      end

      # Stan gry jest w obiekcie source, więc po wczytaniu zaczyna się nowy epizod z nowym ziarnem.
      def resumable? = false

      def load_state_dict(state)
        super
        @pending_seed = T.randint(2**31, [1], generator: generator).item
        self
      end

      def close
        source.close if source.respond_to?(:close)
      end

      private

      def ruby_action(action)
        action = action_spec.to_categorical(action) if action_spec.is_a?(Data::OneHot)
        Ops.to_a(action)
      end

      def read_observation(value)
        value = { observation: value } unless value.is_a?(Hash)
        observation_spec.each_leaf.with_object(TensorDict.new) do |(key, spec), result|
          raw = value.is_a?(Hash) && Array(key).inject(value) { |node, part| node.fetch(part) }
          result.set(key, Ops.as_tensor(raw, dtype: spec.dtype, device: device).reshape(spec.shape))
        end
      end
    end
  end
end
