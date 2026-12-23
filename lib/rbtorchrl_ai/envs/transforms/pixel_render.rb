# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Dodaje wpis z obrazem środowiska [wysokość, szerokość, 3] typu uint8, np. dla Record::VideoRecorder.
    #
    # Obraz rysuje metoda render środowiska: mają ją CartPoleEnv, PendulumEnv oraz GymnasiumEnv utworzone z opcją
    # render_mode: 'rgb_array'. Dla SerialEnv i ParallelEnv dodaj tę transformację do każdego środowiska osobno.
    class PixelRenderTransform < Transform
      def initialize(out_key: :pixels)
        super()
        @target = out_key
      end

      def call(dict) = dict
      def reset(_dict, fresh) = fresh.set(@target, parent.base_env.render(fresh))
      def step(_dict, following) = following.set(@target, parent.base_env.render(following))

      def transform_observation_spec(spec)
        spec[*Array(@target)] = Data::Bounded.new(low: 0, high: 255, dtype: :uint8,
                                                  shape: parent.batch_size + parent.base_env.render_shape)
        spec
      end
    end
  end
end
