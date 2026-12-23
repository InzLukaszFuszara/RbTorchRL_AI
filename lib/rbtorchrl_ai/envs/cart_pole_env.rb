# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Odwrócone wahadło na wózku z równaniami i progami CartPole z Gymnasium.
    #
    # Obserwacja to [położenie, prędkość, kąt, prędkość kątowa]. Wpis :state ma te same wartości i służy
    # do liczenia kroku, więc transformacje mogą dowolnie zmieniać :observation.
    # Limit kroków dodaje transformacja StepCounter.
    class CartPoleEnv < EnvBase
      GRAVITY = 9.8
      CART_MASS = 1.0
      POLE_MASS = 0.1
      TOTAL_MASS = CART_MASS + POLE_MASS
      HALF_LENGTH = 0.5
      FORCE = 10.0
      TIME_STEP = 0.02
      MAX_POSITION = 2.4
      MAX_ANGLE = 12 * Math::PI / 180
      private_constant :GRAVITY, :CART_MASS, :POLE_MASS, :TOTAL_MASS, :HALF_LENGTH, :FORCE, :TIME_STEP

      # one_hot: true zmienia akcje na wektory one-hot.
      def initialize(batch_size: [], seed: nil, one_hot: false)
        super(batch_size: batch_size, seed: seed)
        @one_hot = one_hot
        make_specs
      end

      def reset_env(_dict)
        with_observation((uniform_numbers(batch_size + [4]) * 0.1) - 0.05)
      end

      def step_env(dict)
        state = dict.get(:state).unbind(-1)
        following = integrate(state, *accelerations(state, force(dict.get(:action))))
        position, _, angle, = following
        failed = (position.abs > MAX_POSITION) | (angle.abs > MAX_ANGLE)
        with_observation(T.stack(following, -1)).set(:reward, T.ones(batch_size + [1], device: device))
                                                .set(:terminated, failed.unsqueeze(-1))
      end

      def render_shape = [96, 144, 3]

      # Szerokość obrazu odpowiada dozwolonym położeniom wózka.
      def render(dict)
        position, _, angle, = dict.get(:state).unbind(-1)
        middle = (position * (72 / MAX_POSITION)) + 72
        level = T.full_like(middle, 76)
        joint = T.stack([middle, level], -1)
        tip = T.stack([middle + (angle.sin * 56), level - (angle.cos * 56)], -1)
        body = [-9, 9].map { |shift| T.stack([middle + shift, level], -1) }
        Drawing.render(render_shape, batch_size,
                       [Drawing::Segment.new(from: [0, 82], to: [144, 82], width: 1.5, color: [120, 120, 120]),
                        Drawing::Segment.new(from: body.first, to: body.last, width: 11, color: [40, 40, 40]),
                        Drawing::Segment.new(from: joint, to: tip, width: 5, color: [202, 152, 101])])
      end

      private

      def make_specs
        entry = Data::Unbounded.new(shape: batch_size + [4])
        self.observation_spec = Data::Composite.new({ state: entry, observation: entry }, shape: batch_size)
        spec = Data::Categorical.new(2, shape: batch_size)
        self.action_spec = @one_hot ? spec.to_one_hot_spec : spec
      end

      def with_observation(state)
        TensorDict.new({ state: state, observation: state }, batch_size)
      end

      def force(action)
        action = action_spec.to_categorical(action) if action_spec.is_a?(Data::OneHot)
        (action.to(:float32) * (2 * FORCE)) - FORCE
      end

      def accelerations(state, force)
        _, _, angle, spin = state
        momentum = POLE_MASS * HALF_LENGTH
        push = (force + (spin.square * angle.sin * momentum)) / TOTAL_MASS
        inertia = ((angle.cos.square * (-POLE_MASS / TOTAL_MASS)) + (4.0 / 3.0)) * HALF_LENGTH
        angular = ((angle.sin * GRAVITY) - (angle.cos * push)) / inertia
        [push - (angular * angle.cos * (momentum / TOTAL_MASS)), angular]
      end

      def integrate(state, linear, angular)
        position, speed, angle, spin = state
        [position + (speed * TIME_STEP), speed + (linear * TIME_STEP),
         angle + (spin * TIME_STEP), spin + (angular * TIME_STEP)]
      end
    end
  end
end
