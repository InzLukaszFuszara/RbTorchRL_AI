# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Wahadło sterowane momentem siły, odpowiednik torchrl.envs.PendulumEnv.
    #
    # Stan (:th, :thdot) jest częścią słownika, więc jeden obiekt obsługuje dowolny batch_size.
    # Wpis :observation zawiera [cos(th), sin(th), thdot].
    class PendulumEnv < EnvBase
      PARAMS = { g: 10.0, m: 1.0, l: 1.0, dt: 0.05, max_speed: 8.0, max_torque: 2.0 }.freeze

      # Stałe fizyczne wahadła.
      attr_reader :params

      # params zmienia stałe fizyczne z PARAMS.
      def initialize(batch_size: [], seed: nil, params: {})
        super(batch_size: batch_size, seed: seed)
        unknown = params.keys - PARAMS.keys
        raise ArgumentError, "Unknown pendulum parameters: #{unknown.inspect}" if unknown.any?

        @params = PARAMS.merge(params).freeze
        make_specs
      end

      def reset_env(_dict)
        th = uniform(Math::PI)
        thdot = uniform(1.0)
        with_observation(th, thdot)
      end

      def step_env(dict)
        th = dict.get(:th)
        thdot = dict.get(:thdot)
        torque = bounded(dict.get(:action).squeeze(-1), params[:max_torque])
        cost = normalize(th).square + (thdot.square * 0.1) + (torque.square * 0.001)
        speed = bounded(thdot + (acceleration(th, torque) * params[:dt]), params[:max_speed])
        with_observation(normalize(th + (speed * params[:dt])), speed).set(:reward, -cost.unsqueeze(-1))
      end

      def render_shape = [96, 96, 3]

      # Kąt 0 to wahadło skierowane w górę.
      def render(dict)
        angle = dict.get(:th)
        tip = T.stack([48 - (angle.sin * 36), 48 - (angle.cos * 36)], -1)
        Drawing.render(render_shape, batch_size,
                       [Drawing::Segment.new(from: [48, 48], to: tip, width: 9, color: [204, 77, 77]),
                        Drawing::Segment.new(from: [48, 48], to: [48, 48], width: 4, color: [0, 0, 0])])
      end

      private

      def bounded(value, limit)
        value.clamp(-limit, limit)
      end

      def acceleration(angle, torque)
        gravity = 3.0 * params[:g] / (2.0 * params[:l])
        (angle.sin * gravity) + (torque * (3.0 / (params[:m] * (params[:l]**2))))
      end

      def normalize(angle)
        bounded((angle + Math::PI).remainder(2 * Math::PI) - Math::PI, Math::PI)
      end

      def uniform(limit)
        (uniform_numbers(batch_size) * (2 * limit)) - limit
      end

      def with_observation(angle, speed)
        observation = T.stack([angle.cos, angle.sin, speed], -1)
        TensorDict.new({ th: angle, thdot: speed, observation: observation }, batch_size)
      end

      def make_specs
        speed = params[:max_speed]
        self.observation_spec = Data::Composite.new(
          { th: Data::Bounded.new(low: -Math::PI, high: Math::PI, shape: batch_size),
            thdot: Data::Bounded.new(low: -speed, high: speed, shape: batch_size),
            observation: Data::Bounded.new(low: [-1.0, -1.0, -speed], high: [1.0, 1.0, speed],
                                           shape: batch_size + [3]) }, shape: batch_size
        )
        self.action_spec = Data::Bounded.new(low: -params[:max_torque], high: params[:max_torque],
                                             shape: batch_size + [1])
      end
    end
  end
end
