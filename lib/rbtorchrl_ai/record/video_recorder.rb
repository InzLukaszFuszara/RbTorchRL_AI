# frozen_string_literal: true

module RbTorchRLAI
  module Record
    # Transformacja, która zbiera obrazy środowiska i zapisuje je jako animację w dzienniku.
    #
    #   recorder = Record::VideoRecorder.new(logger, 'ocena')
    #   env = TransformedEnv.new(CartPoleEnv.new, PixelRenderTransform.new, recorder)
    #   env.rollout(200, policy: actor)
    #   recorder.dump(step: 0)
    #
    # Obraz to wpis uint8 [wysokość, szerokość, 3], więc ToTensorImage umieść za tą transformacją. We wsadzie środowisk
    # nagrywane jest pierwsze.
    class VideoRecorder < Envs::Transform
      # Dziennik, do którego trafia film, i jego nazwa.
      attr_reader :logger, :name

      # skip: zapisuje co skip-tą klatkę. max_frames: limit klatek między wywołaniami dump.
      def initialize(logger, name = 'video', in_key: :pixels, skip: 1, fps: 30, max_frames: 1000)
        super(in_keys: [in_key])
        raise ArgumentError, "skip must be positive, got #{skip}" unless skip.positive?

        @logger = logger
        @name = name
        @skip = skip
        @fps = fps
        @max_frames = max_frames
        clear
      end

      # Próbki z bufora nie są nagrywane.
      def call(dict) = dict

      def reset(dict, fresh)
        capture(fresh) if Envs.reset_flags(dict, parent.batch_size).first
        fresh
      end

      def step(_dict, following)
        capture(following)
        following
      end

      # Zebrane klatki [czas, wysokość, szerokość, 3] albo nil.
      def frames = @frames.empty? ? nil : T.stack(@frames, 0)

      # Zapisuje animację i zaczyna następną.
      def dump(step:)
        logger.log_video(name, frames, step: step, fps: @fps) if frames
        clear
      end

      def clear
        @frames = []
        @seen = 0
        self
      end

      private

      def capture(dict)
        @seen += 1
        return if ((@seen - 1) % @skip).positive? || @frames.size >= @max_frames

        image = dict.get(in_keys.first)
        @frames << image.reshape([-1, *image.sizes.last(3)]).select(0, 0).clone
      end
    end
  end
end
