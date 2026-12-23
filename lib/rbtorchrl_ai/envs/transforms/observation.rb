# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Normalizuje obserwacje: obs * scale + loc, a przy standard_normal: true (obs - loc) / scale.
    class ObservationNorm < Transform
      # Przesunięcie i skala; nil przed wywołaniem init_stats.
      attr_reader :loc, :scale

      # Bez loc i scale wywołaj init_stats na transformacji należącej do środowiska.
      def initialize(loc: nil, scale: nil, in_keys: [:observation], out_keys: nil, standard_normal: true)
        super(in_keys: in_keys, out_keys: out_keys)
        @standard_normal = standard_normal
        assign_stats(loc, scale) if loc && scale
      end

      # Wyznacza loc i scale z losowych kroków środowiska bazowego.
      def init_stats(steps, eps: 1e-6)
        raise 'The transform must belong to a TransformedEnv' unless parent

        data = parent.base_env.rollout(steps, break_when_any_done: false).get(in_keys.first)
        data = data.flatten(0, parent.batch_size.size)
        mean = data.mean([0])
        deviation = data.std([0]).clamp_min(eps)
        @standard_normal ? assign_stats(mean, deviation) : assign_stats(-mean / deviation, deviation.reciprocal)
        self
      end

      private

      def assign_stats(loc, scale)
        @loc = Ops.as_tensor(loc)
        @scale = Ops.as_tensor(scale)
      end

      def apply_transform(tensor)
        raise 'ObservationNorm has no statistics: pass loc and scale or call init_stats' unless loc

        @loc, @scale = [loc, scale].map { |value| Ops.on(value, tensor) }
        @standard_normal ? (tensor - loc) / scale : (tensor * scale) + loc
      end

      def transform_spec(spec) = unbounded_like(spec)
    end

    # Łączy kilka wpisów wzdłuż ostatniego wymiaru.
    class CatTensors < Transform
      # Łączone wpisy i wpis z wynikiem.
      attr_reader :sources, :target

      # del_keys: usuwa wpisy źródłowe.
      def initialize(in_keys:, out_key: :observation_vector, del_keys: true)
        super()
        @sources = Keys.list(in_keys)
        @target = Keys.unravel(out_key)
        @del_keys = del_keys
      end

      def call(dict)
        joined = T.cat(sources.map { |key| dict.get(key) }, -1)
        remove_sources(dict)
        dict.set(target, joined)
      end

      def reset(_dict, fresh) = call(fresh)
      def step(_dict, following) = call(following)

      def transform_observation_spec(spec)
        parts = sources.map { |key| spec[*Array(key)] }
        shape = parts.first.shape[0...-1] + [parts.sum { |part| part.shape.last }]
        remove_sources(spec)
        spec[*Array(target)] = Data::Unbounded.new(shape: shape, dtype: parts.first.dtype)
        spec
      end

      private

      def remove_sources(container)
        sources.each { |key| container.delete(key) } if @del_keys
      end
    end

    # Łączy n ostatnich obserwacji wzdłuż wymiaru dim (liczonego od końca).
    #
    # Historia jest częścią słownika, więc transformacja działa też z częściowym resetem.
    class CatFrames < Transform
      # Liczba łączonych obserwacji i wymiar łączenia.
      attr_reader :frames, :dim

      # padding: :same powtarza pierwszą obserwację, :constant wypełnia historię zerami.
      def initialize(frames, dim: -1, in_keys: [:observation], out_keys: nil, padding: :same)
        super(in_keys: in_keys, out_keys: out_keys)
        raise ArgumentError, "Unknown padding #{padding.inspect}" unless %i[same constant].include?(padding)
        raise ArgumentError, 'dim must be negative: leading dimensions belong to the batch' unless dim.negative?

        @frames = frames
        @dim = dim
        @padding = padding
      end

      def call(_dict)
        raise NotImplementedError, 'CatFrames needs the history kept by an environment'
      end

      def reset(_dict, fresh)
        each_pair do |from, to|
          frame = fresh.get(from)
          past = @padding == :same ? frame : T.zeros_like(frame)
          fresh.set(to, T.cat(([past] * (frames - 1)) + [frame], dim))
        end
        fresh
      end

      def step(dict, following)
        each_pair do |from, to|
          frame = following.get(from)
          width = frame.size(dim)
          history = dict.get(to).narrow(dim, width, width * (frames - 1))
          following.set(to, T.cat([history, frame], dim))
        end
        following
      end

      private

      def transform_spec(spec)
        shape = spec.shape.dup
        shape[dim] *= frames
        unbounded_like(spec, shape: shape)
      end
    end
  end
end
