# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Ogranicza losowe akcje do dozwolonych według maski bool zwracanej przez środowisko.
    #
    # Polityka korzysta z tej samej maski przez opcję action_mask_key w QValueActor i EGreedyModule.
    class ActionMask < Transform
      attr_reader :action_mask_key

      def initialize(mask_key: :action_mask)
        super()
        @action_mask_key = Keys.unravel(mask_key)
      end

      def transform_action_spec(spec)
        return spec if spec.respond_to?(:masked_rand)

        raise ArgumentError, "ActionMask needs a discrete action spec, got #{spec.class}"
      end
    end

    # Zamienia ciągłe akcje środowiska na dyskretne: każdy wymiar ma num_intervals wartości.
    #
    # Akcja jest wektorem numerów (MultiCategorical), a przy one_hot: true złączonymi wektorami one-hot
    # (MultiOneHot). Akcja bez wymiarów daje Categorical albo OneHot.
    class ActionDiscretizer < Transform
      SAMPLING = %i[median low high random].freeze

      # num_intervals: liczba albo tablica z liczbą przedziałów każdego wymiaru akcji.
      # sampling: wartość z przedziału: środek, początek, koniec albo losowa.
      def initialize(num_intervals, sampling: :median, one_hot: false)
        super()
        unless SAMPLING.include?(sampling)
          raise ArgumentError, "Unknown sampling #{sampling.inspect}, expected one of #{SAMPLING.inspect}"
        end

        @num_intervals = num_intervals
        @sampling = sampling
        @one_hot = one_hot
      end

      def transform_action_spec(spec)
        raise ArgumentError, "ActionDiscretizer needs a Bounded action spec, got #{spec.class}" unless bounded?(spec)

        @low = spec.low
        @range = spec.high - spec.low
        @scalar = spec.shape.size == parent.batch_size.size
        @nvec = @scalar ? [Integer(@num_intervals)] : Array(@num_intervals)
        @nvec *= spec.shape.last if !@scalar && @num_intervals.is_a?(Integer)
        discrete_spec(spec.shape)
      end

      def inverse(dict)
        index = action_index(dict.get(:action)).to(@low.dtype)
        counts = @scalar ? @nvec.first : T.tensor(@nvec, dtype: @low.dtype, device: @low.device)
        dict.set(:action, @low + (@range * (index + offset) / counts))
      end

      private

      def bounded?(spec) = spec.is_a?(Data::Bounded)

      def discrete_spec(shape)
        type = @scalar ? Data::Categorical : Data::MultiCategorical
        spec = type.new(@scalar ? @nvec.first : @nvec, shape: shape)
        return spec unless @one_hot

        @scalar ? spec.to_one_hot_spec : Data::MultiOneHot.new(@nvec, shape: shape[0...-1] + [@nvec.sum])
      end

      def action_index(action)
        return action unless @one_hot

        parts = action.to(:int64).split(@nvec, -1).map { |part| part.argmax(-1) }
        @scalar ? parts.first : T.stack(parts, -1)
      end

      # Położenie w przedziale: 0 to początek, 1 koniec.
      def offset
        { low: 0.0, median: 0.5, high: 1.0 }.fetch(@sampling) do
          T.rand(@low.sizes, dtype: @low.dtype, device: @low.device)
        end
      end
    end

    # Pozwala polityce zwracać akcje jako wektory one-hot, gdy środowisko przyjmuje numery (Categorical).
    class OneHotAction < Transform
      def transform_action_spec(spec)
        return spec.to_one_hot_spec if spec.is_a?(Data::Categorical)

        raise ArgumentError, "OneHotAction needs a Categorical action spec, got #{spec.class}"
      end

      def inverse(dict)
        dict.set(:action, dict.get(:action).to(:int64).argmax(-1))
      end
    end

    # Pozwala polityce zwracać akcje z przedziału [-1, 1], a przy standard_normal: false [0, 1].
    #
    # Środowisko otrzymuje action * scale + loc. Bez loc i scale wartości wynikają z granic akcji. Wywołana na danych,
    # np. z bufora, normalizuje zapisane akcje środowiska.
    class ActionScaling < Transform
      # Przesunięcie i mnożnik akcji; nil, dopóki nie są znane granice akcji.
      attr_reader :loc, :scale

      # loc i scale: podawane razem. standard_normal: false zmienia przedział akcji polityki na [0, 1].
      def initialize(loc: nil, scale: nil, standard_normal: true, in_keys: [:action])
        super(in_keys: in_keys)
        raise ArgumentError, 'Pass both loc and scale or neither' unless loc.nil? == scale.nil?

        @standard_normal = standard_normal
        return unless loc

        @loc, @scale = [loc, scale].map { |value| Ops.as_tensor(value).to(:float32) }
        raise ArgumentError, 'scale must not contain zeros' if @scale.eq(0).any.item
      end

      def transform_action_spec(spec)
        unless spec.is_a?(Data::Bounded)
          raise ArgumentError, "ActionScaling needs a Bounded action spec, got #{spec.class}"
        end

        derive(spec) unless loc
        Data::Bounded.new(low: normalize(spec.low), high: normalize(spec.high), dtype: spec.dtype)
      end

      def inverse(dict)
        in_keys.each do |key|
          action = dict.get(key)
          action = (action * 2) - 1 unless @standard_normal
          dict.set(key, (action * Ops.on(scale, action)) + Ops.on(loc, action))
        end
        dict
      end

      private

      def derive(spec)
        raise ArgumentError, 'ActionScaling needs finite bounds with high > low' unless scalable?(spec)

        @loc = (spec.high + spec.low) / 2
        @scale = (spec.high - spec.low) / 2
      end

      def scalable?(spec)
        [spec.low, spec.high].all? { |bound| bound.isfinite.all.item } && (spec.high > spec.low).all.item
      end

      def normalize(action)
        raise 'ActionScaling has no statistics: pass loc and scale or add it to an environment' unless loc

        scaled = (action - Ops.on(loc, action)) / Ops.on(scale, action)
        @standard_normal ? scaled : (scaled + 1) / 2
      end

      alias apply_transform normalize
    end
  end
end
