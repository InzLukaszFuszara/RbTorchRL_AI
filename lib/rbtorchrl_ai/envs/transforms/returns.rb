# frozen_string_literal: true

module RbTorchRLAI
  module Envs
    # Zamienia nagrodę na 1 (dodatnia) albo 0. Typ nagrody pozostaje bez zmian.
    class BinarizeReward < Transform
      def initialize(in_keys: [:reward], out_keys: nil)
        super
      end

      private

      def apply_transform(tensor) = tensor.gt(0).to(tensor.dtype)
      def transform_spec(spec) = Data::Binary.new(shape: spec.shape, dtype: spec.dtype)
    end

    # Suma nagród, którą polityka ma jeszcze zebrać, np. dla Decision Transformer.
    class TargetReturn < Transform
      MODES = %i[reduce constant].freeze

      # mode: :reduce odejmuje otrzymane nagrody, :constant zostawia stały cel.
      def initialize(target_return, mode: :reduce, in_key: :reward, out_key: :target_return)
        super()
        raise ArgumentError, "Unknown mode #{mode.inspect}, expected :reduce or :constant" unless MODES.include?(mode)

        @target_return = Float(target_return)
        @mode = mode
        @source = in_key
        @target = Keys.unravel(out_key)
      end

      def call(_dict)
        raise NotImplementedError, 'TargetReturn needs the episode kept by an environment'
      end

      def reset(_dict, fresh)
        fresh.set(@target, T.full(parent.batch_size + [1], @target_return, device: device))
      end

      def step(dict, following)
        remaining = dict.get(@target)
        following.set(@target, @mode == :reduce ? remaining - following.get(@source) : remaining)
      end

      def transform_observation_spec(spec)
        spec[*Array(@target)] = Data::Unbounded.new(shape: parent.batch_size + [1])
        spec
      end
    end

    # Zapisuje sumę przyszłych nagród do końca epizodu.
    #
    # Wymaga pełnych sekwencji, więc użyj jej jako postproc kolektora albo preprocess trenera, a nie w środowisku.
    class Reward2GoTransform < Transform
      def initialize(gamma: 1.0, in_keys: [%i[next reward]], out_keys: nil, done_key: :done)
        super(in_keys: in_keys, out_keys: out_keys)
        @gamma = gamma
        @done_key = done_key
      end

      def parent=(_env)
        raise ArgumentError, 'Reward2GoTransform works on whole trajectories and cannot belong to an environment'
      end

      # Czas jest ostatnim wymiarem wsadu.
      def call(dict)
        @done = dict.get([:next, *@done_key])
        raise ArgumentError, 'Every sequence must contain the end of an episode' unless @done.any(-2).all.item

        super
      end

      private

      def apply_transform(tensor)
        Objectives::ValueFunctional.reward2go(tensor, @done, @gamma)
      end
    end
  end
end
