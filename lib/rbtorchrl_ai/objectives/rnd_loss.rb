# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Uczy sieć predictor_network odtwarzać wynik losowej sieci target_network (Burda i in., RND).
    #
    # Podaj sieci i obs_rms z Envs::RNDTransform. Błąd w poznanych stanach maleje, więc maleje też nagroda za nowość.
    class RNDLoss < LossModule
      # Sieć uczona i losowa sieć docelowa.
      attr_reader :predictor_network, :target_network

      # update_fraction: część próbek użyta w każdym kroku.
      def initialize(predictor_network, target_network, obs_rms: nil, obs_clip: 5.0, update_fraction: 0.25,
                     reduction: :mean)
        super(reduction: reduction)
        unless update_fraction.between?(0, 1)
          raise ArgumentError, "update_fraction must be in [0, 1], got #{update_fraction}"
        end

        @predictor_network = predictor_network
        @target_network = target_network
        @obs_rms = obs_rms
        @obs_clip = obs_clip
        @update_fraction = update_fraction
      end

      def networks = [Modules::TensorDictModule.new(predictor_network, in_keys: [:observation], out_keys: [:features])]

      def parameters = predictor_network.parameters

      def call(dict)
        input = dict.get(tensor_keys[:observation])
        input = @obs_rms.normalize(input).clamp(-@obs_clip, @obs_clip) if @obs_rms
        target = T::NoGradGuard.new { target_network.forward(input) }
        error = (predictor_network.forward(input) - target).square.mean([-1])
        output(loss_predictor: masked(error))
      end

      private

      def default_keys = super.merge(observation: %i[next observation])

      def masked(error)
        return reduce(error) if @update_fraction == 1

        mask = T.rand(error.sizes, device: error.device).lt(@update_fraction).to(error.dtype)
        kept = error * mask
        reduction == :mean ? kept.sum / mask.sum.clamp_min(1) : reduce(kept)
      end
    end
  end
end
