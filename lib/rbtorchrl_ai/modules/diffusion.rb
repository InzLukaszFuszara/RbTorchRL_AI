# frozen_string_literal: true

module RbTorchRLAI
  module Modules
    # Model dyfuzyjny akcji (DDPM) z liniowym harmonogramem szumu.
    #
    # score_network przewiduje szum na podstawie połączonych: zaszumionej akcji, obserwacji i numeru kroku, więc ma
    # action_dim + obserwacja + 1 wejść i action_dim wyjść.
    class DiffusionModel < T::Nn::Module
      extend Rebuildable

      # Liczba kroków usuwania szumu i liczba składowych akcji.
      attr_reader :num_steps, :action_dim

      # beta_start i beta_end: wariancja szumu dodawanego w pierwszym i ostatnim kroku.
      def initialize(score_network, action_dim:, num_steps: 100, beta_start: 1e-4, beta_end: 0.02)
        super('DiffusionModel')
        @score_network = register_module('score_network', score_network)
        @action_dim = action_dim
        @num_steps = num_steps
        betas = T.linspace(beta_start, beta_end, num_steps)
        @betas = register_buffer('betas', betas)
        @alphas_cumprod = register_buffer('alphas_cumprod', (1 - betas).cumprod(0))
      end

      # Zaszumia akcje [*wsad, akcja] do kroków steps [*wsad]. Zwraca akcje i dodany szum.
      def add_noise(action, steps)
        kept = Ops.index(@alphas_cumprod, steps).unsqueeze(-1)
        noise = T.randn_like(action)
        [(action * kept.sqrt) + (noise * (1 - kept).sqrt), noise]
      end

      # Szum przewidziany dla akcji w kroku steps [*wsad, 1].
      def predict_noise(action, observation, steps)
        @score_network.forward(T.cat([action, observation, steps.to(action.dtype)], -1))
      end

      # Tworzy akcję z szumu w num_steps krokach. Przy wyborze deterministycznym zaczyna od zera i nie dodaje szumu.
      def forward(observation)
        random = Modules.exploration_type == :random
        shape = observation.sizes[0...-1]
        action = T.public_send(random ? :randn : :zeros, shape + [action_dim], device: observation.device)
        (num_steps - 1).downto(0) do |step|
          action = denoise(action, observation, step)
          action += T.randn_like(action) * @betas[step].sqrt if random && step.positive?
        end
        action
      end
      alias call forward

      private

      def denoise(action, observation, step)
        noise = predict_noise(action, observation,
                              T.full(observation.sizes[0...-1] + [1], step.to_f, device: observation.device))
        beta = @betas[step]
        (action - (noise * (beta / (1 - @alphas_cumprod[step]).sqrt))) / (1 - beta).sqrt
      end
    end

    # Polityka dyfuzyjna (Chi i in., Diffusion Policy), uczona przez DiffusionBCLoss.
    #
    #   score = MLP.new(in_features: 3 + 1 + 1, out_features: 1)
    #   DiffusionActor.new(score, action_dim: 1, num_steps: 20, spec: env.action_spec)
    class DiffusionActor < Actor
      def initialize(score_network, action_dim:, num_steps: 100, beta_start: 1e-4, beta_end: 0.02, **options)
        model = DiffusionModel.new(score_network, action_dim: action_dim, num_steps: num_steps,
                                                  beta_start: beta_start, beta_end: beta_end)
        super(model, **options)
      end
    end
  end
end
