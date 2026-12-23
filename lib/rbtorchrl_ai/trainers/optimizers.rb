# frozen_string_literal: true

module RbTorchRLAI
  module Trainers
    # Optymalizator Dreamer V3 (LaProp): gradient jest najpierw ograniczany względem normy wag, potem dzielony przez
    # pierwiastek średniego kwadratu, a na końcu uśredniany.
    #
    # Ma te same metody co optymalizatory LibTorch używane przez Trainer.
    class DreamerV3Optimizer
      # Optymalizowane wagi i liczba wykonanych kroków.
      attr_reader :parameters, :steps
      # Krok uczenia.
      attr_accessor :lr

      # agc: największa norma gradientu jako część normy wag; 0 wyłącza ograniczenie. warmup_steps: liczba kroków,
      # w których krok uczenia rośnie od zera.
      def initialize(parameters, lr: 4e-5, agc: 0.3, parameter_norm_min: 1e-3, betas: [0.9, 0.999], eps: 1e-20,
                     warmup_steps: 1000)
        raise ArgumentError, 'Pass at least one parameter' if parameters.empty?

        @parameters = parameters
        @lr = lr
        @agc = agc
        @parameter_norm_min = parameter_norm_min
        @betas = betas
        @eps = eps
        @warmup_steps = warmup_steps
        @steps = 0
        @squares, @momenta = Array.new(2) { parameters.map { |parameter| T.zeros_like(parameter).detach } }
      end

      # Zeruje gradienty.
      def zero_grad
        parameters.each { |parameter| parameter.grad&.zero_ }
      end

      def step
        raise 'The optimizer received no gradients' if parameters.none?(&:grad)

        @steps += 1
        rate = lr * (@warmup_steps.zero? ? 1.0 : [(steps - 1).fdiv(@warmup_steps), 1.0].min)
        T::NoGradGuard.new do
          parameters.each_with_index { |parameter, index| update(parameter, index, rate) if parameter.grad }
        end
      end

      # Zapisuje stan do pliku.
      def save(path)
        state = TensorDict.new({ steps: T.tensor(steps), lr: T.tensor(lr, dtype: :float64) })
        [@squares, @momenta].zip(%i[squares momenta]) do |tensors, name|
          tensors.each_with_index { |tensor, index| state.set([name, :"p#{index}"], tensor) }
        end
        state.save(path)
      end

      # Wczytuje stan zapisany przez save.
      def load(path)
        state = TensorDict.load(path)
        @steps = state.get(:steps).item
        @lr = state.get(:lr).item
        T::NoGradGuard.new do
          { squares: @squares, momenta: @momenta }.each do |name, tensors|
            tensors.each_with_index { |tensor, index| tensor.copy_(state.get([name, :"p#{index}"])) }
          end
        end
        self
      end

      private

      def update(parameter, index, rate)
        gradient = limited_gradient(parameter)
        fast, slow = @betas
        square = @squares[index].mul_(slow).addcmul_(gradient, gradient, 1 - slow)
        normalized = gradient / ((square / (1 - (slow**steps))).sqrt + @eps)
        momentum = @momenta[index].mul_(fast).add_(normalized, alpha: 1 - fast)
        parameter.add_(momentum, alpha: -rate / (1 - (fast**steps)))
      end

      def limited_gradient(parameter)
        gradient = parameter.grad
        return gradient if @agc.zero?

        limit = parameter.norm.clamp_min(@parameter_norm_min) * @agc
        gradient * (limit / T.maximum(gradient.norm, limit))
      end
    end

    # Kilka optymalizatorów zapisywanych i wczytywanych razem.
    class OptimizerGroup
      # Połączone optymalizatory.
      attr_reader :optimizers

      # optimizers: optymalizatory o osobnych parametrach.
      def initialize(*optimizers)
        @optimizers = optimizers
      end

      # Optymalizator o podanym numerze.
      def [](index) = optimizers.fetch(index)
      def parameters = optimizers.flat_map(&:parameters)
      # Grupy parametrów wszystkich optymalizatorów.
      def param_groups = optimizers.flat_map { |optimizer| optimizer.param_groups.to_a }
      # Zeruje gradienty wszystkich parametrów.
      def zero_grad = optimizers.each(&:zero_grad)
      def step = optimizers.each(&:step)

      # Zapisuje stan każdego optymalizatora do pliku z jego numerem.
      def save(path)
        optimizers.each_with_index { |optimizer, index| optimizer.save("#{path}.#{index}") }
      end

      # Wczytuje stan zapisany przez save.
      def load(path)
        optimizers.each_with_index { |optimizer, index| optimizer.load("#{path}.#{index}") }
        self
      end
    end
  end
end
