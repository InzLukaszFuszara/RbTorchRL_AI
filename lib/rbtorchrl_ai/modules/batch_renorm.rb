# frozen_string_literal: true

module RbTorchRLAI
  module Modules # :nodoc:
    # Normalizacja wsadu poprawiana statystykami bieżącymi (Ioffe, Batch Renormalization).
    #
    # Cechy to drugi wymiar wejścia. Przez pierwsze warmup_steps wsadów działa jak zwykła normalizacja wsadu.
    class BatchRenorm1d < T::Nn::Module
      extend Rebuildable

      # Liczba cech wejścia.
      attr_reader :num_features

      # max_r i max_d ograniczają poprawkę skali i przesunięcia. smooth: włącza ją stopniowo.
      def initialize(num_features, momentum: 0.01, eps: 1e-5, max_r: 3.0, max_d: 5.0, warmup_steps: 10_000,
                     smooth: false)
        super('BatchRenorm1d')
        @num_features = num_features
        @momentum = momentum
        @eps = eps
        @max_r = max_r
        @max_d = max_d
        @warmup_steps = warmup_steps
        @smooth = smooth
        register_state
      end

      def forward(input)
        raise ArgumentError, "Expected at least 2 dimensions, got #{input.dim}" if input.dim < 2

        normalized = is_training ? normalize_batch(input) : (input - align(@mean, input)) / align(running_std, input)
        (normalized * align(@weight, input)) + align(@bias, input)
      end
      alias call forward

      private

      def register_state
        @mean = register_buffer('running_mean', T.zeros([num_features]))
        @variance = register_buffer('running_var', T.ones([num_features]))
        @batches = register_buffer('num_batches_tracked', T.tensor(0))
        @weight = register_parameter('weight', T.ones([num_features]))
        @bias = register_parameter('bias', T.zeros([num_features]))
      end

      def align(tensor, input)
        tensor.reshape([1, -1] + ([1] * (input.dim - 2)))
      end

      def running_std
        (@variance + @eps).sqrt
      end

      def normalize_batch(input)
        dims = (0...input.dim).to_a - [1]
        mean = input.mean(dims)
        variance = input.var(dims, false)
        deviation = (variance + @eps).sqrt
        scale, shift = correction(mean.detach, deviation.detach)
        update_statistics(mean.detach, variance.detach, input.size(0))
        ((input - align(mean, input)) / align(deviation, input) * align(scale, input)) + align(shift, input)
      end

      # Poprawka zbliżająca statystyki wsadu do bieżących.
      def correction(mean, deviation)
        current = running_std
        scale = (deviation / current).clamp(1.0 / @max_r, @max_r)
        shift = ((mean - @mean) / current).clamp(-@max_d, @max_d)
        [((scale - 1) * warmup_factor) + 1, shift * warmup_factor]
      end

      def warmup_factor
        return 1.0 unless @warmup_steps.positive?

        progress = [@batches.item.to_f / @warmup_steps, 1.0].min
        @smooth ? progress : progress.floor
      end

      def update_statistics(mean, variance, count)
        T::NoGradGuard.new do
          @variance.lerp_(variance * (count.to_f / (count - 1)), @momentum)
          @mean.lerp_(mean, @momentum)
          @batches.add_(1)
        end
      end
    end
  end
end
