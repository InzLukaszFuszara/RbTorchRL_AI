# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Estymatory wartości i przewagi działające na tensorach.
    #
    # Tensory mają kształt [*wsad, czas, cechy]; time_dim: wskazuje inny wymiar czasu. done kończy
    # trajektorię, a terminated oznacza stan końcowy, po którym wartość następna wynosi zero.
    # gamma to liczba albo tensor o kształcie nagrody.
    module ValueFunctional
      module_function

      # Zwraca parę: przewaga GAE i cel dla sieci wartości.
      def generalized_advantage_estimate(gamma, lmbda, value, next_value, reward, done, terminated = done, time_dim: -2)
        check_shapes(value, next_value, reward, done, terminated)
        delta = reward + (next_value * ~terminated * gamma) - value
        discount = (~done).to(value.dtype) * gamma * lmbda
        advantage = backward_scan(time_dim, delta, discount) { |carry, (step, factor)| step + (carry * factor) }
        [advantage, advantage + value]
      end

      # Nagroda z wartością następnego stanu.
      def td0_return_estimate(gamma, next_value, reward, terminated)
        check_shapes(next_value, reward, terminated)
        reward + (next_value * ~terminated * gamma)
      end

      def td0_advantage_estimate(gamma, value, next_value, reward, _done, terminated)
        check_shapes(value, next_value)
        td0_return_estimate(gamma, next_value, reward, terminated) - value
      end

      # Suma zdyskontowanych nagród do końca trajektorii z wartością ostatniego stanu.
      def td1_return_estimate(gamma, next_value, reward, done, terminated = done, time_dim: -2)
        td_lambda_return_estimate(gamma, 1.0, next_value, reward, done, terminated, time_dim: time_dim)
      end

      def td1_advantage_estimate(gamma, value, next_value, reward, done, terminated = done, time_dim: -2)
        check_shapes(value, next_value)
        td1_return_estimate(gamma, next_value, reward, done, terminated, time_dim: time_dim) - value
      end

      # Średnia ważona celów wielokrokowych z wykładniczą wagą lmbda.
      def td_lambda_return_estimate(gamma, lmbda, next_value, reward, done, terminated = done, time_dim: -2)
        check_shapes(next_value, reward, done, terminated)
        following = next_value * ~terminated
        stop = done.to(reward.dtype)
        gamma = gamma.is_a?(T::Tensor) ? gamma.expand(reward.sizes) : T.full_like(reward, gamma)
        initial = following.select(time_dim, following.size(time_dim) - 1)
        backward_scan(time_dim, reward, gamma, following, stop, initial: initial) do |carry, (gain, rate, value, ended)|
          carry = (carry * (1 - ended)) + (value * ended)
          gain + (rate * ((value * (1 - lmbda)) + (carry * lmbda)))
        end
      end

      def td_lambda_advantage_estimate(gamma, lmbda, value, next_value, reward, done, terminated = done, time_dim: -2)
        check_shapes(value, next_value)
        td_lambda_return_estimate(gamma, lmbda, next_value, reward, done, terminated, time_dim: time_dim) - value
      end

      # V-trace (Espeholt i in., IMPALA): przewaga i cel dla danych zebranych przez inną politykę.
      #
      # log_pi i log_mu to logarytmy prawdopodobieństw akcji w bieżącej i zbierającej polityce.
      def vtrace_advantage_estimate(gamma, log_pi, log_mu, value, next_value, reward, done, terminated = done,
                                    rho_thresh: 1.0, c_thresh: 1.0, time_dim: -2)
        check_shapes(value, next_value, reward, done, terminated)
        ratio = (log_pi - log_mu).exp
        rho = ratio.clamp_max(rho_thresh)
        ahead = (~terminated).to(reward.dtype) * gamma
        delta = rho * (reward + (ahead * next_value) - value)
        discount = (~done).to(reward.dtype) * gamma * ratio.clamp_max(c_thresh)
        target = value + backward_scan(time_dim, delta, discount) { |carry, (step, factor)| step + (carry * factor) }
        [rho * (reward + (ahead * shifted_target(target, next_value, done, time_dim)) - value), target]
      end

      # Suma przyszłych nagród w obrębie trajektorii.
      def reward2go(reward, done, gamma, time_dim: -2)
        check_shapes(reward, done)
        discount = (~done).to(reward.dtype) * gamma
        backward_scan(time_dim, reward, discount) { |carry, (gain, factor)| gain + (carry * factor) }
      end

      # Przechodzi czas od końca. Blok otrzymuje poprzedni wynik i przekroje tensorów.
      def backward_scan(time_dim, *tensors, initial: nil)
        steps = tensors.map { |tensor| tensor.unbind(time_dim) }.transpose
        carry = initial || T.zeros_like(steps.last.first)
        results = steps.reverse.map { |slices| carry = yield(carry, slices) }
        T.stack(results.reverse, time_dim)
      end
      private_class_method :backward_scan

      def shifted_target(target, next_value, done, time_dim)
        length = target.size(time_dim)
        moved = T.cat([target.narrow(time_dim, 1, length - 1), next_value.narrow(time_dim, length - 1, 1)], time_dim)
        T.where(done, next_value, moved)
      end
      private_class_method :shifted_target

      def check_shapes(*tensors)
        shapes = tensors.map(&:sizes).uniq
        return if shapes.size == 1

        raise ArgumentError, "Value, reward and done tensors must share one shape, got #{shapes.inspect}"
      end
      private_class_method :check_shapes
    end
  end
end
