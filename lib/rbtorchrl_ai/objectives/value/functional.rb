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
        advantage = discounted_sum(delta, discount, time_dim)
        [advantage, advantage + value]
      end

      # Nagroda z wartością następnego stanu.
      def td0_return_estimate(gamma, next_value, reward, terminated)
        check_shapes(next_value, reward, terminated)
        reward + (next_value * ~terminated * gamma)
      end

      # Przewaga: cel TD(0) minus wartość stanu.
      def td0_advantage_estimate(gamma, value, next_value, reward, _done, terminated)
        check_shapes(value, next_value)
        td0_return_estimate(gamma, next_value, reward, terminated) - value
      end

      # Suma zdyskontowanych nagród do końca trajektorii z wartością ostatniego stanu.
      def td1_return_estimate(gamma, next_value, reward, done, terminated = done, time_dim: -2)
        td_lambda_return_estimate(gamma, 1.0, next_value, reward, done, terminated, time_dim: time_dim)
      end

      # Przewaga: cel TD(1) minus wartość stanu.
      def td1_advantage_estimate(gamma, value, next_value, reward, done, terminated = done, time_dim: -2)
        check_shapes(value, next_value)
        td1_return_estimate(gamma, next_value, reward, done, terminated, time_dim: time_dim) - value
      end

      # Średnia ważona celów wielokrokowych z wykładniczą wagą lmbda.
      def td_lambda_return_estimate(gamma, lmbda, next_value, reward, done, terminated = done, time_dim: -2)
        check_shapes(next_value, reward, done, terminated)
        following = next_value * ~terminated
        ongoing = (~done).to(reward.dtype)
        gains = reward + (following * (1 - (ongoing * lmbda)) * gamma)
        discount = ongoing * gamma * lmbda
        discounted_sum(gains + last_value(following, discount, time_dim), discount, time_dim)
      end

      # Przewaga: cel TD(lambda) minus wartość stanu.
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
        target = value + discounted_sum(delta, discount, time_dim)
        [rho * (reward + (ahead * shifted_target(target, next_value, done, time_dim)) - value), target]
      end

      # Suma przyszłych nagród w obrębie trajektorii.
      def reward2go(reward, done, gamma, time_dim: -2)
        check_shapes(reward, done)
        discount = (~done).to(reward.dtype) * gamma
        discounted_sum(reward, discount, time_dim)
      end

      # Rozwiązuje y[t] = x[t] + c[t] * y[t + 1] dla całego czasu naraz.
      #
      # Każdy krok podwaja liczbę zsumowanych chwil, więc zamiast pętli po czasie jest log2(czas) działań na tensorach.
      def discounted_sum(values, discount, dim)
        length = values.size(dim)
        offset = 1
        while offset < length
          rest = length - offset
          ahead = discount.narrow(dim, 0, rest) * values.narrow(dim, offset, rest)
          values = T.cat([values.narrow(dim, 0, rest) + ahead, values.narrow(dim, rest, offset)], dim)
          rest -= offset
          discount = discount.narrow(dim, 0, rest) * discount.narrow(dim, offset, rest) if rest.positive?
          offset *= 2
        end
        values
      end
      private_class_method :discounted_sum

      # Wkład wartości stanu po ostatniej chwili.
      def last_value(following, discount, dim)
        last = following.size(dim) - 1
        tail = (following * discount).narrow(dim, last, 1)
        last.zero? ? tail : T.cat([T.zeros_like(following.narrow(dim, 0, last)), tail], dim)
      end
      private_class_method :last_value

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
