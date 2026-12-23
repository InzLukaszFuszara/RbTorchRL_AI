# frozen_string_literal: true

module RbTorchRLAI
  # Funkcje straty i estymatory wartości.
  module Objectives
    module_function

    # Słownik następnych stanów. W trybie sekwencji granice epizodów są tam, gdzie w bieżących stanach,
    # więc stan sieci rekurencyjnej nie przechodzi między epizodami.
    def next_states(dict)
      following = Envs.step_mdp(dict)
      return following unless dict.key?(:is_init) && following.key?(:is_init)

      following.set(:is_init, following.get(:is_init) | dict.get(:is_init))
    end

    # Odległość elementów: :l2, :l1 albo :smooth_l1.
    def distance_loss(first, second, type)
      unless first.sizes == second.sizes
        raise ArgumentError, "Tensors have different shapes: #{first.sizes.inspect} and #{second.sizes.inspect}"
      end

      functional = T::Nn::Functional
      case type
      when :l2 then functional.mse_loss(first, second, reduction: :none)
      when :l1 then functional.l1_loss(first, second, reduction: :none)
      when :smooth_l1 then functional.smooth_l1_loss(first, second, reduction: :none)
      else raise ArgumentError, "Unknown loss function #{type.inspect}, expected :l2, :l1 or :smooth_l1"
      end
    end

    # Redukcja :none, :mean albo :sum. Wagi z bufora priorytetowego dają średnią ważoną.
    def reduce(loss, reduction, weights: nil)
      weights = Ops.expand_right(weights, loss.sizes) if weights
      weighted = weights ? loss * weights : loss
      case reduction
      when :none then weighted
      when :sum then weighted.sum
      when :mean then weights ? weighted.sum / weights.sum : loss.mean
      else raise ArgumentError, "Unknown reduction #{reduction.inspect}, expected :none, :mean or :sum"
      end
    end

    # Wartość wykonanej akcji: bez ostatniego wymiaru values.
    def select_action_value(action_space, action, values)
      if action_space == :one_hot
        (values * action).sum([-1])
      else
        action = action.unsqueeze(-1) if action.dim < values.dim
        values.gather(-1, action.to(:int64)).squeeze(-1)
      end
    end

    # Granice jednej akcji [low, high], bez wymiarów wsadu środowiska, w którym powstał opis.
    def action_bounds(spec)
      [spec.low, spec.high].map { |bound| bound.dim > 1 ? bound.flatten(0, -2).select(0, 0) : bound }
    end

    # Standaryzacja do średniej 0 i odchylenia 1. Dla wymiarów exclude_dims, np. agentów, statystyki są osobne.
    def standardize(tensor, eps: 1e-6, exclude_dims: [])
      return (tensor - tensor.mean) / tensor.std.clamp_min(eps) if exclude_dims.empty?

      dims = (0...tensor.dim).to_a - exclude_dims.map { |dim| Ops.wrap(dim, tensor.dim) }
      (tensor - tensor.mean(dims, true)) / tensor.std(dims, true, true).clamp_min(eps)
    end

    # Wagi kolejnych kroków 1, gamma, gamma^2... Czas jest przedostatnim wymiarem.
    def discounts(tensor, gamma)
      T.pow(gamma, T.arange(tensor.size(-2), device: tensor.device).to(tensor.dtype)).unsqueeze(-1)
    end

    # Ogranicza zmianę wartości stanu do clip_value i wybiera gorszą ze strat. Zwraca też udział obcięć.
    def clip_value_loss(old_value, value, target, loss, clip_value:, type:)
      change = value - old_value
      clipped = change.clamp(-clip_value, clip_value)
      fraction = change.detach.ne(clipped.detach).to(value.dtype).mean
      [T.maximum(loss, distance_loss(target, old_value + clipped, type)), fraction]
    end
  end
end
