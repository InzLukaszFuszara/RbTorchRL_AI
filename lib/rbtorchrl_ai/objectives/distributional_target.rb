# frozen_string_literal: true

module RbTorchRLAI
  module Objectives
    # Cel Bellmana dla kilku wartości następnego stanu naraz: kwantyli albo atomów rozkładu.
    module DistributionalTarget
      private

      # next_values ma w ostatnim wymiarze kolejne wartości; nagroda i znaczniki są do niego rozszerzane.
      def distributional_target(dict, next_values)
        size = next_values.sizes
        following = dict.get(:next)
        keys = tensor_keys.values_at(:reward, :done, :terminated)
        expanded = keys.to_h { |key| [key, following.get(key) { following.get(tensor_keys[:done]) }.expand(size)] }
        data = TensorDict.new({ next: expanded }, dict.batch_size)
        steps = dict.get(:steps_to_next_obs, nil)
        data.set(:steps_to_next_obs, Ops.expand_right(steps, size)) if steps
        value_estimator.value_estimate(data, next_value: next_values)
      end
    end
  end
end
