# frozen_string_literal: true

require 'json'
require 'minitest/autorun'
require 'minitest/mock'
require 'tmpdir'

require 'rbtorchrl_ai'

T = RbTorchAI
TensorDict = RbTorchRLAI::TensorDict
Envs = RbTorchRLAI::Envs
Modules = RbTorchRLAI::Modules
Distributions = RbTorchRLAI::Modules::Distributions
Objectives = RbTorchRLAI::Objectives

# Wspólna klasa testów.
class TorchTest < Minitest::Test
  def setup
    T.manual_seed(0)
  end

  # Porównuje kształt i wartości; expected może być tablicą Ruby.
  def assert_close(expected, actual, message = nil, tolerance: 1e-5)
    expected = RbTorchRLAI::Ops.as_tensor(expected)
    assert_equal expected.sizes, actual.sizes, message
    return if expected.numel.zero?

    difference = (expected.to(:float64) - actual.detach.to(:float64)).abs.max.item
    assert_operator difference, :<=, tolerance, message
  end

  def to_a(tensor)
    RbTorchRLAI::Ops.to_a(tensor)
  end
end

# Dane zapisane przez tools/torchrl_reference.py.
module Reference
  DATA = JSON.parse(File.read(File.join(__dir__, 'fixtures', 'torchrl.json')))

  module_function

  def tensor(entry)
    T.tensor(entry.fetch('data'), dtype: entry.fetch('dtype').to_sym).reshape(entry.fetch('shape'))
  end

  # Hash tensorów z kluczami Symbol.
  def tensors(entry)
    entry.to_h { |key, value| [key.to_sym, value.key?('data') ? tensor(value) : tensors(value)] }
  end
end
