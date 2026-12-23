# frozen_string_literal: true

require 'rbtorch_ai'
require 'rbtorch_ai/bytes'

# Uczenie ze wzmocnieniem w Ruby: odpowiednik biblioteki TorchRL zbudowany na gemie rbtorch_ai.
module RbTorchRLAI
  # Skrót do operacji tensorowych gema rbtorch_ai.
  T = RbTorchAI
end

require_relative 'rbtorchrl_ai/version'
require_relative 'rbtorchrl_ai/ops'
require_relative 'rbtorchrl_ai/tensordict'
require_relative 'rbtorchrl_ai/data'
require_relative 'rbtorchrl_ai/workers'
require_relative 'rbtorchrl_ai/envs'
require_relative 'rbtorchrl_ai/modules'
require_relative 'rbtorchrl_ai/objectives'
require_relative 'rbtorchrl_ai/collectors'
require_relative 'rbtorchrl_ai/record'
require_relative 'rbtorchrl_ai/trainers'
