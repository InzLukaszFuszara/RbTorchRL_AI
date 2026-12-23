# frozen_string_literal: true

require_relative '../test_helper'
require_relative '../reference_test'
require_relative '../world_model_trainers_test'
require_relative '../trainers_test'
require_relative '../offline_models_test'
require_relative '../multi_agent_test'
require_relative '../world_models_test'
require_relative 'fake_device'

# Z tych klas pochodzą tylko sieci; ich testy działają bez zastępczego urządzenia.
[ReferenceTest, WorldModelTrainersTest, TrainersTest, OfflineModelsTest, MultiAgentTest, WorldModelsTest].each do |type|
  Minitest::Runnable.runnables.delete(type)
end
FakeDevice.install

# Wspólna część testów urządzenia. Sprawdzają, czy wszystkie tensory są na urządzeniu wag i danych, a nie wartości.
class DeviceCase < TorchTest
  D = RbTorchRLAI::Data
  Ops = RbTorchRLAI::Ops
  Trainers = RbTorchRLAI::Trainers
  Collectors = RbTorchRLAI::Collectors
  FAKE = FakeDevice::NAME

  def fake(value) = value.to(device: FAKE)

  def assert_device(dict, device = FAKE)
    places = dict.each_leaf.to_h { |key, tensor| [key, tensor.device] }
    assert_empty(places.reject { |_, place| place == device })
  end
end
