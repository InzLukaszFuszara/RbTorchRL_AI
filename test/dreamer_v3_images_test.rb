# frozen_string_literal: true

require_relative 'test_helper'
require_relative 'reference_network'

# Sieci obrazowe, polityka dyskretna i optymalizator Dreamer V3.
class DreamerV3ImagesTest < TorchTest
  include ReferenceNetwork

  DATA = Reference::DATA['dreamer_v3_images']
  SIZES = { depth: 2, mults: [1, 2], kernel_size: 3 }.freeze

  def networks
    decoders = [2, 1].map do |blocks|
      Modules::DreamerV3ImageDecoder.new(in_features: 10, image_shape: [1, 12, 8], num_blocks: blocks, **SIZES)
    end
    [Modules::DreamerV3ImageEncoder.new(in_channels: 1, **SIZES), *decoders,
     Modules::DreamerV3DiscreteActor.new(in_features: 10, out_features: 3, depth: 1, num_cells: 4, unimix: 0.1)]
  end

  def test_networks_match_torchrl
    encoder, decoder, dense, actor = parts = networks
    load_parts(parts, DATA['weights'])
    input = Reference.tensors(DATA['input'])
    latent = input.values_at(:state, :belief)
    output = { encoded: encoder.forward(input[:byte]), encoded_float: encoder.forward(input[:float]),
               decoded: decoder.forward(*latent), decoded_dense: dense.forward(*latent),
               logits: actor.forward(*latent) }
    check_losses(output, DATA['output'])
    output.values.sum { |value| value.square.sum }.backward
    check_gradients(parts, DATA['grads'])
    assert_equal DATA['features'], encoder.output_features([1, 12, 8])
  end

  def test_odd_sizes_and_copies
    encoder = Modules::DreamerV3ImageEncoder.new(in_channels: 3, **SIZES)
    image = T.rand([2, 3, 13, 7])
    assert_equal [2, encoder.output_features([3, 13, 7])], encoder.forward(image).sizes
    assert_close encoder.forward(image), Modules.deep_copy(encoder).forward(image)
  end

  def test_wrong_options
    assert_raises(ArgumentError) { Modules::DreamerV3ImageEncoder.new(kernel_size: 4) }
    assert_raises(ArgumentError) { Modules::DreamerV3ImageEncoder.new(mults: []) }
    assert_raises(ArgumentError) { Modules::DreamerV3ImageDecoder.new(in_features: 8, image_shape: [3, 60, 64]) }
    assert_raises(ArgumentError) { Modules::DreamerV3DiscreteActor.new(in_features: 2, out_features: 2, unimix: 1.0) }
    assert_raises(ArgumentError) { Modules::DreamerV3DiscreteActor.new(in_features: 2, out_features: 2, depth: 0) }
  end

  def optimizer(parameters)
    RbTorchRLAI::Trainers::DreamerV3Optimizer.new(parameters, lr: 0.1, warmup_steps: 2, eps: 1e-8)
  end

  def test_optimizer_matches_torchrl
    reference = DATA['optimizer']
    parameters = reference['start'].map { |entry| Reference.tensor(entry).set_requires_grad(true) }
    current = optimizer(parameters)
    reference['steps'].each_with_index do |step, index|
      current.zero_grad
      parameters.zip(step['gradients']) { |parameter, entry| (parameter * Reference.tensor(entry)).sum.backward }
      current.step
      parameters.zip(step['parameters']) { |parameter, entry| assert_close Reference.tensor(entry), parameter, index }
      current = reloaded(current, parameters)
    end
    assert_equal 4, current.steps
  end

  # Zapis i wczytanie po każdym kroku nie może zmienić wyniku.
  def reloaded(source, parameters)
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'optimizer.pt')
      source.save(path)
      optimizer(parameters).load(path)
    end
  end

  def test_optimizer_needs_gradients
    assert_raises(RuntimeError) { optimizer([T.zeros([1]).set_requires_grad(true)]).step }
    assert_raises(ArgumentError) { optimizer([]) }
  end
end
