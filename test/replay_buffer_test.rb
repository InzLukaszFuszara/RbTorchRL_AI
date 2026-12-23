# frozen_string_literal: true

require_relative 'test_helper'

class ReplayBufferTest < TorchTest
  D = RbTorchRLAI::Data

  def data(count, start = 0)
    values = T.arange(start, start + count, dtype: :float32)
    TensorDict.new({ value: values, next: { reward: values.unsqueeze(-1),
                                            done: T.zeros([count, 1], dtype: :bool) } }, [count])
  end

  def buffer(size: 10, storage: D::LazyTensorStorage, **options)
    D::ReplayBuffer.new(storage: storage.new(size), batch_size: 4, **options)
  end

  def test_storages_overwrite_oldest_items
    [D::ListStorage, D::LazyTensorStorage].each do |storage|
      buffer = buffer(storage: storage)
      assert_equal (0..7).to_a, buffer.extend(data(8))
      assert_equal [8, 9, 0, 1, 2], buffer.extend(data(5, 8))
      assert_equal 3, buffer.add(data(1, 13)[0])
      assert_equal 10, buffer.size
      assert_equal [10, 11, 12, 13, 4, 5, 6, 7, 8, 9], to_a(buffer[0..][:value])
      assert_in_delta 13.0, buffer[3][:value].item
      assert_equal [4], buffer.sample.batch_size
    end
  end

  def test_extend_with_more_items_than_capacity
    buffer = buffer(size: 3)
    buffer.extend(data(8))
    assert_equal [5, 6, 7], to_a(buffer[0..][:value])
  end

  def test_stored_data_is_independent
    source = data(2)
    [D::ListStorage, D::LazyTensorStorage].each do |storage|
      buffer = buffer(storage: storage)
      buffer.extend(source)
      source[:value].add_(1)
      assert_in_delta 1.0, buffer[1][:value].item - source[:value][0].item + 1
      source[:value].sub_(1)
    end
  end

  def test_errors
    assert_raises(RuntimeError) { buffer.sample }
    assert_raises(ArgumentError) { buffer.extend(data(1)[0]) }
    filled = buffer
    filled.extend(data(2))
    assert_raises(IndexError) { filled[5] }
    assert_raises(KeyError) { filled.extend(data(2).exclude(:value)) }
    assert_raises(ArgumentError) { D::ReplayBuffer.new(storage: D::ListStorage.new(2)).sample }
  end

  def test_sampler_without_replacement
    buffer = buffer(sampler: D::SamplerWithoutReplacement.new(seed: 1))
    buffer.extend(data(10))
    batches = buffer.map { |batch| to_a(batch[:value]) }
    assert_equal [4, 4, 2], batches.map(&:size)
    assert_equal (0..9).to_a, batches.flatten.sort
    dropping = buffer(sampler: D::SamplerWithoutReplacement.new(drop_last: true, shuffle: false))
    dropping.extend(data(10))
    assert_equal([[0, 1, 2, 3], [4, 5, 6, 7]], dropping.map { |batch| to_a(batch[:value]) })
  end

  def test_segment_trees
    values = Array.new(13) { |index| (index * 7 % 5) + 1.0 }
    sums = D::SumTree.new(13)
    minima = D::MinTree.new(13)
    values.each_with_index { |value, index| sums[index] = minima[index] = value }
    (0...13).to_a.combination(2) do |first, last|
      assert_in_delta values[first...last].sum, sums.query(first, last)
      assert_in_delta values[first...last].min, minima.query(first, last)
    end
    masses = values.each_index.map { |index| values.first(index).sum + 0.5 }
    assert_equal((0...13).to_a, masses.map { |mass| sums.scan(mass) })
  end

  def test_prioritized_sampling_frequencies_and_weights
    buffer = D::PrioritizedReplayBuffer.new(storage: D::LazyTensorStorage.new(8), alpha: 1.0, beta: 0.5,
                                            batch_size: 4000)
    buffer.sampler.random = Random.new(3)
    buffer.extend(data(3))
    buffer.update_priority([0, 1, 2], [1.0, 2.0, 5.0])
    batch = buffer.sample
    counts = to_a(batch[:index]).tally
    { 0 => 0.125, 1 => 0.25, 2 => 0.625 }.each { |index, share| assert_in_delta share, counts[index] / 4000.0, 0.03 }
    weights = to_a(batch[:index]).zip(to_a(batch[:priority_weight])).to_h
    assert_in_delta 1.0, weights[0], 1e-5
    assert_in_delta 5.0**-0.5, weights[2], 1e-5
  end

  def test_new_items_get_the_highest_priority
    buffer = D::PrioritizedReplayBuffer.new(storage: D::LazyTensorStorage.new(8), batch_size: 4)
    buffer.extend(data(4))
    batch = buffer.sample.set(:td_error, T.full([4, 1], 9.0))
    buffer.update_tensordict_priority(batch)
    assert_in_delta 9.0, buffer.sampler.max_priority
    buffer.extend(data(1))
    assert_in_delta (9.0 + 1e-8)**0.6, buffer.sampler.state_dict[:priorities][4].item, 1e-6
    assert_raises(ArgumentError) { buffer.update_priority([0, 1], [1.0]) }
    assert_raises(ArgumentError) { buffer.update_priority([0], [Float::NAN]) }
  end

  def test_slice_sampler_stays_within_trajectories
    buffer = buffer(size: 12, sampler: D::SliceSampler.new(slice_len: 3, seed: 2))
    source = data(16)
    [4, 9].each { |index| source[:next, :done][index].fill_(true) }
    buffer.extend(source[0...10])
    buffer.extend(source[10..])
    slices = to_a(buffer.sample(300).reshape(-1, 3)[:value]).uniq.sort
    assert_equal [[5, 6, 7], [6, 7, 8], [7, 8, 9], [10, 11, 12], [11, 12, 13], [12, 13, 14], [13, 14, 15]], slices
    assert_equal [false, false, true], to_a(buffer.sample(3)[:next, :truncated].squeeze(-1))
    assert_raises(ArgumentError) { buffer.sample(4) }
  end

  def test_slice_sampler_with_trajectory_ids
    buffer = buffer(sampler: D::SliceSampler.new(slice_len: 2, traj_key: :id))
    buffer.extend(data(5).set(:id, [0, 0, 1, 1, 1]))
    assert_equal [[0, 1], [2, 3], [3, 4]], to_a(buffer.sample(100).reshape(-1, 2)[:value]).uniq.sort
  end

  def test_prioritized_slice_sampler_prefers_high_priority_starts
    sampler = D::PrioritizedSliceSampler.new(12, slice_len: 3, alpha: 1.0, beta: 1.0, seed: 0)
    buffer = buffer(size: 12, sampler: sampler)
    source = data(16)
    [4, 9].each { |index| source[:next, :done][index].fill_(true) }
    buffer.extend(source[0...10])
    buffer.sample(3)
    buffer.extend(source[10..])
    # Wartości 7 i 12 leżą na pozycjach 7 i 0; wartość 8 (pozycja 8) nie może zaczynać fragmentu.
    buffer.update_priority((0...12).to_a, [3.0] + ([0.0] * 6) + [1.0, 100.0] + ([0.0] * 3))
    batch = buffer.sample(6000).reshape(-1, 3)
    counts = to_a(batch[:value]).tally
    assert_equal [[7, 8, 9], [12, 13, 14]], counts.keys.sort
    assert_in_delta 0.75, counts[[12.0, 13.0, 14.0]] / 2000.0, 0.04
    ratio = batch[:priority_weight].masked_select(batch[:value].select(1, 0).unsqueeze(-1).eq(7).expand([2000, 3]))
    others = batch[:priority_weight].masked_select(batch[:value].select(1, 0).unsqueeze(-1).eq(12).expand([2000, 3]))
    assert_in_delta 3.0, ratio.mean.item / others.mean.item, 1e-3
    assert_raises(ArgumentError) { buffer.sample(4) }
  end

  def test_slice_samplers_survive_saving_a_full_buffer
    [D::SliceSampler.new(slice_len: 3, seed: 0),
     D::PrioritizedSliceSampler.new(6, slice_len: 3, alpha: 0.5, beta: 0.5, seed: 0)].each do |sampler|
      Dir.mktmpdir do |directory|
        source = buffer(size: 6, sampler: sampler)
        source.extend(data(6))
        source.extend(data(2, 6))
        source.save(directory)
        source.load(directory)
        assert_equal [[2, 3, 4], [3, 4, 5], [4, 5, 6], [5, 6, 7]],
                     to_a(source.sample(300).reshape(-1, 3)[:value]).uniq.sort
      end
    end
  end

  def test_max_value_writer
    buffer = buffer(size: 3, writer: D::MaxValueWriter.new)
    buffer.extend(data(3))
    assert_empty buffer.extend(data(1))
    buffer.extend(data(2, 7))
    assert_equal [2, 7, 8], to_a(buffer[0..][:value]).sort
  end

  def test_transform_applies_to_samples
    buffer = buffer(transform: ->(batch) { batch.set(:value, batch[:value] * 0) })
    buffer.extend(data(4))
    assert_in_delta 0.0, buffer.sample[:value].sum.item
    assert_in_delta 6.0, buffer[0..][:value].sum.item
  end

  def test_save_and_load
    Dir.mktmpdir do |dir|
      source = D::PrioritizedReplayBuffer.new(storage: D::LazyTensorStorage.new(5), batch_size: 2)
      source.extend(data(7))
      source.update_priority([1], [4.0])
      source.save(dir)
      copy = D::PrioritizedReplayBuffer.new(storage: D::LazyTensorStorage.new(5), batch_size: 2).load(dir)
      assert_equal source[0..], copy[0..]
      assert_close source.sampler.state_dict[:priorities], copy.sampler.state_dict[:priorities]
      assert_equal source.extend(data(1)), copy.extend(data(1))
    end
  end

  def test_clear
    buffer = D::PrioritizedReplayBuffer.new(storage: D::ListStorage.new(5), batch_size: 2)
    buffer.extend(data(3))
    assert_empty buffer.clear
    assert_equal [0], buffer.extend(data(1))
  end

  def test_multi_step_matches_torchrl
    reference = Reference::DATA.dig('data', 'multi_step')
    expected = Reference.tensors(reference['output'])
    source = TensorDict.new(Reference.tensors(reference['input']), [2, 6])
    actual = D::MultiStep.new(gamma: 0.9, n_steps: 3).call(source)
    assert_close expected[:next][:reward], actual[:next, :reward]
    assert_close expected[:next][:observation], actual[:next, :observation]
    assert_close expected[:steps_to_next_obs], actual[:steps_to_next_obs].squeeze(-1)
  end

  # Cel musi pomijać wartość stanu, gdy epizod zakończył się w trakcie sumowania.
  def test_multi_step_moves_done_flags
    source = data(4)
    source[:next, :done][2].fill_(true)
    result = D::MultiStep.new(gamma: 1.0, n_steps: 3).call(source)
    assert_equal [true, true, true, false], to_a(result[:next, :done].squeeze(-1))
    assert_equal [3, 3, 2, 3], to_a(result[:next, :reward].squeeze(-1))
  end
end
