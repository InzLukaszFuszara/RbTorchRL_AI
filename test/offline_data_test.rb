# frozen_string_literal: true

require_relative 'test_helper'

# Magazyn na dysku, łączenie buforów, zbiory danych i fragmenty akcji.
class OfflineDataTest < TorchTest
  D = RbTorchRLAI::Data

  def test_memmap_storage_equals_tensor_storage
    in_directory do |directory|
      storages = [D::LazyTensorStorage.new(12), D::LazyMemmapStorage.new(12, directory: directory)]
      buffers = storages.map { |storage| D::ReplayBuffer.new(storage: storage) }
      3.times do
        data = steps(5)
        buffers.each { |buffer| buffer.extend(data) }
        assert_equal(*buffers.map { |buffer| buffer[0..] })
      end
      storages.last.flush
      reopened = D::LazyMemmapStorage.open(directory)
      assert_equal [12, 12], [reopened.size, reopened.max_size]
      assert_equal buffers.first[0..], reopened.get((0...12).to_a)
      assert_equal %i[bool float32],
                   [reopened.get([0]).get(%i[next done]).dtype, reopened.get([0]).get(:observation).dtype]
      assert_raises(ArgumentError) { D::LazyMemmapStorage.new(3, directory: directory) }
    end
  end

  def test_memmap_storage_writes_reach_other_readers
    in_directory do |directory|
      storage = D::LazyMemmapStorage.new(4, directory: directory)
      assert_empty storage
      storage.set([0, 1], steps(2))
      reader = D::LazyMemmapStorage.open(directory)
      storage.set([1], steps(1))
      assert_equal storage.get([1]), reader.get([1])
      storage.clear
      assert_empty D::LazyMemmapStorage.open(directory)
    end
  end

  def test_memmap_temporary_directory_is_removed
    directory = IO.popen([RbConfig.ruby, '-Ilib', '-rrbtorchrl_ai', '-e', <<~RUBY], &:read)
      storage = RbTorchRLAI::Data::LazyMemmapStorage.new(4)
      storage.set([0], RbTorchRLAI::TensorDict.new({ x: RbTorchAI.ones([1, 2]) }, [1]))
      Process.wait(fork { exit }) if Process.respond_to?(:fork)
      print storage.directory if File.exist?(File.join(storage.directory, 'meta.json'))
    RUBY
    refute_empty directory
    refute_path_exists directory
  end

  def test_buffers_exchange_saved_data
    types = [D::ListStorage, D::LazyTensorStorage, D::LazyMemmapStorage]
    types.product(types) do |from, to|
      buffer = D::ReplayBuffer.new(storage: from.new(6))
      buffer.extend(steps(8))
      in_directory do |directory|
        buffer.save(directory)
        copy = D::ReplayBuffer.new(storage: to.new(6)).load(directory)
        assert_equal buffer[0..], copy[0..]
        assert_equal buffer.writer.cursor, copy.writer.cursor
      end
    end
  end

  def test_saving_twice_replaces_the_copy
    in_directory do |directory|
      [D::LazyMemmapStorage, D::LazyTensorStorage, D::LazyMemmapStorage].each do |type|
        buffer = D::ReplayBuffer.new(storage: type.new(6))
        buffer.extend(steps(4))
        buffer.save(directory)
        assert_equal buffer[0..], D::ReplayBuffer.new(storage: D::ListStorage.new(6)).load(directory)[0..]
      end
    end
  end

  def test_ensemble_fractions
    ensemble = D::ReplayBufferEnsemble.new(buffer(0), buffer(1), batch_size: 9, fractions: [0.3, 0.7])
    batch = ensemble.sample
    assert_equal ([0] * 3) + ([1] * 6), to_a(batch[:buffer_ids])
    assert_close batch[:buffer_ids], batch[:source]
    assert_equal 20, ensemble.size
    assert_equal [2, 2], to_a(D::ReplayBufferEnsemble.new(buffer(0), buffer(1)).sample(4)[:buffer_ids]).tally.values
    assert_raises(ArgumentError) { D::ReplayBufferEnsemble.new(buffer(0), fractions: [0.5, 0.5]) }
    assert_raises(NotImplementedError) { ensemble.extend(steps(1)) }
  end

  def test_ensemble_probabilities
    ensemble = D::ReplayBufferEnsemble.new(buffer(0), buffer(1), buffer(2), probabilities: [1, 3, 0])
    share = ensemble.sample(4000)[:buffer_ids].to(:float32).mean.item
    assert_in_delta 0.75, share, 0.05
  end

  def test_ensemble_priorities
    prioritized = D::PrioritizedReplayBuffer.new(storage: D::ListStorage.new(10), alpha: 1.0, beta: 1.0)
    prioritized.extend(steps(10).set(:source, T.ones([10])))
    ensemble = D::ReplayBufferEnsemble.new(buffer(0), prioritized, batch_size: 200)
    batch = ensemble.sample
    assert_close T.ones([100]), batch[:priority_weight].narrow(0, 0, 100)
    batch.set(:td_error, batch[:index].eq(3).to(:float32).unsqueeze(-1))
    ensemble.update_tensordict_priority(batch)
    chosen = to_a(ensemble.sample[:index].narrow(0, 100, 100)).tally
    assert_operator chosen[3], :>=, 99
  end

  def test_minari_dataset
    with_python do |directory|
      storage = D::Datasets.minari('test/dataset-v0', directory: directory)
      data = storage.get((0...5).to_a)
      assert_close [0, 1, 2, 10, 11].map(&:to_f), data[:observation, :position].select(1, 0)
      assert_close [1, 2, 3, 11, 12].map(&:to_f), data[:next, :observation, :position].select(1, 0)
      assert_close [1, 2, 3, 11, 12].map { |value| [value.to_f] }, data[:next, :reward]
      assert_equal [0, 0, 0, 1, 1], to_a(data[:episode])
      assert_equal [false, false, true, false, true], to_a(data[:next, :done].squeeze(-1))
      assert_equal [false, false, true, false, false], to_a(data[:next, :terminated].squeeze(-1))
      assert_equal %i[float32 int64], [data[:observation, :position].dtype, data[:action].dtype]
      assert_equal 5, D::Datasets.minari('any', directory: directory, python: 'missing-python').size
    end
  end

  def test_dataset_errors_leave_no_files
    with_python do |directory|
      error = assert_raises(D::Datasets::Error) { D::Datasets.minari('other', directory: directory) }
      assert_match(/other is not available/, error.message)
      assert_raises(D::Datasets::Error) { D::Datasets.minari('other', directory: directory, python: 'missing-python') }
      assert_raises(ArgumentError) { D::Datasets.d4rl('missing.hdf5', directory: directory) }
      refute_path_exists directory
      assert_equal 5, D::Datasets.minari('other', directory: directory, download: true).size
    end
  end

  def test_d4rl_dataset_skips_steps_without_the_next_state
    with_python do |directory|
      # Epizody: 0-2 zakończony, 3-5 ucięty, 6-7 przerwany końcem pliku.
      file = d4rl_file(directory, 'terminals=n == 2, timeouts=n == 5')
      data = D::Datasets.d4rl(file, directory: directory).get((0...6).to_a)
      assert_close [0, 1, 2, 3, 4, 6].map { |value| [value.to_f] }, data[:observation]
      assert_close [1, 2, 2, 4, 5, 7].map { |value| [value.to_f] }, data[:next, :observation]
      assert_equal [false, false, true, false, false, false], to_a(data[:next, :terminated].squeeze(-1))
      assert_equal [false, false, true, false, true, true], to_a(data[:next, :done].squeeze(-1))
      assert_equal [0, 0, 0, 1, 1, 2], to_a(data[:episode])
    end
  end

  def test_d4rl_dataset_with_next_observations
    with_python do |directory|
      file = d4rl_file(directory, 'terminals=n == 2, timeouts=n == 5, next_observations=n[:, None] + 0.5')
      data = D::Datasets.d4rl(file, directory: directory).get((0...8).to_a)
      assert_close data[:observation] + 0.5, data[:next, :observation]
      assert_equal([2, 5], (0...8).select { |row| data[:next, :done][row].item })
    end
  end

  def test_action_chunks_stay_within_episodes
    done = T.tensor([[false, true, false, false], [false] * 4]).unsqueeze(-1)
    action = T.arange(8).reshape([2, 4])
    data = TensorDict.new({ action: action, next: { done: done } }, [2, 4])
    chunks = D::ActionChunkTransform.new(3).call(data)
    assert_equal [[[0, 1, 1], [1, 1, 1], [2, 3, 3], [3, 3, 3]], [[4, 5, 6], [5, 6, 7], [6, 7, 7], [7, 7, 7]]],
                 to_a(chunks[:action_chunk])
    assert_equal [[false, false, true], [false, true, true]], to_a(chunks[:action_is_pad][0]).first(2)
  end

  private

  def steps(count)
    TensorDict.new({ observation: T.rand([count, 3]), next: { done: T.rand([count, 1]).gt(0.5) } }, [count])
  end

  def buffer(source)
    storage = D::ListStorage.new(10)
    D::ReplayBuffer.new(storage: storage).tap { |item| item.extend(steps(10).set(:source, T.full([10], source.to_f))) }
  end

  def in_directory(&) = Dir.mktmpdir(&)

  def d4rl_file(directory, entries)
    file = "#{directory}.npz"
    code = 'import numpy, sys; n = numpy.arange(8.0); numpy.savez(sys.argv[1], observations=n[:, None], ' \
           "actions=n[:, None], rewards=n, #{entries})"
    assert system('python3', '-c', code, file)
    file
  end

  # Podaje ścieżkę nieistniejącego katalogu; w Pythonie działają atrapy z test/fixtures/python.
  def with_python
    skip 'python3 with numpy is required' unless system('python3', '-c', 'import numpy', err: File::NULL)

    previous = ENV.fetch('PYTHONPATH', nil)
    ENV['PYTHONPATH'] = File.join(__dir__, 'fixtures', 'python')
    in_directory { |parent| yield File.join(parent, 'dataset') }
  ensure
    ENV['PYTHONPATH'] = previous
  end
end
