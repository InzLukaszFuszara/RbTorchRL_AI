# frozen_string_literal: true

require_relative 'test_helper'

class TensorDictTest < TorchTest
  def setup
    super
    @dict = TensorDict.new({ obs: T.arange(12, dtype: :float32).reshape([4, 3]),
                             next: { reward: T.ones([4, 1]), done: T.tensor([false, true, false, false]) } }, [4])
  end

  def test_get_and_set
    assert_equal [4, 1], @dict[:next, :reward].sizes
    assert_same @dict[:obs], @dict.get('obs')
    @dict[:extra, :deep, :value] = 2
    assert_equal [2, 2, 2, 2], to_a(@dict[:extra, :deep, :value])
    assert_equal [:obs, %i[next reward], %i[next done], %i[extra deep value]], @dict.leaf_keys
  end

  def test_missing_key
    error = assert_raises(KeyError) { @dict[:action] }
    assert_includes error.message, ':action'
    assert_nil @dict.get(:action, nil)
    assert_equal 5, @dict.get(:action) { 5 }
    refute @dict.key?(%i[obs reward])
  end

  def test_rejects_invalid_entries
    assert_raises(ArgumentError) { @dict[:bad] = T.zeros([3]) }
    assert_raises(KeyError) { @dict[:obs, :inner] = T.zeros([4]) }
    assert_raises(ArgumentError) { @dict[0, 1] }
  end

  def test_indexing
    assert_equal [], @dict[0].batch_size
    assert_equal [6.0, 7.0, 8.0], to_a(@dict[-2][:obs])
    assert_equal [2], @dict[1..2].batch_size
    assert_equal [1, 3], @dict[3..][:obs].sizes
    assert_equal [[9.0, 10.0, 11.0], [0.0, 1.0, 2.0]], to_a(@dict[[3, 0]][:obs])
    assert_equal [1], @dict[@dict[:next, :done]].batch_size
    assert_equal [2, 2], @dict[T.tensor([[0, 1], [2, 3]])].batch_size
    assert_raises(IndexError) { @dict[4] }
  end

  def test_index_assignment_changes_data_in_place
    @dict[1..2] = @dict[1..2].clone.zero_
    @dict[[3]] = @dict[[0]]
    assert_equal [[0.0, 1.0, 2.0], [0.0] * 3, [0.0] * 3, [0.0, 1.0, 2.0]], to_a(@dict[:obs])
  end

  def test_shapes
    grid = @dict.reshape(2, -1)
    assert_equal [2, 2], grid.batch_size
    assert_equal [2, 2, 3], grid[:obs].sizes
    assert_equal [2, 2], grid[:next].batch_size
    assert_equal grid.flatten, @dict
    assert_equal [4, 1], @dict.unsqueeze(-1).batch_size
    assert_equal [4], @dict.unsqueeze(1).squeeze(1).batch_size
    assert_equal to_a(grid[:obs].transpose(0, 1)), to_a(grid.transpose(0, 1)[:obs])
    assert_equal [5, 4, 3], @dict.expand(5, 4)[:obs].sizes
    assert_equal [3, 1], @dict.split(3).map(&:size)
    assert_equal 4, @dict.unbind.size
  end

  def test_stack_and_cat
    stacked = TensorDict.stack([@dict, @dict], 1)
    assert_equal [4, 2], stacked.batch_size
    assert_equal [4, 2, 1], stacked[:next, :reward].sizes
    assert_equal [8], TensorDict.cat([@dict, @dict]).batch_size
    assert_raises(KeyError) { TensorDict.stack([@dict, @dict.exclude(:obs)]) }
    assert_raises(ArgumentError) { TensorDict.stack([@dict, @dict[0..1]]) }
  end

  def test_select_exclude_rename
    assert_equal [%i[next reward]], @dict.select(%i[next reward]).leaf_keys
    assert_raises(KeyError) { @dict.select(:missing) }
    assert_empty @dict.select(:missing, strict: false)
    assert_equal [:obs, %i[next done]], @dict.exclude(%i[next reward]).leaf_keys
    assert @dict.key?(%i[next reward]), 'exclude must not change the source'
    assert_equal %i[next state], @dict.rename_key(:obs, :state).keys
  end

  def test_clone_and_update
    shallow = @dict.clone(recurse: false)
    deep = @dict.clone
    @dict[:obs].zero_
    assert_in_delta 0.0, shallow[:obs].sum.item
    assert_in_delta 66.0, deep[:obs].sum.item
    @dict.update(next: { action: T.zeros([4]) })
    assert_equal %i[reward done action], @dict[:next].keys
  end

  def test_apply
    doubled = @dict.select(:obs).apply { |tensor| tensor * 2 }
    assert_in_delta 132.0, doubled[:obs].sum.item
    named = @dict.named_apply { |key, tensor| tensor if key == %i[next done] }
    assert_equal [%i[next done]], named.leaf_keys
  end

  def test_save_and_load
    Dir.mktmpdir do |dir|
      path = File.join(dir, 'data.pt')
      @dict.save(path)
      restored = TensorDict.load(path)
      assert_equal @dict, restored
      assert_equal :bool, restored[:next, :done].dtype
    end
  end

  def test_scalar_values
    dict = TensorDict.new({ flag: false, count: 3, list: [1.5, 2.5] })
    assert_equal %i[bool int64 float32], dict.values.map(&:dtype)
  end
end
