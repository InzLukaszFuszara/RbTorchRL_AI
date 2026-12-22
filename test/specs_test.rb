# frozen_string_literal: true

require_relative 'test_helper'

class SpecsTest < TorchTest
  D = RbTorchRLAI::Data

  def specs
    [D::Unbounded.new(shape: [3]), D::Unbounded.new(shape: [2], dtype: :int64),
     D::Bounded.new(low: [-1.0, 0.0], high: [1.0, 5.0]), D::Bounded.new(low: 0, high: 3, shape: [2], dtype: :int64),
     D::Categorical.new(4), D::OneHot.new(4), D::MultiCategorical.new([2, 5]), D::MultiOneHot.new([2, 5]),
     D::Binary.new(shape: [3])]
  end

  def test_samples_belong_to_the_domain
    specs.each do |spec|
      sample = spec.rand([50])
      assert_equal [50] + spec.shape, sample.sizes, spec.inspect
      assert_equal spec.dtype, sample.dtype, spec.inspect
      assert_includes spec, sample
      assert_equal spec, spec.dup
      assert_equal [7] + spec.shape, spec.expand([7]).rand.sizes
    end
  end

  def test_projection
    bounded = D::Bounded.new(low: -1.0, high: 1.0, shape: [2])
    refute_includes bounded, T.tensor([3.0, 0.5])
    assert_equal [1.0, 0.5], to_a(bounded.project(T.tensor([3.0, 0.5])))
    assert_equal [false, true, false], to_a(D::OneHot.new(3).project(T.tensor([0.1, 0.9, 0.3])))
    assert_equal 3, D::Categorical.new(4).project(T.tensor(9)).item
    assert_equal [1, 4], to_a(D::MultiCategorical.new([2, 5]).project(T.tensor([7, 9])))
  end

  def test_integer_bounds_are_inclusive
    values = to_a(D::Bounded.new(low: 0, high: 2, shape: [], dtype: :int64).rand([300]))
    assert_equal [0, 1, 2], values.uniq.sort
  end

  def test_encode
    assert_equal [false, false, true], to_a(D::OneHot.new(3).encode(2))
    assert_equal 1, D::Categorical.new(3).encode(1).item
    assert_raises(ArgumentError) { D::Categorical.new(3).encode(3) }
  end

  def test_conversion_between_discrete_specs
    categorical = D::Categorical.new(3)
    one_hot = categorical.to_one_hot_spec
    assert_equal categorical, one_hot.to_categorical_spec
    assert_equal [2, 0], to_a(one_hot.to_categorical(categorical.to_one_hot(T.tensor([2, 0]))))
  end

  def test_invalid_arguments
    assert_raises(ArgumentError) { D::Bounded.new(low: 1.0, high: 0.0) }
    assert_raises(ArgumentError) { D::Categorical.new(0) }
    assert_raises(ArgumentError) { D::OneHot.new(3, shape: [4]) }
  end

  def test_composite
    spec = D::Composite.new({ obs: D::Unbounded.new(shape: [3]), agent: { action: D::Categorical.new(2) } })
    sample = spec.rand([4])
    assert_equal [4, 3], sample[:obs].sizes
    assert_includes spec, sample
    refute_includes spec, sample.exclude(:obs)
    assert_equal D::Categorical.new(2), spec[:agent, :action]
    assert_equal [:obs, %i[agent action]], spec.keys(nested: true, leaves: true)
    assert_equal [5], spec.expand([5]).zero.batch_size
    assert_equal spec, spec.clone
    assert_raises(KeyError) { spec[:missing] }
    assert_raises(ArgumentError) { D::Composite.new({ obs: D::Unbounded.new(shape: [3]) }, shape: [2]) }
  end

  def test_composite_projection
    spec = D::Composite.new({ action: D::Bounded.new(low: 0.0, high: 1.0, shape: [1]) })
    assert_equal [[1.0]], to_a(spec.project(TensorDict.new({ action: [[4.0]] }, [1]))[:action])
  end
end
