# frozen_string_literal: true

require_relative 'test_helper'

class TransformsTest < TorchTest
  def transformed(*transforms, batch_size: [2])
    Envs::TransformedEnv.new(Envs::CartPoleEnv.new(batch_size: batch_size, seed: 1), *transforms)
  end

  def test_specs_stay_consistent
    [Envs::DTypeCast.new(:float64), Envs::DoubleToFloat.new, Envs::UnsqueezeTransform.new(-1),
     Envs::ObservationNorm.new(loc: 1.0, scale: 2.0), Envs::CatFrames.new(3), Envs::RewardScaling.new(loc: 0, scale: 2),
     Envs::RewardClipping.new(max: 0.5), Envs::SignTransform.new, Envs::RewardSum.new, Envs::StepCounter.new,
     Envs::InitTracker.new, Envs::FrameSkip.new(2), Envs::VecNorm.new,
     Envs::RenameTransform.new(in_keys: [:observation], out_keys: [:state])].each do |transform|
      [[], [2]].each { |batch| assert Envs.check_env_specs(transformed(transform, batch_size: batch)), transform.class }
    end
  end

  def test_step_counter_truncates
    data = transformed(Envs::StepCounter.new(max_steps: 3)).rollout(5, break_when_any_done: false)
    assert_equal [[1, 2, 3, 1, 2]] * 2, to_a(data[:next, :step_count].squeeze(-1))
    assert_equal [false, false, true, false, false], to_a(data[:next, :truncated].squeeze(-1)[0])
    refute data[:next, :terminated].any.item
  end

  def test_reward_sum_and_init_tracker_follow_episodes
    data = transformed(Envs::StepCounter.new(max_steps: 2), Envs::RewardSum.new, Envs::InitTracker.new)
           .rollout(5, break_when_any_done: false)
    assert_equal [1.0, 2.0, 1.0, 2.0, 1.0], to_a(data[:next, :episode_reward].squeeze(-1)[1])
    assert_equal [true, false, true, false, true], to_a(data[:is_init].squeeze(-1)[0])
  end

  def test_cat_frames_restarts_history
    data = transformed(Envs::StepCounter.new(max_steps: 2), Envs::CatFrames.new(2)).rollout(3,
                                                                                            break_when_any_done: false)
    frames = data[:observation][0]
    assert_equal [3, 8], frames.sizes
    [0, 2].each { |step| assert_close frames[step].narrow(0, 0, 4), frames[step].narrow(0, 4, 4) }
    assert_close frames[0].narrow(0, 4, 4), frames[1].narrow(0, 0, 4)
  end

  def test_frame_skip_sums_rewards_and_stops_at_the_end
    env = transformed(Envs::FrameSkip.new(4))
    assert_equal [[4.0], [4.0]], to_a(env.rand_step[:next, :reward])
    state = env.reset.set(:state, [[0.0, 0.0, 0.0, 0.0], [2.39, 5.0, 0.0, 0.0]]).set(:action, [0, 1])
    following = env.step(state)[:next]
    assert_equal [[4.0], [1.0]], to_a(following[:reward])
    assert_equal [[false], [true]], to_a(following[:done])
  end

  def test_observation_norm_statistics
    env = transformed(Envs::ObservationNorm.new)
    assert_raises(RuntimeError) { env.reset }
    env.transform.transforms.first.init_stats(200)
    values = env.rollout(200, break_when_any_done: false)[:observation].flatten(0, 1)
    assert_operator values.std([0]).max.item, :<, 3
    assert_operator values.mean([0]).abs.max.item, :<, 1
  end

  def test_vec_norm_state
    env = transformed(Envs::VecNorm.new)
    env.rollout(50, break_when_any_done: false)
    norm = env.transform.transforms.first
    copy = Envs::VecNorm.new.load_state_dict(norm.state_dict)
    raw = TensorDict.new({ observation: T.ones([3, 4]) }, [3])
    assert_close norm.call(raw.clone)[:observation], copy.call(raw.clone)[:observation]
    count = norm.stats[:observation].weight.item
    norm.freeze_stats
    env.rollout(5)
    assert_in_delta count, norm.stats[:observation].weight.item
  end

  def test_cat_tensors
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new, Envs::UnsqueezeTransform.new(-1, in_keys: %i[th thdot],
                                                                                           out_keys: %i[a b]),
                                   Envs::CatTensors.new(in_keys: %i[a b], out_key: :vector))
    assert Envs.check_env_specs(env)
    assert_equal [2], env.reset[:vector].sizes
    refute env.reset.key?(:a)
  end

  def test_exclude_and_shape_transforms
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new, Envs::UnsqueezeTransform.new(-2),
                                   Envs::FlattenObservation.new(-2), Envs::UnsqueezeTransform.new(-1),
                                   Envs::SqueezeTransform.new(-1),
                                   Envs::RenameTransform.new(in_keys: [:th], out_keys: [:angle], create_copy: true))
    assert Envs.check_env_specs(env)
    assert_equal [3], env.reset[:observation].sizes
    assert_equal %i[b], Envs::ExcludeTransform.new(:a).call(TensorDict.new({ a: 1, b: 2 })).keys
  end

  def test_transform_works_on_samples
    dict = TensorDict.new({ reward: [[5.0], [-3.0]] }, [2])
    assert_equal [[1.0], [-1.0]], to_a(Envs::Compose.new(Envs::RewardScaling.new(loc: 0, scale: 0.5),
                                                         Envs::RewardClipping.new).call(dict)[:reward])
  end

  def test_append_transform
    env = transformed
    env.append_transform(Envs::StepCounter.new)
    assert env.reset.key?(:step_count)
    assert_includes env.inspect, 'StepCounter'
    assert_raises(ArgumentError) { Envs::StepCounter.new(max_steps: 0) }
  end
end
