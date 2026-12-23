# frozen_string_literal: true

require_relative 'test_helper'

# Transformacje obrazów, akcji, nagród i epizodów oraz gry z wersji 0.4.0.
class ImageActionTransformsTest < TorchTest
  D = RbTorchRLAI::Data
  IMAGES = Reference::DATA.fetch('images')
  ACTIONS = Reference::DATA.fetch('actions')

  def transformed(*transforms, env: Envs::CartPoleEnv.new(batch_size: [2], seed: 1))
    Envs::TransformedEnv.new(env, *transforms)
  end

  def catch_env(*transforms, **options)
    transformed(*transforms, env: Envs::CatchEnv.new(batch_size: [2], seed: 0, **options))
  end

  def test_image_transforms_match_torchrl
    image = Reference.tensor(IMAGES['input'])
    tensor = apply(Envs::ToTensorImage.new, image)
    actual = { to_tensor: tensor, gray: apply(Envs::GrayScale.new, tensor),
               permute: apply(Envs::PermuteTransform.new([-2, -1, -3]), image),
               crop: apply(Envs::Crop.new(4, 5, top: 2, left: 3), tensor),
               center_crop: apply(Envs::CenterCrop.new(4, 5), tensor),
               resize_uint8: apply(Envs::Resize.new(5, 7), image.permute([0, 3, 1, 2])),
               enlarge: apply(Envs::Resize.new(13, 16), tensor) }
    Envs::Resize::MODES.each do |mode|
      actual[:"resize_#{mode}"] = apply(Envs::Resize.new(5, 7, interpolation: mode), tensor)
    end
    assert_equal IMAGES['output'].keys.map(&:to_sym).sort, actual.keys.sort
    IMAGES['output'].each do |key, entry|
      assert_close Reference.tensor(entry), actual[key.to_sym], key
      assert_equal entry['dtype'].to_sym, actual[key.to_sym].dtype, key
    end
  end

  def test_action_transforms_match_torchrl
    %i[median low high].each do |sampling|
      env = transformed(Envs::ActionDiscretizer.new(5, sampling: sampling), env: Envs::PendulumEnv.new)
      assert_kind_of D::MultiCategorical, env.action_spec
      actual = T.cat(Array.new(5) { |index| inverse(env, [index]) }, 0)
      assert_close ACTIONS["discrete_#{sampling}"], actual
    end
    { 'scaled' => true, 'scaled_unit' => false }.each do |name, normal|
      env = transformed(Envs::ActionScaling.new(standard_normal: normal), env: Envs::PendulumEnv.new)
      assert_close ACTIONS[name], T.cat([0.0, 0.25, 1.0].map { |value| inverse(env, [value]) }, 0)
    end
  end

  def test_tic_tac_toe_matches_torchrl
    Reference::DATA['tic_tac_toe'].each do |game|
      env = Envs::TicTacToeEnv.new
      state = env.reset
      game['actions'].zip(game['steps']) do |action, expected|
        following = env.step(state.set(:action, action)).get(:next)
        actual = { 'board' => following[:board].flatten, 'mask' => following[:mask] }.transform_values { |v| to_a(v) }
        %w[turn done reward].each { |key| actual[key] = following[key.to_sym].item }
        assert_equal expected, actual
        state = Envs.step_mdp(state)
      end
    end
  end

  def test_specs_stay_consistent
    [[Envs::ToTensorImage.new], [Envs::PermuteTransform.new([-1, -3, -2])], [Envs::ActionMask.new],
     [Envs::ToTensorImage.new, Envs::Resize.new(8, 6), Envs::GrayScale.new, Envs::Crop.new(4),
      Envs::CatFrames.new(2, dim: -3, in_keys: [:pixels])],
     [Envs::BinarizeReward.new], [Envs::TargetReturn.new(3.0)],
     [Envs::ClipTransform.new(low: -0.5, in_keys: [:reward])],
     [Envs::ClipTransform.new(low: -0.5, high: 0.5, in_keys: [:reward])], [Envs::FiniteTensorDictCheck.new],
     [Envs::SelectTransform.new(:ball, :paddle)], [Envs::TrajCounter.new], [Envs::EndOfLifeTransform.new { [1, 1] }],
     [Envs::StepCounter.new, Envs::RandomTruncationTransform.new(2, 5, prob: 0.5)]].each do |transforms|
      assert Envs.check_env_specs(catch_env(*transforms), steps: 25), transforms.map(&:class)
    end
  end

  def test_games_match_their_specs
    [[], [3]].each do |batch|
      [Envs::TicTacToeEnv.new(batch_size: batch), Envs::TicTacToeEnv.new(batch_size: batch, single_player: true),
       Envs::CatchEnv.new(batch_size: batch)].each { |env| assert Envs.check_env_specs(env, steps: 30) }
    end
  end

  def test_tic_tac_toe_against_random_player
    data = Envs::TicTacToeEnv.new(batch_size: [64], single_player: true).rollout(9, break_when_any_done: false)
    running = ~data.get(%i[next done])
    assert_equal 0, data.get(%i[next turn]).masked_select(running).sum.item
    rewards = to_a(data.get(%i[next reward])).flatten
    assert_equal [-1.0, 0.0, 1.0], rewards.uniq.sort
    own, other = [1, 0].map { |value| data.get(:board).eq(value).flatten(-2, -1).sum([-1]) }
    assert T.equal(own, other), 'the agent always moves with equal numbers of marks on the board'
  end

  def test_catch_dynamics_and_image
    env = Envs::CatchEnv.new(rows: 3, columns: 3, cell: 2)
    state = env.reset.set(:ball, [0, 0]).set(:paddle, T.tensor(1)).set(:action, 0)
    first = env.step(state).get(:next)
    assert_equal [[1, 0], 0, [0.0], [false]],
                 [to_a(first[:ball]), first[:paddle].item, to_a(first[:reward]), to_a(first[:done])]
    pixels = first[:pixels]
    assert_equal [6, 6, 3], pixels.sizes
    assert_equal [4 * 255, 4 * 255, 0], to_a(pixels.to(:int64).sum([0, 1]))
    assert_equal [255, 255, 0, 255, 0],
                 [pixels[2][0][0], pixels[3][1][0], pixels[2][2][0], pixels[4][1][1], pixels[1][0][0]].map(&:item)
    { 1 => 1.0, 2 => -1.0 }.each do |action, reward|
      last = env.step(Envs.step_mdp(state).set(:action, action)).get(:next)
      assert_equal [[reward], [true]], [to_a(last[:reward]), to_a(last[:done])]
    end
  end

  def test_masked_random_actions
    mask = T.tensor([[true, false, false, false, true], [false, true, true, false, false]])
    { D::Categorical.new(5, shape: [2]) => ->(action) { action },
      D::OneHot.new(5, shape: [2, 5]) => ->(action) { action.to(:int64).argmax(-1) } }.each do |spec, index|
      drawn = T.stack(Array.new(60) { index.call(spec.masked_rand(mask)) }, 0)
      assert_equal([[0, 4], [1, 2]], drawn.unbind(1).map { |column| to_a(column).uniq.sort })
    end
    multi = Array.new(40) { to_a(D::MultiCategorical.new([2, 3]).masked_rand(mask[0])) }
    assert_equal [[0, 2]], multi.uniq
    assert_equal [true, false, false, false, true], to_a(D::MultiOneHot.new([2, 3]).masked_rand(mask[0]))
    assert_raises(ArgumentError) { D::Categorical.new(2).masked_rand(T.tensor([false, false])) }
  end

  def test_action_mask_reaches_every_random_action
    base = Envs::TicTacToeEnv.new(batch_size: [8])
    renamed = transformed(Envs::RenameTransform.new(in_keys: [:mask], out_keys: [:allowed]),
                          Envs::ActionMask.new(mask_key: :allowed), env: base)
    serial = Envs::SerialEnv.new(3) { Envs::TicTacToeEnv.new }
    { base => :mask, renamed => :allowed, serial => :mask }.each do |env, key|
      data = env.rollout(20, break_when_any_done: false)
      assert data.get(key).gather(-1, data.get(:action).unsqueeze(-1)).all.item
    end
    greedy = Modules::EGreedyModule.new(spec: base.action_spec, eps_end: 1.0, action_mask_key: :mask)
    policy = ->(dict) { greedy.call(dict.set(:action, dict.get(:mask).to(:int64).argmax(-1))) }
    data = base.rollout(20, policy: policy, break_when_any_done: false)
    assert data.get(:mask).gather(-1, data.get(:action).unsqueeze(-1)).all.item
    assert_raises(ArgumentError) { transformed(Envs::ActionMask.new, env: Envs::PendulumEnv.new) }
  end

  def test_discretizer_variants
    low = T.tensor([-1.0, 0.0])
    spec = D::Bounded.new(low: low, high: T.tensor([1.0, 4.0]))
    source = Struct.new(:actions) do
      def reset(**) = [0.0]
      def step(action) = [[0.0], 0.0, (actions << action).nil?, false, {}]
    end.new([])
    env = Envs::GymLikeEnv.new(source, observation_spec: D::Unbounded.new, action_spec: spec)
    wrapped = transformed(Envs::ActionDiscretizer.new([2, 4], one_hot: true), env: env)
    assert_equal D::MultiOneHot.new([2, 4]), wrapped.action_spec
    wrapped.step(wrapped.reset.set(:action, [false, true, false, false, true, false]))
    assert_equal [0.5, 2.5], source.actions.last
    random = transformed(Envs::ActionDiscretizer.new(2, sampling: :random), env: env)
    10.times { random.step(random.reset.set(:action, [0, 1])) }
    drawn = source.actions.last(10).transpose
    assert(drawn[0].all? { |value| value.between?(-1, 0) } && drawn[1].all? { |value| value.between?(2, 4) })
    assert_operator drawn[0].uniq.size, :>, 5
    assert_raises(ArgumentError) { transformed(Envs::ActionDiscretizer.new(2)) }
    assert_raises(ArgumentError) { Envs::ActionDiscretizer.new(2, sampling: :middle) }
  end

  def test_action_scaling_in_both_directions
    scaling = Envs::ActionScaling.new(loc: 1.0, scale: 2.0)
    dict = TensorDict.new({ action: T.tensor([3.0, -1.0]) })
    assert_close [1.0, -1.0], scaling.call(dict).get(:action)
    assert_close [3.0, -1.0], scaling.inverse(dict).get(:action)
    assert_raises(RuntimeError) { Envs::ActionScaling.new.call(dict) }
    assert_raises(ArgumentError) { Envs::ActionScaling.new(loc: 1.0) }
    env = transformed(Envs::ActionScaling.new, env: Envs::PendulumEnv.new(batch_size: [3]))
    assert_equal [-1.0, 1.0], [env.action_spec.low.min.item, env.action_spec.high.max.item]
    assert Envs.check_env_specs(env)
  end

  def test_reward_transforms
    data = catch_env(Envs::TargetReturn.new(5.0), Envs::BinarizeReward.new).rollout(9)
    final = catch_env(Envs::TargetReturn.new(5.0)).rollout(9)
    assert_close final.get(:target_return).select(1, 8) - final.get(%i[next reward]).select(1, 8),
                 final.get(%i[next target_return]).select(1, 8)
    assert_empty to_a(data.get(%i[next reward])).flatten.uniq - [0.0, 1.0]
    assert_raises(ArgumentError) { Envs::TargetReturn.new(1.0, mode: :other) }

    dict = TensorDict.new({ next: { reward: [[1.0], [2.0], [4.0]], done: [[false], [true], [true]] } }, [3])
    result = Envs::Reward2GoTransform.new(gamma: 0.5, out_keys: [:reward_to_go]).call(dict)
    assert_close [[2.0], [2.0], [4.0]], result.get(:reward_to_go)
    assert_raises(ArgumentError) { transformed(Envs::Reward2GoTransform.new) }
    dict.get(%i[next done]).zero_
    assert_raises(ArgumentError) { Envs::Reward2GoTransform.new.call(dict) }
  end

  def test_clip_and_finite_check
    env = transformed(Envs::ClipTransform.new(low: -0.01, high: 0.01, in_keys: [:observation], in_keys_inv: [:action]))
    assert_operator env.rollout(5).get(:observation).abs.max.item, :<=, 0.01
    assert_close [0.01, -0.01], env.transform.inverse(TensorDict.new({ action: [5.0, -5.0] })).get(:action)
    assert_raises(ArgumentError) { Envs::ClipTransform.new }
    assert_raises(ArgumentError) { Envs::ClipTransform.new(low: 1, high: 1) }
    check = Envs::FiniteTensorDictCheck.new
    assert check.call(TensorDict.new({ x: [1.0], n: 3 }))
    assert_raises(FloatDomainError) { check.call(TensorDict.new({ next: { x: [Float::NAN] } })) }
  end

  def test_trajectory_counter_numbers_episodes
    env = transformed(Envs::StepCounter.new(max_steps: 2), Envs::TrajCounter.new)
    data = env.rollout(5, break_when_any_done: false)
    assert_equal [[0, 0, 2, 2, 4], [1, 1, 3, 3, 5]], to_a(data.get(:traj_count).squeeze(-1))
  end

  def test_random_truncation_spreads_episode_ends
    env = transformed(Envs::StepCounter.new, Envs::RandomTruncationTransform.new(3, 6, prob: 1.0),
                      env: Envs::CatchEnv.new(rows: 50, batch_size: [40]))
    data = env.rollout(30, break_when_any_done: false)
    lengths = data.get(%i[next step_count]).masked_select(data.get(%i[next truncated]))
    assert_operator to_a(lengths).max, :<=, 6
    first = to_a(data.get(%i[next truncated]).squeeze(-1)).map { |row| row.index(true) + 1 }
    assert_equal (1..6).to_a, first.uniq.sort
    later = to_a(data.get(%i[next truncated]).squeeze(-1)).flat_map do |row|
      ends = row.each_index.select { |i| row[i] }
      ends.each_cons(2).map do |a, b|
        b - a
      end
    end
    assert_equal [3, 4, 5, 6], later.uniq.sort
    assert_raises(ArgumentError) { transformed(Envs::RandomTruncationTransform.new(1, 2)) }
    assert_raises(ArgumentError) { Envs::RandomTruncationTransform.new(3, 2) }
  end

  def test_noop_reset
    env = transformed(Envs::NoopResetEnv.new(3, random: false), Envs::StepCounter.new, env: Envs::CatchEnv.new)
    fresh = env.reset
    assert_equal [3, 0], [fresh.get(:ball)[0].item, fresh.get(:step_count).item]
    refute fresh.key?(:reward)
    assert Envs.check_env_specs(env, steps: 20)
    assert_raises(RuntimeError) { transformed(Envs::NoopResetEnv.new(20, random: false), env: Envs::CatchEnv.new).reset }
    assert_raises(ArgumentError) { transformed(Envs::NoopResetEnv.new(2)) }
    assert_raises(ArgumentError) { transformed(Envs::StepCounter.new, Envs::NoopResetEnv.new(2), env: Envs::CatchEnv.new).reset }
  end

  def test_end_of_life
    lives = [3, 3, 2, 2]
    env = transformed(Envs::EndOfLifeTransform.new { lives.shift }, env: Envs::CatchEnv.new)
    data = env.rollout(3)
    assert_equal [false, true, false], to_a(data.get(%i[next end_of_life]).squeeze(-1))
    assert_equal [3, 2, 2], to_a(data.get(%i[next lives]))
    refute data.get(%i[next done]).any.item
    assert_raises(ArgumentError) { Envs::EndOfLifeTransform.new }
  end

  def test_invalid_image_arguments
    image = T.zeros([3, 4, 4])
    assert_raises(ArgumentError) { apply(Envs::Crop.new(3, top: 2), image) }
    assert_raises(ArgumentError) { apply(Envs::CenterCrop.new(5), image) }
    assert_raises(ArgumentError) { apply(Envs::GrayScale.new, T.zeros([2, 4, 4])) }
    assert_raises(ArgumentError) { Envs::Resize.new(2, interpolation: :cubic) }
    assert_raises(ArgumentError) { Envs::PermuteTransform.new([0, 1]) }
  end

  private

  def apply(transform, image)
    transform.call(TensorDict.new({ pixels: image })).get(:pixels)
  end

  def inverse(env, action)
    env.transform.inverse(TensorDict.new({ action: T.tensor(action) })).get(:action)
  end
end
