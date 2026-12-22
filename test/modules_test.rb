# frozen_string_literal: true

require_relative 'test_helper'

class ModulesTest < TorchTest
  D = RbTorchRLAI::Data

  # Sieć użytkownika bez informacji o tym, jak ją odtworzyć.
  class Plain < T::Nn::Module
    def initialize
      super('Plain')
      @layer = register_module('layer', T::Nn::LinearImpl.new(2, 2))
    end

    def forward(input) = @layer.forward(input)
  end

  class Copyable < Plain
    extend Modules::Rebuildable
  end

  def mlp(inputs = 3, outputs = 2, **options)
    Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [8], **options)
  end

  def test_mlp
    assert_equal [5, 2], mlp.forward(T.zeros([5, 3])).sizes
    assert_equal [5, 2, 4], mlp(3, [2, 4]).forward(T.zeros([5, 3])).sizes
    assert_equal [5, 2], mlp.forward(T.zeros([5, 1]), T.zeros([5, 2])).sizes
    assert_equal 8, Modules::MLP.new(in_features: 3, out_features: 1, num_cells: 16).parameters.size
    assert_operator mlp(activate_last_layer: true).forward(T.full([1, 3], 1e3)).abs.max.item, :<=, 1
    assert_raises(ArgumentError) { mlp(activation: :magic) }
  end

  def test_conv_net
    network = Modules::ConvNet.new(in_channels: 4)
    output = network.forward(T.zeros([2, 3, 4, 84, 84]))
    assert_equal [2, 3, 3136], output.sizes
    assert_equal 3136, network.output_size([4, 84, 84])
  end

  def test_dueling_network_separates_value_and_advantage
    network = Modules::DuelingMLP.new(in_features: 3, out_features: 4)
    assert_equal [5, 4], network.forward(T.zeros([5, 3])).sizes
  end

  def test_noisy_linear
    layer = Modules::NoisyLinear.new(4, 2)
    input = T.ones([1, 4])
    first = layer.forward(input)
    assert_close first.detach, layer.forward(input)
    layer.reset_noise
    refute T.equal(first, layer.forward(input))
    layer.eval
    assert_close (layer.named_parameters.to_h.find { |name, _| name.to_s == 'weight_mu' }.last.sum([1]) +
                  layer.named_parameters.to_h.find { |name, _| name.to_s == 'bias_mu' }.last).detach.unsqueeze(0),
                 layer.forward(input)
  end

  def test_sequential_accepts_ruby_modules
    network = Modules::Sequential.new(mlp(3, 4), Modules::NormalParamExtractor.new)
    loc, scale = network.forward(T.randn([5, 3]))
    assert_equal [[5, 2], [5, 2]], [loc.sizes, scale.sizes]
    assert_operator scale.min.item, :>, 0
    copy = Modules.deep_copy(network)
    assert_close network.forward(T.ones([1, 3])).first.detach, copy.forward(T.ones([1, 3])).first
    T::NoGradGuard.new { copy.parameters.each(&:zero_) }
    assert_operator network.parameters.first.abs.sum.item, :>, 0
  end

  def test_deep_copy_of_user_networks
    copy = Modules.deep_copy(Copyable.new)
    assert_instance_of Copyable, copy
    error = assert_raises(ArgumentError) { Modules.deep_copy(Plain.new) }
    assert_includes error.message, 'Rebuildable'
  end

  def test_tensordict_modules
    first = Modules::TensorDictModule.new(mlp(3, 2), in_keys: [:observation], out_keys: [:hidden])
    second = Modules::TensorDictModule.new(->(hidden, scale) { [hidden * scale, scale] }, in_keys: %i[hidden scale],
                                                                                          out_keys: [%i[a b], :c])
    chain = Modules::TensorDictSequential.new(first, second)
    assert_equal %i[observation scale], chain.in_keys
    result = chain.call(TensorDict.new({ observation: T.ones([4, 3]), scale: T.zeros([4, 1]) }, [4]))
    assert_in_delta 0.0, result[:a, :b].abs.sum.item
    assert_equal 4, chain.parameters.size
    wrong = Modules::TensorDictModule.new(->(value) { value }, in_keys: [:c], out_keys: %i[d e])
    assert_raises(ArgumentError) { wrong.call(result) }
  end

  def test_q_value_actor_with_mask
    values = T.tensor([[1.0, 5.0, 3.0]])
    actor = Modules::QValueActor.new(->(_) { values }, spec: D::OneHot.new(3), action_mask_key: :mask)
    result = actor.call(TensorDict.new({ observation: [[0.0]], mask: [[true, false, true]] }, [1]))
    assert_equal [[false, false, true]], to_a(result[:action])
    assert_equal [[3.0]], to_a(result[:chosen_action_value])
    assert_raises(ArgumentError) { Modules::QValueActor.new(->(_) { values }) }
  end

  def test_actor_projects_to_the_spec
    actor = Modules::Actor.new(->(input) { input * 10 }, spec: D::Bounded.new(low: -1.0, high: 1.0, shape: [1]))
    assert_equal [[1.0]], to_a(actor.call(TensorDict.new({ observation: [[3.0]] }, [1]))[:action])
  end

  def test_exploration_type
    parameters = Modules::TensorDictModule.new(->(input) { [input, input.exp] }, in_keys: [:observation],
                                                                                 out_keys: %i[loc scale])
    actor = Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale],
                                                        distribution_class: Distributions::IndependentNormal)
    dict = TensorDict.new({ observation: T.ones([4, 2]) }, [4])
    Modules.with_exploration_type(:deterministic) { assert_close dict[:observation], actor.call(dict.clone)[:action] }
    refute T.equal(dict[:observation], actor.call(dict.clone)[:action])
    assert_raises(ArgumentError) { Modules.with_exploration_type(:magic) { nil } }
  end

  def test_epsilon_greedy
    module_ = Modules::EGreedyModule.new(spec: D::Categorical.new(4), eps_init: 1.0, eps_end: 0.2,
                                         annealing_num_steps: 10)
    dict = TensorDict.new({ action: T.zeros([1000], dtype: :int64) }, [1000])
    assert_in_delta 750, to_a(module_.call(dict.clone)[:action]).count(&:positive?), 60
    module_.step(5)
    assert_in_delta 0.6, module_.eps
    module_.step(50)
    assert_in_delta 0.2, module_.eps
    Modules.with_exploration_type(:deterministic) { assert_equal dict, module_.call(dict.clone) }
  end

  def test_gaussian_noise_respects_the_spec
    spec = D::Bounded.new(low: -1.0, high: 1.0, shape: [2])
    noise = Modules::AdditiveGaussianModule.new(spec: spec, sigma_init: 2.0)
    action = noise.call(TensorDict.new({ action: T.zeros([500, 2]) }, [500]))[:action]
    assert_includes spec, action
    assert_operator action.std.item, :>, 0.5
  end

  def test_ornstein_uhlenbeck_noise_is_correlated
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [50], seed: 0), Envs::InitTracker.new)
    noise = Modules::OrnsteinUhlenbeckModule.new(spec: env.action_spec, eps_init: 1.0)
    actor = Modules::Actor.new(->(observation) { observation.narrow(-1, 0, 1) * 0 })
    actions = env.rollout(40, policy: Modules::TensorDictSequential.new(actor, noise))[:action].squeeze(-1)
    first = actions.narrow(1, 20, 19)
    second = actions.narrow(1, 21, 19)
    assert_operator (first * second).mean.item, :>, first.square.mean.item * 0.5
  end

  def test_random_policy
    spec = D::Categorical.new(3)
    assert_includes spec, Modules::RandomPolicy.new(spec).call(TensorDict.new({}, []))[:action]
  end

  def test_state_dict
    source, copy = Array.new(2) { Modules::ValueOperator.new(mlp(3, 1)) }
    copy.load_state_dict(source.state_dict)
    source.parameters.zip(copy.parameters) { |expected, actual| assert_close expected.detach, actual }
    source.eval
    refute source.network.is_training
  end
end

class DistributionsTest < TorchTest
  def test_tanh_normal_stays_in_bounds
    distribution = Distributions::TanhNormal.new(loc: T.full([1000, 1], 3.0), scale: T.full([1000, 1], 4.0), low: -2.0,
                                                 high: 1.0)
    sample, log_prob = distribution.rsample_and_log_prob
    assert_operator sample.max.item, :<=, 1.0
    assert_operator sample.min.item, :>=, -2.0
    assert log_prob.isfinite.all.item
    assert distribution.log_prob(sample).isfinite.all.item
  end

  # Całka gęstości po przedziale wynosi 1.
  def test_tanh_normal_density_integrates_to_one
    grid = T.linspace(-1.999, 0.999, 4000).unsqueeze(-1)
    distribution = Distributions::TanhNormal.new(loc: T.full([4000, 1], 0.3), scale: T.full([4000, 1], 0.6), low: -2.0,
                                                 high: 1.0)
    assert_in_delta 1.0, distribution.log_prob(grid).exp.sum.item * (2.998 / 3999), 1e-2
  end

  def test_masked_categorical_never_samples_forbidden_values
    mask = T.tensor([true, false, true])
    distribution = Distributions::Categorical.new(logits: T.zeros([3]), mask: mask)
    assert_equal [0, 2], to_a(distribution.sample([200])).uniq.sort
    assert_in_delta Math.log(2), distribution.entropy.item, 1e-5
    assert_in_delta 0.0, Distributions.kl_divergence(distribution, distribution).item, 1e-6
  end

  def test_one_hot_categorical
    distribution = Distributions::OneHotCategorical.new(probs: T.tensor([[0.2, 0.8]]))
    assert_equal [10, 1, 2], distribution.sample([10]).sizes
    assert_equal [[false, true]], to_a(distribution.mode)
    assert_in_delta Math.log(0.8), distribution.log_prob(distribution.mode).item, 1e-5
    assert_raises(ArgumentError) { Distributions::Categorical.new }
  end

  def test_delta
    distribution = Distributions::Delta.new(param: T.ones([2, 1]))
    assert_equal [Float::INFINITY, -Float::INFINITY], to_a(distribution.log_prob(T.tensor([[1.0], [2.0]])))
  end

  def test_monte_carlo_entropy
    distribution = Distributions::TanhNormal.new(loc: T.zeros([1]), scale: T.full([1], 0.01))
    normal = Distributions::IndependentNormal.new(loc: T.zeros([1]), scale: T.full([1], 0.01))
    assert_in_delta normal.entropy.item, distribution.entropy_estimate(2000).item, 0.1
  end
end
