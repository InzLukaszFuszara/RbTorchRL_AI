# frozen_string_literal: true

require_relative 'test_helper'
require_relative 'reference_network'

# Sieci, planer i strata TD-MPC2.
class TdMpc2Test < TorchTest
  include ReferenceNetwork

  DATA = Reference::DATA['td_mpc2']
  LATENT = 8
  BINS = 11
  SIZES = { latent_dim: LATENT, mlp_dim: 6 }.freeze

  def setup
    super
    @world_model = Modules::TdMpc2.world_model(observation_dim: 3, action_dim: 2, encoder_dim: 6, simnorm_dim: 4,
                                               num_bins: BINS, **SIZES)
    @policy = Modules::TdMpc2.policy(action_dim: 2, log_std_range: [-5.0, 1.0], **SIZES)
    @ensemble = Modules::TdMpc2.q_ensemble(action_dim: 2, num_q: 3, num_bins: BINS, vmin: -5.0, vmax: 5.0,
                                           dropout: 0.0, **SIZES)
  end

  def test_loss_matches_torchrl
    loss = reference_loss
    parts = @world_model.networks
    in_order { check_loss(loss, data, DATA, parts) }
    DATA['q_grads'].each_with_index do |grads, index|
      check_gradients([@ensemble.networks[index]], grads.transform_keys { |key| "0.#{key}" })
    end
    assert(@policy.parameters.all? { |parameter| parameter.grad.nil? })
    assert(@ensemble.target.parameters.none?(&:requires_grad))
  end

  def test_actor_loss_matches_torchrl
    loss = reference_loss
    losses = in_order do
      without_noise do
        loss.call(data)
        loss.actor_loss
      end
    end
    check_losses(losses, DATA['actor']['output'])
    loss.total(losses).backward
    check_gradients(@policy.networks, DATA['actor']['grads'])
    assert(loss.model_parameters.all? { |parameter| parameter.grad.nil? && parameter.requires_grad })
  end

  def test_planner_matches_torchrl
    reference_loss
    planner = planner(horizon: 3, discount: 0.9, num_samples: 12, num_elites: 5, num_pi_trajs: 4, iterations: 3)
    # W Pythonie wymiar czasu jest przed wymiarem planów.
    noise = DATA['planner']['noise'].map { |entry| Reference.tensor(entry).transpose(0, 1).unsqueeze(0) }
    dict = TensorDict.new(Reference.tensors(DATA['planner']['input']), [1])
    dict.set(:is_init, T.zeros([1, 1], dtype: :bool))
    result = in_order do
      without_noise(noise) do
        T.stub(:rand, ->(size, **) { T.full(size, 0.5) }) do
          Modules.with_exploration_type(:deterministic) { planner.call(dict) }
        end
      end
    end
    assert_close Reference.tensor(DATA['planner']['action']), result[:action], tolerance: 1e-4
    assert_close Reference.tensor(DATA['planner']['mean']), result[:next, :planner_mean], tolerance: 1e-4
  end

  def test_planner_starts_again_with_each_episode
    subject = planner(num_samples: 16, num_elites: 4, num_pi_trajs: 2)
    previous = T.arange(12).to(:float32).reshape([2, 3, 2])
    dict = TensorDict.new({ planner_mean: previous, is_init: T.tensor([[true], [false]]) }, [2])
    mean = subject.send(:start_mean, dict, T.zeros([2, 4]))
    assert_close T.zeros([3, 2]), mean.select(0, 0)
    assert_close [[8.0, 9.0], [10.0, 11.0], [0.0, 0.0]], mean.select(0, 1)
  end

  def test_planner_accepts_any_batch_and_keeps_the_training_mode
    subject = planner(num_samples: 16, num_elites: 4, num_pi_trajs: 2)
    @ensemble.train
    dict = TensorDict.new({ observation: T.rand([2, 5, 3]) }, [2, 5])
    assert_equal [2, 5, 2], subject.call(dict)[:action].sizes
    assert_operator dict[:action].abs.max.item, :<=, 1.0
    assert(@ensemble.networks.all?(&:is_training))
  end

  def test_wrong_arguments
    assert_raises(ArgumentError) { planner(num_samples: 4, num_elites: 5, num_pi_trajs: 0) }
    assert_raises(ArgumentError) { planner(num_samples: 4, num_elites: 2, num_pi_trajs: 5) }
    assert_raises(ArgumentError) { Modules::TdMpc2QEnsemble.new([nil]) }
    assert_raises(ArgumentError) { Modules::SimplicialNormalization.new(3).forward(T.ones([2, 8])) }
    loss = Objectives::TdMpc2Loss.new(@world_model, @policy, @ensemble, horizon: 4)
    assert_raises(ArgumentError) { loss.call(data) }
    assert_raises(ArgumentError) { Modules::SymlogTwoHot.new(vmin: 1.0, vmax: 0.0) }
  end

  def test_simplicial_normalization
    output = Modules::SimplicialNormalization.new(4).forward(T.randn([3, 8]) * 10)
    assert_close T.ones([3, 2]), output.reshape([3, 2, 4]).sum([-1])
  end

  def test_symlog_two_hot_round_trip
    codec = Modules::SymlogTwoHot.new
    values = T.tensor([[-30.0], [0.0], [0.7], [1200.0]])
    assert_close values, codec.decode(codec.encode(values).clamp_min(1e-30).log), tolerance: 1e-2
  end

  def test_target_networks_follow_the_online_ones
    loss = Objectives::TdMpc2Loss.new(@world_model, @policy, @ensemble)
    T::NoGradGuard.new { @ensemble.parameters.each { |parameter| parameter.add_(1.0) } }
    before = @ensemble.target.parameters.first.clone
    Objectives::SoftUpdate.new(loss, tau: 0.25).step
    assert_close before + 0.25, @ensemble.target.parameters.first
  end

  def test_policy_loss_scales_values_with_their_range
    loss = Objectives::TdMpc2Loss.new(@world_model, @policy, @ensemble, scale_tau: 0.5)
    values = T.linspace(0, 10, 11).reshape([11, 1, 1]).expand([11, 3, 1])
    scale = @ensemble.stub(:value, values) { loss.actor_loss(T.rand([11, 3, LATENT]))[:pi_scale] }
    # Rozstęp centyli to 9, a poprzednia skala 1 ma wagę 0.5.
    assert_close [5.0], scale
    copy = Objectives::TdMpc2Loss.new(@world_model, @policy, @ensemble)
    copy.load_state_dict(loss.state_dict)
    assert_close [5.0], copy.instance_variable_get(:@scale).scale
  end

  def test_dropout_works_only_in_online_networks
    ensemble = Modules::TdMpc2.q_ensemble(action_dim: 2, dropout: 0.5, **SIZES)
    weights = ensemble.parameters + ensemble.target.parameters
    T::NoGradGuard.new { weights.each { |weight| weight.copy_(T.randn(weight.sizes)) } }
    input = [T.rand([4, LATENT]), T.rand([4, 2])]
    online, target = %i[online target].map { |source| Array.new(2) { ensemble.logits(*input, source: source) } }
    refute_equal(*online.map { |logits| to_a(logits) })
    assert_equal(*target.map { |logits| to_a(logits) })
  end

  def test_world_model_parts
    dict = @world_model.call(TensorDict.new({ observation: T.rand([4, 3]), action: T.rand([4, 2]) }, [4]))
    assert_equal [4, LATENT], dict[:next, :latent].sizes
    assert_equal [4, BINS], dict[:next, :reward_logits].sizes
    copy = Modules.deep_copy(@world_model)
    assert_close dict[:latent], copy.encode(TensorDict.new({ observation: dict[:observation] }, [4]))[:latent]
    assert_raises(ArgumentError) { @world_model.decode(dict) }
  end

  private

  def data = TensorDict.new(Reference.tensors(DATA['input']), [4, 3])

  def planner(**options)
    Modules::TdMpc2Planner.new(@world_model, @policy, @ensemble, action_dim: 2, **options)
  end

  # Zamiast losowych sieci Q wybiera dwie pierwsze.
  def in_order(&) = T.stub(:randperm, ->(count, **) { T.arange(count) }, &)

  # Sieci mają jedną warstwę ukrytą, bo tak jest we wzorcu.
  def reference_loss
    joint = LATENT + 2
    encoder = shallow(3, LATENT, simnorm_dim: 4)
    dynamics = shallow(joint, LATENT, simnorm_dim: 4)
    parts = @world_model.modules.zip([encoder, dynamics, shallow(joint, BINS)]).map do |part, layers|
      Modules::TensorDictModule.new(layers, in_keys: part.in_keys, out_keys: part.out_keys)
    end
    @world_model = Modules::WorldModel.new(*parts)
    net = shallow(LATENT, 4)
    @policy = Modules::TensorDictModule.new(Modules::TdMpc2Policy.new(net, log_std_range: [-5.0, 1.0]),
                                            in_keys: @policy.in_keys, out_keys: @policy.out_keys)
    q_nets = Array.new(3) { shallow(joint, BINS) }
    load_parts([*@world_model.networks, net, *q_nets], DATA['weights'])
    @ensemble = Modules::TdMpc2QEnsemble.new(q_nets, codec: @ensemble.codec)
    T::NoGradGuard.new { @ensemble.target.parameters.each { |parameter| parameter.mul_(0.5) } }
    Objectives::TdMpc2Loss.new(@world_model, @policy, @ensemble, horizon: 3, discount: 0.9, rho: 0.7,
                                                                 entropy_coef: 0.1, scale_tau: 0.5)
  end

  def shallow(inputs, outputs, **options) = Modules::TdMpc2.network(inputs, [6], outputs, **options)
end
