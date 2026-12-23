# frozen_string_literal: true

require_relative 'test_helper'
require_relative 'reference_network'

# Sieci i straty Dreamer V3.
class DreamerV3Test < TorchTest
  include ReferenceNetwork

  D = RbTorchRLAI::Data
  DATA = Reference::DATA['dreamer_v3']
  STATE = 12
  BELIEF = 8
  BINS = 7
  SIZES = { hidden_dim: 6, rnn_hidden_dim: BELIEF, num_categoricals: 3, num_classes: 4 }.freeze
  LATENT = [%i[next state], %i[next belief]].freeze

  def test_symlog_and_symexp_are_inverse
    values = T.tensor([-50.0, -1.0, 0.0, 0.5, 200.0])
    assert_close [-Math.log(51), -Math.log(2), 0.0, Math.log(1.5), Math.log(201)], Modules.symlog(values)
    assert_close values, Modules.symexp(Modules.symlog(values)), tolerance: 1e-3
  end

  def test_two_hot_matches_torchrl
    reference = DATA['two_hot']
    values = Reference.tensor(reference['values'])
    [7, 8].each do |size|
      codec = Modules::SymExpTwoHot.new(size)
      expected = Reference.tensors(reference[size.to_s])
      logits = Reference.tensor(reference['logits']).narrow(-1, 0, size)
      relative = ->(tensor) { Modules.symlog(tensor) }
      assert_close relative.call(expected[:bins]), relative.call(codec.bins)
      assert_close expected[:encoded], codec.encode(values)
      assert_close relative.call(expected[:decoded]), relative.call(codec.decode(logits))
      assert_close expected[:loss], codec.loss(logits, values).squeeze(-1)
    end
    assert_raises(ArgumentError) { Modules::SymExpTwoHot.new.loss(T.zeros([2, 255]), T.zeros([2])) }
  end

  def test_equal_weights_decode_to_zero
    assert_equal [[0.0]], to_a(Modules::SymExpTwoHot.new.decode(T.zeros([1, 255])))
  end

  def test_percentile_norm
    norm = Modules::PercentileValueNorm.new(rate: 0.5, quantiles: [0.25, 0.75], center: true)
    norm.update(T.arange(5).to(:float32).unsqueeze(-1))
    assert_close [0.5], norm.low
    assert_close [1.5], norm.high
    assert_close [[1.0]], norm.normalize(T.tensor([[1.5]]))
    copy = Modules::PercentileValueNorm.new.load_state_dict(norm.state_dict)
    assert_close norm.scale, copy.scale
    assert_raises(ArgumentError) { Modules::PercentileValueNorm.new(quantiles: [0.9, 0.1]) }
  end

  def test_block_linear_keeps_blocks_independent
    layer = Modules::BlockLinear.new(4, 6, 2)
    input = T.ones([1, 4])
    changed = T.tensor([[1.0, 1.0, 5.0, 5.0]])
    difference = to_a((layer.forward(changed) - layer.forward(input)).abs).first
    assert_equal [0.0] * 3, difference.first(3)
    assert_operator difference.last(3).min, :>, 0
    assert_raises(ArgumentError) { Modules::BlockLinear.new(4, 5, 2) }
  end

  def test_states_are_one_hot_vectors
    prior = Modules::RSSMPriorV3.new(action_dim: 2, unimix: 0.01, **SIZES)
    logits, state, belief = prior.forward(T.zeros([5, STATE]), T.zeros([5, BELIEF]), T.ones([5, 2]))
    assert_equal [[5, 3, 4], [5, BELIEF]], [logits.sizes, belief.sizes]
    assert_close T.ones([5, 3]), state.reshape([5, 3, 4]).sum([-1])
    assert_close T.ones([5, 3]), state.reshape([5, 3, 4]).amax([-1])
    (state * T.rand([5, STATE])).sum.backward
    assert_operator prior.parameters.last.grad.abs.sum.item, :>, 0
    assert_raises(ArgumentError) { Modules::RSSMPriorV3.new(action_dim: 2, recurrent_model: :lstm) }
    assert_raises(ArgumentError) { Modules::RSSMPriorV3.new(action_dim: 2, unimix: 1.0) }
  end

  def test_sampling_follows_the_probabilities
    logits = T.tensor([0.1, 0.6, 0.3]).log.expand([20_000, 1, 3])
    assert_close [0.1, 0.6, 0.3], Modules::CategoricalState.sample(logits, 0.0).mean([0]).squeeze(0), tolerance: 0.02
  end

  def test_state_estimator_matches_torchrl
    reference = DATA['estimator']
    parts = [Modules::RSSMPriorV3.new(action_dim: 2, recurrent_model: :block_gru, num_blocks: 2, **SIZES),
             Modules::RSSMPosteriorV3.new(obs_embed_dim: 5, **SIZES)]
    load_parts(parts, reference['weights'])
    dict = TensorDict.new(Reference.tensors(reference['input']), [2])
    with_middle_samples { Modules::RSSMStateEstimatorV3.new(*parts).call(dict) }
    Reference.tensors(reference['output']).each { |key, value| assert_close value, dict[key], key }
  end

  def test_model_losses_match_torchrl
    [['model', :block_gru, { kl_mode: :separate, lambda_continue: 0.5, continue_target_scale: 0.9, unimix: 0.01,
                             free_bits: 0.01, lambda_representation: 0.2 }],
     ['model_gru', :gru, { reward_two_hot: false, global_average: true, reco_loss: :l1, reco_symlog: false,
                           free_bits: 0.001, lambda_kl: 0.5 }]].each do |name, recurrent, options|
      model, parts = world_model(recurrent, reward_two_hot: options.fetch(:reward_two_hot, true))
      load_parts(parts, DATA[name]['weights'])
      loss = Objectives::DreamerV3ModelLoss.new(model, reconstructions: { observation: :reco }, num_reward_bins: BINS,
                                                       **options)
      with_middle_samples { check_loss(loss, data, DATA[name], parts) }
      Reference.tensors(DATA[name]['latents']).each do |key, value|
        assert_close value, loss.world_data[:next, key], key
      end
    end
  end

  def test_actor_losses_match_torchrl
    prior, reward, ongoing = parts = [prior_net(:block_gru), head(BINS), head(1)]
    load_parts(parts, DATA['behaviour_weights'])
    [['actor', Distributions::TanhNormal, {}],
     ['reinforce', Distributions::IndependentNormal, { use_reinforce: true, entropy_bonus: 0.1,
                                                       continuation_model: continuation(ongoing) }]]
      .each do |name, distribution, options|
      actor, value, actor_net, value_net = heads(distribution)
      load_parts([actor_net], DATA[name]['weights'])
      load_parts([value_net], DATA[name]['critic'])
      norm = Modules::PercentileValueNorm.new(rate: 0.5, min_scale: 0.1)
      loss = Objectives::DreamerV3ActorLoss.new(actor, value, dream_env(prior, reward), imagination_horizon: 3,
                                                                                        return_norm: norm, **options)
      loss.make_value_estimator(gamma: 0.9, lmbda: 0.8)
      with_middle_samples { check_loss(loss, data, DATA[name], [actor_net]) }
      { 'target' => :lambda_target, 'discount' => :discount_weight }.each do |key, entry|
        assert_close Reference.tensor(DATA[name][key]).flatten(0, 1), loss.imagined_data[entry], key, tolerance: 1e-3
      end
      (parts + [value_net]).flat_map(&:parameters).each { |item| assert item.requires_grad && item.grad.nil? }
    end
  end

  def test_value_losses_match_torchrl
    imagined = with_middle_samples { imagined_by_reinforce }
    [['value', {}], ['value_two_hot', { value_loss: :two_hot, slow_critic_regularization: 0.5 }]]
      .each do |name, options|
      _, value, _, value_net = heads(Distributions::IndependentNormal)
      load_parts([value_net], DATA[name]['weights'])
      loss = Objectives::DreamerV3ValueLoss.new(value, num_value_bins: BINS, **options)
      halve(loss.target_value_model) if loss.target_value_model
      losses = loss.call(imagined).update(loss.replay_value_loss(replay_data, horizon: 10, lmbda: 0.7))
      check_losses(losses, DATA[name]['output'])
      loss.total(losses).backward
      check_gradients([value_net], DATA[name]['grads'])
    end
  end

  def test_joint_loss_matches_torchrl
    loss, parts = joint_loss
    load_parts(parts, DATA['joint']['weights'])
    with_middle_samples { check_loss(loss, data, DATA['joint'], parts) }
    assert_equal parts.sum { |part| part.parameters.size }, loss.parameters.size
    state = loss.state_dict
    copy, = joint_loss
    copy.load_state_dict(state)
    assert_close loss.actor_loss.return_norm.high, copy.actor_loss.return_norm.high
  end

  def test_losses_reject_wrong_options
    model, = world_model(:gru)
    assert_raises(ArgumentError) { Objectives::DreamerV3ModelLoss.new(model, kl_mode: :other) }
    assert_raises(ArgumentError) { Objectives::DreamerV3ModelLoss.new(model, lambda_other: 1.0) }
    assert_raises(ArgumentError) { Objectives::DreamerV3ModelLoss.new(model, continue_target_scale: 0.0) }
    assert_raises(ArgumentError) { Objectives::DreamerV3ValueLoss.new(nil, value_loss: :other) }
    detached = Objectives::DreamerV3ModelLoss.new(model)
    assert_raises(ArgumentError) { Objectives::DreamerV3Loss.new(detached, nil, nil) }
  end

  def test_rollout_forgets_the_previous_episode
    model, = world_model(:block_gru)
    changed = data
    changed[:next, :observation].narrow(0, 1, 1).narrow(1, 0, 2).fill_(9.0)
    first, second = [data, changed].map do |dict|
      with_middle_samples { model.call(dict)[:next, :belief].narrow(0, 1, 1) }
    end
    # W drugiej sekwencji nowy epizod zaczyna się w kroku 2.
    assert_close first.narrow(1, 2, 2), second.narrow(1, 2, 2)
    refute_equal to_a(first.narrow(1, 1, 1)), to_a(second.narrow(1, 1, 1))
  end

  def test_arrival_records
    dict = TensorDict.new({ observation: [[[1.0], [2.0], [10.0]], [[4.0], [5.0], [6.0]]],
                            action: [[[0.1], [0.2], [0.3]], [[0.4], [0.5], [0.6]]],
                            is_init: [[[true], [false], [true]], [[false], [false], [false]]],
                            next: { observation: [[[2.0], [3.0], [11.0]], [[5.0], [6.0], [7.0]]],
                                    reward: [[[1.0], [2.0], [3.0]], [[4.0], [5.0], [6.0]]],
                                    done: [[[false], [true], [false]], [[false]] * 3],
                                    terminated: [[[false], [true], [false]], [[false]] * 3] } }, [2, 3])
    records = D.arrival_records(dict)
    assert_equal [8], records.batch_size
    assert_close [1.0, 2.0, 3.0, 10.0, 11.0, 5.0, 6.0, 7.0], records[:next, :observation].squeeze(-1)
    assert_close [0.0, 0.1, 0.2, 0.0, 0.3, 0.4, 0.5, 0.6], records[:action].squeeze(-1)
    assert_close [0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 5.0, 6.0], records[:next, :reward].squeeze(-1)
    assert_equal [0, 3], to_a(records[:is_init].squeeze(-1).nonzero.squeeze(-1))
    # Ostatni zapis wiersza kończy ciąg, ale nie epizod.
    assert_equal [2, 4, 7], to_a(records[:next, :done].squeeze(-1).nonzero.squeeze(-1))
    assert_equal [4, 7], to_a(records[:sequence_end].squeeze(-1).nonzero.squeeze(-1))
    assert_equal [2], to_a(records[:next, :terminated].squeeze(-1).nonzero.squeeze(-1))
  end

  def test_actor_scale_stays_in_range
    actor = Modules::DreamerV3Actor.new(in_features: STATE + BELIEF, out_features: 2, depth: 1, num_cells: 8)
    mean, std = actor.forward(T.rand([10, STATE]) * 100, T.rand([10, BELIEF]))
    assert_operator mean.abs.max.item, :<=, 1
    assert_operator std.min.item, :>=, 0.1
    assert_operator std.max.item, :<=, 1.0
  end

  private

  # Wzorzec losuje zmienne stanu z liczbą 0.5 zamiast losowej.
  def with_middle_samples(&)
    T.stub(:rand, ->(size, **) { T.full(size, 0.5) }, &)
  end

  def data = TensorDict.new(Reference.tensors(DATA['input']), [2, 4])

  def head(outputs)
    Modules::DreamerV3MLP.new(in_features: STATE + BELIEF, out_features: outputs, depth: 1, num_cells: 6)
  end

  def prior_net(recurrent)
    Modules::RSSMPriorV3.new(action_dim: 2, recurrent_model: recurrent, num_blocks: 2, num_layers: 2, unimix: 0.01,
                             **SIZES)
  end

  def world_model(recurrent, reward_two_hot: true)
    encoder = Modules::DreamerV3MLP.new(in_features: 3, depth: 1, num_cells: 5)
    prior = prior_net(recurrent)
    posterior = Modules::RSSMPosteriorV3.new(obs_embed_dim: 5, use_rms_norm: recurrent == :block_gru, unimix: 0.01,
                                             **SIZES)
    heads = [head(3), head(reward_two_hot ? BINS : 1), head(1)]
    keys = [:reco, reward_two_hot ? :reward_logits : :reward, :continue_pred]
    rollout = Modules::RSSMRolloutV3.new(
      dict_module(prior, %i[state belief action], [%i[next prior_logits], *LATENT]),
      dict_module(posterior, [%i[next belief], %i[next encoded]], [%i[next posterior_logits], %i[next state]])
    )
    model = Modules::TensorDictSequential.new(
      dict_module(encoder, [%i[next observation]], [%i[next encoded]]), rollout,
      *heads.zip(keys).map { |net, key| dict_module(net, LATENT, [[:next, key]]) }
    )
    [model, [encoder, prior, posterior, *heads]]
  end

  def dict_module(network, in_keys, out_keys)
    Modules::TensorDictModule.new(network, in_keys: in_keys, out_keys: out_keys)
  end

  # Sieć zwracająca logity i zamiana ich na liczbę.
  def scalar_model(network, name)
    logits = :"#{name}_logits"
    Modules::TensorDictSequential.new(dict_module(network, %i[state belief], [logits]),
                                      dict_module(Modules::SymExpTwoHot.new(BINS), [logits], [name]))
  end

  def heads(distribution)
    actor_net = head(4)
    parameters = Modules::TensorDictSequential.new(
      dict_module(actor_net, %i[state belief], [:parameters]),
      dict_module(Modules::NormalParamExtractor.new, [:parameters], %i[loc scale])
    )
    actor = Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale], distribution_class: distribution)
    value_net = head(BINS)
    [actor, scalar_model(value_net, :state_value), actor_net, value_net]
  end

  def continuation(network)
    dict_module(->(*inputs) { network.forward(*inputs).sigmoid }, %i[state belief], [:continuation])
  end

  def dream_env(prior, reward)
    model = Modules::WorldModelWrapper.new(dict_module(prior, %i[state belief action], %i[logits state belief]),
                                           scalar_model(reward, :reward))
    latent = D::Composite.new({ state: D::Unbounded.new(shape: [STATE]), belief: D::Unbounded.new(shape: [BELIEF]) })
    Envs::ModelBasedEnv.new(model, observation_spec: latent, action_spec: D::Unbounded.new(shape: [2]))
  end

  def imagined_by_reinforce
    parts = [prior_net(:block_gru), head(BINS), head(1)]
    load_parts(parts, DATA['behaviour_weights'])
    actor, value, actor_net, value_net = heads(Distributions::IndependentNormal)
    load_parts([actor_net], DATA['reinforce']['weights'])
    load_parts([value_net], DATA['reinforce']['critic'])
    loss = Objectives::DreamerV3ActorLoss.new(actor, value, dream_env(*parts.first(2)), imagination_horizon: 3,
                                                                                        use_reinforce: true,
                                                                                        continuation_model:
                                                                                          continuation(parts.last))
    loss.make_value_estimator(gamma: 0.9, lmbda: 0.8)
    without_noise { loss.call(data) }
    loss.imagined_data
  end

  def replay_data
    dict = data.select(:state, :belief)
    dict.set(:bootstrap, T.linspace(-3, 3, 8).reshape([2, 4, 1]))
    dict.set(:next, data[:next].select(:reward, :done, :terminated))
  end

  def halve(network)
    T::NoGradGuard.new { network.parameters.each { |parameter| parameter.mul_(0.5) } }
  end

  def joint_loss
    model, parts = world_model(:block_gru)
    actor, value, *nets = heads(Distributions::IndependentNormal)
    model_loss = Objectives::DreamerV3ModelLoss.new(model, reconstructions: { observation: :reco }, unimix: 0.01,
                                                           num_reward_bins: BINS, kl_mode: :separate, free_bits: 0.01,
                                                           lambda_continue: 1.0, detach_output: false)
    actor_loss = Objectives::DreamerV3ActorLoss.new(actor, value, dream_env(parts[1], parts[4]),
                                                    imagination_horizon: 3, use_reinforce: true,
                                                    continuation_model: continuation(parts[5]))
    actor_loss.make_value_estimator(gamma: 1.0, lmbda: 0.8)
    value_loss = Objectives::DreamerV3ValueLoss.new(value, value_loss: :two_hot, num_value_bins: BINS)
    [Objectives::DreamerV3Loss.new(model_loss, actor_loss, value_loss, continuation_horizon: 10.0, lmbda: 0.7),
     parts + nets]
  end
end
