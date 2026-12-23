# frozen_string_literal: true

require_relative 'device_case'

# Sieci i straty danych offline, wielu agentów i modeli świata na zastępczym urządzeniu.
class DeviceModelsTest < DeviceCase
  DATA = Reference::DATA

  def offline = OfflineModelsTest.new('x')
  def agents = MultiAgentTest.new('x')
  def worlds = WorldModelsTest.new('x')

  # Sieci trafiają na urządzenie przed zbudowaniem straty.
  def assert_loss(batch, *networks)
    networks.each { |network| network.to(FAKE) }
    loss = yield
    losses = loss.call(fake(batch))
    assert_device losses
    loss.total(losses).backward
    T::Optim::Adam.new(loss.parameters, lr: 1e-3).step
    assert_device loss.state_dict
    loss
  end

  def dt_actor
    Modules::TensorDictModule.new(Modules::DTActor.new(3, 2, **OfflineModelsTest::DT_OPTIONS),
                                  in_keys: OfflineModelsTest::DT_KEYS, out_keys: [:action])
  end

  def offline_batch(name, batch_size)
    TensorDict.new(Reference.tensors(DATA['offline'][name]['input']), batch_size)
  end

  def test_decision_transformers
    batch = offline_batch('dt', [2])
    actor = dt_actor
    assert_loss(batch, actor) { Objectives::DTLoss.new(actor) }
    assert_device Modules::DecisionTransformerInferenceWrapper.new(actor, inference_context: 3).call(fake(batch))
    online = offline.send(:online_actor)
    assert_loss(batch, online) { Objectives::OnlineDTLoss.new(online, alpha_init: 0.5, target_entropy: -2.0) }
  end

  def test_diffusion
    actor = Modules::DiffusionActor.new(offline.send(:mlp, 6, 2), action_dim: 2, num_steps: 4)
    batch = offline_batch('diffusion_bc', [2, 5])
    assert_loss(batch, actor) { Objectives::DiffusionBCLoss.new(actor) }
    assert_device actor.call(fake(batch))
  end

  def test_action_chunking
    model = offline.send(:act_model)
    actor = Modules::TensorDictModule.new(model, in_keys: %i[observation action_chunk],
                                                 out_keys: %i[action_pred mu log_var])
    batch = offline_batch('act', [])
    batch = TensorDict.new(batch.to_h, batch[:observation].sizes[0...-1])
    assert_loss(batch, actor) { Objectives::ACTLoss.new(actor, kl_weight: 2.0) }
    assert_equal FAKE, model.forward(fake(batch[:observation])).first.device
  end

  MultiAgentTest::LOSSES.each do |name|
    define_method(:"test_multi_agent_#{name}") do
      loss = agents.send(:build_loss, name)
      # Sieci docelowe powstają razem ze stratą, więc przenoszone są osobno.
      targets = loss.target_pairs.map(&:last)
      batch = TensorDict.new(Reference.tensors(DATA['multi_agent']['losses'][name]['input']), [2, 6])
      assert_loss(batch, *loss.networks, *targets) { loss }
    end
  end

  def test_multi_agent_env_with_a_policy
    loss = agents.send(:policy_loss, Objectives::MAPPOLoss, 14, 5, centralized: true, share_params: true)
    loss.networks.each { |network| network.to(FAKE) }
    data = Envs::SpreadEnv.new(n_agents: 3, batch_size: [2]).to(FAKE).rollout(3, policy: loss.actor_network)
    assert_device data
    assert_device loss.value_estimator.call(data)
  end

  def test_dreamer
    reference = DATA['world_models']['dreamer']
    source = worlds
    model, = source.send(:world_model)
    batch = TensorDict.new(Reference.tensors(reference['model']['input']), [2, 3])
    loss = assert_loss(batch, model) { Objectives::DreamerModelLoss.new(model) }
    assert_device loss.world_data
    prior = source.send(:rssm_prior)
    reward = source.send(:mlp, 9, 1)
    value_net = source.send(:mlp, 9, 1)
    actor_net = Modules::DreamerActor.new(in_features: 9, out_features: 2, depth: 2, num_cells: 8)
    [prior, reward].each { |network| network.to(FAKE) }
    actor, value = source.send(:behaviour, actor_net, value_net)
    latents = TensorDict.new(Reference.tensors(reference['latents']), [2, 3])
    loss = assert_loss(latents, actor, value) do
      Objectives::DreamerActorLoss.new(actor, value, source.send(:dream_env, prior, reward), imagination_horizon: 4)
    end
    imagined = loss.imagined_data
    assert_device imagined
    assert_loss(imagined, value) { Objectives::DreamerValueLoss.new(value) }
  end

  def test_imitation
    source = worlds
    batch = source.send(:imitation_data)
    [[:d_logits, Objectives::GAILLoss, { use_grad_penalty: true }],
     [:discriminator_score, Objectives::AMPLoss,
      { variant: :logistic, gradient_penalty: 3.0 }]].each do |key, type, options|
      network = source.send(:discriminator, source.send(:mlp, 5, 1), key)
      assert_loss(batch, network) { type.new(network, **options) }
    end
  end

  def test_novelty
    source = worlds
    target, predictor = Array.new(2) { source.send(:mlp, 3, 4) }
    transform = Envs::RNDTransform.new(target, predictor, observation_size: 3)
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [2]), transform).to(FAKE)
    [target, predictor].each { |network| network.to(FAKE) }
    data = env.rollout(3)
    assert_device data
    # Liczba próbek jest liczbą Ruby.
    assert_device transform.state_dict.exclude(%i[obs_rms count], %i[reward_rms count])
    assert_loss(data) { Objectives::RNDLoss.new(predictor, target, obs_rms: transform.obs_rms, update_fraction: 0.5) }
  end
end
