# frozen_string_literal: true

require_relative 'test_helper'

# Modele świata, planowanie, przeszukiwanie drzewa oraz nagrody za nowość i naśladowanie.
class WorldModelsTest < TorchTest
  D = RbTorchRLAI::Data
  DATA = Reference::DATA['world_models']
  LATENT = [%i[next state], %i[next belief]].freeze

  # Punkt na prostej przesuwany o akcję. Nagroda to minus odległość od zera, a epizod kończy się po przekroczeniu 5.
  POINT = lambda do |position, action|
    following = position + action
    [following, -following.abs, following.abs.gt(5)]
  end

  def test_planners_match_torchrl
    reference = DATA['planners']
    start = Reference.tensors(reference['input'])
    start[:observation] = T.stack([start[:th].cos, start[:th].sin, start[:thdot]], -1)
    critic = Modules::ValueOperator.new(load_weights(mlp(3, 1), reference['critic']))
    estimator = Objectives::TDLambdaEstimator.new(gamma: 0.9, lmbda: 0.8, value_network: critic)
    options = { planning_horizon: 5, optim_steps: 3, num_candidates: 8, top_k: 4 }
    env = Envs::PendulumEnv.new
    { 'cem' => Modules::CEMPlanner.new(env, **options),
      'mppi' => Modules::MPPIPlanner.new(env, advantage_module: estimator, temperature: 0.7,
                                              **options) }.each do |name, planner|
      noise = reference[name]['noise'].map { |entry| Reference.tensor(entry) }
      dict = TensorDict.new(start, [2])
      T.stub(:randn, ->(*, **) { noise.shift }) { planner.call(dict) }
      assert_close Reference.tensor(reference[name]['action']), dict[:action], name, tolerance: 1e-4
    end
  end

  def test_planners_swing_up_the_pendulum
    env = Envs::PendulumEnv.new(batch_size: [4], seed: 1)
    planner = Modules::CEMPlanner.new(Envs::PendulumEnv.new, planning_horizon: 15, optim_steps: 3,
                                                             num_candidates: 100, top_k: 10)
    data = env.rollout(80, policy: planner)
    assert_operator data[:next, :reward].narrow(1, 70, 10).mean.item, :>, -0.5
  end

  def test_planner_ignores_rewards_after_the_end
    planner = Modules::CEMPlanner.new(point_env, planning_horizon: 3, optim_steps: 1, num_candidates: 2, top_k: 1)
    following = TensorDict.new({ reward: T.ones([2, 4, 1]),
                                 done: T.tensor([[false, true, false, false], [false] * 4]).unsqueeze(-1) }, [2, 4])
    assert_close [[1.0, 1.0, 0.0, 0.0], [1.0] * 4], planner.send(:before_done, following).squeeze(-1)
  end

  def test_planners_reject_wrong_arguments
    options = { planning_horizon: 3, optim_steps: 1, num_candidates: 4 }
    assert_raises(ArgumentError) { Modules::CEMPlanner.new(point_env, top_k: 5, **options) }
    assert_raises(ArgumentError) { Modules::CEMPlanner.new(Envs::CartPoleEnv.new, top_k: 2, **options) }
    assert_raises(NotImplementedError) { Envs::TicTacToeEnv.new.with_batch_size([2]) }
  end

  def test_model_based_env
    env = point_env([3])
    assert Envs.check_env_specs(env)
    start = TensorDict.new({ position: T.tensor([[1.0], [2.0], [4.5]]) }, [3])
    data = env.rollout(2, policy: ->(dict) { dict.set(:action, T.ones([3, 1])) }, tensordict: start,
                          break_when_any_done: false)
    assert_close [[1.0, 2.0], [2.0, 3.0], [4.5, 5.5]], data[:position].squeeze(-1)
    assert_equal [[false, false], [false, false], [true, true]], to_a(data[:next, :done].squeeze(-1))
    assert_close start[:position], env.reset(start)[:position]
    copy = Envs::ModelBasedEnv.from_env(env.world_model, Envs::PendulumEnv.new(batch_size: [2]))
    assert_equal [2, 1], copy.action_spec.shape
    assert_equal [2, 3], copy.observation_spec[:observation].shape
  end

  def test_envs_with_another_batch_size
    [Envs::PendulumEnv.new, Envs::CartPoleEnv.new(one_hot: true), Envs::SpreadEnv.new].each do |env|
      copy = env.with_batch_size([2, 3])
      assert Envs.check_env_specs(copy)
      assert_equal [], env.batch_size
      assert Envs.check_env_specs(env)
    end
  end

  def test_gradient_flows_through_the_model
    env = point_env([2])
    gain = T.tensor([0.5]).requires_grad_(true)
    start = TensorDict.new({ position: T.tensor([[1.0], [2.0]]) }, [2])
    data = env.rollout(2, policy: ->(dict) { dict.set(:action, dict[:position] * gain * -1) }, tensordict: start)
    data[:next, :reward].sum.backward
    assert_operator gain.grad.item, :>, 0
  end

  def test_dreamer_model_loss_matches_torchrl
    reference = DATA['dreamer']
    [['model', { free_nats: 0.1, lambda_kl: 0.5 }],
     ['model_average', { global_average: true, delayed_clamp: true, free_nats: 0.01,
                         reward_loss: :l1 }]].each do |name, options|
      model, parts = world_model
      load_parts(parts, reference[name]['weights'])
      loss = Objectives::DreamerModelLoss.new(model, **options)
      check_loss(loss, TensorDict.new(Reference.tensors(reference['model']['input']), [2, 3]), reference[name], parts)
      latents = Reference.tensors(reference['latents'])
      latents.each { |key, value| assert_close value, loss.world_data[key], key }
    end
  end

  def test_dreamer_behaviour_matches_torchrl
    reference = DATA['dreamer']
    prior, reward, value_net = parts = [rssm_prior, mlp(9, 1), mlp(9, 1)]
    load_parts(parts, reference['behaviour_weights'])
    actor_net = Modules::DreamerActor.new(in_features: 9, out_features: 2, depth: 2, num_cells: 8)
    actor, value = behaviour(actor_net, value_net)
    loss = Objectives::DreamerActorLoss.new(actor, value, dream_env(prior, reward), imagination_horizon: 4)
    loss.make_value_estimator(gamma: 0.9, lmbda: 0.8)
    load_parts([actor_net], reference['actor']['weights'])
    check_loss(loss, TensorDict.new(Reference.tensors(reference['latents']), [2, 3]), reference['actor'], [actor_net])
    assert_close Reference.tensor(reference['actor']['target']), loss.imagined_data[:lambda_target], tolerance: 1e-4
    # Uczenie polityki nie zmienia modelu ani krytyka.
    parts.flat_map(&:parameters).each { |parameter| assert parameter.requires_grad && parameter.grad.nil? }
    critic_loss = Objectives::DreamerValueLoss.new(value, gamma: 0.9)
    check_loss(critic_loss, loss.imagined_data, reference['value'], [value_net])
  end

  def test_dreamer_actor_learns_in_a_known_model
    # Stan przesuwa się o akcję, a nagroda jest największa w zerze.
    model = Modules::TensorDictModule.new(
      ->(state, belief, action) { [state + action, belief, -(state + action).square] },
      in_keys: %i[state belief action], out_keys: %i[state belief reward]
    )
    env = Envs::ModelBasedEnv.new(model, observation_spec: latent_spec(1, 1),
                                         action_spec: D::Bounded.new(low: -1, high: 1, shape: [1]))
    net = Modules::DreamerActor.new(in_features: 2, out_features: 1, depth: 1, num_cells: 32, std_bias: 0.5)
    actor, value = behaviour(net, mlp(2, 1))
    loss = Objectives::DreamerActorLoss.new(actor, value, env, imagination_horizon: 3)
    critic_loss = Objectives::DreamerValueLoss.new(value)
    optimizer = T::Optim::Adam.new(loss.parameters + critic_loss.parameters, lr: 1e-2)
    history = Array.new(150) do
      start = TensorDict.new({ state: (T.rand([64, 1]) * 2) - 1, belief: T.zeros([64, 1]) }, [64])
      optimizer.zero_grad
      losses = loss.call(start)
      loss.total(losses).backward
      critic_loss.total(critic_loss.call(loss.imagined_data)).backward
      optimizer.step
      loss.imagined_data[:next, :reward].mean.item
    end
    assert_operator history.last(10).sum, :>, history.first(10).sum * 0.3
  end

  def test_rollout_carries_the_state
    prior, posterior = rssm_modules(rssm_prior, rssm_posterior)
    data = Modules::RSSMRollout.new(prior, posterior).call(
      TensorDict.new({ state: T.zeros([2, 4, 3]), belief: T.zeros([2, 4, 6]), action: T.rand([2, 4, 2]),
                       next: { encoded: T.rand([2, 4, 64]) } }, [2, 4])
    )
    %i[state belief].each { |key| assert_close data[:next, key].narrow(1, 0, 3), data[key].narrow(1, 1, 3) }
  end

  def test_gail_loss_matches_torchrl
    { 'gail' => {}, 'gail_penalty' => { use_grad_penalty: true, gp_lambda: 2.0 } }.each do |name, options|
      net = Modules::Sequential.new(mlp(5, 1), T::Nn::SigmoidImpl.new)
      loss = Objectives::GAILLoss.new(discriminator(net, :d_logits), **options)
      half = ->(size, **) { T.full(size, 0.5) }
      T.stub(:rand, half) { check_imitation(name, loss, net) }
    end
  end

  def test_amp_loss_matches_torchrl
    %i[least_squares logistic].each do |variant|
      net = mlp(5, 1)
      loss = Objectives::AMPLoss.new(discriminator(net, :discriminator_score), variant: variant, gradient_penalty: 3.0)
      name = "amp_#{variant}"
      check_imitation(name, loss, net)
      reward = loss.style_reward(imitation_data)[:style_reward]
      assert_close Reference.tensor(DATA['imitation'][name]['style_reward']), reward
    end
    assert_raises(ArgumentError) { Objectives::AMPLoss.new(nil, variant: :other) }
  end

  def test_rnd_loss_matches_torchrl
    reference = DATA['novelty']
    predictor, target = nets = Array.new(2) { mlp(3, 2) }
    load_parts(nets, reference['weights'])
    dict = TensorDict.new(Reference.tensors(reference['input']), [4])
    observation = dict[:next, :observation]
    stats = Envs::RunningMeanStd.new(shape: [3])
    observation.split(2).each { |part| stats.update(part) }
    assert_close Reference.tensor(reference['normalized']), stats.normalize(observation), tolerance: 1e-4
    loss = Objectives::RNDLoss.new(predictor, target, obs_rms: stats, obs_clip: 1.0, update_fraction: 1)
    check_loss(loss, dict, reference, [predictor])
    assert_nil target.parameters.first.grad
    assert_raises(ArgumentError) { Objectives::RNDLoss.new(predictor, target, update_fraction: 2) }
  end

  def test_novelty_reward_decreases_for_known_states
    target, predictor = Array.new(2) { mlp(3, 4) }
    transform = Envs::RNDTransform.new(target, predictor, observation_size: 3, normalize_reward: false)
    env = Envs::TransformedEnv.new(Envs::PendulumEnv.new(batch_size: [8]), transform)
    assert Envs.check_env_specs(env)
    data = env.rollout(20)
    before = data[:next, :intrinsic_reward].mean.item
    loss = Objectives::RNDLoss.new(predictor, target, obs_rms: transform.obs_rms, update_fraction: 0.5)
    optimizer = T::Optim::Adam.new(loss.parameters, lr: 1e-2)
    200.times do
      optimizer.zero_grad
      loss.total(loss.call(data)).backward
      optimizer.step
    end
    transform.updating = false
    count = transform.obs_rms.count
    assert_operator env.rollout(20)[:next, :intrinsic_reward].mean.item, :<, before / 5
    assert_in_delta count, transform.obs_rms.count
  end

  def test_mcts_scores_match_torchrl
    input = Reference.tensors(DATA['scores']['input'])
    { 'puct' => Modules::PUCTScore.new(coefficient: 1.5), 'ucb' => Modules::UCBScore.new(coefficient: 1.5),
      'ucb1_tuned' => Modules::UCB1TunedScore.new }.each do |name, score|
      assert_close Reference.tensor(DATA['scores'][name]), score.call(TensorDict.new(input))[:score], name
    end
    unvisited = TensorDict.new({ win_count: [0.0, 1.0], visits: [0.0, 1.0], sum_squared_rewards: [0.0, 1.0],
                                 total_visits: 1.0 })
    assert_equal 0, Modules::UCB1TunedScore.new.call(unvisited)[:score].argmax.item
  end

  def test_forest_merges_equal_states
    env = Envs::TicTacToeEnv.new
    forest = D::MCTSForest.new(observation_keys: %i[board turn])
    games = [[0, 4, 8, 1, 7, 6, 2, 5], [8, 4, 0, 1, 7, 6, 2, 3]].map { |moves| play(env, moves) }
    games.each { |game| forest.extend(game) }
    root = env.reset
    assert_equal 2, forest[root].visits
    assert_equal 2, forest[root].edges.size
    # Pierwsze trzy ruchy dają ten sam stan, więc następne pięć przejść jest wspólnych aż do ostatniego.
    assert_equal 12, forest.size
    paths = forest.valid_paths(root).map { |path| to_a(path[:action]) }
    assert_equal 4, paths.size
    assert_includes paths, [0, 4, 8, 1, 7, 6, 2, 3]
    assert_equal ['0 (1)', '  4 (1)', '8 (1)', '  4 (1)'], forest.to_string(root, max_depth: 2).lines(chomp: true)
    assert_raises(KeyError) { D::MCTSForest.new(observation_keys: [:board]).to_string(root) }
  end

  def test_tree_search_wins_and_blocks
    env = Envs::TicTacToeEnv.new
    # Gracz 0 zajął pola 0 i 1, a gracz 1 pola 3 i 4: gracz 0 wygrywa polem 2.
    assert_equal 2, search(env, [0, 3, 1, 4])
    # Gracz 1 musi zablokować pole 2, bo sam nie ma dwóch pól w linii.
    assert_equal 2, search(env, [0, 4, 1])
    # Gracz 1 wygrywa polem 5.
    assert_equal 5, search(env, [0, 3, 1, 4, 8])
  end

  def test_tree_search_uses_the_evaluator
    env = Envs::TicTacToeEnv.new
    calls = 0
    evaluator = lambda do |_dict|
      calls += 1
      [0.0, T.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])]
    end
    planner = Modules::MCTSPlanner.new(env, simulations: 10, score: Modules::PUCTScore.new, evaluator: evaluator,
                                            observation_keys: %i[board turn], player_key: :turn)
    dict = planner.call(env.reset)
    assert_equal 4, dict[:action].item
    assert_equal 10, dict[:action_visits].sum.item
    assert_operator calls, :>, 1
    assert_operator planner.forest.size, :>, 0
    assert_equal 0, planner.clear.forest.size
    assert_raises(ArgumentError) { Modules::MCTSPlanner.new(Envs::PendulumEnv.new) }
    assert_raises(ArgumentError) { Modules::MCTSPlanner.new(Envs::TicTacToeEnv.new(batch_size: [2])) }
  end

  private

  def mlp(inputs, outputs)
    Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [8], activation: :tanh)
  end

  def point_env(batch_size = [])
    model = Modules::TensorDictModule.new(POINT, in_keys: %i[position action], out_keys: %i[position reward terminated])
    Envs::ModelBasedEnv.new(model, observation_spec: D::Composite.new({ position: D::Unbounded.new(shape: [1]) }),
                                   action_spec: D::Bounded.new(low: -1, high: 1, shape: [1]), batch_size: batch_size)
  end

  def rssm_prior = Modules::RSSMPrior.new(action_dim: 2, state_dim: 3, hidden_dim: 6, rnn_hidden_dim: 6)
  def rssm_posterior = Modules::RSSMPosterior.new(obs_embed_dim: 64, state_dim: 3, hidden_dim: 6, rnn_hidden_dim: 6)

  def rssm_modules(prior, posterior)
    [Modules::TensorDictModule.new(prior, in_keys: %i[state belief action],
                                          out_keys: %i[prior_mean prior_std prior_state belief].map do |key|
                                            [:next, key]
                                          end),
     Modules::TensorDictModule.new(posterior, in_keys: [%i[next belief], %i[next encoded]],
                                              out_keys: %i[posterior_mean posterior_std state].map do |key|
                                                [:next, key]
                                              end)]
  end

  def world_model
    parts = [Modules::ObsEncoder.new(in_channels: 1, channels: 2), rssm_prior, rssm_posterior,
             Modules::ObsDecoder.new(latent_dim: 9, channels: 1, out_channels: 1), mlp(9, 1)]
    encoder, prior, posterior, decoder, reward = parts
    transition = Modules::TensorDictSequential.new(
      Modules::TensorDictModule.new(encoder, in_keys: [%i[next pixels]], out_keys: [%i[next encoded]]),
      Modules::RSSMRollout.new(*rssm_modules(prior, posterior)),
      Modules::TensorDictModule.new(decoder, in_keys: LATENT, out_keys: [%i[next reco_pixels]])
    )
    head = Modules::TensorDictModule.new(reward, in_keys: LATENT, out_keys: [%i[next reward]])
    [Modules::WorldModelWrapper.new(transition, head), parts]
  end

  def latent_spec(state, belief)
    D::Composite.new({ state: D::Unbounded.new(shape: [state]), belief: D::Unbounded.new(shape: [belief]) })
  end

  def dream_env(prior, reward)
    transition = Modules::TensorDictModule.new(prior, in_keys: %i[state belief action],
                                                      out_keys: %i[prior_mean prior_std state belief])
    head = Modules::TensorDictModule.new(reward, in_keys: %i[state belief], out_keys: [:reward])
    Envs::ModelBasedEnv.new(Modules::WorldModelWrapper.new(transition, head),
                            observation_spec: latent_spec(3, 6),
                            action_spec: D::Bounded.new(low: -1, high: 1, shape: [2]))
  end

  def behaviour(actor_net, value_net)
    parameters = Modules::TensorDictModule.new(actor_net, in_keys: %i[state belief], out_keys: %i[loc scale])
    [Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale], distribution_class: Distributions::TanhNormal),
     Modules::ValueOperator.new(value_net, in_keys: %i[state belief])]
  end

  def discriminator(net, key)
    Modules::TensorDictModule.new(JoinInputs.new(net), in_keys: %i[observation action], out_keys: [key])
  end

  # Łączy obserwację i akcję przed siecią.
  class JoinInputs < T::Nn::Module
    def initialize(net)
      super('JoinInputs')
      @net = register_module('net', net)
    end

    def forward(*inputs) = @net.forward(T.cat(inputs, -1))
  end

  def imitation_data
    TensorDict.new(Reference.tensors(DATA['imitation']['input']), [4])
  end

  def check_imitation(name, loss, net)
    load_parts([net], DATA['imitation'][name]['weights'])
    check_loss(loss, imitation_data, DATA['imitation'][name], [net])
  end

  # Python i Ruby tworzą warstwy w tej samej kolejności, ale nadają im inne nazwy.
  def load_parts(parts, state)
    T::NoGradGuard.new { each_pair(parts, state) { |parameter, value| parameter.copy_(value) } }
  end

  def load_weights(net, state)
    net.tap { T::NoGradGuard.new { net.parameters.zip(state.values) { |old, new| old.copy_(Reference.tensor(new)) } } }
  end

  def each_pair(parts, state)
    parts.each_with_index do |part, index|
      values = state.select { |key, _| key.start_with?("#{index}.") }
      part.parameters.zip(values.to_a) { |parameter, (key, value)| yield parameter, Reference.tensor(value), key }
    end
  end

  def check_loss(loss, dict, reference, parts)
    losses = T.stub(:randn_like, ->(tensor, **) { T.zeros_like(tensor) }) do
      T.stub(:randn, ->(size, **) { T.zeros(size) }) { loss.call(dict) }
    end
    reference['output'].each do |key, entry|
      assert_close Reference.tensor(entry), losses[key.to_sym], key, tolerance: 1e-4
    end
    loss.total(losses).backward
    each_pair(parts, reference['grads']) do |parameter, value, key|
      assert_close value, parameter.grad, "gradient of #{key}", tolerance: 1e-4 * [1, value.abs.max.item].max
    end
  end

  def play(env, moves)
    remaining = moves.dup
    env.rollout(moves.size, policy: ->(dict) { dict.set(:action, T.tensor(remaining.shift)) })
  end

  # Akcja wybrana po podanych ruchach.
  def search(env, moves)
    dict = Envs.step_mdp(play(env, moves)[-1])
    planner = Modules::MCTSPlanner.new(env, simulations: 150, observation_keys: %i[board turn], player_key: :turn)
    planner.call(dict)[:action].item
  end
end
