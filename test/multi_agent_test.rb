# frozen_string_literal: true

require_relative 'test_helper'

# Wielu agentów: sieci, mieszanie wartości, funkcje straty i środowiska z grupami agentów.
class MultiAgentTest < TorchTest
  D = RbTorchRLAI::Data
  DATA = Reference::DATA['multi_agent']
  LOSSES = %w[ippo mappo mappo_norm qmix qmix_lambda vdn].freeze
  AGENTS = 3
  VALUES = %i[action_value action chosen_action_value].map { |key| [:agents, key] }.freeze
  # Tych miar wersja Ruby nie zapisuje, a wariancję i ESS TorchRL liczy tylko po pierwszym wymiarze wsadu.
  UNCOMPARED = %w[max_ratio mean_ratio explained_variance ESS].freeze

  # Środowisko z osobną akcją i nagrodą każdego agenta. Stan zwiększa się o akcję, a nagroda to nowy stan agenta.
  class CounterEnv < Envs::EnvBase
    def initialize(batch_size: [])
      super
      shape = batch_size + [2]
      self.observation_spec = group(shape, observation: D::Unbounded.new(shape: shape + [1]))
      self.action_spec = group(shape, action: D::Categorical.new(3, shape: shape))
      self.reward_spec = group(shape, reward: D::Unbounded.new(shape: shape + [1]))
    end

    def reset_env(_dict) = wrap(observation: T.zeros(batch_size + [2, 1]))

    def step_env(dict)
      state = dict[:agents, :observation] + dict[:agents, :action].unsqueeze(-1)
      wrap(observation: state, reward: state.clone).set(:terminated, state.sum([-2]).gt(6))
    end

    private

    def group(shape, **specs)
      D::Composite.new({ agents: D::Composite.new(specs, shape: shape) }, shape: batch_size)
    end

    def wrap(**entries)
      TensorDict.new({ agents: TensorDict.new(entries, batch_size + [2]) }, batch_size)
    end
  end

  DATA['nets'].each_key do |name|
    define_method(:"test_#{name}_net_matches_torchrl") do
      reference = DATA['nets'][name]
      options = { n_agents: AGENTS, centralized: reference['centralized'], share_params: reference['share_params'] }
      net = if name.start_with?('mlp')
              mlp(2, **options)
            else
              Modules::MultiAgentConvNet.new(in_channels: 2, num_cells: [3, 4], kernel_sizes: 3, strides: 1, **options)
            end
      load_weights(net, reference['weights'])
      assert_close Reference.tensor(reference['output']), net.forward(Reference.tensor(reference['input']))
    end
  end

  LOSSES.each do |name|
    define_method(:"test_#{name}_matches_torchrl") { check_loss(name, DATA['losses'].fetch(name)) }
  end

  def test_every_reference_loss_is_covered
    assert_equal LOSSES, DATA['losses'].keys.sort
  end

  def test_value_norms_match_torchrl
    batches = DATA['value_norms']['batches'].map { |entry| Reference.tensor(entry) }
    { 'pop_art' => Modules::PopArtValueNorm.new(beta: 0.9),
      'running' => Modules::RunningValueNorm.new }.each do |name, norm|
      batches.each { |batch| norm.update(batch) }
      copy = norm.class.new.load_state_dict(norm.state_dict)
      expected = Reference.tensors(DATA['value_norms'][name])
      assert_close expected[:scale], norm.scale, name
      assert_close expected[:normalized], copy.normalize(batches[0]), name
      assert_close expected[:denormalized], norm.denormalize(batches[1]), name, tolerance: 1e-4
      assert_raises(ArgumentError) { norm.update(T.zeros([4, 2])) }
    end
  end

  def test_running_value_norm_matches_statistics_of_all_targets
    batches = Array.new(5) { |index| (T.randn([7, 1]) * (index + 1)) + index }
    norm = batches.inject(Modules::RunningValueNorm.new) { |result, batch| result.update(batch) }
    all = T.cat(batches, 0)
    assert_close all.mean([0]), norm.mean
    assert_close all.std([0], false), norm.scale
  end

  def test_nets_reject_a_wrong_number_of_agents
    net = mlp(2, n_agents: 3, centralized: false, share_params: true)
    assert_raises(ArgumentError) { net.forward(T.zeros([4, 2, 3])) }
    assert_raises(ArgumentError) { net.forward(T.zeros([3])) }
    assert_raises(ArgumentError) { Modules::VDNMixer.new(n_agents: 3).forward(T.zeros([4, 3])) }
    mixer = Modules::QMixer.new(state_shape: [5], n_agents: 3)
    assert_raises(ArgumentError) { mixer.forward(T.zeros([4, 3, 1]), T.zeros([4, 6])) }
  end

  def test_local_agents_do_not_see_each_other
    input = T.rand([4, 3, 3])
    changed = input.clone
    changed.select(1, 2).fill_(5.0)
    { false => true, true => false }.each do |centralized, independent|
      net = mlp(2, n_agents: 3, centralized: centralized, share_params: false)
      before, after = [input, changed].map { |tensor| net.forward(tensor).narrow(1, 0, 2) }
      assert_equal independent, T.allclose(before, after)
    end
  end

  def test_nets_can_be_copied
    net = mlp(2, n_agents: 3, centralized: true, share_params: false)
    copy = Modules.deep_copy(net)
    input = T.rand([4, 3, 3])
    assert_close net.forward(input), copy.forward(input)
    T::NoGradGuard.new { net.parameters.each { |parameter| parameter.fill_(0.0) } }
    refute_in_delta 0.0, copy.forward(input).abs.sum.item
  end

  def test_qmixer_is_monotonic
    mixer = Modules::QMixer.new(state_shape: [2, 2], n_agents: 3)
    values = T.randn([16, 5, 3, 1]).requires_grad_(true)
    team = mixer.forward(values, T.randn([16, 5, 2, 2]))
    assert_equal [16, 5, 1], team.sizes
    team.sum.backward
    assert_operator values.grad.min.item, :>=, 0
  end

  def test_multi_agent_gae_equals_gae_of_each_agent
    value, following = Array.new(2) { T.randn([2, 5, 3, 1]) }
    done = T.zeros([2, 5, 1], dtype: :bool)
    done.select(1, 2).fill_(true)
    reward = T.randn([2, 5, 1])
    actual = Objectives::MultiAgentGAE.new(gamma: 0.9, lmbda: 0.8).call(gae_input(value, following, reward, done))
    3.times do |agent|
      input = gae_input(value.select(2, agent), following.select(2, agent), reward, done)
      expected = Objectives::GAE.new(gamma: 0.9, lmbda: 0.8).call(input)
      assert_close expected[:advantage], actual[:advantage].select(2, agent)
      assert_close expected[:value_target], actual[:value_target].select(2, agent)
    end
  end

  def test_environment_with_an_entry_for_each_agent
    [[], [4]].each do |batch_size|
      env = CounterEnv.new(batch_size: batch_size)
      assert Envs.check_env_specs(env)
      assert_equal [%i[agents action]], env.action_keys
      assert_equal [%i[agents reward]], env.reward_keys
      data = env.rollout(20, break_when_any_done: false)
      assert_equal batch_size + [20, 2, 1], data[:next, :agents, :reward].sizes
      refute data.key?(%i[agents reward])
      assert_close data[:next, :agents, :observation], data[:next, :agents, :reward]
    end
  end

  def test_transforms_handle_rewards_of_agents
    env = Envs::TransformedEnv.new(
      CounterEnv.new(batch_size: [2]),
      Envs::RewardSum.new(in_key: %i[agents reward], out_key: %i[agents episode_reward]),
      Envs::RewardScaling.new(scale: 2.0, loc: 0.0, in_keys: [%i[agents reward]]), Envs::StepCounter.new(max_steps: 4)
    )
    assert Envs.check_env_specs(env)
    data = env.rollout(4, break_when_any_done: false)
    reward = data[:next, :agents, :reward]
    assert_close data[:next, :agents, :observation] * 2, reward
    first = data[:next, :agents, :episode_reward].select(1, 0)
    assert_close data[:next, :agents, :observation].select(1, 0), first
  end

  def test_agents_explore_independently
    spec = D::Categorical.new(5, shape: [200, 3])
    explore = Modules::EGreedyModule.new(spec: spec, action_key: %i[agents action], eps_init: 0.5, eps_end: 0.5,
                                         annealing_num_steps: 1)
    group = TensorDict.new({ action: T.full([200, 3], 7, dtype: :int64) }, [200, 3])
    kept = explore.call(TensorDict.new({ agents: group }, [200]))[:agents, :action].eq(7).to(:int64).sum([-1])
    assert_operator to_a(kept).uniq.size, :>, 2
  end

  def test_spread_env_follows_the_rules
    env = Envs::SpreadEnv.new(n_agents: 2, radius: 0.1, batch_size: [1])
    # Agenci w (0, 0) i (0.5, 0) bez prędkości, cele w (0.05, 0) i (0.5, 1).
    state = T.tensor([[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.5, 1.0]])
    group = TensorDict.new({ action: T.tensor([[2, 0]]) }, [1, 2])
    result = env.step(TensorDict.new({ state: state, agents: group }, [1]))[:next]
    # Prędkość 5 * 0.1, więc pierwszy agent staje dokładnie na pierwszym celu, a drugi jest o 1 od drugiego.
    assert_close [[-1.0]], result[:reward]
    expected = [[[0.5, 0.0, 0.05, 0.0, 0.0, 0.0, 0.45, 1.0, 0.45, 0.0],
                 [0.0, 0.0, 0.5, 0.0, -0.45, 0.0, 0.0, 1.0, -0.45, 0.0]]]
    assert_close expected, result[:agents, :observation]
    close = T.tensor([[0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0]])
    still = TensorDict.new({ action: T.tensor([[0, 0]]) }, [1, 2])
    assert_close [[-1.0]], env.step(TensorDict.new({ state: close, agents: still }, [1]))[:next, :reward]
    assert_raises(ArgumentError) { Envs::SpreadEnv.new(n_agents: 1) }
  end

  def test_spread_env_specs
    [[], [3], [2, 2]].each { |size| assert Envs.check_env_specs(Envs::SpreadEnv.new(n_agents: 4, batch_size: size)) }
    first, second = Array.new(2) { Envs::SpreadEnv.new(batch_size: [2], seed: 3).reset[:state] }
    assert_close first, second
  end

  def test_qmix_learns_a_cooperative_choice
    # Nagroda 1 tylko wtedy, gdy obaj agenci wybiorą akcję wskazaną w obserwacji.
    actor = q_actor(Modules::MultiAgentMLP.new(in_features: 2, out_features: 2, n_agents: 2, centralized: false,
                                               share_params: true, num_cells: [32]))
    mixer = mixer_module(Modules::QMixer.new(state_shape: 2, n_agents: 2, mixing_embed_dim: 8), [:state])
    loss = Objectives::QMixerLoss.new(actor, mixer, delay_value: false)
    optimizer = T::Optim::Adam.new(loss.parameters, lr: 1e-2)
    300.times do
      optimizer.zero_grad
      loss.total(loss.call(choice_batch(128))).backward
      optimizer.step
    end
    batch = choice_batch(64)
    assert_close batch[:state].argmax(-1).unsqueeze(-1).expand([64, 2]), actor.call(batch)[:agents, :action]
  end

  def test_mappo_trains_on_the_cooperative_env
    env = Envs::TransformedEnv.new(Envs::SpreadEnv.new(n_agents: 3, batch_size: [4]),
                                   Envs::StepCounter.new(max_steps: 5))
    loss = policy_loss(Objectives::MAPPOLoss, 14, 5, centralized: true, share_params: true,
                                                     value_norm: Modules::PopArtValueNorm.new)
    before = loss.parameters.map { |parameter| parameter.detach.clone }
    buffer = D::ReplayBuffer.new(storage: D::LazyTensorStorage.new(40), batch_size: 20)
    collector = RbTorchRLAI::Collectors::Collector.new(env, loss.actor_network, frames_per_batch: 40,
                                                                                total_frames: 80)
    trainer = RbTorchRLAI::Trainers::Trainer.new(
      collector: collector, loss: loss, replay_buffer: buffer, clear_buffer: true, optim_steps: 2,
      optimizer: T::Optim::Adam.new(loss.parameters, lr: 1e-2), preprocess: loss.value_estimator
    )
    trainer.train
    assert_equal 4, trainer.optim_count
    before.zip(loss.parameters) { |old, new| refute T.equal(old, new) }
    copy = Modules.deep_copy(loss.critic_network)
    assert_equal 1, copy.out_keys.size
    assert_loss_state(loss)
  end

  private

  def mlp(outputs, inputs: 3, **options)
    Modules::MultiAgentMLP.new(in_features: inputs, out_features: outputs, num_cells: [8], activation: :tanh, **options)
  end

  def q_actor(net)
    Modules::QValueActor.new(net, in_keys: [%i[agents observation]], out_keys: VALUES, action_space: :categorical)
  end

  def mixer_module(mixer, keys)
    Modules::TensorDictModule.new(mixer, in_keys: [VALUES.last, *keys], out_keys: [:chosen_action_value])
  end

  def policy_loss(klass, inputs, actions, centralized:, share_params:, **options)
    build = lambda do |outputs, central|
      mlp(outputs, inputs: inputs, n_agents: AGENTS, centralized: central, share_params: share_params)
    end
    logits = Modules::TensorDictModule.new(build.call(actions, false), in_keys: [%i[agents observation]],
                                                                       out_keys: [%i[agents logits]])
    actor = Modules::ProbabilisticActor.new(logits, in_keys: [%i[agents logits]], out_key: %i[agents action],
                                                    distribution_class: Distributions::Categorical,
                                                    return_log_prob: true)
    critic = Modules::TensorDictModule.new(build.call(1, centralized), in_keys: [%i[agents observation]],
                                                                       out_keys: [%i[agents state_value]])
    klass.new(actor, critic, **options)
  end

  def build_loss(name)
    case name
    when 'vdn' then q_loss(true, Modules::VDNMixer.new(n_agents: AGENTS), [])
    when 'qmix' then q_loss(true, qmixer, [:state])
    when 'qmix_lambda' then q_loss(false, qmixer, [:state], :td_lambda, lmbda: 0.8)
    else multi_agent_ppo(name)
    end
  end

  def multi_agent_ppo(name)
    options = { 'mappo' => {}, 'ippo' => { value_norm: Modules::RunningValueNorm.new },
                'mappo_norm' => { value_norm: Modules::PopArtValueNorm.new(beta: 0.9), clip_value: 0.2 } }
    klass = name == 'ippo' ? Objectives::IPPOLoss : Objectives::MAPPOLoss
    loss = policy_loss(klass, 3, 4, centralized: name != 'ippo', share_params: name != 'mappo_norm', **options[name])
    loss.set_keys(reward: %i[agents reward]) if name == 'ippo'
    loss.make_value_estimator(gamma: 0.9, lmbda: 0.8)
  end

  def qmixer = Modules::QMixer.new(state_shape: [5], n_agents: AGENTS, mixing_embed_dim: 8)

  def q_loss(shared, mixer, keys, estimator = :td0, **options)
    actor = q_actor(mlp(4, n_agents: AGENTS, centralized: false, share_params: shared))
    loss = Objectives::QMixerLoss.new(actor, mixer_module(mixer, keys))
    loss.make_value_estimator(estimator, gamma: 0.9, **options)
  end

  def check_loss(name, reference)
    loss = build_loss(name)
    networks = loss.networks.zip(reference['networks'].values).select(&:last)
    networks.each { |network, state| load_weights(network.networks.first, state['weights']) }
    halve_targets(loss)
    batch = TensorDict.new(Reference.tensors(reference['input']), [2, 6])
    losses = loss.call(batch)
    reference['output'].except(*UNCOMPARED).each do |key, entry|
      assert_close Reference.tensor(entry), losses[key.to_sym], key, tolerance: 1e-4
    end
    loss.total(losses).backward
    networks.each { |network, state| check_gradients(network.networks.first, state['grads']) }
    check_extras(loss, reference, batch)
  end

  def check_extras(loss, reference, batch)
    if reference.key?('priority')
      assert_close Reference.tensor(reference['priority']), batch[:td_error],
                   tolerance: 1e-4
    end
    return unless reference.key?('advantage')

    loss.value_estimator.call(batch)
    %i[advantage value_target].each do |key|
      assert_close Reference.tensor(reference[key.to_s]), batch[key], key, tolerance: 1e-4
    end
  end

  # Wagi sieci docelowych w danych z Pythona to połowa wag uczonych.
  def halve_targets(loss)
    loss.target_pairs.each do |network, target|
      T::NoGradGuard.new do
        network.parameters.zip(target.parameters) { |source, copy| copy.copy_(source * 0.5) }
      end
    end
  end

  def load_weights(net, state)
    T::NoGradGuard.new { each_pair(net, state) { |parameter, value| parameter.copy_(value) } }
  end

  def check_gradients(net, state)
    each_pair(net, state) do |parameter, value, name|
      assert_close value, parameter.grad, "gradient of #{name}", tolerance: 1e-4 * [1, value.abs.max.item].max
    end
  end

  # Python trzyma osobne wagi agentów w jednym tensorze z wymiarem agentów na początku.
  def each_pair(net, state)
    separate = net.respond_to?(:share_params) && !net.share_params
    net.named_parameters.each do |name, parameter|
      agent, rest = name.to_s.match(/\A(?:agent(\d)\.layers\.)?(.+)\z/).captures
      value = Reference.tensor(state.fetch(state.keys.find { |key| key.end_with?(".#{rest}") }))
      yield parameter, (separate ? value.select(0, agent.to_i) : value), name
    end
  end

  def gae_input(value, following, reward, done)
    TensorDict.new({ state_value: value,
                     next: { state_value: following, reward: reward, done: done, terminated: done } }, [2, 5])
  end

  def choice_batch(size)
    state = T.eye(2).index_select(0, T.randint(2, [size]))
    action = T.randint(2, [size, 2])
    observation = state.unsqueeze(1).expand([size, 2, 2])
    reward = action.eq(state.argmax(-1).unsqueeze(-1)).to(:float32).prod(-1, true)
    ended = T.ones([size, 1], dtype: :bool)
    group = TensorDict.new({ observation: observation, action: action }, [size, 2])
    following = { state: state, agents: TensorDict.new({ observation: observation }, [size, 2]), reward: reward,
                  done: ended, terminated: ended }
    TensorDict.new({ state: state, agents: group, next: following }, [size])
  end

  def assert_loss_state(loss)
    copy = policy_loss(Objectives::MAPPOLoss, 14, 5, centralized: true, share_params: true,
                                                     value_norm: Modules::PopArtValueNorm.new)
    copy.load_state_dict(loss.state_dict)
    assert_close loss.value_norm.scale, copy.value_norm.scale
    loss.parameters.zip(copy.parameters) { |expected, actual| assert_close expected, actual }
  end
end
