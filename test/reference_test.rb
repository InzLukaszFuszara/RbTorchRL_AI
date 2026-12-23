# frozen_string_literal: true

require_relative 'test_helper'

# Porównanie z wynikami oryginalnej biblioteki TorchRL.
class ReferenceTest < TorchTest
  OBS = 3
  ACT = 2
  ACTIONS = 4
  EPS = 1e-4

  # Klasa straty, budowa sieci i opcje. Opcje odpowiadają tools/torchrl_reference.py.
  ALPHA = { alpha_init: 0.5, target_entropy: -2.0 }.freeze
  CASES = {
    dqn: [:DQNLoss, %i[q_actor], {}],
    double_dqn: [:DQNLoss, %i[q_actor], { double_dqn: true }],
    dqn_weighted: [:DQNLoss, %i[q_actor], {}],
    dqn_td_lambda: [:DQNLoss, %i[q_actor], {}],
    ddpg: [:DDPGLoss, %i[deterministic_actor q_network], {}],
    td3: [:TD3Loss, %i[deterministic_actor q_network], { bounds: [-1.0, 1.0] }],
    td3_bc: [:TD3BCLoss, %i[deterministic_actor q_network], { bounds: [-1.0, 1.0] }],
    sac: [:SACLoss, %i[tanh_actor q_network], ALPHA],
    discrete_sac: [:DiscreteSACLoss, %i[discrete_actor discrete_q_network],
                   { num_actions: ACTIONS, action_space: :one_hot, alpha_init: 0.5, target_entropy: 0.7 }],
    iql: [:IQLLoss, %i[tanh_actor q_network critic], { expectile: 0.7, temperature: 3.0 }],
    a2c: [:A2CLoss, %i[normal_actor critic], { loss_critic_type: :l2 }],
    ppo: [:PPOLoss, %i[normal_actor critic], {}],
    clip_ppo: [:ClipPPOLoss, %i[normal_actor critic], { clip_epsilon: 0.1, normalize_advantage: true }],
    clip_ppo_value: [:ClipPPOLoss, %i[normal_actor critic], { clip_value: 0.2, critic_coeff: 0.5 }],
    kl_ppo: [:KLPENPPOLoss, %i[normal_actor critic], { beta: 0.7, increment: 1.0 }],
    reinforce: [:ReinforceLoss, %i[normal_actor critic], {}],
    bc: [:BCLoss, %i[normal_actor], {}],
    redq: [:REDQLoss, %i[tanh_actor q_network], { num_qvalue_nets: 3, **ALPHA }],
    crossq: [:CrossQLoss, %i[tanh_actor normalized_q_network], ALPHA],
    tqc: [:TQCLoss, %i[tanh_actor quantile_network],
          { num_qvalue_nets: 2, top_quantiles_to_drop_per_net: 1, **ALPHA }],
    cql: [:CQLLoss, %i[tanh_actor q_network], { num_random: 4, **ALPHA }],
    cql_lagrange: [:CQLLoss, %i[tanh_actor q_network],
                   { num_random: 4, with_lagrange: true, lagrange_thresh: 0.3, min_q_weight: 2.0, temperature: 1.5,
                     deterministic_backup: false, **ALPHA }],
    cql_max_backup: [:CQLLoss, %i[tanh_actor q_network], { num_random: 4, max_q_backup: true, **ALPHA }],
    # TorchRL 0.15 pomija tu sieć docelową, więc porównanie jest możliwe tylko bez niej.
    discrete_cql: [:DiscreteCQLLoss, %i[q_actor], { delay_value: false }],
    discrete_iql: [:DiscreteIQLLoss, %i[discrete_actor discrete_q_network critic],
                   { action_space: :one_hot, expectile: 0.7, temperature: 3.0 }],
    fql: [:FQLLoss, %i[flow_policy one_step_policy q_network], { alpha: 3.0 }],
    fql_min: [:FQLLoss, %i[flow_policy one_step_policy q_network], { q_aggregation: :min, normalize_q_loss: true }],
    distributional_dqn: [:DistributionalDQNLoss, %i[distributional_actor], { gamma: 0.9 }]
  }.freeze
  # TorchRL zwraca maksima tylko w DDPG, a wariancję i ESS liczy po pierwszym wymiarze wsadu, tu [2, 6] zamiast [12].
  UNCOMPARED = %w[pred_value_max target_value_max explained_variance ESS].freeze
  BUFFERS = %w[running_mean running_var num_batches_tracked].freeze
  ON_POLICY = %i[a2c ppo clip_ppo clip_ppo_value kl_ppo reinforce].freeze

  def test_every_reference_case_is_covered
    assert_equal Reference::DATA['losses'].keys.map(&:to_sym).sort, CASES.keys.sort
  end

  CASES.each_key do |name|
    define_method(:"test_#{name}_matches_torchrl") { check_loss(name, Reference::DATA['losses'].fetch(name.to_s)) }
  end

  def test_value_functional_matches_torchrl
    input = Reference.tensors(Reference::DATA.dig('functional', 'input'))
    value, *signals = input.values_at(:value, :next_value, :reward, :done, :terminated)
    functional = Objectives::ValueFunctional
    gae = functional.generalized_advantage_estimate(0.9, 0.8, value, *signals)
    vtrace = functional.vtrace_advantage_estimate(0.9, input[:log_pi], input[:log_mu], value, *signals)
    actual = { gae_advantage: gae[0], gae_target: gae[1], vtrace_advantage: vtrace[0], vtrace_target: vtrace[1],
               td0: functional.td0_return_estimate(0.9, signals[0], signals[1], signals[3]),
               td1: functional.td1_return_estimate(0.9, *signals),
               td_lambda: functional.td_lambda_return_estimate(0.9, 0.8, *signals),
               reward2go: functional.reward2go(signals[1], signals[2], 0.9) }
    compare(Reference::DATA.dig('functional', 'output'), actual)
  end

  def test_distributions_match_torchrl
    input = Reference.tensors(Reference::DATA.dig('distributions', 'input'))
    actual = { **continuous(input), **truncated(input), **discrete(input) }
    compare(Reference::DATA.dig('distributions', 'output'), actual)
  end

  def test_batch_renorm_matches_torchrl
    reference = Reference::DATA['batch_renorm']
    batches = Reference.tensor(reference['input']).unbind(0)
    layer = Modules::BatchRenorm1d.new(ACT, warmup_steps: 0)
    outputs = batches.map { |batch| layer.forward(batch) }
    layer.eval
    assert_close Reference.tensor(reference['output']), T.stack([*outputs, layer.forward(batches.first)], 0)
  end

  private

  def compare(expected, actual)
    assert_equal expected.keys.map(&:to_sym).sort, actual.keys.sort
    expected.each { |key, entry| assert_close Reference.tensor(entry), actual[key.to_sym], key, tolerance: EPS }
  end

  def continuous(input)
    loc, scale, value = input.values_at(:loc, :scale, :value)
    tanh, squashed = [false, true].map do |tanh_loc|
      Distributions::TanhNormal.new(loc: loc, scale: scale, low: -2.0, high: 2.0, tanh_loc: tanh_loc)
    end
    normal = Distributions::IndependentNormal.new(loc: loc, scale: scale)
    other = Distributions::IndependentNormal.new(loc: loc * 0.5, scale: scale + 0.3)
    extracted = Modules::NormalParamExtractor.new.forward(T.cat([loc, scale], -1))
    { tanh_log_prob: tanh.log_prob(value), tanh_deterministic: tanh.deterministic_sample,
      tanh_loc_log_prob: squashed.log_prob(value), normal_log_prob: normal.log_prob(value),
      normal_entropy: normal.entropy, normal_kl: Distributions.kl_divergence(normal, other),
      extracted_loc: extracted[0], extracted_scale: extracted[1] }
  end

  def truncated(input)
    loc, scale, value = input.values_at(:loc, :scale, :value)
    truncated = Distributions::TruncatedNormal.new(loc: loc, scale: scale, low: -2.0, high: 2.0)
    exponential = Modules::NormalParamExtractor.new(scale_mapping: :exp).forward(T.cat([loc, scale], -1))
    { truncated_log_prob: truncated.log_prob(value), truncated_mean: truncated.mean, truncated_mode: truncated.mode,
      truncated_entropy: truncated.entropy, exp_scale: exponential.last }
  end

  def discrete(input)
    masked = Distributions::Categorical.new(logits: input[:logits], mask: input[:mask])
    one_hot = Distributions::OneHotCategorical.new(logits: input[:logits])
    { ordinal_logits: Distributions::Ordinal.new(scores: input[:logits]).logits,
      masked_log_prob: masked.log_prob(T.zeros([5], dtype: :int64)), categorical_entropy: one_hot.entropy,
      categorical_log_prob: one_hot.log_prob(one_hot.mode) }
  end

  def check_loss(name, reference)
    loss = build_loss(name)
    networks = load_networks(loss, reference['networks'])
    input = Reference.tensors(reference['input'])
    batch = TensorDict.new(input, input[:observation].sizes[0...-1])
    losses = without_noise { loss.call(batch) }
    check_outputs(reference['output'], losses)
    losses.keys.grep(/^loss/).map { |key| losses[key] }.inject(:+).backward
    networks.each do |network, state|
      check_gradients(network, state['grads'])
      check_buffers(network, state['weights'])
    end
    check_extras(reference, loss, batch)
  end

  def build_loss(name)
    type, networks, options = CASES.fetch(name)
    loss = Objectives.const_get(type).new(*networks.map { |network| send(network) }, **options)
    return loss if %i[bc distributional_dqn].include?(name)

    estimator = ON_POLICY.include?(name) ? :gae : :td0
    estimator = :td_lambda if name == :dqn_td_lambda
    loss.make_value_estimator(estimator, gamma: 0.9, **(estimator == :td0 ? {} : { lmbda: 0.8 }))
  end

  # Wczytuje wagi i zwraca pary: sieć oraz jej zapis. Wagi sieci docelowych to połowa wag uczonych.
  def load_networks(loss, reference)
    networks = loss.networks.flat_map(&:networks).zip(reference_order(reference))
    T::NoGradGuard.new do
      networks.each do |network, state|
        network.named_parameters.each { |name, parameter| parameter.copy_(find(state['weights'], name)) }
      end
      loss.target_pairs.each do |source, target|
        source.parameters.zip(target.parameters) { |from, to| to.copy_(from * 0.5) }
      end
    end
    networks
  end

  def reference_order(reference)
    reference.values_at('actor_network', 'qvalue_network', 'value_network', 'critic_network',
                        'flow_policy').compact.flatten
  end

  # Nazwy warstw: layers.0.weight w Ruby to 0.weight w Pythonie.
  def find(state, name)
    name = name.to_s.sub('layers.', '')
    Reference.tensor(state.fetch(name) { state.fetch("0.#{name}") })
  end

  def without_noise(&block)
    stubs = { randn_like: ->(tensor, **) { T.zeros_like(tensor) }, randperm: ->(count) { T.arange(count) },
              randn: ->(size, **options) { T.zeros(size, **options) },
              rand: ->(size, **options) { T.full(size, 0.5, **options) } }
    stubs.inject(block) { |inner, (name, stub)| ->(*) { T.stub(name, stub, &inner) } }.call
  end

  # Miary, które TorchRL zwraca bez uśredniania, są porównywane jako średnie.
  def check_outputs(expected, losses)
    expected.each do |key, entry|
      next if UNCOMPARED.include?(key) || !losses.key?(key.to_sym)

      value = Reference.tensor(entry)
      value = value.select(0, 0) if key == 'state_action_value_actor' && value.dim == 3
      actual = losses[key.to_sym]
      assert_close value.to(:float32).mean, actual.to(:float32).mean, key, tolerance: EPS
    end
    assert_equal loss_keys(expected.keys), loss_keys(losses.keys)
  end

  def loss_keys(keys)
    keys.map(&:to_s).select { |key| key.start_with?('loss') }.sort
  end

  def check_gradients(network, expected)
    network.named_parameters.each do |name, parameter|
      assert_close find(expected, name), parameter.grad, "gradient of #{name}", tolerance: EPS
    end
  end

  def check_buffers(network, expected)
    network.named_buffers.each do |name, buffer|
      assert_close find(expected, name), buffer, name if BUFFERS.include?(name.to_s.split('.').last)
    end
  end

  def check_extras(reference, loss, batch)
    if reference['priority']
      expected = Reference.tensor(reference['priority'])
      assert_close expected.reshape(batch.batch_size + [1]), batch[:td_error], 'priority', tolerance: EPS
    end
    %i[log_alpha log_alpha_prime].each do |name|
      expected = reference["#{name}_grad"]
      assert_close Reference.tensor(expected), loss.public_send(name).grad, name, tolerance: EPS if expected
    end
  end

  def mlp(inputs, outputs)
    Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: [8], activation: :tanh)
  end

  def q_actor
    Modules::QValueActor.new(mlp(OBS, ACTIONS), action_space: :one_hot)
  end

  def deterministic_actor
    Modules::Actor.new(Modules::Sequential.new(mlp(OBS, ACT), Modules.build_activation(:tanh)))
  end

  def q_network
    Modules::ValueOperator.new(mlp(OBS + ACT, 1), in_keys: %i[observation action])
  end

  def flow_policy = Modules::FlowMatchingPolicy.new(mlp(OBS + ACT + 1, ACT), action_dim: ACT, num_steps: 4)
  def one_step_policy = Modules::OneStepPolicy.new(mlp(OBS + ACT, ACT), action_dim: ACT)

  def normalized_q_network
    network = Modules::MLP.new(in_features: OBS + ACT, out_features: 1, num_cells: [8],
                               norm_class: Modules::BatchRenorm1d)
    Modules::ValueOperator.new(network, in_keys: %i[observation action])
  end

  def quantile_network
    Modules::ValueOperator.new(mlp(OBS + ACT, 5), in_keys: %i[observation action])
  end

  def distributional_actor
    Modules::DistributionalQValueActor.new(mlp(OBS, [7, ACTIONS]), action_space: :one_hot,
                                                                   support: T.linspace(-2.0, 2.0, 7))
  end

  def critic
    Modules::ValueOperator.new(mlp(OBS, 1))
  end

  def gaussian_actor(distribution)
    network = Modules::Sequential.new(mlp(OBS, 2 * ACT), Modules::NormalParamExtractor.new)
    parameters = Modules::TensorDictModule.new(network, in_keys: [:observation], out_keys: %i[loc scale])
    Modules::ProbabilisticActor.new(parameters, in_keys: %i[loc scale], distribution_class: distribution,
                                                return_log_prob: true)
  end

  def tanh_actor = gaussian_actor(Distributions::TanhNormal)
  def normal_actor = gaussian_actor(Distributions::IndependentNormal)

  def discrete_actor
    parameters = Modules::TensorDictModule.new(mlp(OBS, ACTIONS), in_keys: [:observation], out_keys: [:logits])
    Modules::ProbabilisticActor.new(parameters, in_keys: [:logits],
                                                distribution_class: Distributions::OneHotCategorical)
  end

  def discrete_q_network
    Modules::TensorDictModule.new(mlp(OBS, ACTIONS), in_keys: [:observation], out_keys: [:action_value])
  end
end
