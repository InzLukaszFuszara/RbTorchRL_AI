# frozen_string_literal: true

require_relative 'test_helper'

# Decision Transformer, dyfuzja, polityki przepływowe i ACT: porównanie z TorchRL i własności.
class OfflineModelsTest < TorchTest
  D = RbTorchRLAI::Data
  DATA = Reference::DATA['offline']
  DT_OPTIONS = { hidden_size: 8, num_layers: 2, num_heads: 2, inner_size: 16, max_positions: 30, resid_dropout: 0.0,
                 attn_dropout: 0.0 }.freeze
  DT_KEYS = %i[observation action return_to_go].freeze
  # Nazwy części w Ruby i w Pythonie.
  NAMES = {
    /block(\d)\./ => 'transformer.h.\1.', 'attn_norm' => 'ln_1', 'c_attn' => 'attn.c_attn',
    'attn_proj' => 'attn.c_proj', 'mlp_norm' => 'ln_2', 'c_fc' => 'mlp.c_fc', 'mlp_proj' => 'mlp.c_proj',
    'positions' => 'transformer.wpe.weight', 'ln_f' => 'transformer.ln_f', 'cls_embed' => 'cls_embed.weight',
    'action_queries' => 'action_queries.weight', 'score_network.layers' => 'score_network',
    /encoder(\d)/ => 'cvae_encoder.layers.\1', /(?<!cvae_)decoder(\d)/ => 'transformer_decoder.layers.\1'
  }.freeze
  # GPT-2 zapisuje wagi tych warstw transponowane.
  TRANSPOSED = /(c_attn|c_proj|c_fc)\.weight\z/

  def test_dt_loss_matches_torchrl
    actor = Modules::TensorDictModule.new(Modules::DTActor.new(3, 2, **DT_OPTIONS), in_keys: DT_KEYS,
                                                                                    out_keys: [:action])
    check('dt', Objectives::DTLoss.new(actor), actor)
    wrapper = Modules::DecisionTransformerInferenceWrapper.new(actor, inference_context: 3)
    dict = TensorDict.new(Reference.tensors(DATA['dt']['input']), [2])
    assert_close Reference.tensor(DATA['dt']['inferred']), wrapper.call(dict)[:action], tolerance: 1e-4
  end

  def test_online_dt_loss_matches_torchrl
    actor = online_actor
    loss = Objectives::OnlineDTLoss.new(actor, alpha_init: 0.5, target_entropy: -2.0)
    check('online_dt', loss, actor)
    assert_close Reference.tensor(DATA['online_dt']['log_alpha_grad']), loss.log_alpha.grad, tolerance: 1e-4
    assert_equal actor.parameters.size + 1, loss.parameters.size
  end

  def test_diffusion_loss_matches_torchrl
    actor = Modules::DiffusionActor.new(mlp(6, 2), action_dim: 2, num_steps: 10)
    check('diffusion_bc', Objectives::DiffusionBCLoss.new(actor), actor)
    dict = TensorDict.new(Reference.tensors(DATA['diffusion_bc']['input']), [2, 5])
    sample = Modules.with_exploration_type(:deterministic) { actor.call(dict)[:action] }
    assert_close Reference.tensor(DATA['diffusion_bc']['inferred']), sample, tolerance: 1e-4
  end

  def test_act_loss_matches_torchrl
    model = act_model
    actor = Modules::TensorDictModule.new(model, in_keys: %i[observation action_chunk],
                                                 out_keys: %i[action_pred mu log_var])
    check('act', Objectives::ACTLoss.new(actor, kl_weight: 2.0), actor)
    observation = Reference.tensor(DATA['act']['input']['observation'])
    assert_close Reference.tensor(DATA['act']['inferred']), model.forward(observation).first, tolerance: 1e-4
  end

  def test_action_chunks_match_torchrl
    dict = TensorDict.new(Reference.tensors(DATA['action_chunk']['input']), [2, 6])
    result = D::ActionChunkTransform.new(3).call(dict)
    expected = Reference.tensors(DATA['action_chunk']['output'])
    assert_close expected[:action_chunk], result[:action_chunk]
    assert_close expected[:action_is_pad], result[:action_is_pad]
  end

  def test_decision_transformer_does_not_look_ahead
    model = Modules::DecisionTransformer.new(3, 2, **DT_OPTIONS)
    model.eval
    inputs = [T.rand([4, 6, 3]), T.rand([4, 6, 2]), T.rand([4, 6, 1])]
    before = model.forward(*inputs)
    # Krok 3 widzi swój stan i sumę nagród, ale nie swoją akcję ani dalsze kroki.
    changed = inputs.map(&:clone)
    changed[1].narrow(1, 3, 3).fill_(9.0)
    [0, 2].each { |index| changed[index].narrow(1, 4, 2).fill_(9.0) }
    after = model.forward(*changed)
    assert_close before.narrow(1, 0, 4), after.narrow(1, 0, 4)
    refute T.allclose(before.narrow(1, 4, 2), after.narrow(1, 4, 2))
    assert_equal [2, 2, 6, 8], model.forward(*inputs.map { |input| input.reshape([2, 2, 6, -1]) }).sizes
    assert_raises(ArgumentError) { model.forward(*Array.new(3) { |index| T.zeros([1, 11, [3, 2, 1][index]]) }) }
  end

  def test_decision_transformer_dropout_only_in_training
    model = Modules::DTActor.new(3, 2, **DT_OPTIONS, resid_dropout: 0.5, attn_dropout: 0.5)
    inputs = [T.rand([1, 4, 3]), T.rand([1, 4, 2]), T.rand([1, 4, 1])]
    refute T.equal(model.forward(*inputs), model.forward(*inputs))
    model.eval
    assert_close model.forward(*inputs), Modules.deep_copy(model).tap(&:eval).forward(*inputs)
  end

  def test_decision_transformer_drives_an_environment
    actor = Modules::TensorDictModule.new(Modules::DTActor.new(3, 1, **DT_OPTIONS), in_keys: %i[states actions returns],
                                                                                    out_keys: [:action])
    policy = Modules::DecisionTransformerInferenceWrapper.new(actor.eval, observation: :states, action: :actions,
                                                                          return_to_go: :returns)
    env = Envs::PendulumEnv.new(batch_size: [2])
    prepare = lambda do |dict|
      dict.set(:states, dict[:observation].unsqueeze(-2).expand([2, 4, 3]))
      dict.set(:actions, T.zeros([2, 4, 1])).set(:returns, T.ones([2, 4, 1]))
      policy.call(dict)
    end
    assert_equal [2, 5, 1], env.rollout(5, policy: prepare)[:action].sizes
  end

  def test_diffusion_and_flow_policies_learn_the_data
    [diffusion_setup, flow_setup].each do |loss, policy|
      optimizer = T::Optim::Adam.new(loss.parameters, lr: 3e-3)
      400.times do
        observation = (T.rand([128, 1]) * 2) - 1
        action = observation * 0.5
        dict = { observation: observation, action: action, next: { observation: observation, reward: T.zeros([128, 1]),
                                                                   done: T.ones([128, 1], dtype: :bool),
                                                                   terminated: T.ones([128, 1], dtype: :bool) } }
        optimizer.zero_grad
        loss.total(loss.call(TensorDict.new(dict, [128]))).backward
        optimizer.step
      end
      observation = T.tensor([[-0.8], [0.0], [0.8]])
      actions = T::NoGradGuard.new { Array.new(20) { policy.call(TensorDict.new({ observation: observation }, [3]))[:action] } }
      assert_close observation * 0.5, T.stack(actions).mean([0]), policy.class.name, tolerance: 0.2
    end
  end

  def test_new_losses_reject_wrong_options
    assert_raises(ArgumentError) { Modules::OneStepPolicy.new(mlp(2, 1), action_dim: 1, low: 1.0, high: 1.0) }
    assert_raises(ArgumentError) { Modules::DecisionTransformer.new(3, 1, hidden_size: 10, num_heads: 4) }
    assert_raises(ArgumentError) do
      Objectives::FQLLoss.new(flow_policy, one_step_policy, critic, q_aggregation: :max)
    end
  end

  private

  def mlp(inputs, outputs, cells = [8])
    Modules::MLP.new(in_features: inputs, out_features: outputs, num_cells: cells, activation: :tanh)
  end

  def online_actor
    params = Modules::TensorDictModule.new(Modules::OnlineDTActor.new(3, 2, **DT_OPTIONS), in_keys: DT_KEYS,
                                                                                           out_keys: %i[loc scale])
    Modules::ProbabilisticActor.new(params, in_keys: %i[loc scale], distribution_class: Distributions::TanhNormal)
  end

  def act_model
    Modules::ACTModel.new(3, 2, chunk_size: 4, hidden_dim: 8, num_heads: 2, num_encoder_layers: 1,
                                num_decoder_layers: 2, latent_dim: 3, dropout: 0.0)
  end

  def flow_policy = Modules::FlowMatchingPolicy.new(mlp(3, 1, [64]), action_dim: 1, num_steps: 5)
  def one_step_policy = Modules::OneStepPolicy.new(mlp(2, 1, [64]), action_dim: 1)
  def critic = Modules::ValueOperator.new(mlp(2, 1), in_keys: %i[observation action])

  def flow_setup
    loss = Objectives::FQLLoss.new(flow_policy, one_step_policy, critic)
    [loss, loss.actor_network]
  end

  def diffusion_setup
    actor = Modules::DiffusionActor.new(mlp(3, 1, [64, 64]), action_dim: 1, num_steps: 20, beta_end: 0.3)
    [Objectives::DiffusionBCLoss.new(actor), actor]
  end

  # Wczytuje wagi z Pythona i porównuje wartości straty oraz gradienty.
  def check(name, loss, actor)
    reference = DATA[name]
    actor.eval
    T::NoGradGuard.new { each_pair(actor, reference['weights']) { |parameter, value| parameter.copy_(value) } }
    input = Reference.tensors(reference['input'])
    losses = without_noise { loss.call(TensorDict.new(input, input[:observation].sizes[0...-1])) }
    reference['output'].each do |key, entry|
      expected = Reference.tensor(entry)
      # Strata rzędu 4000 ma w float32 krok 0.0005, więc wynik zależy od procesora na ostatnich cyfrach.
      assert_close expected, losses[key], key, tolerance: [1e-4, 1e-6 * expected.abs.max.item].max
    end
    loss.total(losses).backward
    each_pair(actor, reference['grads']) do |parameter, value, key|
      # Duże gradienty mają błąd zaokrągleń float32 proporcjonalny do wartości.
      assert_close value, parameter.grad, "gradient of #{key}", tolerance: 1e-4 * [1, value.abs.max.item].max
    end
  end

  def each_pair(actor, state)
    actor.networks.first.named_parameters.each do |name, parameter|
      python = NAMES.inject(name.to_s) { |text, (from, to)| text.sub(from, to) }
      key = state.keys.find { |candidate| candidate.end_with?(".#{python}") }
      refute_nil key, "no reference for #{name} (#{python})"
      value = Reference.tensor(state.fetch(key))
      yield parameter, (key.match?(TRANSPOSED) ? value.t : value), key
    end
  end

  def without_noise(&block)
    stubs = { randn_like: ->(tensor, **) { T.zeros_like(tensor) },
              randn: ->(size, **) { T.zeros(size) },
              randint: ->(high, size, **) { T.full(size, high / 2, dtype: :int64) } }
    stubs.inject(block) { |inner, (name, stub)| ->(*) { T.stub(name, stub, &inner) } }.call
  end
end
