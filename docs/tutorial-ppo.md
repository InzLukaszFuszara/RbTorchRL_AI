# PPO krok po kroku

W tym tutorialu zbudujesz bez gotowego trenera pętlę uczenia PPO dla CartPole. Każdy blok korzysta z poprzednich.

## Środowisko

Jeden obiekt prowadzi osiem gier naraz. `StepCounter` kończy grę po 200 krokach, a `RewardSum` sumuje nagrody.

```ruby
require 'rbtorchrl_ai'

RL = RbTorchRLAI
T = RbTorchAI
T.manual_seed(0)

env = RL::Envs::TransformedEnv.new(
  RL::Envs::CartPoleEnv.new(batch_size: [8], seed: 0),
  RL::Envs::StepCounter.new(max_steps: 200),
  RL::Envs::RewardSum.new
)
p env.batch_size # [8]
p env.reset.keys # [:state, :observation, :done, :terminated, :truncated, :step_count, :episode_reward]
```

## Polityka i krytyk

`TensorDictModule` mówi, z jakich wpisów słownika korzysta sieć i gdzie zapisuje wynik. `ProbabilisticActor` losuje
akcję z rozkładu i zapisuje jej logarytm prawdopodobieństwa, którego potrzebuje PPO.

```ruby
logits = RL::Modules::TensorDictModule.new(
  RL::Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [64, 64]),
  in_keys: [:observation], out_keys: [:logits]
)
actor = RL::Modules::ProbabilisticActor.new(
  logits, in_keys: [:logits], distribution_class: RL::Modules::Distributions::Categorical, return_log_prob: true
)
critic = RL::Modules::ValueOperator.new(RL::Modules::MLP.new(in_features: 4, out_features: 1, num_cells: [64, 64]))
data = env.rollout(5, policy: actor)
p data[:action].sizes # [8, 5]
```

Czas jest zawsze ostatnim wymiarem wsadu, a dane następnego kroku są pod kluczem `:next`.

## Strata i przewaga

`GAE` dodaje do danych wpisy `:advantage` i `:value_target`. Strata zwraca słownik, a `total` sumuje wpisy `loss_*`.

```ruby
advantage = RL::Objectives::GAE.new(gamma: 0.99, lmbda: 0.95, value_network: critic)
loss = RL::Objectives::ClipPPOLoss.new(actor, critic, normalize_advantage: true)
optimizer = T::Optim::Adam.new(loss.parameters, lr: 1e-3)
losses = loss.call(advantage.call(data))
p losses.keys.grep(/^loss/) # [:loss_objective, :loss_entropy, :loss_critic]
```

## Pętla uczenia

Kolektor zbiera kolejne partie i sam zaczyna nowe gry. Każda partia służy do kilku przejść optymalizacji.

```ruby
collector = RL::Collectors::Collector.new(env, actor, frames_per_batch: 1024, total_frames: 10_240)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(1024),
                                    sampler: RL::Data::SamplerWithoutReplacement.new, batch_size: 256)
collector.each do |batch|
  buffer.clear
  buffer.extend(advantage.call(batch).flatten)
  16.times do
    optimizer.zero_grad
    loss.total(loss.call(buffer.sample)).backward
    T::Nn::Utils.clip_grad_norm_(loss.parameters, 1.0)
    optimizer.step
  end
end
p collector.frames # 10240
```

## Ocena

W trybie `:deterministic` polityka wybiera najbardziej prawdopodobną akcję.

```ruby
score = T::NoGradGuard.new do
  RL::Modules.with_exploration_type(:deterministic) do
    env.rollout(200, policy: actor, break_when_any_done: false)[:next, :episode_reward].amax([1]).mean.item
  end
end
p score > 60 # true
```

Losowa polityka utrzymuje drążek przez około 20 kroków. Dłuższe uczenie prowadzi do 200 kroków.

To samo robi w jednym wywołaniu `PPOTrainer.from_env`, razem z zapisem kopii i oceną. Zobacz
[Gotowe trenery](../README.md#gotowe-trenery) i `examples/ppo_trainer_cartpole.rb`.
