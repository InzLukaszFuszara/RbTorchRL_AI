# RbTorchRL_AI

Gem `rbtorchrl_ai` to port biblioteki [TorchRL](https://github.com/pytorch/rl) do Ruby. Obliczenia wykonuje gem
[rbtorch_ai](https://rubygems.org/gems/rbtorch_ai), czyli Ruby na LibTorch.

Gem zawiera kompletną ścieżkę uczenia ze wzmocnieniem: od środowiska do wytrenowanej polityki. Liczy na CPU,
a obsługa [kart NVIDIA](#karta-graficzna) jest napisana, ale jeszcze niesprawdzona na prawdziwej karcie.
Nie jest to cały TorchRL: [lista klas](docs/zgodnosc.md) podaje stan każdej z nich, a plany opisuje
[ROADMAP.md](ROADMAP.md).

## Dokumentacja

**[35 tutoriali po polsku i po angielsku](https://inzlukaszfuszara.github.io/RbTorchRL_AI/)** ([35 tutorials in Polish
and English](https://inzlukaszfuszara.github.io/RbTorchRL_AI/#/en)): od pierwszej gry po agentów planujących ruchy.

- [PPO krok po kroku](docs/tutorial-ppo.md)
- [Własne środowisko](docs/tutorial-srodowisko.md)
- [Własna funkcja straty](docs/tutorial-strata.md)
- [Dla znających TorchRL w Pythonie](docs/z-pythona.md)
- [Klasy TorchRL i ich odpowiedniki](docs/zgodnosc.md)
- [Wspólne interfejsy](docs/interfejsy.md)
- [Zasady wersji](docs/wersje.md)

Opis wszystkich klas i metod tworzy polecenie `bundle exec rake rdoc` w katalogu `doc`.

## Instalacja

Potrzebujesz Ruby od 3.1 do 4.0 i LibTorch 2.15.0. Najpierw zainstaluj rbtorch_ai według
[instrukcji dla Linuksa](https://github.com/InzLukaszFuszara/RbTorch_AI/blob/main/BUILDING_LINUX.md) albo
[dla Windows](https://github.com/InzLukaszFuszara/RbTorch_AI/blob/main/BUILDING_WINDOWS.md). Potem:

```sh
gem install rbtorchrl_ai
```

[Strona z tutorialami](https://inzlukaszfuszara.github.io/RbTorchRL_AI/#/pl/install) podaje wszystkie polecenia dla Linuksa.

## Pierwsze kroki

```ruby
require 'rbtorchrl_ai'

RL = RbTorchRLAI

env = RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [4], seed: 0),
                                   RL::Envs::StepCounter.new(max_steps: 200))
network = RL::Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [64])
policy = RL::Modules::QValueActor.new(network, spec: env.action_spec)

data = env.rollout(50, policy: policy, break_when_any_done: false)
p data.batch_size             # [4, 50]
p data[:next, :reward].sizes  # [4, 50, 1]

loss = RL::Objectives::DQNLoss.new(policy, double_dqn: true)
optimizer = RbTorchAI::Optim::Adam.new(loss.parameters, lr: 1e-3)
updater = RL::Objectives::SoftUpdate.new(loss, tau: 0.005)
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(10_000), batch_size: 32)
buffer.extend(data.flatten)

losses = loss.call(buffer.sample)
optimizer.zero_grad
loss.total(losses).backward
optimizer.step
updater.step
```

Używaj skrótu `RL`, a nie `include RbTorchRLAI`: Ruby od wersji 3.2 ma własną klasę `Data`, która przesłania
moduł `RbTorchRLAI::Data`.

Pełne przykłady z pętlą uczenia są w katalogu [examples](examples). Tabela podaje wyniki jednego przebiegu na jednym
wątku CPU. Inne ziarno daje inny wynik, a DQN waha się najbardziej.

| Przykład | Kroki środowiska | Czas | Wynik po uczeniu |
| --- | --- | --- | --- |
| `ruby -Ilib examples/ppo_cartpole.rb` | 100 000 | 42 s | średnio 500 z 500 kroków w epizodzie |
| `ruby -Ilib examples/ppo_trainer_cartpole.rb` | 60 000 | 57 s | `PPOTrainer` z oceną, filmami i kopiami: średnio 500 z 500 kroków |
| `ruby -Ilib examples/dqn_cartpole.rb` | 40 000 | 71 s | średnio 360 z 500 kroków w epizodzie |
| `ruby -Ilib examples/c51_cartpole.rb` | 40 000 | 79 s | średnio 500 z 500 kroków w epizodzie |
| `ruby -Ilib examples/sac_pendulum.rb` | 10 000 | 75 s | średnia suma nagród -218, losowa polityka -1134 |
| `ruby -Ilib examples/crossq_pendulum.rb` | 10 000 | 105 s | średnia suma nagród -129 |
| `ruby -Ilib examples/recurrent_ppo_cartpole.rb` | 100 000 | 54 s | bez prędkości w obserwacji: średnio 500 z 500 kroków, a sieć bez pamięci 42 |
| `ruby -Ilib examples/dqn_pixels_catch.rb` | 20 000 | 29 s | z obrazu: 100% złapanych piłek, losowa polityka 24% |
| `ruby -Ilib examples/offline_iql_pendulum.rb` | 0, zbiór 40 000 kroków | 77 s | średnia suma nagród -135, w zbiorze -1084, a klonowanie zachowania -1443 |
| `ruby -Ilib examples/mappo_spread.rb` | 600 000 | 112 s | trzej współpracujący agenci: średnia suma nagród -29,5, losowe ruchy -53,6 |
| `ruby -Ilib examples/planning_pendulum.rb` | 20 000 | 29 s | planowanie na uczonym modelu: średnia suma nagród -146, losowe akcje -1147 |
| `ruby -Ilib examples/dreamer_pendulum.rb` | 12 000 | 316 s | Dreamer V3: średnia suma nagród -128, losowe akcje -1182 |
| `ruby -Ilib examples/dreamer_pixels_catch.rb` | 16 000 | 634 s | Dreamer V3 z obrazu: 100% złapanych piłek, a dla ziaren 1 i 2 84% i 88% |
| `ruby -Ilib examples/td_mpc2_pendulum.rb` | 8000 | 304 s | TD-MPC2: średnia suma nagród -122, losowe akcje -1141 |

Przykład `parallel_ppo_gymnasium.rb` zbiera dane w czterech procesach i wymaga Pythona z Gymnasium i MuJoCo. Dla
`Hopper-v5` po 200 000 kroków średnia suma nagród wzrosła z 9 do 1597 w 252 s.

## Zakres

| Moduł | Zawartość |
| --- | --- |
| `TensorDict` | zagnieżdżone klucze, indeksowanie, zmiana kształtu, `stack`, `cat`, zapis na dysk |
| `Data` | specyfikacje: `Unbounded`, `Bounded`, `Categorical`, `OneHot`, `MultiCategorical`, `MultiOneHot`, `Binary`, `Composite`; `ReplayBuffer` i `PrioritizedReplayBuffer`; próbkowanie losowe, bez zwracania, priorytetowe i fragmentami trajektorii; `LazyMemmapStorage`, `ReplayBufferEnsemble`, `Datasets` (Minari i D4RL); `MultiStep`, `BurnInTransform`, `ActionChunkTransform`, `MCTSForest`, `arrival_records` |
| `Envs` | `PendulumEnv`, `CartPoleEnv`, `TicTacToeEnv`, `CatchEnv` (obserwacja jest obrazem), `SpreadEnv` (gra zespołowa), `ModelBasedEnv`, `SerialEnv`, `ParallelEnv`, `GymnasiumEnv`, `GymLikeEnv` (dla obiektów Ruby z interfejsem Gymnasium), `TransformedEnv` i 41 transformacji, `check_env_specs`, `step_mdp` |
| `Modules` | `MLP`, `ConvNet`, `DuelingMLP`, `NoisyLinear`, `LSTMModule`, `GRUModule`, `BatchRenorm1d`, `Actor`, `ValueOperator`, `ProbabilisticActor`, `QValueActor`, `DistributionalQValueActor`, `DecisionTransformer`, `DTActor`, `OnlineDTActor`, `DiffusionActor`, `FlowMatchingPolicy`, `OneStepPolicy`, `ACTModel`, `MultiAgentMLP`, `MultiAgentConvNet`, `VDNMixer`, `QMixer`, `PopArtValueNorm`, `RunningValueNorm`, `PercentileValueNorm`, `RSSMPrior`, `RSSMPosterior`, `RSSMRollout`, `DreamerActor`, `RSSMPriorV3`, `RSSMPosteriorV3`, `RSSMRolloutV3`, `RSSMStateEstimatorV3`, `DreamerV3MLP`, `DreamerV3Actor`, `DreamerV3DiscreteActor`, `DreamerV3ImageEncoder`, `DreamerV3ImageDecoder`, `DreamerV3Agent`, `DreamerV3BlockGRU`, `SymExpTwoHot`, `SymlogTwoHot`, `WorldModel`, `TdMpc2`, `TdMpc2QEnsemble`, `CEMPlanner`, `MPPIPlanner`, `TdMpc2Planner`, `MCTSPlanner`; rozkłady `IndependentNormal`, `TanhNormal`, `TruncatedNormal`, `Ordinal`, `Composite`, `Categorical`, `OneHotCategorical`, `Delta`; eksploracja epsilon-zachłanna, gaussowska i Ornsteina-Uhlenbecka |
| `Objectives` | DQN, Double DQN i C51, DDPG, TD3, TD3+BC, SAC, dyskretny SAC, REDQ, CrossQ, TQC, CQL i IQL (także dla akcji dyskretnych), REINFORCE, A2C, PPO (podstawowe, z obcinaniem, z karą KL), BC, Decision Transformer (`DTLoss`, `OnlineDTLoss`), `DiffusionBCLoss`, `FQLLoss`, `ACTLoss`, `QMixerLoss` (QMIX i VDN), `MAPPOLoss`, `IPPOLoss`, Dreamer (`DreamerModelLoss`, `DreamerActorLoss`, `DreamerValueLoss`), Dreamer V3 (`DreamerV3ModelLoss`, `DreamerV3ActorLoss`, `DreamerV3ValueLoss`, `DreamerV3Loss`), `TdMpc2Loss`, `RNDLoss`, `GAILLoss`, `AMPLoss`; estymatory TD(0), TD(1), TD(lambda), GAE, GAE wielu agentów i V-trace; `SoftUpdate`, `HardUpdate` |
| `Collectors`, `Trainers`, `Record` | `Collector`, `MultiSyncCollector`, `MultiAsyncCollector`, `split_trajectories`, `Trainer` ze zdarzeniami i zapisem stanu, `PPOTrainer`, `SACTrainer`, `DQNTrainer`, `DreamerV3Trainer`, `TdMpc2Trainer`, `DreamerV3Optimizer`, `Evaluator`, `Checkpointer`, `EarlyStopping`, `KLAdaptiveLR`, `KLStopping`; `CSVLogger`, `ConsoleLogger`, `TensorboardLogger`, `VideoRecorder` |

## Gotowe trenery

`PPOTrainer`, `SACTrainer` i `DQNTrainer` tworzą z podanych sieci funkcję straty, optymalizator, bufor i kolektor.
Pozostałe opcje `from_env` to hiperparametry metody i opcje klasy `Trainer`.

```ruby
env, test_env = [0, 1].map do |seed|
  RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [4], seed: seed),
                               RL::Envs::StepCounter.new(max_steps: 200))
end
network = RL::Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [32])
trainer = RL::Trainers::DQNTrainer.from_env(env, network: network, total_frames: 2000, learning_starts: 500)
trainer.attach(RL::Trainers::Evaluator.new(test_env, trainer.actor, interval: 1000, max_steps: 200))
trainer.train
p trainer.collector.frames                    # 2048
p trainer.metrics.key?(:evaluation_reward)    # true
```

Metoda `attach` dołącza składniki uczenia:

| Składnik | Działanie |
| --- | --- |
| `Evaluator` | co `interval` kroków sprawdza politykę w osobnym środowisku i zapisuje średnią sumę nagród |
| `Checkpointer` | co `interval` kroków zapisuje kopię całego uczenia i zostawia `keep` najnowszych |
| `EarlyStopping` | kończy uczenie, gdy wybrana miara nie poprawia się przez `patience` kroków |
| `KLAdaptiveLR` | dopasowuje krok uczenia PPO do rozbieżności polityk; włącza go też opcja `target_kl` w `PPOTrainer` |
| `KLStopping` | przerywa kroki PPO na bieżącej partii po przekroczeniu rozbieżności; włącza go też opcja `max_kl` |

### Wznawianie uczenia

Kopia zawiera wagi, optymalizator, bufor, bieżące epizody, statystyki transformacji, składniki i stan generatorów liczb
losowych. Zbuduj trener tak samo jak poprzednio, wczytaj kopię i uruchom `train`:

```rb
trainer.attach(RL::Trainers::Checkpointer.new('kopie', interval: 50_000))
latest = RL::Trainers::Checkpointer.latest('kopie')
trainer.load(latest) if latest
trainer.train
```

Dla środowisk Ruby, `SerialEnv` i `ParallelEnv` z takich środowisk oraz `MultiSyncCollector` wznowione uczenie daje na CPU
te same wagi, co uczenie bez przerwy. `GymnasiumEnv`, `GymLikeEnv` i `MultiAsyncCollector` zaczynają po wczytaniu nowe
epizody. Wczytuj tylko zaufane pliki.

### Miary i filmy

`TensorboardLogger` zapisuje pliki zdarzeń TensorBoard bez Pythona, a `CSVLogger` pliki CSV. Oba zapisują też filmy jako
animowane pliki PNG. `PixelRenderTransform` dodaje obraz środowiska (`CartPoleEnv`, `PendulumEnv` albo `GymnasiumEnv` z
opcją `render_mode: 'rgb_array'`), a `VideoRecorder` go nagrywa:

```rb
logger = RL::Record::TensorboardLogger.new('ppo', log_dir: 'logs') # tensorboard --logdir logs
recorder = RL::Record::VideoRecorder.new(logger, 'ocena')
test_env = RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(seed: 1),
                                        RL::Envs::PixelRenderTransform.new, recorder)
trainer.attach(RL::Trainers::Evaluator.new(test_env, actor, interval: 10_000, recorder: recorder))
```

## Karta graficzna

> Obsługa CUDA nie była jeszcze uruchomiona na karcie NVIDIA. Testy sprawdzają na CPU tylko to, czy żaden tensor nie
> zostaje na niewłaściwym urządzeniu. Jeśli masz kartę, uruchom `bundle exec ruby -Ilib -Itest test/cuda_test.rb`.

Potrzebujesz LibTorch w wersji z CUDA. Trenery przenoszą sieci, stratę i dane po podaniu opcji `device:`, a środowisko
może zostać na procesorze:

```rb
trainer = RL::Trainers::SACTrainer.from_env(env, actor: actor, qvalue: qvalue, total_frames: 100_000, device: 'cuda')
```

Przy własnym uczeniu przenieś sieci **przed** utworzeniem straty i optymalizatora, bo powstają z nich sieci docelowe:

```rb
RL::Modules.place('cuda', actor, qvalue)
loss = RL::Objectives::SACLoss.new(actor, qvalue, action_spec: env.action_spec)
env = RL::Envs::PendulumEnv.new(batch_size: [1024]).to('cuda')
```

| Element | Wybór urządzenia |
| --- | --- |
| `TensorDict` | `td.to(device: 'cuda')`, `td.device`; liczby i tablice trafiają na urządzenie słownika |
| Środowiska Ruby | `env.to('cuda')` zmienia środowisko, jego transformacje i specyfikacje |
| Bufor | `LazyTensorStorage.new(rozmiar, device: 'cpu')`; bez opcji na urządzeniu pierwszych danych |
| `Collector` | `policy_device:` dla polityki i `storing_device:` dla zebranych partii |
| `Evaluator` | `policy_device:`, domyślnie urządzenie trenera |

Generatory liczb losowych środowisk działają na procesorze, więc to samo ziarno daje te same epizody na każdym
urządzeniu. `SerialEnv`, `ParallelEnv` i `GymnasiumEnv` liczą na procesorze i przenoszą tylko wyniki. `MultiSyncCollector`
i `MultiAsyncCollector` używają w procesach kopii polityki na procesorze, bo CUDA nie działa po `fork`.

## Własna sieć

Funkcje straty z siecią docelową kopiują przekazaną sieć. Podklasa `RbTorchAI::Nn::Module` musi więc zapamiętać
argumenty konstruktora:

```ruby
class Network < RbTorchAI::Nn::Module
  extend RbTorchRLAI::Modules::Rebuildable

  def initialize(width)
    super('Network')
    @layer = register_module('layer', RbTorchAI::Nn::LinearImpl.new(4, width))
  end

  def forward(input) = @layer.forward(input)
end
```

## Sieci rekurencyjne

`LSTMModule` i `GRUModule` pracują w dwóch trybach. W środowisku wykonują jeden krok i przekazują stan przez słownik.
W funkcjach straty i estymatorach wartości przetwarzają całe sekwencje, w których czas jest ostatnim wymiarem wsadu.

```ruby
gru = RL::Modules::GRUModule.new(input_size: 4, hidden_size: 64, in_key: :observation, out_key: :features)
env = RL::Envs::TransformedEnv.new(RL::Envs::CartPoleEnv.new(batch_size: [4]),
                                   RL::Envs::InitTracker.new,     # wpis :is_init, granice epizodów
                                   gru.make_tensordict_primer)    # zerowy stan po resecie
head = RL::Modules::QValueActor.new(RL::Modules::MLP.new(in_features: 64, out_features: 2), in_keys: [:features],
                                    spec: env.action_spec)
policy = RL::Modules::TensorDictSequential.new(gru, head)
data = env.rollout(50, policy: policy, break_when_any_done: false)
loss = RL::Objectives::DQNLoss.new(policy).call(data)
```

Poza funkcją straty tryb sekwencji włącza `Modules.with_recurrent_mode(true) { ... }`. Metody on-policy zapisują
w buforze całe sekwencje (`Trainer` z `flatten: false`), a off-policy losują fragmenty (`SliceSampler`,
`PrioritizedSliceSampler`). `Data::BurnInTransform` odświeża stan początkowy fragmentu bieżącymi wagami.

## Zbieranie danych w kilku procesach

`MultiSyncCollector` i `MultiAsyncCollector` uruchamiają w każdym procesie środowisko i kopię polityki. Przed każdą
partią proces otrzymuje bieżące wagi i postęp eksploracji. Blok tworzy środowisko już w procesie potomnym.

```ruby
network = RL::Modules::MLP.new(in_features: 4, out_features: 2, num_cells: [64])
policy = RL::Modules::QValueActor.new(network, spec: RL::Data::Categorical.new(2))
collector = RL::Collectors::MultiSyncCollector.new(2, policy, frames_per_batch: 100, total_frames: 200) do |index|
  RL::Envs::CartPoleEnv.new(seed: index)
end
collector.each { |batch| p batch.batch_size } # [2, 50]
collector.close
```

`MultiSyncCollector` łączy dane wszystkich procesów w jedną partię i pasuje do metod on-policy.
`MultiAsyncCollector` oddaje partię z procesu, który skończył pierwszy, więc pasuje do metod off-policy.
`ParallelEnv` rozdziela na procesy same środowiska, a polityka działa w procesie głównym na całym wsadzie.

Tabela podaje liczbę kroków na sekundę dla czterech środowisk i czterech rdzeni CPU, razem z obliczeniem akcji przez
sieć MLP 64x64 (`tools/bench_parallel.rb`):

| Środowisko | `SerialEnv` | `ParallelEnv` | `MultiSyncCollector` | `MultiAsyncCollector` |
| --- | --- | --- | --- | --- |
| `CartPoleEnv` (Ruby) | 1200 | 700 | 2900 | 2900 |
| `CartPole-v1` | 900 | 800 | 2400 | 3300 |
| `Hopper-v5` | 800 | 700 | 2100 | 2500 |
| `HumanoidStandup-v5` | 600 | 1000 | 1600 | 2100 |

To wyniki jednego przebiegu, a kolejne różniły się nawet o 40%.

`ParallelEnv` przesyła dane po każdym kroku, więc opłaca się dopiero dla wolnych środowisk. Środowiska wbudowane
w gem najszybciej liczy jeden proces z `batch_size`. Procesy potomne wymagają funkcji `fork`, której nie ma
w Windows. Działa tam `SerialEnv` ze zwykłym kolektorem.

## Środowiska Gymnasium

`GymnasiumEnv` uruchamia środowisko w osobnym procesie Pythona. Gem nie ma zależności od Pythona, a interpreter
z pakietem `gymnasium` wskazuje opcja `python:` albo zmienna `RBTORCHRL_PYTHON`:

```rb
env = RL::Envs::TransformedEnv.new(RL::Envs::GymnasiumEnv.new('Hopper-v5', python: 'venv/bin/python', seed: 0),
                                   RL::Envs::DoubleToFloat.new) # MuJoCo podaje float64
env.rollout(100)
env.close
```

Obsługiwane są przestrzenie `Discrete`, `Box`, `MultiDiscrete`, `MultiBinary` oraz, w obserwacjach, `Dict`. Most
sprawdzono z Gymnasium 1.4.0: `CartPole-v1` daje tę samą trajektorię co `CartPoleEnv` z różnicą poniżej 1e-6.

## Uczenie offline i duże bufory

`LazyMemmapStorage` trzyma dane w plikach mapowanych do pamięci, więc bufor może być większy niż RAM. Inny program
otworzy te same pliki przez `open`. `ReplayBufferEnsemble` losuje partie z kilku buforów naraz.

```ruby
offline = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyMemmapStorage.new(10_000)) # directory: 'bufor' zachowa pliki
online = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(10_000))
env = RL::Envs::PendulumEnv.new(batch_size: [4])
[offline, online].each { |buffer| buffer.extend(env.rollout(50).flatten) }

mixed = RL::Data::ReplayBufferEnsemble.new(offline, online, batch_size: 32, fractions: [0.75, 0.25])
p mixed.sample[:buffer_ids].sum.item # 8 elementów z bufora numer 1
```

`Data::Datasets` zamienia gotowe zbiory na pliki `LazyMemmapStorage`. Robi to osobny proces Pythona z pakietem `minari`
albo `h5py`. Kolejne uruchomienia czytają gotowe pliki i nie potrzebują Pythona:

```rb
storage = RL::Data::Datasets.minari('mujoco/hopper/medium-v0', directory: 'dane/hopper', download: true)
storage = RL::Data::Datasets.d4rl('hopper_medium-v2.hdf5', directory: 'dane/hopper-d4rl')
buffer = RL::Data::ReplayBuffer.new(storage: storage, batch_size: 256)
```

Most sprawdzono z Minari 0.6.0 i h5py 3.16.0 na zbiorach utworzonych lokalnie, bez pobierania z serwera Minari.

## Wielu agentów

Dane agentów trafiają do wspólnego wpisu, np. `:agents`, z wymiarem agentów za wymiarami wsadu. Środowisko podaje wtedy
`action_spec` jako `Composite`, a w razie potrzeby tak samo `reward_spec`. Koniec epizodu jest wspólny dla wszystkich.

```ruby
env = RL::Envs::SpreadEnv.new(n_agents: 3, batch_size: [4])
network = RL::Modules::MultiAgentMLP.new(in_features: 14, out_features: 5, n_agents: 3,
                                         centralized: false,  # każdy agent widzi tylko swoje obserwacje
                                         share_params: true)  # wszyscy mają wspólne wagi
values = %i[action_value action chosen_action_value].map { |key| [:agents, key] }
actor = RL::Modules::QValueActor.new(network, in_keys: [%i[agents observation]], out_keys: values,
                                              action_space: :categorical)
mixer = RL::Modules::TensorDictModule.new(RL::Modules::QMixer.new(state_shape: 18, n_agents: 3),
                                          in_keys: [values.last, :state], out_keys: [:chosen_action_value])
data = env.rollout(50, policy: actor)
loss = RL::Objectives::QMixerLoss.new(actor, mixer).call(data)
p data[:agents, :action].sizes
```

`MAPPOLoss` uczy polityki z krytykiem, który widzi wszystkich agentów, a `IPPOLoss` z krytykiem osobnym dla każdego.
Kompletny przykład to [examples/mappo_spread.rb](examples/mappo_spread.rb).

## Modele świata i planowanie

`CEMPlanner` i `MPPIPlanner` nie potrzebują uczonej polityki. W każdym kroku sprawdzają wiele ciągów akcji
w symulatorze albo w `ModelBasedEnv`, czyli środowisku, którego ruch przewiduje sieć.

```ruby
env = RL::Envs::PendulumEnv.new(batch_size: [2])
planner = RL::Modules::CEMPlanner.new(RL::Envs::PendulumEnv.new, planning_horizon: 10, optim_steps: 2,
                                                                 num_candidates: 50, top_k: 5)
p env.rollout(5, policy: planner)[:action].sizes
```

`MCTSPlanner` przeszukuje drzewo gry. `player_key` wskazuje wpis z numerem gracza, a `evaluator` może zastąpić
losowe dogrywki siecią, jak w AlphaZero.

```ruby
env = RL::Envs::TicTacToeEnv.new
player = RL::Modules::MCTSPlanner.new(env, simulations: 50, observation_keys: %i[board turn], player_key: :turn)
p env.rollout(9, policy: player)[:next, :done].any.item
```

Planowanie na modelu uczonym z danych pokazuje [examples/planning_pendulum.rb](examples/planning_pendulum.rb).

### Dreamer

Dreamer uczy politykę wyłącznie na trajektoriach wyobrażonych przez model świata. `DreamerV3Loss` łączy trzy straty:
modelu, polityki i krytyka, więc wystarczy jedno wywołanie na sekwencji `[wsad, czas]`. Całość, od danych do gotowej
polityki, pokazuje [examples/dreamer_pendulum.rb](examples/dreamer_pendulum.rb).

`RSSMRolloutV3` oczekuje zapisów dotarcia do obserwacji: akcja w zapisie to ta, która do obserwacji doprowadziła.
Zebrane przejścia zamienia na taki układ `Data.arrival_records`, a środowisko potrzebuje transformacji `InitTracker`:

```ruby
env = RL::Envs::TransformedEnv.new(RL::Envs::PendulumEnv.new(batch_size: [2]), RL::Envs::InitTracker.new)
p RL::Data.arrival_records(env.rollout(10)).batch_size
```

`DreamerV3Agent` buduje wszystkie sieci na podstawie specyfikacji środowiska, a `DreamerV3Trainer` prowadzi uczenie.
Obserwacja może być wektorem albo obrazem `[kanały, wysokość, szerokość]`, a akcja ciągła albo dyskretna. Tak wygląda
gra w łapanie piłki, w której agent widzi tylko piksele:

```ruby
env = RL::Envs::TransformedEnv.new(RL::Envs::CatchEnv.new(rows: 8, columns: 8, cell: 2, batch_size: [4]),
                                   RL::Envs::PermuteTransform.new([-1, -3, -2]))
agent = RL::Modules::DreamerV3Agent.new(env, observation_key: :pixels, hidden_dim: 32, belief_dim: 32,
                                             num_categoricals: 4, num_classes: 4, num_blocks: 2,
                                             image: { depth: 4, mults: [1, 2], kernel_size: 3 })
trainer = RL::Trainers::DreamerV3Trainer.from_env(env, agent: agent, total_frames: 128, frames_per_batch: 64,
                                                       batch_size: 4, slice_len: 8, replay_ratio: 1)
trainer.train
p trainer.optim_count                         # 4
```

`replay_ratio` to liczba kroków z bufora użytych w uczeniu na jeden krok środowiska. Wartości, przy których agent się
uczy, zawiera [examples/dreamer_pixels_catch.rb](examples/dreamer_pixels_catch.rb). Przy małym `entropy_bonus` polityka
zbyt wcześnie wybiera jedną akcję i nagroda nie rośnie.

Straty pierwszej wersji algorytmu, `DreamerModelLoss`, `DreamerActorLoss` i `DreamerValueLoss`, wywołuje się kolejno:
`model_loss.world_data` jest wejściem straty polityki, a `actor_loss.imagined_data` wejściem straty krytyka. Porównano je
z TorchRL, ale pełne uczenie sprawdzono tylko dla Dreamer V3.

### TD-MPC2

`TdMpc2Planner` planuje w przestrzeni stanów uczonego modelu i korzysta z polityki oraz sieci wartości akcji. Moduł
`TdMpc2` buduje wszystkie potrzebne sieci. Akcje mają zakres od -1 do 1, więc dla innych użyj transformacji
`ActionScaling`.

```ruby
sizes = { action_dim: 1, latent_dim: 32, mlp_dim: 32 }
planner = RL::Modules::TdMpc2Planner.new(RL::Modules::TdMpc2.world_model(observation_dim: 3, **sizes),
                                         RL::Modules::TdMpc2.policy(**sizes), RL::Modules::TdMpc2.q_ensemble(**sizes),
                                         action_dim: 1, num_samples: 32, num_elites: 8, num_pi_trajs: 4)
env = RL::Envs::TransformedEnv.new(RL::Envs::PendulumEnv.new(batch_size: [2]), RL::Envs::ActionScaling.new,
                                   RL::Envs::InitTracker.new, planner.make_tensordict_primer)
p env.rollout(5, policy: planner)[:action].sizes
```

`TdMpc2Loss` uczy model i sieci Q, a jego metoda `actor_loss` politykę. Gotową pętlę ma
`TdMpc2Trainer.from_env(env, planner: planner, total_frames: 8000)`, który sam dodaje potrzebne transformacje. Pętlę
napisaną ręcznie zawiera [examples/td_mpc2_pendulum.rb](examples/td_mpc2_pendulum.rb).

### Nowość i naśladowanie

`Envs::RNDTransform` z `RNDLoss` dodaje nagrodę za nowość we wpisie `:intrinsic_reward`. Uczenie na niej włącza
`loss.set_keys(reward: :intrinsic_reward)`. `GAILLoss` i `AMPLoss` uczą dyskryminator odróżniający politykę od eksperta.

## Zgodność z TorchRL

Plik `test/fixtures/torchrl.json` zawiera wyniki oryginalnego TorchRL 0.15.0 z torch 2.15.0. Testy porównują z nim 55
wariantów funkcji straty (wartości, gradienty wszystkich wag i priorytety), estymatory wartości, rozkłady, LSTM i GRU w
obu trybach, rekurencyjne PPO, `split_trajectories`, transformacje obrazów i akcji, `TicTacToeEnv`,
`ActionChunkTransform`, `MultiStep`, `PendulumEnv`, sieci wielu agentów, normalizację wartości, planery CEM, MPPI i
TD-MPC2, sieci RSSM i sieci obrazowe Dreamer V3, `DreamerV3Optimizer`, zapis liczb dwoma punktami, oceny gałęzi MCTS
oraz `KLAdaptiveLR`. Dopuszczalna różnica wynosi 1e-4, dla gradientów Decision Transformera, dyfuzji i ACT większych od 1 jest względna, a dla `MultiStep` i wahadła 1e-5.

Świadome różnice:

- Klucze to symbole, a zagnieżdżone klucze podaje się po przecinku: `td[:next, :reward]`.
- Funkcje straty mają zawsze sieci docelowe (`delay_value`, `delay_actor`, `delay_qvalue` w TorchRL). Wyłączyć je
  można tylko w `DQNLoss`.
- `MultiStep` przenosi znaczniki `done` i `terminated` z ostatniego zsumowanego kroku. TorchRL zostawia znaczniki
  kroku początkowego, przez co cel może uwzględnić wartość stanu po końcu epizodu.
- `KLPENPPOLoss` liczy gradient z tą samą wagą `beta`, co wartość straty. TorchRL zmienia `beta` w miejscu przed
  `backward`, więc gradient korzysta już z nowej wagi.
- `DiscreteCQLLoss` liczy cel siecią docelową. TorchRL 0.15 ją tworzy, ale jej nie używa.
- `BatchRenorm1d` kończy zwiększanie poprawki po `warmup_steps`. W TorchRL licznik rośnie dalej i poprawka staje się
  za duża.
- `CQLLoss#total` dodaje jedną ze strat aktora: `loss_actor` albo, przy `behavior_cloning = true`, `loss_actor_bc`.
- `explained_variance` i `ESS` w PPO dotyczą całej partii, a nie tylko pierwszego wymiaru.
- Estymatory wartości same włączają tryb sekwencji sieci rekurencyjnych. W TorchRL robią to tylko funkcje straty.
- `BurnInTransform` zostawia zapisany stan, gdy po rozgrzewce zaczyna się nowy epizod. TorchRL wpisuje tam stan
  poprzedniego epizodu.
- Transformacje obrazów przyjmują rozmiar w kolejności wysokość, szerokość. `Resize(w, h)` i `Crop(w, h)` w TorchRL
  traktują pierwszą liczbę jako wysokość mimo nazwy `w`.
- Środowisko zmienia urządzenie metodą `to`, bez opcji `device` w konstruktorze. Trenery mają jedną opcję `device`
  zamiast `optim_device`, `policy_device` i `storing_device`.
- `from_env` mają wszystkie trenery, a w TorchRL tylko `PPOTrainer`. Składniki dołącza `attach`, a nie `register_op`.
- `Evaluator` liczy tylko pierwszy epizod każdego środowiska. `KLStopping` nie ma odpowiednika w TorchRL.
- `EarlyStopping` domyślnie obserwuje miarę od początku (`wait_for: 0`), a TorchRL od 1 000 000 kroków.
- Zapis trenera zawsze obejmuje bufor i kolektor; `save(katalog, buffer: false)` pomija bufor.
- `TicTacToeEnv` ma jedną nagrodę z perspektywy gracza 0: 1 za wygraną i -1 za przegraną.
- `Reward2GoTransform` wywołuje się na danych, np. jako `postproc` kolektora. W TorchRL działa przy zapisie do bufora.
- `RandomTruncationTransform` losuje nową granicę także przy pełnym resecie, a nie tylko częściowym.
- Domyślnym sposobem wyboru akcji jest losowanie. Ocenę polityki obejmij blokiem
  `Modules.with_exploration_type(:deterministic) { ... }`.
- `MultiSyncCollector` i `MultiAsyncCollector` domyślnie przekazują bieżące wagi przed każdą partią. W TorchRL
  odpowiada za to opcja `update_at_each_batch`, domyślnie wyłączona.
- `DecisionTransformer` ma własną implementację GPT-2, więc nie wymaga pakietu Transformers. Opcje podaje się jako
  argumenty, np. `hidden_size:` zamiast `n_embd`.
- `ReplayBufferEnsemble` zwraca jedną płaską partię z domyślnie równym udziałem buforów. TorchRL domyślnie losuje bufory
  i dodaje do partii osobny wymiar.
- `ACTLoss#total` zwraca `loss_act`, bo pozostałe wpisy to jego składniki.
- `FQLLoss` ogranicza akcje do granic `low` i `high` polityki, a nie zawsze do przedziału od -1 do 1.
- `MAPPOLoss` i `IPPOLoss` biorą nazwy wpisów z aktora i krytyka, więc `set_keys` jest potrzebne tylko dla nagrody
  osobnej dla każdego agenta.
- `DreamerActorLoss` liczy cel TD(lambda) wzdłuż czasu. TorchRL 0.15 podaje estymatorowi słownik bez wymiarów wsadu,
  więc cel jest jednokrokowy i `lmbda` nic nie zmienia.
- Straty Dreamer zwracają tylko wpisy straty, a dane dla następnej straty są w `world_data` i `imagined_data`.
- `DreamerV3ActorLoss` ma tę samą poprawkę wymiaru czasu. Przy `use_reinforce: true` nie liczy gradientu przez model, bo
  strata z niego nie korzysta.
- `DreamerV3ModelLoss` stosuje `unimix` w obu trybach `kl_mode`. TorchRL pomija tę opcję w trybie `balanced`.
- Obserwacje porównywane przez `DreamerV3ModelLoss` podaje opcja `reconstructions`, a nie klucze `pixels` i `reco_pixels`.
- `DreamerV3Agent`, `DreamerV3Trainer` i `OneHotAction` nie mają odpowiednika w TorchRL 0.15, które ma tylko części
  składowe Dreamer V3. `TdMpc2Trainer` nie ma opcji `seed_pretrain_steps`.
- `TdMpc2Planner` planuje dla całego wsadu naraz, a średnia planu jest we wpisie `:planner_mean`. TorchRL liczy każde
  środowisko osobno.
- `TdMpc2Loss` nie obsługuje masek uzupełnionych kroków, więc fragmenty muszą mieć pełną długość `horizon`.
- `ModelBasedEnv` ma ustalony `batch_size`; kopię o innym tworzy `with_batch_size`. Zastępuje też `DreamerEnv`.
- `AMPLoss` pochodzi z gałęzi `main` TorchRL, bo wydanie 0.15.0 jej nie ma.
- `MCTSPlanner` nie ma odpowiednika w TorchRL, który zawiera tylko graf stanów i oceny gałęzi.
- `SpreadEnv` nie ma odpowiednika w TorchRL. Zasady pochodzą z `simple_spread`, ale zderzenie pary agentów odejmuje
  1 od wspólnej nagrody, a agenci się nie odpychają.
- `CartPoleEnv` nie ma odpowiednika w TorchRL, który korzysta z Gymnasium. Równania i progi są takie jak w `CartPole-v1`.

## Szybkość

Mediana czasu jednego wywołania na jednym wątku procesora, bez GPU. Operacje i sieci są te same, a środowisko w Pythonie
jest napisane na wzór `PendulumEnv` z tego gema:

| Operacja | RbTorchRL_AI | TorchRL 0.15 |
| --- | --- | --- |
| zebranie 50 kroków z 16 środowisk | 69 ms | 37 ms |
| GAE dla 16 x 128 kroków | 3,1 ms | 3,0 ms |
| krok optymalizacji PPO, 256 próbek | 3,6 ms | 3,3 ms |
| krok optymalizacji SAC, 256 próbek | 17 ms | 13 ms |
| zapis 2048 kroków do bufora | 1,3 ms | 0,27 ms |
| próbka 256 kroków z bufora | 0,35 ms | 0,09 ms |

To mediany z pięciu uruchomień; kolejne uruchomienia różniły się nawet o połowę.

Jedno działanie na małym tensorze trwa przez rbtorch_ai około 14 µs, a w PyTorch około 1,2 µs. Dlatego zbieranie danych,
złożone z wielu małych działań, jest wolniejsze niż w TorchRL. Większy `batch_size` środowiska
zmniejsza tę różnicę. Pomiar powtórzysz poleceniami `ruby -Ilib tools/bench_torchrl.rb` i
`python tools/bench_torchrl.py` z `OMP_NUM_THREADS=1`.

## Rozwój

```sh
bundle install
bundle exec rake            # testy, testy urządzeń i RuboCop
bundle exec rake rdoc        # opis klas w katalogu doc
bundle exec rake test_device # tylko położenie tensorów, na zastępczym urządzeniu
ruby tools/check_installed.rb # tutoriale i przykłady na zainstalowanym gemie, około 3 minut
```

Dane wzorcowe odtworzysz poleceniem `python3 -B tools/torchrl_reference.py test/fixtures/torchrl.json` po instalacji
pakietów `torch==2.15.0`, `torchrl==0.15.0`, `tensordict==0.15.7`, `transformers` i `pillow` oraz
`torchvision==0.29.2` z opcją `--no-deps`. Zmienna `TORCHRL_AMP` musi wskazywać plik `torchrl/objectives/amp.py`
z gałęzi `main` TorchRL.

## Licencja

Kod: GPL-3.0-only ([LICENSES/GPL-3.0-only.txt](LICENSES/GPL-3.0-only.txt)). Projekt jest pochodną TorchRL, którego
licencja MIT znajduje się w [LICENSES/TorchRL-MIT.txt](LICENSES/TorchRL-MIT.txt).
