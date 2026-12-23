# Plan rozwoju

Celem jest wersja 1.0.0 z odpowiednikami tych części [TorchRL](https://github.com/pytorch/rl), które mają sens w Ruby
na LibTorch. Punktem odniesienia jest TorchRL 0.15.0.

Każda wersja jest gotowa, gdy:

1. nowe klasy mają testy, a wzory są porównane z oryginalnym TorchRL w `test/fixtures/torchrl.json`,
2. `bundle exec rake` przechodzi, a RuboCop nie zgłasza uwag,
3. co najmniej jeden przykład pokazuje, że nowy algorytm się uczy,
4. README i CHANGELOG opisują zmiany.

| Wersja | Temat | Stan |
| --- | --- | --- |
| [0.1.0](#010--pełna-ścieżka-uczenia) | Pełna ścieżka uczenia | gotowa |
| [0.2.0](#020--pozostałe-metody-off-policy) | Pozostałe metody off-policy | gotowa |
| [0.3.0](#030--sieci-rekurencyjne-i-trajektorie) | Sieci rekurencyjne i trajektorie | gotowa |
| [0.4.0](#040--obrazy-i-kolejne-transformacje) | Obrazy i kolejne transformacje | planowana |
| [0.5.0](#050--równoległe-zbieranie-danych) | Równoległe zbieranie danych | planowana |
| [0.6.0](#060--uczenie-offline-i-duże-bufory) | Uczenie offline i duże bufory | planowana |
| [0.7.0](#070--wiele-agentów) | Wiele agentów | planowana |
| [0.8.0](#080--modele-świata-i-planowanie) | Modele świata i planowanie | planowana |
| [0.9.0](#090--gpu-trenery-i-logowanie) | GPU, trenery i logowanie | planowana |
| [1.0.0](#100--stabilne-api) | Stabilne API | planowana |

## 0.1.0 – pełna ścieżka uczenia

- [x] `TensorDict` z zagnieżdżonymi kluczami i zapisem na dysk
- [x] Specyfikacje: ciągłe, dyskretne, binarne i złożone
- [x] `PendulumEnv`, `CartPoleEnv`, `SerialEnv`, `GymLikeEnv`, `TransformedEnv` i 18 transformacji
- [x] Bufory powtórek: losowy, bez zwracania, priorytetowy i fragmentami trajektorii
- [x] Sieci, polityki, rozkłady i moduły eksploracji
- [x] DQN, DDPG, TD3, TD3+BC, SAC, dyskretny SAC, IQL, REINFORCE, A2C, PPO, BC
- [x] TD(0), TD(1), TD(lambda), GAE, V-trace
- [x] `Collector`, `Trainer`, `CSVLogger`, `ConsoleLogger`
- [x] Porównanie z oryginalnym TorchRL i przykłady PPO, DQN, SAC

## 0.2.0 – pozostałe metody off-policy

- [x] `DistributionalDQNLoss` (C51) z `DistributionalQValueActor`
- [x] `CQLLoss`, `DiscreteCQLLoss`, `DiscreteIQLLoss`
- [x] `REDQLoss`, `CrossQLoss` z `BatchRenorm1d`, `TQCLoss`
- [x] Rozkłady `TruncatedNormal`, `Ordinal` i wybór odwzorowania w `NormalParamExtractor`
- [x] Wektorowe wersje GAE i TD(lambda) dla długich trajektorii
- [x] `CompositeDistribution`: kilka akcji w jednej polityce
- [x] Przykłady C51 i CrossQ

## 0.3.0 – sieci rekurencyjne i trajektorie

- [x] `LSTMModule`, `GRUModule` z resetem stanu na granicy epizodów
- [x] `TensorDictPrimer`, `BurnInTransform`, `with_recurrent_mode` (`set_recurrent_mode` w TorchRL)
- [x] `split_trajectories`, dopełnianie i maski trajektorii o różnych długościach
- [x] `PrioritizedSliceSampler`
- [x] Przykład: rekurencyjne PPO w środowisku z ukrytą prędkością

## 0.4.0 – obrazy i kolejne transformacje

- [ ] `ToTensorImage`, `Resize`, `Crop`, `CenterCrop`, `GrayScale`, `PermuteTransform`
- [ ] `ActionMask`, `ActionDiscretizer`, `ActionScaling`, `NoopResetEnv`, `EndOfLifeTransform`
- [ ] `TargetReturn`, `Reward2GoTransform`, `BinarizeReward`, `SelectTransform`, `ClipTransform`
- [ ] `TrajCounter`, `RandomTruncationTransform`, `FiniteTensorDictCheck`
- [ ] Środowiska `TicTacToeEnv` i prosta gra z obrazem jako obserwacją
- [ ] Przykład: DQN uczący się z obrazu

## 0.5.0 – równoległe zbieranie danych

- [ ] `ParallelEnv`: środowiska w osobnych procesach
- [ ] `MultiSyncCollector` i `MultiAsyncCollector`
- [ ] Przekazywanie wag polityki do procesów zbierających
- [ ] Most do Gymnasium przez osobny proces Pythona, bez zależności w gemie
- [ ] Pomiar liczby kroków na sekundę względem `SerialEnv`

## 0.6.0 – uczenie offline i duże bufory

- [ ] Magazyn na dysku w plikach mapowanych do pamięci, odpowiednik `LazyMemmapStorage`
- [ ] `TensorDictReplayBuffer` z kilkoma źródłami (`ReplayBufferEnsemble`)
- [ ] Wczytywanie zbiorów Minari i D4RL
- [ ] `DTLoss`, `OnlineDTLoss` i `DecisionTransformer`
- [ ] `DiffusionBCLoss`, `FQLLoss`, `ACTLoss`
- [ ] Przykład: IQL albo CQL na gotowym zbiorze

## 0.7.0 – wiele agentów

- [ ] Grupy agentów w `TensorDict` i specyfikacjach
- [ ] `MultiAgentMLP`, `MultiAgentConvNet`, `VDNMixer`, `QMixer`
- [ ] `QMixerLoss`, `MAPPOLoss`, `IPPOLoss`
- [ ] Proste środowisko kooperacyjne w Ruby i przykład MAPPO

## 0.8.0 – modele świata i planowanie

- [ ] `WorldModelWrapper`, `ModelBasedEnvBase`
- [ ] `CEMPlanner`, `MPPIPlanner`
- [ ] `RSSMPrior`, `RSSMPosterior` i straty Dreamer oraz Dreamer V3
- [ ] `TdMpc2Loss`
- [ ] `MCTSForest` i przeszukiwanie drzewa dla `TicTacToeEnv`
- [ ] Nagrody wewnętrzne i naśladowanie: `RNDLoss`, `GAILLoss`, `AMPLoss`

## 0.9.0 – GPU, trenery i logowanie

- [ ] Wybór urządzenia we wszystkich klasach i testy na CUDA, wymaga maszyny z GPU
- [ ] Gotowe trenery: `PPOTrainer`, `SACTrainer`, `DQNTrainer`
- [ ] Zapis i wznowienie całego treningu razem z buforem i kolektorem
- [ ] `TensorboardLogger`, nagrywanie obrazu środowiska
- [ ] `KLAdaptiveLR`, wczesne zatrzymanie PPO, okresowa ocena polityki
- [ ] Profilowanie i pomiar szybkości względem TorchRL

## 1.0.0 – stabilne API

- [ ] Tabela wszystkich publicznych klas TorchRL ze stanem w Ruby i uzasadnieniem pominięć
- [ ] Dokumentacja RDoc każdej publicznej metody i strona z tutorialami
- [ ] Testy na Ruby 3.1, 3.2, 3.3, 3.4 i 4.0, na Linuksie i Windows
- [ ] Zasady zgodności wstecznej, publikacja 1.0.0

## Poza planem

- Moduły dla modeli językowych (`torchrl.envs.llm`, `GRPOLoss`, `SFTLoss`): wymagają vLLM i Transformers w Pythonie.
- Modele VLA i wstępnie wytrenowane kodery obrazu (R3M, VIP, VC1): wymagają wag i bibliotek Pythona.
- Wiązania z symulatorami w Pythonie (Isaac Lab, Brax, Habitat, VMAS i inne): dostęp da most z wersji 0.5.0.
- Zbieranie danych na wielu maszynach przez Ray i RPC.
