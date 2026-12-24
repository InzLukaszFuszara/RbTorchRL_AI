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
| [0.4.0](#040--obrazy-i-kolejne-transformacje) | Obrazy i kolejne transformacje | gotowa |
| [0.5.0](#050--równoległe-zbieranie-danych) | Równoległe zbieranie danych | gotowa |
| [0.6.0](#060--uczenie-offline-i-duże-bufory) | Uczenie offline i duże bufory | gotowa |
| [0.7.0](#070--wiele-agentów) | Wiele agentów | gotowa |
| [0.8.0](#080--modele-świata-i-planowanie) | Modele świata i planowanie | gotowa |
| [0.9.0](#090--dreamer-v3-i-td-mpc2) | Dreamer V3 i TD-MPC2 | gotowa |
| [0.10.0](#0100--trenery-wznawianie-i-logowanie) | Trenery, wznawianie i logowanie | gotowa |
| [0.11.0](#0110--duże-modele-świata-i-pomiar-szybkości) | Duże modele świata i pomiar szybkości | gotowa |
| [0.12.0](#0120--gpu) | GPU | kod gotowy, niesprawdzony na CUDA |
| [1.0.0](#100--stabilne-api) | Stabilne API | wydana 2026-12-23 |
| [1.0.1](#101--ruby-od-31-do-40) | Ruby od 3.1 do 4.0 | wydana 2026-12-23 |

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

- [x] `ToTensorImage`, `Resize`, `Crop`, `CenterCrop`, `GrayScale`, `PermuteTransform`
- [x] `ActionMask`, `ActionDiscretizer`, `ActionScaling`, `NoopResetEnv`, `EndOfLifeTransform`
- [x] `TargetReturn`, `Reward2GoTransform`, `BinarizeReward`, `SelectTransform`, `ClipTransform`
- [x] `TrajCounter`, `RandomTruncationTransform`, `FiniteTensorDictCheck`
- [x] Środowiska `TicTacToeEnv` i `CatchEnv` z obrazem jako obserwacją
- [x] Przykład: DQN uczący się z obrazu

## 0.5.0 – równoległe zbieranie danych

- [x] `ParallelEnv`: środowiska w osobnych procesach
- [x] `MultiSyncCollector` i `MultiAsyncCollector`
- [x] Przekazywanie wag polityki do procesów zbierających
- [x] Most do Gymnasium przez osobny proces Pythona, bez zależności w gemie
- [x] Pomiar liczby kroków na sekundę względem `SerialEnv`

## 0.6.0 – uczenie offline i duże bufory

- [x] Magazyn na dysku w plikach mapowanych do pamięci, odpowiednik `LazyMemmapStorage`
- [x] Losowanie z kilku buforów (`ReplayBufferEnsemble`)
- [x] Wczytywanie zbiorów Minari i D4RL
- [x] `DTLoss`, `OnlineDTLoss` i `DecisionTransformer`
- [x] `DiffusionBCLoss`, `FQLLoss`, `ACTLoss`
- [x] Przykład: IQL albo CQL na gotowym zbiorze

## 0.7.0 – wiele agentów

- [x] Grupy agentów w `TensorDict` i specyfikacjach
- [x] `MultiAgentMLP`, `MultiAgentConvNet`, `VDNMixer`, `QMixer`
- [x] `QMixerLoss`, `MAPPOLoss`, `IPPOLoss`
- [x] Proste środowisko kooperacyjne w Ruby i przykład MAPPO

## 0.8.0 – modele świata i planowanie

- [x] `WorldModelWrapper`, `ModelBasedEnv`
- [x] `CEMPlanner`, `MPPIPlanner`
- [x] `RSSMPrior`, `RSSMPosterior`, `RSSMRollout` i straty Dreamer
- [x] `MCTSForest` i przeszukiwanie drzewa dla `TicTacToeEnv`
- [x] Nagrody wewnętrzne i naśladowanie: `RNDLoss`, `GAILLoss`, `AMPLoss`

## 0.9.0 – Dreamer V3 i TD-MPC2

- [x] Sieci RSSM i straty Dreamer V3
- [x] Sieci, planer i `TdMpc2Loss`
- [x] Przykład, w którym Dreamer uczy się sterowania

## 0.10.0 – trenery, wznawianie i logowanie

- [x] Gotowe trenery: `PPOTrainer`, `SACTrainer`, `DQNTrainer`
- [x] Zapis i wznowienie całego treningu razem z buforem i kolektorem
- [x] `TensorboardLogger`, nagrywanie obrazu środowiska
- [x] `KLAdaptiveLR`, wczesne zatrzymanie, okresowa ocena polityki
- [x] Przykład PPO z trenerem i wznawianiem

## 0.11.0 – duże modele świata i pomiar szybkości

- [x] `TdMpc2Trainer` i `DreamerV3Trainer`
- [x] Sieci Dreamer V3 dla obrazów i akcji dyskretnych, `DreamerV3Optimizer`
- [x] Profilowanie i pomiar szybkości względem TorchRL
- [x] Przykład: Dreamer V3 gra z obrazu

## 0.12.0 – GPU

- [x] Wybór urządzenia w środowiskach, buforach, sieciach, stratach, kolektorach i trenerach
- [x] Testy położenia tensorów na zastępczym urządzeniu, działają bez GPU
- [x] Testy na CUDA w `test/cuda_test.rb`, pomijane bez karty
- [ ] Uruchomienie testów na maszynie z kartą NVIDIA
- [ ] Pomiar szybkości na GPU względem TorchRL

## 1.0.0 – stabilne API

- [x] [Tabela](docs/zgodnosc.md) wszystkich publicznych klas TorchRL ze stanem w Ruby i uzasadnieniem pominięć
- [x] Opis każdej publicznej metody, tutoriale i test, który pilnuje kompletności
- [x] [Zasady zgodności wstecznej](docs/wersje.md)
- [x] Testy na Linuksie: Ruby 3.1, 3.2, 3.3, 3.4 i 4.0
- [ ] Testy na Windows
- [x] Publikacja 1.0.0 na [rubygems.org](https://rubygems.org/gems/rbtorchrl_ai)

## 1.0.1 – Ruby od 3.1 do 4.0

- [x] Instalacja zbudowanego gema bez Bundlera na każdej wersji Ruby
- [x] Wszystkie tutoriale i skrócone przykłady na zainstalowanym gemie, z włączonymi ostrzeżeniami
- [x] Wznowienie uczenia z kopii zapisanej na Ruby 3.1
- [x] Publikacja 1.0.1 na [rubygems.org](https://rubygems.org/gems/rbtorchrl_ai)

## Poza planem

- Moduły dla modeli językowych (`torchrl.envs.llm`, `GRPOLoss`, `SFTLoss`): wymagają vLLM i Transformers w Pythonie.
- Modele VLA i wstępnie wytrenowane kodery obrazu (R3M, VIP, VC1): wymagają wag i bibliotek Pythona.
- Wiązania z symulatorami w Pythonie (Isaac Lab, Brax, Habitat, VMAS i inne): dostęp da most z wersji 0.5.0.
- Zbieranie danych na wielu maszynach przez Ray i RPC.
