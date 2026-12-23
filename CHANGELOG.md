# Zmiany

## 1.0.1

Niewydana na rubygems.org. Kod w `lib` jest taki sam jak w 1.0.0.

- Obsługiwane wersje Ruby: 3.1, 3.2, 3.3, 3.4 i 4.0. CI na każdej z nich instaluje zbudowany gem poleceniem `gem install`
  i uruchamia bez Bundlera 38 tutoriali i 14 skróconych przykładów; ostrzeżenie Ruby z tego gema też jest błędem.
- Test wznawia na każdej wersji Ruby uczenie z kopii zapisanej przez 1.0.0 na Ruby 3.1.
- [35 tutoriali po polsku i po angielsku](https://inzlukaszfuszara.github.io/RbTorchRL_AI/): 20 podstawowych,
  10 średnio zaawansowanych i 5 eksperckich. Scenariusze Cucumber wykonują każdy z nich tak jak czytelnik.

## 1.0.0

Wydana 2026-12-23, pierwsza wersja na rubygems.org. Kod działa tak samo jak w 0.12.0.

- [Zasady wersji](docs/wersje.md): co należy do publicznego API i jak będzie się zmieniać.
- [Lista klas TorchRL](docs/zgodnosc.md) z odpowiednikami w Ruby i powodami pominięć.
- Opis każdej publicznej klasy i metody; `rake rdoc` tworzy z nich dokumentację, a test pilnuje, aby była kompletna.
- Tutoriale: PPO krok po kroku, własne środowisko i własna strata. Ich kod jest uruchamiany w testach.
- Przewodnik dla znających TorchRL w Pythonie.

## 0.12.0

Niewydana na rubygems.org. Obsługa CUDA nie została jeszcze sprawdzona na karcie NVIDIA.

- Opcja `device:` w `from_env` wszystkich trenerów i w `Trainer`. Kopia uczenia zawiera też stan generatora karty.
- `TensorDict#device` i `TensorDict#to(device:)`, `device` i `to` w specyfikacjach i środowiskach.
- `LazyTensorStorage` z opcją `device:`, `Collector` z opcjami `policy_device:` i `storing_device:`, `Evaluator` z opcją
  `policy_device:`.
- `Modules.place`, `Modules.device_of` oraz `to` w modułach `TensorDict`, `DreamerV3Agent` i `TdMpc2Planner`.
- `rake test_device` sprawdza na CPU, czy wszystkie tensory są na właściwym urządzeniu, a `test/cuda_test.rb` porównuje
  wyniki z procesorem na maszynie z kartą.

## 0.11.0

Niewydana na rubygems.org.

- `DreamerV3Trainer` i `TdMpc2Trainer`. Wznowione uczenie daje te same wagi, co uczenie bez przerwy.
- `DreamerV3ImageEncoder`, `DreamerV3ImageDecoder` i `DreamerV3DiscreteActor`: Dreamer V3 dla obrazów i akcji
  dyskretnych.
- `DreamerV3Agent` buduje wszystkie sieci Dreamer V3 na podstawie specyfikacji środowiska.
- `DreamerV3Optimizer` (LaProp z ograniczaniem gradientu względem wag) i `OptimizerGroup`.
- Transformacja `OneHotAction` oraz `TdMpc2Planner#prepare_env`.
- `Data.arrival_records` dodaje wpis `:sequence_end`, dzięki któremu fragmenty mogą obejmować kilka krótkich epizodów.
- Próbka z bufora powstaje 1,5-2 razy szybciej, a zbieranie danych z `TanhNormal` trwa o około jedną piątą krócej.
- Narzędzia `tools/bench_torchrl.rb` i `tools/bench_torchrl.py` porównują szybkość z TorchRL.
- Przykład `examples/dreamer_pixels_catch.rb`.
- Wybór urządzenia i testy na CUDA przeniesiono do 0.12.0.

## 0.10.0

Niewydana na rubygems.org.

- `PPOTrainer`, `SACTrainer` i `DQNTrainer` z metodą `from_env`, która buduje całe uczenie z podanych sieci.
- `Trainer#save` i `Trainer#load` obejmują bufor, kolektor, środowiska, eksplorację i generatory liczb losowych. Wznowione
  uczenie daje te same wagi, co uczenie bez przerwy. Starsze kopie nadal się wczytują.
- `Checkpointer`, `Evaluator`, `EarlyStopping`, `KLAdaptiveLR` i `KLStopping`, dołączane przez `Trainer#attach`.
- `Trainer#record`, `metrics`, `request_stop`, `skip_updates` i zdarzenie `checkpoint`.
- `TensorboardLogger` bez zależności od Pythona, `log_video` w dziennikach i `VideoRecorder`.
- `PixelRenderTransform` i metoda `render` w `CartPoleEnv`, `PendulumEnv` i `GymnasiumEnv`.
- `ReplayBufferEnsemble` ma `save`, `load` i `clear`, a pusty bufor można zapisać.
- Poprawki: `Collector#reset` nadaje nowe numery trajektorii, stan `KLPENPPOLoss` zawiera `beta`, a `VecNorm` wczytuje
  statystyki zagnieżdżonych wpisów.
- Wybór urządzenia, sieci obrazowe Dreamer V3, `TdMpc2Trainer` i `DreamerV3Trainer` przeniesiono do 0.11.0.

## 0.9.0

Niewydana na rubygems.org.

- Dreamer V3: `RSSMPriorV3`, `RSSMPosteriorV3`, `RSSMRolloutV3`, `RSSMStateEstimatorV3`, `DreamerV3BlockGRU`,
  `DreamerV3MLP` i `DreamerV3Actor` oraz `DreamerV3ModelLoss`, `DreamerV3ActorLoss`, `DreamerV3ValueLoss`
  i łączący je `DreamerV3Loss`.
- TD-MPC2: `TdMpc2Planner`, `TdMpc2Loss`, `TdMpc2QEnsemble`, `WorldModel`, `SimplicialNormalization` i moduł `TdMpc2`,
  który buduje sieci.
- `SymExpTwoHot` i `SymlogTwoHot`: liczby zapisane jako rozkład na ustalonych punktach.
- `PercentileValueNorm`: skala z kwantyli sum nagród.
- `Data.arrival_records`: układ danych dla modeli RSSM z granicami epizodów.
- Przykłady `examples/dreamer_pendulum.rb` i `examples/td_mpc2_pendulum.rb`.

## 0.8.0

Niewydana na rubygems.org.

- `ModelBasedEnv`: środowisko, którego ruch i nagrodę wyznacza uczony model. `EnvBase#with_batch_size` tworzy kopię
  środowiska o innym wsadzie.
- `CEMPlanner` i `MPPIPlanner`: planowanie akcji na modelu, przykład `examples/planning_pendulum.rb`.
- Dreamer: `ObsEncoder`, `ObsDecoder`, `RSSMPrior`, `RSSMPosterior`, `RSSMRollout`, `WorldModelWrapper`, `DreamerActor`
  oraz `DreamerModelLoss`, `DreamerActorLoss` i `DreamerValueLoss`.
- `MCTSPlanner`, `MCTSForest` i oceny `PUCTScore`, `UCBScore`, `UCB1TunedScore`.
- `RNDTransform` z `RNDLoss`, `GAILLoss` i `AMPLoss`.
- Dreamer V3 i TD-MPC2 przeniesiono do 0.9.0.

## 0.7.0

Niewydana na rubygems.org.

- `EnvBase` przyjmuje `action_spec` i `reward_spec` z wpisami grup agentów.
- `MultiAgentMLP` i `MultiAgentConvNet`: wspólne albo osobne wagi, obserwacje własne albo całego zespołu.
- `VDNMixer` i `QMixer` z `QMixerLoss`.
- `MAPPOLoss` i `IPPOLoss` z estymatorem `MultiAgentGAE` oraz normalizacją wartości `PopArtValueNorm`
  i `RunningValueNorm`.
- `SpreadEnv`: gra zespołowa ze wspólną nagrodą i przykład `examples/mappo_spread.rb`.
- `QValueActor` ma opcję `out_keys`, `PPOLoss` opcję `normalize_advantage_exclude_dims`, a `Trainer` opcję `reward_key`.

## 0.6.0

Niewydana na rubygems.org.

- `LazyMemmapStorage`: bufor w plikach mapowanych do pamięci, który można otworzyć w innym programie.
- `ReplayBufferEnsemble`: partie z kilku buforów o zadanych udziałach albo prawdopodobieństwach.
- `Datasets.minari` i `Datasets.d4rl`: zbiory offline wczytywane przez osobny proces Pythona.
- `DecisionTransformer`, `DTActor`, `OnlineDTActor` i `DecisionTransformerInferenceWrapper` z `DTLoss`
  i `OnlineDTLoss`.
- `DiffusionActor` z `DiffusionBCLoss`, `FlowMatchingPolicy` i `OneStepPolicy` z `FQLLoss`, `ACTModel`
  i `ActionChunkTransform` z `ACTLoss`.

## 0.5.0

Niewydana na rubygems.org.

- `ParallelEnv`: środowiska w osobnych procesach.
- `MultiSyncCollector` i `MultiAsyncCollector` z przekazywaniem wag polityki i postępu eksploracji do procesów.
- `GymnasiumEnv`: środowiska Gymnasium w osobnym procesie Pythona, bez zależności w gemie.
- `tools/bench_parallel.rb` mierzy szybkość zbierania danych.
- Procesy potomne wymagają funkcji `fork`, więc nie działają w Windows.

## 0.4.0

Niewydana na rubygems.org.

- Transformacje obrazów: `ToTensorImage`, `Resize`, `Crop`, `CenterCrop`, `GrayScale`, `PermuteTransform`.
- Transformacje akcji: `ActionMask`, `ActionDiscretizer`, `ActionScaling`.
- Pozostałe transformacje: `TargetReturn`, `Reward2GoTransform`, `BinarizeReward`, `SelectTransform`, `ClipTransform`,
  `TrajCounter`, `RandomTruncationTransform`, `NoopResetEnv`, `EndOfLifeTransform`, `FiniteTensorDictCheck`.
- Środowiska `TicTacToeEnv` i `CatchEnv` z obrazem jako obserwacją.
- Losowe akcje uwzględniają maskę dozwolonych akcji: `EnvBase#rand_action`, `masked_rand` w specyfikacjach
  dyskretnych i opcja `action_mask_key` w `EGreedyModule`.

## 0.3.0

Niewydana na rubygems.org.

- `LSTMModule` i `GRUModule` z resetem stanu na granicy epizodów oraz `Modules.with_recurrent_mode`. Funkcje straty
  i estymatory wartości przetwarzają sieci rekurencyjne na całych sekwencjach.
- `TensorDictPrimer`, `BurnInTransform`, `Collectors.split_trajectories` i `PrioritizedSliceSampler`.
- `SliceSampler` oznacza początek fragmentu wpisem `:is_init`.
- Elementem bufora może być cała sekwencja; `Trainer` ma opcję `flatten`.
- Środowisko zachowuje wpisy, które polityka zapisała w `:next`.
- `TensorDictSequential` zakończony `QValueActor` działa jako sieć `DQNLoss`. `TensorDict#narrow`.
- Naprawione: `parameters` podaje wagi wspólne dla aktora i krytyka raz, a nie dwa razy.
- Naprawione: `SliceSampler` pamięta po wczytaniu bufora z dysku, gdzie zaczynają się najstarsze dane.
- Naprawione: częściowy reset `SerialEnv` ze środowiskami o niepustym wsadzie, gdy polityka zapisuje własne wpisy.

## 0.2.0

Niewydana na rubygems.org.

- Nowe funkcje straty: `DistributionalDQNLoss` (C51) z `DistributionalQValueActor`, `CQLLoss`, `DiscreteCQLLoss`,
  `DiscreteIQLLoss`, `REDQLoss`, `CrossQLoss` i `TQCLoss`.
- Nowe rozkłady: `TruncatedNormal`, `Ordinal`, `OneHotOrdinal` i `Composite` dla polityk z kilkoma akcjami.
- `BatchRenorm1d`, `StateIndependentScale`, opcja `norm_class` w `MLP` i `scale_mapping` w `NormalParamExtractor`.
- GAE, TD(lambda), V-trace i `reward2go` działają na całych trajektoriach zamiast w pętli po czasie.
  GAE dla 16 trajektorii po 1000 kroków zajmuje około 3 ms zamiast 43 ms.
- Naprawione: `TD3Loss` i `TD3BCLoss` przyjmują `action_spec` środowiska z niepustym `batch_size`.

## 0.1.0

Pierwsza wersja, niewydana na rubygems.org.

- `TensorDict`, specyfikacje, bufory powtórek i `MultiStep`.
- Środowiska `PendulumEnv`, `CartPoleEnv`, `SerialEnv`, `GymLikeEnv` i 18 transformacji.
- Sieci, polityki, rozkłady i moduły eksploracji.
- Funkcje straty DQN, DDPG, TD3, TD3+BC, SAC, dyskretny SAC, IQL, REINFORCE, A2C, PPO i BC.
- Estymatory TD(0), TD(1), TD(lambda), GAE i V-trace.
- `Collector`, `Trainer`, `CSVLogger` i `ConsoleLogger`.
- Testy porównujące wyniki z TorchRL 0.15.0.
