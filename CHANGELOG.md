# Zmiany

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
