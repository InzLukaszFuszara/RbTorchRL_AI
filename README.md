# RbTorchRL_AI

Gem `rbtorchrl_ai` to port biblioteki [TorchRL](https://github.com/pytorch/rl) do Ruby. Obliczenia wykonuje gem
[rbtorch_ai](https://rubygems.org/gems/rbtorch_ai), czyli Ruby na LibTorch.

Gem zawiera kompletną ścieżkę uczenia ze wzmocnieniem na CPU: od środowiska do wytrenowanej polityki.
Nie jest to jeszcze cały TorchRL. Kolejne części opisuje [ROADMAP.md](ROADMAP.md).

## Instalacja

Potrzebujesz Ruby 3.1 lub nowszego i LibTorch 2.15.0. Najpierw zainstaluj rbtorch_ai według
[instrukcji dla Linuksa](https://github.com/InzLukaszFuszara/RbTorch_AI/blob/main/BUILDING_LINUX.md) albo
[dla Windows](https://github.com/InzLukaszFuszara/RbTorch_AI/blob/main/BUILDING_WINDOWS.md). Gem nie jest jeszcze
opublikowany na rubygems.org, więc zbuduj go z repozytorium:

```sh
gem build rbtorchrl_ai.gemspec
gem install rbtorchrl_ai-0.4.0.gem
```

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
| `ruby -Ilib examples/dqn_cartpole.rb` | 40 000 | 71 s | średnio 360 z 500 kroków w epizodzie |
| `ruby -Ilib examples/c51_cartpole.rb` | 40 000 | 79 s | średnio 500 z 500 kroków w epizodzie |
| `ruby -Ilib examples/sac_pendulum.rb` | 10 000 | 75 s | średnia suma nagród -218, losowa polityka -1134 |
| `ruby -Ilib examples/crossq_pendulum.rb` | 10 000 | 105 s | średnia suma nagród -129 |
| `ruby -Ilib examples/recurrent_ppo_cartpole.rb` | 100 000 | 54 s | bez prędkości w obserwacji: średnio 500 z 500 kroków, a sieć bez pamięci 42 |
| `ruby -Ilib examples/dqn_pixels_catch.rb` | 20 000 | 29 s | z obrazu: 100% złapanych piłek, losowa polityka 24% |

## Zakres

| Moduł | Zawartość |
| --- | --- |
| `TensorDict` | zagnieżdżone klucze, indeksowanie, zmiana kształtu, `stack`, `cat`, zapis na dysk |
| `Data` | specyfikacje: `Unbounded`, `Bounded`, `Categorical`, `OneHot`, `MultiCategorical`, `MultiOneHot`, `Binary`, `Composite`; `ReplayBuffer` i `PrioritizedReplayBuffer`; próbkowanie losowe, bez zwracania, priorytetowe i fragmentami trajektorii; `MultiStep`, `BurnInTransform` |
| `Envs` | `PendulumEnv`, `CartPoleEnv`, `TicTacToeEnv`, `CatchEnv` (obserwacja jest obrazem), `SerialEnv`, `GymLikeEnv` (dla obiektów z interfejsem Gymnasium), `TransformedEnv` i 38 transformacji, `check_env_specs`, `step_mdp` |
| `Modules` | `MLP`, `ConvNet`, `DuelingMLP`, `NoisyLinear`, `LSTMModule`, `GRUModule`, `BatchRenorm1d`, `Actor`, `ValueOperator`, `ProbabilisticActor`, `QValueActor`, `DistributionalQValueActor`; rozkłady `IndependentNormal`, `TanhNormal`, `TruncatedNormal`, `Ordinal`, `Composite`, `Categorical`, `OneHotCategorical`, `Delta`; eksploracja epsilon-zachłanna, gaussowska i Ornsteina-Uhlenbecka |
| `Objectives` | DQN, Double DQN i C51, DDPG, TD3, TD3+BC, SAC, dyskretny SAC, REDQ, CrossQ, TQC, CQL i IQL (także dla akcji dyskretnych), REINFORCE, A2C, PPO (podstawowe, z obcinaniem, z karą KL), BC; estymatory TD(0), TD(1), TD(lambda), GAE i V-trace; `SoftUpdate`, `HardUpdate` |
| `Collectors`, `Trainers`, `Record` | `Collector`, `split_trajectories`, `Trainer` ze zdarzeniami i zapisem stanu, `CSVLogger`, `ConsoleLogger` |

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

## Zgodność z TorchRL

Plik `test/fixtures/torchrl.json` zawiera wyniki oryginalnego TorchRL 0.15.0 z torch 2.15.0. Testy porównują z nim
26 wariantów funkcji straty (wartości, gradienty wszystkich wag i priorytety), estymatory wartości, rozkłady,
LSTM i GRU w obu trybach, rekurencyjne PPO, `split_trajectories`, transformacje obrazów i akcji, `TicTacToeEnv`,
`MultiStep` i `PendulumEnv`. Dopuszczalna różnica wynosi 1e-4, a dla `MultiStep` i wahadła 1e-5.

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
- `TicTacToeEnv` ma jedną nagrodę z perspektywy gracza 0: 1 za wygraną i -1 za przegraną.
- `Reward2GoTransform` wywołuje się na danych, np. jako `postproc` kolektora. W TorchRL działa przy zapisie do bufora.
- `RandomTruncationTransform` losuje nową granicę także przy pełnym resecie, a nie tylko częściowym.
- Domyślnym sposobem wyboru akcji jest losowanie. Ocenę polityki obejmij blokiem
  `Modules.with_exploration_type(:deterministic) { ... }`.
- `CartPoleEnv` nie ma odpowiednika w TorchRL, który korzysta z Gymnasium. Równania i progi są takie jak w `CartPole-v1`.

## Rozwój

```sh
bundle install
bundle exec rake            # testy i RuboCop
```

Dane wzorcowe odtworzysz poleceniem `python3 -B tools/torchrl_reference.py test/fixtures/torchrl.json` po instalacji
pakietów `torch==2.15.0`, `torchrl==0.15.0`, `tensordict==0.15.7` i `pillow` oraz `torchvision==0.29.2` z opcją `--no-deps`.

## Licencja

Kod: GPL-3.0-only ([LICENSES/GPL-3.0-only.txt](LICENSES/GPL-3.0-only.txt)). Projekt jest pochodną TorchRL, którego
licencja MIT znajduje się w [LICENSES/TorchRL-MIT.txt](LICENSES/TorchRL-MIT.txt).
