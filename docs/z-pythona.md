# TorchRL w Pythonie a RbTorchRL_AI

Klasy, opcje i nazwy wpisów są takie same, więc większość kodu wystarczy zapisać składnią Ruby. Pełną listę nazw zawiera
[zgodnosc.md](zgodnosc.md).

| Python | Ruby |
| --- | --- |
| `td["next", "reward"]` | `td[:next, :reward]` |
| `td.set(("agents", "action"), x)` | `td.set(%i[agents action], x)` |
| `td[:, 0]` | `td.unbind(1).first` |
| `td.to("cuda")` | `td.to(device: 'cuda')` |
| `loss(td)`, `policy(td)` | `loss.call(td)`, `policy.call(td)` |
| `sum(v for k, v in losses.items() if k.startswith("loss_"))` | `loss.total(losses)` |
| `with set_exploration_type(ExplorationType.DETERMINISTIC):` | `Modules.with_exploration_type(:deterministic) { ... }` |
| `with torch.no_grad():` | `RbTorchAI::NoGradGuard.new { ... }` |
| `env.rollout(100, policy)` | `env.rollout(100, policy: policy)` |
| `for data in collector:` | `collector.each { \|data\| ... }` |
| `TensorDictModule(net, in_keys=["observation"], out_keys=["loc"])` | `TensorDictModule.new(net, in_keys: [:observation], out_keys: [:loc])` |
| `ParallelEnv(4, make_env)` | `ParallelEnv.new(4) { \|index\| make_env(index) }` |
| `GymEnv("Hopper-v5")` | `GymnasiumEnv.new('Hopper-v5')` |
| `loss.make_value_estimator(ValueEstimators.TDLambda, lmbda=0.9)` | `loss.make_value_estimator(:td_lambda, lmbda: 0.9)` |
| `action == 0` na tensorze | `action.eq(0)`, bo `==` w rbtorch_ai porównuje obiekty |

O czym trzeba pamiętać:

- Własna sieć z siecią docelową wymaga `extend RbTorchRLAI::Modules::Rebuildable`, bo Ruby nie ma odpowiednika
  `deepcopy` dla modułów C++.
- Sieci przenieś na kartę przed utworzeniem straty.
- Domyślnie polityka losuje akcje, a nie wybiera najbardziej prawdopodobnej.
- `MultiSyncCollector` sam przekazuje nowe wagi przed każdą partią.
- Plików zapisanych przez `torch.save` gem nie czyta. Wagi przenieś jako tablice, np. przez JSON.
