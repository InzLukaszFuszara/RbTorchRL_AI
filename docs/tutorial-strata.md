# Własna funkcja straty

Dodasz do klonowania zachowania karę za duże akcje i użyjesz nowej straty w pętli uczenia.

## Klasa straty

Podklasa `LossModule` podaje uczone sieci w `networks` i zwraca z `call` słownik. Wpisy `loss_*` są optymalizowane,
a pozostałe są miarami.

```ruby
require 'rbtorchrl_ai'

RL = RbTorchRLAI
T = RbTorchAI
T.manual_seed(0)

class SmallActionLoss < RL::Objectives::LossModule
  attr_reader :actor_network

  def initialize(actor_network, weight: 0.01, reduction: :mean)
    super(reduction: reduction)
    @actor_network = actor_network
    @weight = weight
  end

  def networks = [actor_network]

  def call(dict)
    action = actor_network.call(dict.clone(recurse: false)).get(tensor_keys[:action])
    error = (action - dict.get(tensor_keys[:action])).square
    output(loss_actor: reduce(error), loss_size: reduce(action.square) * @weight, action_size: action.abs.mean.detach)
  end
end
```

- `clone(recurse: false)` chroni partię: polityka zapisuje akcję w kopii słownika.
- `reduce` łączy próbki według opcji `reduction`, a `output` tworzy słownik wyniku.
- `tensor_keys` pozwala użytkownikowi zmienić nazwy wpisów przez `set_keys`.
- Zapis stanu, parametry i wybór urządzenia pochodzą z `networks`.

## Uczenie

```ruby
observation = T.randn([512, 3])
expert = (observation.narrow(-1, 0, 1) - observation.narrow(-1, 1, 1)).tanh
buffer = RL::Data::ReplayBuffer.new(storage: RL::Data::LazyTensorStorage.new(512), batch_size: 64)
buffer.extend(RL::TensorDict.new({ observation: observation, action: expert }, [512]))

actor = RL::Modules::Actor.new(RL::Modules::MLP.new(in_features: 3, out_features: 1, num_cells: [32]))
loss = SmallActionLoss.new(actor, weight: 0.001)
optimizer = T::Optim::Adam.new(loss.parameters, lr: 1e-2)
before = loss.call(buffer.sample)[:loss_actor].item
300.times do
  optimizer.zero_grad
  loss.total(loss.call(buffer.sample)).backward
  optimizer.step
end
p loss.call(buffer.sample)[:loss_actor].item < before / 20 # true
p loss.call(buffer.sample).keys # [:loss_actor, :loss_size, :action_size]
```

## Sieć docelowa

Stratę z siecią docelową tworzy `create_target(sieć)` w konstruktorze. Zwraca kopię bez gradientu i zapisuje parę,
którą aktualizuje `SoftUpdate`. Własna sieć musi mieć wtedy `extend RbTorchRLAI::Modules::Rebuildable`, jak w
[README](../README.md#własna-sieć).
