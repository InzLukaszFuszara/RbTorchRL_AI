# Własne środowisko

Zbudujesz grę, w której pionek na odcinku o długości 7 ma dojść do prawego końca, a potem nauczysz jej DQN.

## Klasa środowiska

Podklasa `EnvBase` podaje specyfikacje w `make_specs` oraz definiuje `reset_env` i `step_env`. Cały stan jest
w słowniku, więc jeden obiekt prowadzi dowolnie wiele gier, a planery mogą kopiować środowisko.

```ruby
require 'rbtorchrl_ai'

RL = RbTorchRLAI
T = RbTorchAI
T.manual_seed(0)

class Corridor < RL::Envs::EnvBase
  LENGTH = 7

  def initialize(batch_size: [], seed: nil)
    super
    make_specs
  end

  def reset_env(_dict)
    observe(T.zeros(batch_size, dtype: :int64, device: device))
  end

  def step_env(dict)
    move = (dict.get(:action) * 2) - 1
    position = (dict.get(:position) + move).clamp(0, LENGTH - 1)
    finished = position.eq(LENGTH - 1).unsqueeze(-1)
    observe(position).set(:reward, finished.to(:float32) - 0.1).set(:terminated, finished)
  end

  private

  def make_specs
    self.observation_spec = RL::Data::Composite.new(
      { position: RL::Data::Categorical.new(LENGTH, shape: batch_size),
        observation: RL::Data::Unbounded.new(shape: batch_size + [LENGTH]) }, shape: batch_size
    )
    self.action_spec = RL::Data::Categorical.new(2, shape: batch_size)
  end

  def observe(position)
    RL::TensorDict.new({ position: position, observation: T.one_hot(position, LENGTH).to(:float32) }, batch_size)
  end
end

p RL::Envs.check_env_specs(Corridor.new(batch_size: [3])) # true
```

- `check_env_specs` porównuje dane z `rollout` ze specyfikacjami. Uruchom je w testach swojego środowiska.
- Nagroda i `:terminated` mają na końcu wymiar 1. Wpisy `:done` i `:truncated` uzupełnia `EnvBase`.
- Nowe tensory twórz z `device: device`, a liczby losowe przez `uniform_numbers`. Metoda `to` działa wtedy bez zmian.

## Transformacje

Limit kroków i inne dodatki nie należą do gry, więc dodają je transformacje. Własna transformacja zmienia wpis metodą
`apply_transform`, a gdy zmienia dziedzinę, także `transform_spec`:

```ruby
class ScaleReward < RL::Envs::Transform
  def initialize(factor)
    super(in_keys: [:reward])
    @factor = factor
  end

  private

  def apply_transform(tensor) = tensor * @factor
end

env = RL::Envs::TransformedEnv.new(Corridor.new(batch_size: [4], seed: 0), RL::Envs::StepCounter.new(max_steps: 30),
                                   ScaleReward.new(2.0))
p env.rand_step[:next, :reward].sizes # [4, 1]
```

## Uczenie

```ruby
network = RL::Modules::MLP.new(in_features: Corridor::LENGTH, out_features: 2, num_cells: [32])
trainer = RL::Trainers::DQNTrainer.from_env(env, network: network, total_frames: 4000, learning_starts: 200,
                                                 learning_rate: 1e-3, annealing_num_steps: 2000)
trainer.train
path = env.rollout(30, policy: trainer.actor)
p path[:action].sizes            # [4, 6]
p path[:next, :terminated].any.item # true
```

Nauczona polityka dochodzi do celu w sześciu krokach, czyli najkrótszą drogą.

Obiekt Ruby z metodami `reset` i `step` w stylu Gymnasium nie wymaga nowej klasy: opakuje go `GymLikeEnv`. Środowisko
Pythona uruchomi `GymnasiumEnv`.
