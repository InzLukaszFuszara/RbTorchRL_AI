"""Czas operacji z tools/bench_torchrl.rb w oryginalnym TorchRL.

OMP_NUM_THREADS=1 venv/bin/python tools/bench_torchrl.py
"""
import sys
import time
import warnings

import torch
from tensordict import TensorDict
from tensordict.nn import NormalParamExtractor, TensorDictModule
from torchrl.data import Bounded, Composite, LazyTensorStorage, TensorDictReplayBuffer, Unbounded
from torchrl.envs import EnvBase
from torchrl.modules import MLP, ProbabilisticActor, TanhNormal, ValueOperator
from torchrl.objectives import ClipPPOLoss, SACLoss, SoftUpdate
from torchrl.objectives.value import GAE

warnings.filterwarnings("ignore")
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0


def measure(name, function):
    """Mediana czasu jednego wywołania w milisekundach, po rozruchu."""
    for _ in range(5):
        function()
    times = []
    start = time.perf_counter()
    while (now := time.perf_counter()) - start < SECONDS:
        function()
        times.append(time.perf_counter() - now)
    print(f"{name:<22} {sorted(times)[len(times) // 2] * 1000:9.3f} ms", flush=True)


def mlp(inputs, outputs, cells=64):
    return MLP(in_features=inputs, out_features=outputs, num_cells=[cells] * 2)


def gaussian(cells=64):
    network = torch.nn.Sequential(mlp(3, 2, cells), NormalParamExtractor())
    return ProbabilisticActor(TensorDictModule(network, in_keys=["observation"], out_keys=["loc", "scale"]),
                              in_keys=["loc", "scale"], distribution_class=TanhNormal,
                              distribution_kwargs={"low": -2.0, "high": 2.0}, return_log_prob=True)


class Pendulum(EnvBase):
    """To samo środowisko co PendulumEnv w Ruby. Wersja z TorchRL przenosi w każdym kroku parametry fizyczne."""

    def __init__(self, count):
        super().__init__(batch_size=[count])
        self.observation_spec = Composite(observation=Unbounded(shape=[count, 3]), theta=Unbounded(shape=[count, 1]),
                                          theta_dot=Unbounded(shape=[count, 1]), shape=[count])
        self.state_spec = Composite(theta=Unbounded(shape=[count, 1]), theta_dot=Unbounded(shape=[count, 1]),
                                    shape=[count])
        self.action_spec = Bounded(-2.0, 2.0, shape=[count, 1])
        self.reward_spec = Unbounded(shape=[count, 1])

    def state(self, theta, theta_dot, **others):
        observation = torch.cat([theta.cos(), theta.sin(), theta_dot], -1)
        return TensorDict({"observation": observation, "theta": theta, "theta_dot": theta_dot, **others},
                          self.batch_size)

    def _reset(self, tensordict, **options):
        theta = (torch.rand(*self.batch_size, 1) * 2 - 1) * torch.pi
        return self.state(theta, torch.rand(*self.batch_size, 1) * 2 - 1)

    def _step(self, tensordict):
        theta, theta_dot = tensordict["theta"], tensordict["theta_dot"]
        torque = tensordict["action"].clamp(-2.0, 2.0)
        angle = (theta + torch.pi) % (2 * torch.pi) - torch.pi
        cost = angle**2 + 0.1 * theta_dot**2 + 0.001 * torque**2
        speed = (theta_dot + (15.0 * theta.sin() + 3.0 * torque) * 0.05).clamp(-8.0, 8.0)
        done = torch.zeros(*self.batch_size, 1, dtype=torch.bool)
        return self.state(theta + speed * 0.05, speed, reward=-cost, done=done, terminated=done.clone())

    def _set_seed(self, seed):
        torch.manual_seed(seed)


def optimize(loss, optimizer, data):
    optimizer.zero_grad()
    losses = loss(data)
    sum(value for key, value in losses.items() if key.startswith("loss_")).backward()
    optimizer.step()


def rollout(steps):
    with torch.no_grad():
        return env.rollout(steps, actor)


torch.manual_seed(0)
actor = gaussian()
env = Pendulum(16)
measure("rollout, 16 x 50", lambda: rollout(50))

data = rollout(128)
critic = ValueOperator(mlp(3, 1), in_keys=["observation"])
gae = GAE(gamma=0.99, lmbda=0.95, value_network=critic)
measure("GAE, 16 x 128", lambda: gae(data))

ppo = ClipPPOLoss(actor, critic)
ppo_optimizer = torch.optim.Adam(ppo.parameters(), lr=1e-4)
minibatch = data.reshape(-1)[:256]
measure("PPO, krok, 256", lambda: optimize(ppo, ppo_optimizer, minibatch))

buffer = TensorDictReplayBuffer(storage=LazyTensorStorage(100_000), batch_size=256)
transitions = data.reshape(-1).select("observation", "action", "next")
measure("bufor, zapis 2048", lambda: buffer.extend(transitions))
measure("bufor, próbka 256", buffer.sample)

qvalue = ValueOperator(mlp(4, 1, 256), in_keys=["observation", "action"])
sac = SACLoss(gaussian(256), qvalue, action_spec=env.action_spec)
sac_optimizer = torch.optim.Adam(sac.parameters(), lr=1e-4)
updater = SoftUpdate(sac, tau=0.005)
sample = buffer.sample()


def sac_step():
    optimize(sac, sac_optimizer, sample)
    updater.step()


measure("SAC, krok, 256", sac_step)
