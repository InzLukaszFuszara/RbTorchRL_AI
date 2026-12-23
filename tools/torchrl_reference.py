"""Zapisuje wyniki oryginalnej biblioteki TorchRL, z którymi porównują się testy Ruby.

Użycie: python3 -B tools/torchrl_reference.py test/fixtures/torchrl.json
Wymaga: pip install torch==2.15.0 torchrl==0.15.0 tensordict pillow transformers; pip install --no-deps torchvision==0.29.2

AMPLoss nie ma w wydaniu 0.15.0. Zmienna TORCHRL_AMP wskazuje plik torchrl/objectives/amp.py z gałęzi main.

Szum losowy (torch.normal, randn_like, uniform_) jest zastąpiony zerami, a testy Ruby robią to samo, więc wyniki
metod losowych (SAC, TD3) można porównać bezpośrednio. Wagi sieci docelowych to połowa wag uczonych.
"""
import importlib.util
import json
import os
import sys

import torch
import torchrl
from tensordict import TensorDict
from tensordict.nn import NormalParamExtractor, TensorDictModule, TensorDictSequential
from torch import nn
from torch.distributions.utils import _standard_normal  # noqa: F401
from torchrl.data import Bounded, MultiStep, OneHot
from torchrl.envs import PendulumEnv, TicTacToeEnv, TransformedEnv
from torchrl.envs import transforms as tr
from torchrl.collectors.utils import split_trajectories
from torchrl.envs.transforms import BurnInTransform
from torchrl.modules import (Actor, BatchRenorm1d, DistributionalQValueActor, GRUModule, IndependentNormal, LSTMModule,
                             MaskedCategorical, MLP, set_recurrent_mode,
                             ProbabilisticActor, QValueActor, TanhNormal, TruncatedNormal, ValueOperator)
from torchrl.envs.utils import ExplorationType, set_exploration_type
from torchrl.modules import DiffusionActor, DTActor, FlowMatchingPolicy, OneStepPolicy, OnlineDTActor
from torchrl.modules import (MultiAgentConvNet, MultiAgentMLP, PopArtValueNorm, QMixer, QValueModule, RunningValueNorm,
                             VDNMixer)
from torchrl.modules import (CEMPlanner, DreamerActor, MPPIPlanner, ObsDecoder, ObsEncoder, RSSMPosterior, RSSMPrior,
                             RSSMRollout, WorldModelWrapper)
from torchrl.modules import (DreamerV3MLP, RSSMPosteriorV3, RSSMPriorV3, RSSMRolloutV3, RSSMStateEstimatorV3,
                             SymExpTwoHot)
from torchrl.modules import SimplicialNormalization, TdMpc2Planner, TdMpc2QEnsemble, WorldModel
from torchrl.modules.models.tdmpc2 import _TdMpc2PolicyPrior
from torchrl.modules.mcts.scores import PUCTScore, UCB1TunedScore, UCBScore
from torchrl.envs.model_based.dreamer import DreamerEnv
from torchrl.envs.transforms.rnd import RunningMeanStd
from torchrl.data import Composite, Unbounded
from torchrl.modules.models.act import ACTModel
from torchrl.modules.tensordict_module.actors import DecisionTransformerInferenceWrapper
from torchrl.modules.distributions import OneHotCategorical, Ordinal
from torchrl import objectives as obj
from torchrl.objectives.rnd import RNDLoss
from torchrl.objectives.value import advantages as vest
from torchrl.objectives.value import functional as vf

OBS, ACT, N = 3, 2, 4
BATCH, TIME = 2, 6
AGENTS, STATE = 3, 5


def no_noise():
    """Zastępuje losowy szum zerami."""
    torch.distributions.normal._standard_normal = lambda shape, dtype, device: torch.zeros(
        shape, dtype=dtype, device=device)
    torch.normal = lambda mean, std, **kw: mean.clone()
    torch.randn_like = lambda x, **kw: torch.zeros_like(x)
    torch.randperm = lambda n, **kw: torch.arange(n)


def plain(value):
    if isinstance(value, torch.Tensor):
        return {"dtype": str(value.dtype).replace("torch.", ""), "shape": list(value.shape),
                "data": value.detach().reshape(-1).tolist()}
    if hasattr(value, "items"):
        return {k: plain(v) for k, v in value.items()}
    return value


def mlp(inputs, outputs):
    return MLP(in_features=inputs, out_features=outputs, num_cells=[8], activation_class=nn.Tanh)


def weights(params):
    """Wagi pod nazwami warstw MLP, np. 0.weight."""
    flat = params.flatten_keys(".")
    return {k.split("module.")[-1]: v for k, v in sorted(flat.items())}


def nets(loss, names):
    out = {}
    for name in names:
        params = getattr(loss, f"{name}_params")
        count = params.batch_size[0] if params.batch_size else None
        if count is None:
            out[name] = [(weights(params.data), weights(params.apply(lambda p: p.grad)))]
        else:
            grads = params.apply(lambda p: p.grad)
            out[name] = [(weights(params.data[i]), weights(grads[i])) for i in range(count)]
    return out


def clean(items):
    return {k: v for k, v in items.items() if v is not None and not k.startswith("_")}


def halve_targets(loss, names):
    for name in names:
        target = getattr(loss, f"target_{name}_params")
        target.data.apply_(lambda t: t.mul_(0.5))


def run(loss, data, names, targets=(), estimator=None):
    if estimator:
        kind, hp = estimator
        loss.make_value_estimator(kind, **hp)
    before = data.clone()
    halve_targets(loss, targets)
    # CQL losuje akcje z rozkładu jednostajnego na [-1, 1]; zastępuje je środek przedziału.
    uniform = torch.Tensor.uniform_
    torch.Tensor.uniform_ = lambda self, *args, **kw: self.zero_()
    out = loss(data)
    torch.Tensor.uniform_ = uniform
    total = sum(v for k, v in out.items() if k.startswith("loss"))
    total.backward()
    result = {"input": plain(before), "output": plain(out), "networks": {}}
    for name, items in nets(loss, names).items():
        result["networks"][name] = [{"weights": plain(clean(w)), "grads": plain(clean(g))} for w, g in items]
    if "td_error" in data.keys():
        result["priority"] = plain(data["td_error"])
    if getattr(loss, "log_alpha", None) is not None and loss.log_alpha.grad is not None:
        result["log_alpha_grad"] = plain(loss.log_alpha.grad)
    if getattr(loss, "log_alpha_prime", None) is not None:
        result["log_alpha_prime_grad"] = plain(loss.log_alpha_prime.grad)
    return result


def transitions(action, extra=None):
    done = torch.zeros(BATCH, TIME, 1, dtype=torch.bool)
    done[0, 2] = done[1, 4] = True
    terminated = done.clone()
    terminated[1, 4] = False
    data = {"observation": torch.randn(BATCH, TIME, OBS), "action": action,
            "next": {"observation": torch.randn(BATCH, TIME, OBS), "reward": torch.randn(BATCH, TIME, 1),
                     "done": done, "terminated": terminated}}
    data.update(extra or {})
    return TensorDict(data, [BATCH, TIME])


def functional_cases():
    data = transitions(torch.zeros(BATCH, TIME, ACT))
    value, nxt = torch.randn(BATCH, TIME, 1), torch.randn(BATCH, TIME, 1)
    log_pi, log_mu = torch.randn(BATCH, TIME, 1) - 1, torch.randn(BATCH, TIME, 1) - 1
    reward, done, term = data["next", "reward"], data["next", "done"], data["next", "terminated"]
    args = (value, nxt, reward, done, term)
    gae = vf.generalized_advantage_estimate(0.9, 0.8, *args)
    vtrace = vf.vtrace_advantage_estimate(0.9, log_pi, log_mu, *args)
    return {
        "input": plain({"value": value, "next_value": nxt, "reward": reward, "done": done, "terminated": term,
                        "log_pi": log_pi, "log_mu": log_mu}),
        "output": plain({
            "gae_advantage": gae[0], "gae_target": gae[1],
            "td0": vf.td0_return_estimate(0.9, nxt, reward, term),
            "td1": vf.td1_return_estimate(0.9, nxt, reward, done, term),
            "td_lambda": vf.td_lambda_return_estimate(0.9, 0.8, nxt, reward, done, term),
            "vtrace_advantage": vtrace[0], "vtrace_target": vtrace[1],
            "reward2go": vf.reward2go(reward, done, 0.9)})}


def distribution_cases():
    loc, scale = torch.randn(5, ACT), torch.rand(5, ACT) + 0.2
    value = torch.rand(5, ACT) * 3 - 1.5
    tanh = TanhNormal(loc, scale, low=-2.0, high=2.0)
    squashed = TanhNormal(loc, scale, low=-2.0, high=2.0, tanh_loc=True)
    normal = IndependentNormal(loc, scale)
    logits = torch.randn(5, N)
    mask = torch.rand(5, N) > 0.3
    mask[:, 0] = True
    masked = MaskedCategorical(logits=logits, mask=mask)
    one_hot = OneHotCategorical(logits=logits)
    index = torch.zeros(5, dtype=torch.long)
    extracted = NormalParamExtractor()(torch.cat([loc, scale], -1))
    other = IndependentNormal(loc * 0.5, scale + 0.3)
    truncated = TruncatedNormal(loc, scale, low=-2.0, high=2.0)
    return {
        "input": plain({"loc": loc, "scale": scale, "value": value, "logits": logits, "mask": mask}),
        "output": plain({
            "tanh_log_prob": tanh.log_prob(value), "tanh_deterministic": tanh.deterministic_sample,
            "tanh_loc_log_prob": squashed.log_prob(value),
            "normal_log_prob": normal.log_prob(value), "normal_entropy": normal.entropy(),
            "normal_kl": torch.distributions.kl_divergence(normal, other),
            "truncated_log_prob": truncated.log_prob(value), "truncated_mean": truncated.mean,
            "truncated_mode": truncated.mode, "truncated_entropy": truncated.entropy(),
            "ordinal_logits": Ordinal(logits).logits,
            "exp_scale": NormalParamExtractor("exp")(torch.cat([loc, scale], -1))[1],
            "masked_log_prob": masked.log_prob(index),
            "categorical_entropy": one_hot.entropy(), "categorical_log_prob": one_hot.log_prob(one_hot.mode),
            "extracted_loc": extracted[0], "extracted_scale": extracted[1]})}


def gaussian_actor(dist=TanhNormal, log_prob=True):
    net = nn.Sequential(mlp(OBS, 2 * ACT), NormalParamExtractor())
    module = TensorDictModule(net, in_keys=["observation"], out_keys=["loc", "scale"])
    return ProbabilisticActor(module, in_keys=["loc", "scale"], distribution_class=dist, return_log_prob=log_prob)


def qnet():
    return ValueOperator(mlp(OBS + ACT, 1), in_keys=["observation", "action"])


def critic():
    return ValueOperator(mlp(OBS, 1), in_keys=["observation"])


def one_hot_actions():
    return torch.nn.functional.one_hot(torch.randint(N, (BATCH, TIME)), N).bool()


def continuous_actions():
    return torch.rand(BATCH, TIME, ACT) * 1.8 - 0.9


def q_actor():
    return QValueActor(mlp(OBS, N), in_keys=["observation"], spec=OneHot(N))


def value_cases():
    td = obj.ValueEstimators
    gamma = {"gamma": 0.9}
    weight = {"priority_weight": torch.rand(BATCH, TIME) + 0.1}
    cases = {}
    for name, double in (("dqn", False), ("double_dqn", True)):
        cases[name] = run(obj.DQNLoss(q_actor(), action_space="one-hot", double_dqn=double),
                          transitions(one_hot_actions()), ["value_network"], ["value_network"], (td.TD0, gamma))
    cases["dqn_weighted"] = run(obj.DQNLoss(q_actor(), action_space="one-hot"),
                                transitions(one_hot_actions(), weight), ["value_network"], ["value_network"],
                                (td.TD0, gamma))
    cases["dqn_td_lambda"] = run(obj.DQNLoss(q_actor(), action_space="one-hot"), transitions(one_hot_actions()),
                                 ["value_network"], ["value_network"], (td.TDLambda, {"gamma": 0.9, "lmbda": 0.8}))
    actor = Actor(nn.Sequential(mlp(OBS, ACT), nn.Tanh()), in_keys=["observation"])
    both = ["actor_network", "value_network"]
    cases["ddpg"] = run(obj.DDPGLoss(actor, qnet(), loss_function="l2", delay_actor=True, delay_value=True),
                        transitions(continuous_actions()), both, both, (td.TD0, gamma))
    pair = ["actor_network", "qvalue_network"]
    for name, cls in (("td3", obj.TD3Loss), ("td3_bc", obj.TD3BCLoss)):
        actor = Actor(nn.Sequential(mlp(OBS, ACT), nn.Tanh()), in_keys=["observation"])
        cases[name] = run(cls(actor, qnet(), bounds=(-1.0, 1.0), delay_actor=True, delay_qvalue=True),
                          transitions(continuous_actions()), pair, pair, (td.TD0, gamma))
    cases["sac"] = run(obj.SACLoss(gaussian_actor(), qnet(), alpha_init=0.5, target_entropy=-2.0),
                       transitions(continuous_actions()), pair, ["qvalue_network"], (td.TD0, gamma))
    net = TensorDictModule(mlp(OBS, N), in_keys=["observation"], out_keys=["logits"])
    actor = ProbabilisticActor(net, in_keys=["logits"], distribution_class=OneHotCategorical)
    qvalue = TensorDictModule(mlp(OBS, N), in_keys=["observation"], out_keys=["action_value"])
    cases["discrete_sac"] = run(
        obj.DiscreteSACLoss(actor, qvalue, action_space="one-hot", num_actions=N, alpha_init=0.5, target_entropy=0.7,
                            loss_function="smooth_l1"),
        transitions(one_hot_actions()), pair, ["qvalue_network"], (td.TD0, gamma))
    cases["iql"] = run(obj.IQLLoss(gaussian_actor(), qnet(), critic(), expectile=0.7, temperature=3.0,
                                   loss_function="smooth_l1"),
                       transitions(continuous_actions()), [*pair, "value_network"], ["qvalue_network"],
                       (td.TD0, gamma))
    return cases


def ensemble_cases():
    gamma = (obj.ValueEstimators.TD0, {"gamma": 0.9})
    names, targets = ["actor_network", "qvalue_network"], ["qvalue_network"]
    alpha = {"alpha_init": 0.5, "target_entropy": -2.0}
    cases = {"redq": run(obj.REDQLoss(gaussian_actor(), qnet(), num_qvalue_nets=3, **alpha),
                         transitions(continuous_actions()), names, targets, gamma)}
    normalized = ValueOperator(MLP(in_features=OBS + ACT, out_features=1, num_cells=[8], activation_class=nn.Tanh,
                                   norm_class=BatchRenorm1d, norm_kwargs={"num_features": 8}),
                               in_keys=["observation", "action"])
    cases["crossq"] = run(obj.CrossQLoss(gaussian_actor(), normalized, **alpha),
                          transitions(continuous_actions()).reshape(-1), names, (), gamma)
    quantiles = ValueOperator(mlp(OBS + ACT, 5), in_keys=["observation", "action"])
    cases["tqc"] = run(obj.TQCLoss(gaussian_actor(), quantiles, num_qvalue_nets=2, top_quantiles_to_drop_per_net=1,
                                   **alpha), transitions(continuous_actions()), names, targets, gamma)
    options = {"cql": {}, "cql_lagrange": {"with_lagrange": True, "lagrange_thresh": 0.3, "min_q_weight": 2.0,
                                           "temperature": 1.5, "deterministic_backup": False},
               "cql_max_backup": {"max_q_backup": True}}
    for name, kwargs in options.items():
        cases[name] = run(obj.CQLLoss(gaussian_actor(), qnet(), num_random=4, **alpha, **kwargs),
                          transitions(continuous_actions()), names, targets, gamma)
    return cases


def discrete_cases():
    gamma = (obj.ValueEstimators.TD0, {"gamma": 0.9})
    value = ["value_network"]
    cases = {"discrete_cql": run(obj.DiscreteCQLLoss(q_actor(), action_space="one-hot"),
                                 transitions(one_hot_actions()), value, value, gamma)}
    net = TensorDictModule(mlp(OBS, N), in_keys=["observation"], out_keys=["logits"])
    actor = ProbabilisticActor(net, in_keys=["logits"], distribution_class=OneHotCategorical)
    qvalue = TensorDictModule(mlp(OBS, N), in_keys=["observation"], out_keys=["state_action_value"])
    cases["discrete_iql"] = run(obj.DiscreteIQLLoss(actor, qvalue, critic(), action_space="one-hot", expectile=0.7,
                                                    temperature=3.0),
                                transitions(one_hot_actions().long()), ["actor_network", "qvalue_network", *value],
                                ["qvalue_network"], gamma)
    network = nn.Sequential(MLP(in_features=OBS, out_features=[7, N], num_cells=[8], activation_class=nn.Tanh),
                            nn.LogSoftmax(-2))
    actor = DistributionalQValueActor(network, in_keys=["observation"], spec=OneHot(N),
                                      support=torch.linspace(-2.0, 2.0, 7))
    cases["distributional_dqn"] = run(obj.DistributionalDQNLoss(actor, gamma=0.9),
                                      transitions(one_hot_actions()).reshape(-1), value, value)
    return cases


def batch_renorm_case():
    layer = BatchRenorm1d(ACT, warmup_steps=0)
    batches = [torch.randn(5, ACT) * (i + 1) + i for i in range(3)]
    outputs = [layer(batch).detach() for batch in batches]
    layer.eval()
    outputs.append(layer(batches[0]).detach())
    return {"input": plain(torch.stack(batches)), "output": plain(torch.stack(outputs))}


def image_cases():
    """Transformacje obrazów; Resize, Crop i GrayScale korzystają z torchvision."""
    image = torch.randint(0, 256, (2, 9, 12, 3), dtype=torch.uint8)
    tensor = tr.ToTensorImage()._apply_transform(image)
    pixels = image.permute(0, 3, 1, 2)
    outputs = {"to_tensor": tensor, "gray": tr.GrayScale()._apply_transform(tensor),
               "permute": tr.PermuteTransform([-2, -1, -3])._apply_transform(image),
               "crop": tr.Crop(4, 5, top=2, left=3)._apply_transform(tensor),
               "center_crop": tr.CenterCrop(4, 5)._apply_transform(tensor),
               "resize_uint8": tr.Resize(5, 7)._apply_transform(pixels)}
    for mode in ("bilinear", "bicubic", "nearest"):
        outputs[f"resize_{mode}"] = tr.Resize(5, 7, interpolation=mode)._apply_transform(tensor)
    outputs["enlarge"] = tr.Resize(13, 16)._apply_transform(tensor)
    return {"input": plain(image), "output": plain({k: v.contiguous() for k, v in outputs.items()})}


def action_cases():
    """Akcje otrzymane przez środowisko z granicami -2 i 2."""
    cases = {}
    for name in ("median", "low", "high"):
        sampling = getattr(tr.ActionDiscretizer.SamplingStrategy, name.upper())
        env = TransformedEnv(PendulumEnv(), tr.ActionDiscretizer(5, sampling=sampling))
        env.reset()
        cases[f"discrete_{name}"] = [env.transform.inv(TensorDict({"action": torch.tensor([i])}))["action"].item()
                                     for i in range(5)]
    for name, normal in {"scaled": True, "scaled_unit": False}.items():
        env = TransformedEnv(PendulumEnv(), tr.ActionScaling(standard_normal=normal))
        env.reset()
        cases[name] = [env.transform.inv(TensorDict({"action": torch.tensor([v])}))["action"].item()
                       for v in (0.0, 0.25, 1.0)]
    return cases


def tic_tac_toe_cases():
    """Wygrana gracza 0, wygrana gracza 1, przekątna i remis."""
    games = [[0, 3, 1, 4, 2], [0, 3, 1, 4, 8, 5], [2, 0, 4, 1, 6], [0, 1, 2, 4, 3, 5, 7, 6, 8]]
    cases = []
    for game in games:
        env = TicTacToeEnv()
        state, steps = env.reset(), []
        for action in game:
            state["action"] = torch.tensor(action)
            following = env.step(state)["next"]
            steps.append({"board": following["board"].flatten().tolist(), "mask": following["mask"].tolist(),
                          "turn": following["turn"].item(), "done": following["done"].item(),
                          "reward": following["player0", "reward"].item() - following["player1", "reward"].item()})
            state = following.exclude("player0", "player1")
        cases.append({"actions": game, "steps": steps})
    return cases


def recurrent_data(states):
    """Przejścia z początkami epizodów wewnątrz sekwencji i zapisanymi stanami sieci."""
    is_init = torch.zeros(BATCH, TIME, 1, dtype=torch.bool)
    is_init[0, 2] = is_init[1, 0] = is_init[1, 3] = is_init[1, 5] = True
    data = transitions(continuous_actions(), {"action_log_prob": torch.randn(BATCH, TIME) * 0.3 - 2,
                                              "is_init": is_init})
    data["next", "is_init"] = torch.zeros_like(is_init)
    data["next", "done"][..., :-1, :] = is_init[..., 1:, :]
    data["next", "terminated"] = data["next", "done"].clone()
    for key, size in states.items():
        data[key] = torch.randn(BATCH, TIME, *size)
        data["next", key] = torch.randn(BATCH, TIME, *size)
    return data


def recurrent_cases():
    keys = {"in_key": "observation", "out_key": "features"}
    lstm = {"recurrent_state_h": (2, 5), "recurrent_state_c": (2, 5)}
    modules = {"lstm": (LSTMModule(OBS, 5, num_layers=2, **keys), lstm),
               "gru": (GRUModule(OBS, 5, num_layers=2, **keys), {"recurrent_state": (2, 5)}),
               "gru_bidirectional": (GRUModule(OBS, 5, bidirectional=True, **keys), {"recurrent_state": (2, 5)})}
    cases = {}
    for name, (module, states) in modules.items():
        data = recurrent_data(states)
        case = {"weights": [plain(p) for p in module.parameters()], "input": plain(data)}
        for mode in (True, False):
            with set_recurrent_mode(mode), torch.no_grad():
                out = module(data.clone())
            case["sequence" if mode else "steps"] = plain(out.select("features", *[("next", key) for key in states]))
        with torch.no_grad(), set_recurrent_mode(True):
            case["burn_in"] = plain(BurnInTransform([module], burn_in=2)(data.clone()).select(*states))
        cases[name] = case

    loss = recurrent_ppo()
    data = recurrent_data({"actor_h": (1, 5), "actor_c": (1, 5), "critic_state": (1, 5)})
    nets = [loss.actor_network_params, loss.critic_network_params]
    parameters = [p for net in nets for p in net.values(True, True)]
    case = {"input": plain(data)}
    with set_recurrent_mode(True):
        loss.value_estimator(data, params=loss.critic_network_params, target_params=loss.target_critic_network_params)
    case["advantage"] = plain(data["advantage"])
    out = loss(data)
    grads = torch.autograd.grad(sum(v for k, v in out.items() if k.startswith("loss_")), parameters)
    case["losses"] = plain({k: v for k, v in out.items() if k.startswith("loss_")})
    named = [k for net in nets for k in net.keys(True, True)]
    case["weights"] = {str(i) + "." + ".".join(k): plain(p) for i, (k, p) in enumerate(zip(named, parameters))}
    case["grads"] = {str(i) + "." + ".".join(k): plain(g) for i, (k, g) in enumerate(zip(named, grads))}
    cases["ppo"] = case

    data = recurrent_data({})
    cases["split"] = {"input": plain(data), "output": plain(split_trajectories(data.clone()))}
    return cases


def recurrent_ppo():
    lstm = LSTMModule(OBS, 5, in_keys=["observation", "actor_h", "actor_c"],
                      out_keys=["features", ("next", "actor_h"), ("next", "actor_c")])
    head = TensorDictModule(nn.Sequential(nn.Linear(5, 2 * ACT), NormalParamExtractor()), in_keys=["features"],
                            out_keys=["loc", "scale"])
    actor = ProbabilisticActor(TensorDictSequential(lstm, head), in_keys=["loc", "scale"],
                               distribution_class=IndependentNormal, return_log_prob=True)
    gru = GRUModule(OBS, 5, in_keys=["observation", "critic_state"],
                    out_keys=["critic_features", ("next", "critic_state")])
    value = TensorDictSequential(gru, ValueOperator(nn.Linear(5, 1), in_keys=["critic_features"]))
    loss = obj.ClipPPOLoss(actor, value, clip_epsilon=0.1)
    loss.make_value_estimator(obj.ValueEstimators.GAE, gamma=0.9, lmbda=0.8, deactivate_vmap=True)
    return loss


def policy_cases():
    gae = (obj.ValueEstimators.GAE, {"gamma": 0.9, "lmbda": 0.8})
    names = ["actor_network", "critic_network"]

    def data(actor):
        old = {"action_log_prob": torch.randn(BATCH, TIME) * 0.3 - 2,
               "loc": torch.randn(BATCH, TIME, ACT) * 0.5, "scale": torch.rand(BATCH, TIME, ACT) + 0.5}
        return transitions(continuous_actions(), old)

    options = {
        "a2c": (obj.A2CLoss, {"loss_critic_type": "l2"}),
        "ppo": (obj.PPOLoss, {}),
        "clip_ppo": (obj.ClipPPOLoss, {"clip_epsilon": 0.1, "normalize_advantage": True}),
        "clip_ppo_value": (obj.ClipPPOLoss, {"clip_value": 0.2, "critic_coeff": 0.5}),
        # TorchRL zmienia beta w miejscu przed backward, więc gradient używa już nowej wartości. increment=1 to wyłącza.
        "kl_ppo": (obj.KLPENPPOLoss, {"beta": 0.7, "increment": 1.0}),
        "reinforce": (obj.ReinforceLoss, {}),
    }
    cases = {}
    for name, (cls, kwargs) in options.items():
        actor = gaussian_actor(IndependentNormal)
        batch = data(actor)
        if "clip_value" in kwargs:
            # GAE nadpisuje state_value, więc obcinanie wartości wymaga przewagi policzonej wcześniej.
            batch["state_value"] = torch.randn(BATCH, TIME, 1)
            batch["advantage"] = torch.randn(BATCH, TIME, 1)
            batch["value_target"] = torch.randn(BATCH, TIME, 1)
        cases[name] = run(cls(actor, critic(), **kwargs), batch, names, (), gae)
    cases["bc"] = run(obj.BCLoss(gaussian_actor(IndependentNormal)), data(None).exclude("loc", "scale"),
                      ["actor_network"])
    return cases


def data_cases():
    data = transitions(continuous_actions())
    multi = MultiStep(0.9, 3)(data.clone())
    env = PendulumEnv()
    state = env.reset()
    state["th"], state["thdot"] = torch.tensor(2.5), torch.tensor(-0.7)
    state["action"] = torch.tensor([1.3])
    step = env.step(state)["next"]
    return {"multi_step": {"input": plain(data), "output": plain(multi)},
            "pendulum": {"th": step["th"].item(), "thdot": step["thdot"].item(), "reward": step["reward"].item()}}


def network_state(module):
    """Wagi modułu i ich gradienty pod nazwami z Pythona."""
    return {"weights": plain(module.state_dict()),
            "grads": plain({k: p.grad for k, p in module.named_parameters() if p.grad is not None})}


def sequence(length):
    return TensorDict({"observation": torch.randn(BATCH, length, OBS), "action": torch.rand(BATCH, length, ACT) - 0.5,
                       "return_to_go": torch.randn(BATCH, length, 1)}, [BATCH, length])


def copy_grads(loss, module):
    """Kopiuje gradienty z parametrów funkcji straty do modułu."""
    params = loss.actor_network_params.flatten_keys(".")
    for key, parameter in module.named_parameters():
        parameter.grad = params[key].grad


def decision_transformer_cases():
    config = {"n_embd": 8, "n_layer": 2, "n_head": 2, "n_inner": 16, "activation": "relu", "n_positions": 30,
              "resid_pdrop": 0.0, "attn_pdrop": 0.0}
    keys = ["observation", "action", "return_to_go"]
    data, result = sequence(5), {}
    actor = TensorDictModule(DTActor(OBS, ACT, config), in_keys=keys, out_keys=["action"])
    params = TensorDictModule(OnlineDTActor(OBS, ACT, config), in_keys=keys, out_keys=["loc", "scale"])
    online = ProbabilisticActor(params, in_keys=["loc", "scale"], distribution_class=TanhNormal).eval()
    inferred = DecisionTransformerInferenceWrapper(actor.eval(), inference_context=3)(data.clone())["action"]
    losses = {"dt": (obj.DTLoss(actor), actor),
              "online_dt": (obj.OnlineDTLoss(online, alpha_init=0.5, target_entropy=-2.0), online)}
    for name, (loss, network) in losses.items():
        out = loss(data.clone())
        sum(v for k, v in out.items() if k.startswith("loss")).backward()
        copy_grads(loss, network)
        result[name] = {"input": plain(data), "output": plain(out), **network_state(network)}
    result["dt"]["inferred"] = plain(inferred)
    result["online_dt"]["log_alpha_grad"] = plain(losses["online_dt"][0].log_alpha.grad)
    return result


def generative_cases():
    data = sequence(5)
    diffusion = DiffusionActor(ACT, score_network=mlp(OBS + ACT + 1, ACT), num_steps=10)
    loss = obj.DiffusionBCLoss(diffusion)
    out = loss(data.clone())
    out["loss_diffusion_bc"].backward()
    copy_grads(loss, diffusion)
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        sample = diffusion(data.clone())["action"]
    result = {"diffusion_bc": {"input": plain(data), "output": plain(out), "inferred": plain(sample),
                               **network_state(diffusion)}}
    model = ACTModel(OBS, ACT, 4, hidden_dim=8, nheads=2, num_encoder_layers=1, num_decoder_layers=2, latent_dim=3,
                     dropout=0.0)
    actor = TensorDictModule(model, in_keys=["observation", "action_chunk"], out_keys=["action_pred", "mu", "log_var"])
    batch = TensorDict({"observation": torch.randn(BATCH, OBS), "action_chunk": torch.randn(BATCH, 4, ACT)}, [BATCH])
    loss = obj.ACTLoss(actor, kl_weight=2.0)
    loss.set_keys(action_chunk="action_chunk")
    out = loss(batch.clone())
    out["loss_act"].backward()
    copy_grads(loss, actor)
    result["act"] = {"input": plain(batch), "output": plain(out), "inferred": plain(model(batch["observation"])[0]),
                     **network_state(actor)}
    return result


def fql_cases():
    torch.Tensor.normal_ = lambda self, *args, **kw: self.zero_()

    def build(**options):
        flow = FlowMatchingPolicy(mlp(OBS + ACT + 1, ACT), ACT, num_steps=4)
        actor = OneStepPolicy(mlp(OBS + ACT, ACT), ACT)
        return run(obj.FQLLoss(flow, actor, qnet(), **options),
                   transitions(torch.rand(BATCH, TIME, ACT) - 0.5),
                   ["actor_network", "qvalue_network", "flow_policy"], ["qvalue_network"], ("td0", {"gamma": 0.9}))
    return {"fql": build(alpha=3.0), "fql_min": build(q_aggregation="min", normalize_q_loss=True)}


def action_chunk_case():
    data = transitions(torch.randn(BATCH, TIME, ACT))
    out = tr.ActionChunkTransform(3, chunk_key="action_chunk")(data.clone())
    return {"input": plain(data), "output": plain(out.select("action_chunk", "action_is_pad"))}


def offline_cases():
    """Decision Transformer, dyfuzja, ACT i FQL. Szum to zero, czas 0.5, a krok dyfuzji to połowa liczby kroków."""
    torch.rand_like = lambda x, **kw: torch.full_like(x, 0.5)
    torch.randint = lambda low, high, size, **kw: torch.full(tuple(size), high // 2)
    return {**decision_transformer_cases(), **generative_cases(), "action_chunk": action_chunk_case()}


def multi_agent_mlp(outputs, centralized=False, share_params=True):
    return MultiAgentMLP(OBS, outputs, n_agents=AGENTS, centralized=centralized, share_params=share_params,
                         num_cells=[8], activation_class=nn.Tanh)


def multi_agent_nets():
    result, options = {}, [(c, s) for c in (False, True) for s in (False, True)]
    observation, image = torch.randn(BATCH, AGENTS, OBS), torch.randn(BATCH, AGENTS, 2, 7, 7)
    for centralized, shared in options:
        name = f"{'central' if centralized else 'local'}_{'shared' if shared else 'separate'}"
        conv = MultiAgentConvNet(AGENTS, centralized=centralized, share_params=shared, in_features=2, num_cells=[3, 4],
                                 kernel_sizes=3, strides=1)
        for kind, net, data in (("mlp", multi_agent_mlp(2, centralized, shared), observation), ("conv", conv, image)):
            result[f"{kind}_{name}"] = {"centralized": centralized, "share_params": shared, "input": plain(data),
                                        "output": plain(net(data)), "weights": plain(dict(net.named_parameters()))}
    return result


def multi_agent_data(action, agent_reward=False):
    """Wspólne done i nagroda, a gdy agent_reward, nagroda osobna dla każdego agenta."""
    data = transitions(action)
    for part in (data, data["next"]):
        del part["observation"]
        part["agents"] = TensorDict({"observation": torch.randn(BATCH, TIME, AGENTS, OBS)}, [BATCH, TIME, AGENTS])
        part["state"] = torch.randn(BATCH, TIME, STATE)
    data["agents", "action"] = data.pop("action")
    if agent_reward:
        del data["next", "reward"]
        data["next", "agents", "reward"] = torch.randn(BATCH, TIME, AGENTS, 1)
    return data


def multi_agent_run(loss, data, modules, targets=()):
    """Uruchamia stratę i zapisuje wagi oraz gradienty modułów o podanych nazwach."""
    before = data.clone()
    halve_targets(loss, targets)
    out = loss(data)
    sum(v for k, v in out.items() if k.startswith("loss")).backward()
    result = {"input": plain(before), "output": plain(out), "networks": {}}
    for name in modules:
        params = getattr(loss, f"{name}_params").flatten_keys(".")
        result["networks"][name] = {"weights": plain({k: v.data for k, v in params.items()}),
                                    "grads": plain({k: v.grad for k, v in params.items() if v.grad is not None})}
    if "td_error" in data.keys():
        result["priority"] = plain(data["td_error"])
    return result


def qmixer_case(mixer, in_keys, shared, estimator):
    names = [("agents", key) for key in ("action_value", "action", "chosen_action_value")]
    network = TensorDictModule(multi_agent_mlp(N, share_params=shared), in_keys=[("agents", "observation")],
                               out_keys=[names[0]])
    actor = TensorDictSequential(network, QValueModule(action_space="categorical", action_value_key=names[0],
                                                       out_keys=[names[1], names[0], names[2]]))
    mixer = TensorDictModule(mixer, in_keys=[names[2], *in_keys], out_keys=["chosen_action_value"])
    loss = obj.QMixerLoss(actor, mixer, action_space="categorical")
    loss.make_value_estimator(estimator[0], **estimator[1])
    data = multi_agent_data(torch.randint(0, N, (BATCH, TIME, AGENTS)))
    modules = ["local_value_network", *(["mixer_network"] if in_keys else [])]
    return multi_agent_run(loss, data, modules, modules)


def mappo_case(cls, centralized, shared, agent_reward=False, **options):
    actor = ProbabilisticActor(
        TensorDictModule(multi_agent_mlp(N, share_params=shared), in_keys=[("agents", "observation")],
                         out_keys=[("agents", "logits")]),
        in_keys=[("agents", "logits")], out_keys=[("agents", "action")],
        distribution_class=torch.distributions.Categorical, return_log_prob=True)
    critic = TensorDictModule(multi_agent_mlp(1, centralized, shared), in_keys=[("agents", "observation")],
                              out_keys=[("agents", "state_value")])
    data = multi_agent_data(torch.randint(0, N, (BATCH, TIME, AGENTS)), agent_reward)
    data["agents", "action_log_prob"] = -torch.rand(BATCH, TIME, AGENTS) - 1
    loss = cls(actor, critic, **options)
    loss.set_keys(action=("agents", "action"), sample_log_prob=("agents", "action_log_prob"),
                  value=("agents", "state_value"), **({"reward": ("agents", "reward")} if agent_reward else {}))
    loss.make_value_estimator(loss.default_value_estimator, gamma=0.9, lmbda=0.8)
    before = data.clone()
    loss.value_estimator(data, params=loss.critic_network_params, target_params=loss.target_critic_network_params)
    advantage, target = data["advantage"].clone(), data["value_target"].clone()
    result = multi_agent_run(loss, data, ["actor_network", "critic_network"])
    return {**result, "input": plain(before), "advantage": plain(advantage), "value_target": plain(target)}


def value_norm_cases():
    batches = [torch.randn(4, AGENTS, 1) * 3 + 5, torch.randn(2, AGENTS, 1) - 1]
    result = {"batches": [plain(batch) for batch in batches]}
    for name, norm in (("pop_art", PopArtValueNorm(beta=0.9)), ("running", RunningValueNorm())):
        for batch in batches:
            norm.update(batch)
        result[name] = {"normalized": plain(norm.normalize(batches[0])), "scale": plain(norm.scale()),
                        "denormalized": plain(norm.denormalize(batches[1]))}
    return result


def multi_agent_cases():
    return {
        "nets": multi_agent_nets(), "value_norms": value_norm_cases(),
        "losses": {
            "qmix": qmixer_case(QMixer((STATE,), 8, AGENTS, "cpu"), ["state"], True, ("td0", {"gamma": 0.9})),
            "qmix_lambda": qmixer_case(QMixer((STATE,), 8, AGENTS, "cpu"), ["state"], False,
                                       ("tdlambda", {"gamma": 0.9, "lmbda": 0.8})),
            "vdn": qmixer_case(VDNMixer(AGENTS, "cpu"), [], True, ("td0", {"gamma": 0.9})),
            "mappo": mappo_case(obj.multiagent.MAPPOLoss, True, True),
            "mappo_norm": mappo_case(obj.multiagent.MAPPOLoss, True, False, value_norm=PopArtValueNorm(beta=0.9),
                                     clip_value=True),
            "ippo": mappo_case(obj.multiagent.IPPOLoss, False, True, agent_reward=True,
                               value_norm=RunningValueNorm())}}


def planner_cases():
    env = PendulumEnv()
    network = mlp(OBS, 1)
    critic = TensorDictModule(lambda th, speed: network(torch.stack([th.cos(), th.sin(), speed], -1)),
                              in_keys=["th", "thdot"], out_keys=["state_value"])
    advantage = vest.TDLambdaEstimator(gamma=0.9, lmbda=0.8, value_network=critic)
    options = {"planning_horizon": 5, "optim_steps": 3, "num_candidates": 8, "top_k": 4}
    planners = {"cem": CEMPlanner(env, **options), "mppi": MPPIPlanner(env, advantage, temperature=0.7, **options)}
    start = env.reset(env.gen_params(batch_size=[BATCH]))
    result = {"input": plain(start.select("th", "thdot")), "critic": plain(network.state_dict())}
    randn = torch.randn
    for name, planner in planners.items():
        noise = [randn(BATCH, 8, 5, 1) for _ in range(3)]
        queue = list(noise)
        torch.randn = lambda *shape, **kw: queue.pop(0)
        action = planner(start.clone())["action"]
        torch.randn = randn
        result[name] = {"noise": [plain(tensor) for tensor in noise], "action": plain(action)}
    return result


def module_grads(*modules):
    """Wagi i gradienty kilku modułów pod nazwami z numerem modułu na początku."""
    state = [network_state(module) for module in modules]
    return {part: {f"{index}.{key}": value for index, item in enumerate(state) for key, value in item[part].items()}
            for part in ("weights", "grads")}


def world_model():
    """Model Dreamer dla obrazów 64x64: koder, rollout RSSM, dekoder i nagroda."""
    size = {"state_dim": 3, "rnn_hidden_dim": 6, "hidden_dim": 6}
    encoder = ObsEncoder(channels=2, in_channels=1)
    prior = RSSMPrior(Unbounded(shape=(ACT,)), action_dim=ACT, **size)
    posterior = RSSMPosterior(obs_embed_dim=64, **size)
    decoder, reward = ObsDecoder(channels=1, latent_dim=9, out_channels=1), mlp(9, 1)
    rollout = RSSMRollout(
        TensorDictModule(prior, in_keys=["state", "belief", "action"], out_keys=[
            ("next", "prior_mean"), ("next", "prior_std"), "_", ("next", "belief")]),
        TensorDictModule(posterior, in_keys=[("next", "belief"), ("next", "encoded")], out_keys=[
            ("next", "posterior_mean"), ("next", "posterior_std"), ("next", "state")]))
    latent = [("next", "state"), ("next", "belief")]
    model = WorldModelWrapper(
        TensorDictSequential(TensorDictModule(encoder, in_keys=[("next", "pixels")], out_keys=[("next", "encoded")]),
                             rollout,
                             TensorDictModule(decoder, in_keys=latent, out_keys=[("next", "reco_pixels")])),
        TensorDictModule(reward, in_keys=latent, out_keys=[("next", "reward")]))
    return model, [encoder, prior, posterior, decoder, reward]


def dreamer_cases():
    model, parts = world_model()
    data = TensorDict({"state": torch.randn(BATCH, 3, 3), "belief": torch.randn(BATCH, 3, 6),
                       "action": torch.randn(BATCH, 3, ACT),
                       "next": {"pixels": torch.randint(0, 3, (BATCH, 3, 1, 64, 64)) / 2,
                                "reward": torch.randn(BATCH, 3, 1)}},
                      [BATCH, 3])
    result = {}
    for name, options in (("model", {"free_nats": 0.1, "lambda_kl": 0.5}),
                          ("model_average", {"global_average": True, "delayed_clamp": True, "free_nats": 0.01,
                                             "reward_loss": "l1"})):
        for part in parts:
            part.zero_grad()
        losses, latents = obj.DreamerModelLoss(model, **options)(data.clone())
        sum(value.sum() for value in losses.values()).backward()
        output = {key: value.squeeze(-1) for key, value in losses.items()}
        result[name] = {"output": plain(output), **module_grads(*parts)}
    result["model"]["input"] = plain(data)
    result["latents"] = plain(latents.select("state", "belief"))
    return {**result, **dreamer_behaviour(latents.select("state", "belief").reshape(-1), parts)}


def dreamer_behaviour(latents, parts):
    prior, reward = parts[1], parts[4]
    actor_net, value_net = DreamerActor(ACT, depth=2, num_cells=8), mlp(9, 1)
    actor_net(torch.zeros(1, 3), torch.zeros(1, 6))
    actor = ProbabilisticActor(TensorDictModule(actor_net, in_keys=["state", "belief"], out_keys=["loc", "scale"]),
                               in_keys=["loc", "scale"], distribution_class=TanhNormal)
    value = TensorDictModule(value_net, in_keys=["state", "belief"], out_keys=["state_value"])
    transition = TensorDictModule(prior, in_keys=["state", "belief", "action"],
                                  out_keys=["_", "_", "state", "belief"])
    env = DreamerEnv(WorldModelWrapper(transition, TensorDictModule(reward, in_keys=["state", "belief"],
                                                                    out_keys=["reward"])),
                     prior_shape=(3,), belief_shape=(6,))
    env.observation_spec = Composite(state=Unbounded(shape=(3,)), belief=Unbounded(shape=(6,)))
    env.action_spec, env.reward_spec = Bounded(-1, 1, shape=(ACT,)), Unbounded(shape=(1,))
    loss = obj.DreamerActorLoss(actor, value, env, imagination_horizon=4)
    loss.make_value_estimator(gamma=0.9, lmbda=0.8)
    # DreamerActorLoss podaje estymatorowi słownik bez wymiarów wsadu, więc TorchRL 0.15 liczy cel wzdłuż ostatniego
    # wymiaru zamiast czasu i lmbda nic nie zmienia. Jawny wymiar czasu to naprawia.
    loss.value_estimator.time_dim = -2
    out, fake = loss(latents.clone())
    out["loss_actor"].backward()
    result = {"actor": {"output": plain(out), "target": plain(fake["lambda_target"]), **module_grads(actor_net)},
              "behaviour_weights": plain({**{f"0.{k}": v for k, v in prior.state_dict().items()},
                                          **{f"1.{k}": v for k, v in reward.state_dict().items()},
                                          **{f"2.{k}": v for k, v in value_net.state_dict().items()}})}
    value_net.zero_grad()
    out, _ = obj.DreamerValueLoss(value, gamma=0.9)(fake)
    out["loss_value"].backward()
    result["value"] = {"output": plain(out), **module_grads(value_net)}
    return result


def amp_loss_class():
    spec = importlib.util.spec_from_file_location("amp", os.environ["TORCHRL_AMP"])
    module = importlib.util.module_from_spec(spec)
    sys.modules["amp"] = module
    spec.loader.exec_module(module)
    return module.AMPLoss


def imitation_cases():
    torch.distributions.Uniform.sample = lambda self, shape=(): torch.full(shape, 0.5)
    result = {}
    expert, policy = [{"observation": torch.randn(N, OBS), "action": torch.randn(N, ACT)} for _ in range(2)]
    data = TensorDict({**expert, "collector_observation": policy["observation"],
                       "collector_action": policy["action"], "expert": policy}, [N])
    for name, penalty in (("gail", False), ("gail_penalty", True)):
        net = nn.Sequential(*mlp(OBS + ACT, 1), nn.Sigmoid())
        module = TensorDictModule(lambda obs, act, net=net: net(torch.cat([obs, act], -1)),
                                  in_keys=["observation", "action"], out_keys=["d_logits"])
        module.net = net
        loss = obj.GAILLoss(module, use_grad_penalty=penalty, gp_lambda=2.0)
        # Moduł z funkcją nie ma parametrów w stracie, więc gradienty trafiają wprost do sieci.
        out = loss(data.clone())
        out["loss"].backward()
        result[name] = {"output": plain(out), **module_grads(net)}
    for variant in ("least_squares", "logistic"):
        net = mlp(OBS + ACT, 1)
        module = TensorDictModule(net, in_keys=["observation", "action"], out_keys=["discriminator_score"])
        loss = amp_loss_class()(module, variant=variant, gradient_penalty=3.0)
        out = loss(data.clone())
        sum(out.values()).backward()
        reward = loss.style_reward(data.clone())["style_reward"]
        result[f"amp_{variant}"] = {"output": plain(out), "style_reward": plain(reward), **module_grads(net)}
    return {"input": plain(data), **result}


def novelty_cases():
    data = TensorDict({"next": {"observation": torch.randn(N, OBS) * 3 + 1}}, [N])
    observation = data["next", "observation"]
    predictor, target, stats = mlp(OBS, 2), mlp(OBS, 2), RunningMeanStd((OBS,))
    for part in observation.split(2):
        stats.update(part)
    out = RNDLoss(predictor, target, obs_rms=stats, obs_clip=1.0, update_fraction=1.0)(data)
    out["loss_predictor"].backward()
    return {"input": plain(data), "output": plain(out), "normalized": plain(stats.normalize(observation)),
            **module_grads(predictor, target)}


def score_cases():
    data = TensorDict({"win_count": torch.tensor([3.0, 1.0, 0.5]), "visits": torch.tensor([5.0, 2.0, 1.0]),
                       "total_visits": torch.tensor(8.0), "prior_prob": torch.tensor([0.2, 0.5, 0.3]),
                       "sum_squared_rewards": torch.tensor([2.5, 1.0, 0.25])}, [])
    scores = {"puct": PUCTScore(c=1.5), "ucb": UCBScore(c=1.5), "ucb1_tuned": UCB1TunedScore()}
    return {"input": plain(data), **{name: plain(score(data.clone())["score"]) for name, score in scores.items()}}


V3 = {"state": 12, "belief": 8, "bins": 7}


def randomized(modules):
    """Losuje wagi, bo no_noise zeruje rozkład, z którego pochodzą początkowe wagi Dreamer V3."""
    for parameter in [item for module in modules for item in module.parameters()]:
        parameter.data = torch.randn(parameter.shape) * 0.5
    return modules


def centered(network):
    """Zmniejsza wagę skrajnych punktów ±4,85e8, przy których wynik zależy od błędów zaokrągleń."""
    bias = list(network.parameters())[-1]
    if len(bias) == V3["bins"]:
        bias.data = bias.data - 20 * torch.linspace(-1, 1, V3["bins"]).abs()


def v3_world_model(recurrent, reward_two_hot=True):
    """Model Dreamer V3 dla obserwacji wektorowych: koder, rollout, dekoder, nagroda i trwanie epizodu."""
    size = {"num_categoricals": 3, "num_classes": 4, "rnn_hidden_dim": V3["belief"], "hidden_dim": 6, "unimix": 0.01}
    block = {"recurrent_model": "block_gru", "num_blocks": 2, "num_layers": 2} if recurrent == "block_gru" else {}
    encoder = DreamerV3MLP(OBS, None, depth=1, num_cells=5)
    prior = RSSMPriorV3(action_dim=ACT, **size, **block)
    posterior = RSSMPosteriorV3(obs_embed_dim=5, use_rms_norm=bool(block), **size)
    features = V3["state"] + V3["belief"]
    decoder = DreamerV3MLP(features, OBS, depth=1, num_cells=6)
    reward = DreamerV3MLP(features, V3["bins"] if reward_two_hot else 1, depth=1, num_cells=6)
    ongoing = DreamerV3MLP(features, 1, depth=1, num_cells=6)
    latent = [("next", "state"), ("next", "belief")]
    rollout = RSSMRolloutV3(
        TensorDictModule(prior, in_keys=["state", "belief", "action"], out_keys=[
            ("next", "prior_logits"), ("next", "state"), ("next", "belief")]),
        TensorDictModule(posterior, in_keys=[("next", "belief"), ("next", "encoded_latents")], out_keys=[
            ("next", "posterior_logits"), ("next", "state")]))
    model = TensorDictSequential(
        TensorDictModule(encoder, in_keys=[("next", "observation")], out_keys=[("next", "encoded_latents")]), rollout,
        TensorDictModule(decoder, in_keys=latent, out_keys=[("next", "reco")]),
        TensorDictModule(reward, in_keys=latent, out_keys=[("next", "reward_logits" if reward_two_hot else "reward")]),
        TensorDictModule(ongoing, in_keys=latent, out_keys=[("next", "continue_pred")]))
    parts = randomized([encoder, prior, posterior, decoder, reward, ongoing])
    centered(reward)
    return model, parts


def v3_data():
    is_init = torch.zeros(BATCH, 4, 1, dtype=torch.bool)
    is_init[0, 0] = is_init[1, 2] = True
    done = is_init.roll(-1, 1)
    return TensorDict({"state": torch.randn(BATCH, 4, V3["state"]), "belief": torch.randn(BATCH, 4, V3["belief"]),
                       "action": torch.randn(BATCH, 4, ACT) * 2, "is_init": is_init,
                       "next": {"observation": torch.randn(BATCH, 4, OBS) * 3, "reward": torch.randn(BATCH, 4, 1) * 5,
                                "done": done, "terminated": done & (torch.arange(4) == 1).reshape(1, 4, 1)}},
                      [BATCH, 4])


def v3_heads(loc_scale=IndependentNormal):
    """Polityka i krytyk Dreamer V3 razem z ich sieciami."""
    features = V3["state"] + V3["belief"]
    actor_net = DreamerV3MLP(features, 2 * ACT, depth=1, num_cells=6)
    value_net = DreamerV3MLP(features, V3["bins"], depth=1, num_cells=6)
    randomized([actor_net, value_net])
    centered(value_net)
    parameters = TensorDictSequential(
        TensorDictModule(actor_net, in_keys=["state", "belief"], out_keys=["parameters"]),
        TensorDictModule(NormalParamExtractor(), in_keys=["parameters"], out_keys=["loc", "scale"]))
    actor = ProbabilisticActor(parameters, in_keys=["loc", "scale"], distribution_class=loc_scale)
    value = TensorDictSequential(
        TensorDictModule(value_net, in_keys=["state", "belief"], out_keys=["state_value_logits"]),
        TensorDictModule(SymExpTwoHot(V3["bins"]), in_keys=["state_value_logits"], out_keys=["state_value"]))
    return actor, value, actor_net, value_net


def v3_env(prior, reward):
    model = WorldModelWrapper(
        TensorDictModule(prior, in_keys=["state", "belief", "action"], out_keys=["_", "state", "belief"]),
        TensorDictSequential(TensorDictModule(reward, in_keys=["state", "belief"], out_keys=["reward_logits"]),
                             TensorDictModule(SymExpTwoHot(V3["bins"]), in_keys=["reward_logits"],
                                              out_keys=["reward"])))
    env = DreamerEnv(model, prior_shape=(V3["state"],), belief_shape=(V3["belief"],))
    env.observation_spec = Composite(state=Unbounded(shape=(V3["state"],)), belief=Unbounded(shape=(V3["belief"],)))
    env.action_spec, env.reward_spec = Unbounded(shape=(ACT,)), Unbounded(shape=(1,))
    return env


def v3_continuation(network):
    return TensorDictSequential(TensorDictModule(network, in_keys=["state", "belief"], out_keys=["logits"]),
                                TensorDictModule(nn.Sigmoid(), in_keys=["logits"], out_keys=["continuation"]))


def zero_grads(modules):
    for module in modules:
        module.zero_grad()


def total(losses):
    return sum(value.sum() for key, value in losses.items() if key.startswith("loss_"))


def copy_value_grads(loss, value_net):
    """Strata krytyka trzyma własne parametry, więc gradienty wracają do sieci w kolejności parametrów."""
    for target, source in zip(value_net.parameters(), loss.value_model_params.parameters()):
        target.grad = source.grad


def v3_model_cases(data):
    result = {}
    for name, recurrent, options in (
            ("model", "block_gru", {"kl_mode": "separate", "lambda_continue": 0.5, "continue_target_scale": 0.9,
                                    "unimix": 0.01, "free_bits": 0.01, "lambda_representation": 0.2}),
            ("model_gru", "gru", {"reward_two_hot": False, "global_average": True, "reco_loss": "l1",
                                  "reco_symlog": False, "free_bits": 0.001, "lambda_kl": 0.5})):
        model, parts = v3_world_model(recurrent, options.get("reward_two_hot", True))
        loss = obj.DreamerV3ModelLoss(model, num_reward_bins=V3["bins"], **options)
        loss.set_keys(pixels="observation", reco_pixels="reco")
        losses, latents = loss(data.clone())
        total(losses).backward()
        result[name] = {"output": plain({key: value.squeeze(-1) for key, value in losses.items()}),
                        "latents": plain(latents["next"].select("state", "belief")), **module_grads(*parts)}
    return result


def v3_behaviour_cases(data):
    model, parts = v3_world_model("block_gru")
    prior, reward, ongoing = parts[1], parts[4], parts[5]
    result = {"behaviour_weights": module_grads(prior, reward, ongoing)["weights"]}
    for name, dist, options in (("actor", TanhNormal, {"continuation_model": None}),
                                ("reinforce", IndependentNormal, {"use_reinforce": True, "entropy_bonus": 0.1,
                                                                  "continuation_model": v3_continuation(ongoing)})):
        actor, value, actor_net, value_net = v3_heads(dist)
        loss = obj.DreamerV3ActorLoss(actor, value, v3_env(prior, reward), imagination_horizon=3,
                                      return_normalization_rate=0.5, return_normalization_min_scale=0.1, **options)
        loss.make_value_estimator(gamma=0.9, lmbda=0.8)
        # Tak jak w DreamerActorLoss, estymator dostaje słownik bez wymiarów wsadu.
        loss.value_estimator.time_dim = -2
        out, fake = loss(data.clone())
        out["loss_actor"].backward()
        result[name] = {"output": plain(out), "target": plain(fake["lambda_target"]),
                        "discount": plain(fake["discount_weight"]), **module_grads(actor_net),
                        "critic": module_grads(value_net)["weights"]}
    zero_grads([value_net])
    for name, options in (("value", {}), ("value_two_hot", {"value_loss": "two_hot",
                                                            "slow_critic_regularization": 0.5})):
        loss = obj.DreamerV3ValueLoss(value, num_value_bins=V3["bins"], **options)
        if options:
            for key, weight in loss.target_value_model_params.data.items(True, True):
                weight.mul_(1.0 if "bins" in key else 0.5)
        out, _ = loss(fake)
        replay = data.select("state", "belief").set("bootstrap", torch.linspace(-3, 3, 8).reshape(BATCH, 4, 1))
        replay.set("next", data["next"].select("reward", "done", "terminated"))
        replay_loss = loss.replay_value_loss(replay, horizon=10, lmbda=0.7)["loss_replay_value"]
        (out["loss_value"] + replay_loss).backward()
        copy_value_grads(loss, value_net)
        result[name] = {"output": plain({**out, "loss_replay_value": replay_loss}), **module_grads(value_net)}
        zero_grads([value_net])
    return result


def v3_joint_case(data):
    """Wszystkie straty naraz, ze wspólnym modelem świata."""
    model, parts = v3_world_model("block_gru")
    actor, value, actor_net, value_net = v3_heads()
    model_loss = obj.DreamerV3ModelLoss(model, num_reward_bins=V3["bins"], kl_mode="separate", lambda_continue=1.0,
                                        detach_output=False, unimix=0.01, free_bits=0.01)
    model_loss.set_keys(pixels="observation", reco_pixels="reco")
    actor_loss = obj.DreamerV3ActorLoss(actor, value, v3_env(parts[1], parts[4]), imagination_horizon=3,
                                        use_reinforce=True, continuation_model=v3_continuation(parts[5]))
    actor_loss.make_value_estimator(gamma=1.0, lmbda=0.8)
    value_loss = obj.DreamerV3ValueLoss(value, value_loss="two_hot", num_value_bins=V3["bins"])
    loss = obj.DreamerV3Loss(model_loss, actor_loss, value_loss, continuation_horizon=10.0, lmbda=0.7)
    out = loss(data.clone())
    total(out).backward()
    copy_value_grads(value_loss, value_net)
    return {"output": plain(out.exclude("replay_context")), **module_grads(*parts, actor_net, value_net)}


def two_hot_cases():
    values = torch.tensor([[-1e4], [-3.0], [0.0], [0.4], [5.0], [1e12]])
    logits = torch.randn(6, 8)
    result = {"values": plain(values), "logits": plain(logits)}
    for bins in (7, 8):
        codec = SymExpTwoHot(bins)
        result[str(bins)] = {"bins": plain(codec.bins), "encoded": plain(codec.encode(values.squeeze(-1))),
                             "decoded": plain(codec(logits[:, :bins])),
                             "loss": plain(codec.loss(logits[:, :bins], values))}
    return result


def v3_estimator_case():
    size = {"num_categoricals": 3, "num_classes": 4, "rnn_hidden_dim": V3["belief"], "hidden_dim": 6}
    prior = RSSMPriorV3(action_dim=ACT, recurrent_model="block_gru", num_blocks=2, **size)
    posterior = RSSMPosteriorV3(obs_embed_dim=5, **size)
    randomized([prior, posterior])
    data = TensorDict({"state": torch.randn(BATCH, V3["state"]), "belief": torch.randn(BATCH, V3["belief"]),
                       "previous_action": torch.randn(BATCH, ACT), "encoded_latents": torch.randn(BATCH, 5),
                       "is_init": torch.tensor([[True], [False]])}, [BATCH])
    output = RSSMStateEstimatorV3(prior, posterior)(data.clone()).select("state", "belief")
    return {"input": plain(data), "output": plain(output), "weights": module_grads(prior, posterior)["weights"]}


def dreamer_v3_cases():
    data = v3_data()
    rand = torch.rand
    torch.rand = lambda *shape, **_: torch.full(shape[0] if isinstance(shape[0], (tuple, list)) else shape, 0.5)
    try:
        return {"input": plain(data), "two_hot": two_hot_cases(), "estimator": v3_estimator_case(),
                **v3_model_cases(data), **v3_behaviour_cases(data), "joint": v3_joint_case(data)}
    finally:
        torch.rand = rand


def td_mpc2_network(inputs, outputs, simnorm=False):
    """Sieć jak w konfiguracji tdmpc2 trenera TorchRL, ale z jedną warstwą ukrytą."""
    layers = [nn.Linear(inputs, 6), nn.LayerNorm(6), nn.Mish(), nn.Linear(6, outputs)]
    return nn.Sequential(*layers, *([nn.LayerNorm(outputs), SimplicialNormalization(4)] if simnorm else []))


def td_mpc2_cases():
    latent, bins = 8, 11
    encoder, dynamics = td_mpc2_network(OBS, latent, True), td_mpc2_network(latent + ACT, latent, True)
    reward, policy_net = td_mpc2_network(latent + ACT, bins), td_mpc2_network(latent, 2 * ACT)
    q_nets = [td_mpc2_network(latent + ACT, bins) for _ in range(3)]
    parts = [encoder, dynamics, reward, policy_net]
    # no_noise zeruje także początkowe wagi warstw liniowych.
    randomized([*parts, *q_nets])
    joined = lambda net: TensorDictModule(lambda state, action: net(torch.cat([state, action], -1)),
                                          in_keys=["latent", "action"], out_keys=["_"])
    head, transition = joined(reward), joined(dynamics)
    head.out_keys, transition.out_keys = [("next", "reward_logits")], [("next", "latent")]
    world_model = WorldModel(TensorDictModule(encoder, in_keys=["observation"], out_keys=["latent"]), transition, head)
    policy = TensorDictModule(_TdMpc2PolicyPrior(policy_net, log_std_min=-5.0, log_std_max=1.0), in_keys=["latent"],
                              out_keys=["action", "mean", "log_std", "entropy", "scaled_entropy"])
    ensemble = TdMpc2QEnsemble(q_nets, num_bins=bins, vmin=-5.0, vmax=5.0)
    ensemble.target_q_params.data.apply_(lambda weight: weight.mul_(0.5))
    data = TensorDict({"observation": torch.randn(N, 3, OBS), "action": torch.rand(N, 3, ACT) * 2 - 1,
                       "next": {"observation": torch.randn(N, 3, OBS), "reward": torch.randn(N, 3, 1) * 4,
                                "terminated": torch.zeros(N, 3, 1, dtype=torch.bool)}}, [N, 3])
    data["next", "terminated"][0, 2] = True
    randperm, torch.randperm = torch.randperm, lambda count, **_: torch.arange(count)
    loss = obj.TdMpc2Loss(world_model, policy, ensemble, horizon=3, discount=0.9, rho=0.7, entropy_coef=0.1,
                          scale_tau=0.5)
    losses = loss(data.clone())
    total(losses).backward()
    q_grads = [{key: weight.grad[index] for key, weight in ensemble.q_params.items(True, True)} for index in range(3)]
    model = module_grads(encoder, dynamics, reward)
    result = {"input": plain(data), "weights": module_grads(*parts, *q_nets)["weights"],
              "output": plain(losses), "grads": model["grads"], "q_grads": [
                  plain({".".join(key) if isinstance(key, tuple) else key: value for key, value in item.items()})
                  for item in q_grads]}
    policy_net.zero_grad()
    actor_loss, extra = loss.actor_loss_from_latents(loss.model_loss(data.clone())[1]["actor_latents"])
    actor_loss.backward()
    result["actor"] = {"output": plain({"loss_actor": actor_loss, "pi_entropy": extra["pi_entropy"].mean(),
                                        "pi_scale": extra["pi_scale"]}), "grads": module_grads(policy_net)["grads"]}
    result["planner"] = td_mpc2_plan(world_model, policy, ensemble, data[:1, 0].select("observation"))
    torch.randperm = randperm
    return result


def td_mpc2_plan(world_model, policy, ensemble, start):
    planner = TdMpc2Planner(world_model, policy, ensemble, action_dim=ACT, horizon=3, discount=0.9, num_samples=12,
                            num_elites=5, num_pi_trajs=4, iterations=3)
    start = start.set("is_init", torch.zeros(1, 1, dtype=torch.bool)).set("_tdmpc2_prev_mean",
                                                                          torch.randn(1, 3, ACT) / 2)
    noise = [torch.randn(3, 8, ACT) for _ in range(3)]
    queue = list(noise)
    randn, torch.randn = torch.randn, lambda *shape, **_: queue.pop(0)
    exponential, torch.Tensor.exponential_ = torch.Tensor.exponential_, lambda self: self.fill_(1.0)
    with set_exploration_type(ExplorationType.DETERMINISTIC):
        output = planner(start.clone())
    torch.randn, torch.Tensor.exponential_ = randn, exponential
    return {"input": {"observation": plain(start["observation"]), "planner_mean": plain(start["_tdmpc2_prev_mean"])},
            "noise": [plain(item) for item in noise], "action": plain(output["action"]),
            "mean": plain(output["next", "_tdmpc2_prev_mean"])}


def kl_adaptive_lr_case():
    from torchrl.objectives import KLAdaptiveLR
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    schedule = KLAdaptiveLR(optimizer, target_kl=0.01, factor=2.0, min_lr=1e-4, max_lr=5e-3)
    divergences = [0.05, 0.021, 0.01, 0.0, -0.1, 0.004, 0.001, 0.001, 0.001, 0.001] + [1.0] * 7
    rates = []
    for divergence in divergences:
        schedule.step(divergence)
        rates.append(schedule.get_last_lr()[0])
    return {"lr": 1e-3, "kl": divergences, "rates": rates}


def dreamer_v3_image_cases():
    from torchrl.modules import DreamerV3DiscreteActor, DreamerV3ImageDecoder, DreamerV3ImageEncoder
    from torchrl.trainers.algorithms.dreamer_v3 import DreamerV3Optimizer
    images = {"byte": (torch.arange(576) * 7 % 256).to(torch.uint8).reshape(2, 3, 1, 12, 8), "float": torch.rand(2, 1, 12, 8)}
    encoder = DreamerV3ImageEncoder(in_channels=1, depth=2, mults=(1, 2), kernel_size=3)
    decoders = [DreamerV3ImageDecoder(10, image_shape=(1, 12, 8), depth=2, mults=(1, 2), kernel_size=3,
                                      num_blocks=blocks) for blocks in (2, 1)]
    actor = DreamerV3DiscreteActor(10, 3, depth=1, num_cells=4, unimix=0.1)
    parts = randomized([encoder, *decoders, actor])
    state, belief = torch.randn(2, 3, 6), torch.randn(2, 3, 4)
    output = {"encoded": encoder(images["byte"]), "encoded_float": encoder(images["float"]),
              "decoded": decoders[0](state, belief), "decoded_dense": decoders[1](state, belief),
              "logits": actor[0](TensorDict({"state": state, "belief": belief}, [2, 3]))["logits"]}
    sum(value.square().sum() for value in output.values()).backward()
    result = {"input": plain({**images, "state": state, "belief": belief}), "features": encoder.output_features((1, 12, 8)),
              "output": plain(output), **module_grads(*parts)}
    parameters = [torch.nn.Parameter(torch.randn(3, 2)), torch.nn.Parameter(torch.zeros(4))]
    optimizer = DreamerV3Optimizer(parameters, lr=0.1, warmup_steps=2, eps=1e-8)
    steps = []
    start = [plain({"value": parameter})["value"] for parameter in parameters]
    for _ in range(4):
        gradients = [torch.randn_like(parameter) if index == 0 else torch.randn(4) * 0.01
                     for index, parameter in enumerate(parameters)]
        gradients[0] = torch.arange(6.0).reshape(3, 2) - len(steps)
        for parameter, gradient in zip(parameters, gradients):
            parameter.grad = gradient.clone()
        optimizer.step()
        steps.append({"gradients": [plain({"value": item})["value"] for item in gradients],
                      "parameters": [plain({"value": item})["value"] for item in parameters]})
    return {**result, "optimizer": {"start": start, "steps": steps}}


def main():
    torch.manual_seed(0)
    functional = functional_cases()
    distributions = distribution_cases()
    no_noise_after = data_cases()
    # Dane wejściowe są losowane przez torch.randn, którego no_noise nie zmienia.
    no_noise()
    result = {"versions": {"torch": torch.__version__, "torchrl": torchrl.__version__}, "functional": functional,
              "distributions": distributions, "data": no_noise_after, "losses": {**value_cases(), **policy_cases(),
                                                                                **ensemble_cases(), **discrete_cases()}}
    result["batch_renorm"] = batch_renorm_case()
    result["recurrent"] = recurrent_cases()
    result["images"], result["actions"], result["tic_tac_toe"] = image_cases(), action_cases(), tic_tac_toe_cases()
    result["offline"] = offline_cases()
    result["losses"].update(fql_cases())
    result["multi_agent"] = multi_agent_cases()
    result["world_models"] = {"planners": planner_cases(), "dreamer": dreamer_cases(), "novelty": novelty_cases(),
                              "imitation": imitation_cases(), "scores": score_cases()}
    result["dreamer_v3"], result["td_mpc2"] = dreamer_v3_cases(), td_mpc2_cases()
    result["kl_adaptive_lr"] = kl_adaptive_lr_case()
    result["dreamer_v3_images"] = dreamer_v3_image_cases()
    with open(sys.argv[1], "w", encoding="utf-8") as file:
        json.dump(result, file)


if __name__ == "__main__":
    main()
