"""Udostępnia środowisko Gymnasium procesowi Ruby: polecenia i odpowiedzi to wiersze JSON.

Uruchamia go RbTorchRLAI::Envs::GymnasiumEnv. Tablice są zapisane jako base64 z typem i kształtem.
"""
import base64
import json
import os
import sys

# Biblioteki gier piszą na standardowe wyjście, więc odpowiedzi idą przez jego kopię.
REPLIES = os.fdopen(os.dup(1), "w", encoding="utf-8")
os.dup2(2, 1)

import gymnasium  # noqa: E402


def pack(value):
    if isinstance(value, dict):
        return {"dict": {str(key): pack(item) for key, item in value.items()}}
    if hasattr(value, "tobytes"):
        return {"array": base64.b64encode(value.tobytes()).decode(), "dtype": str(value.dtype),
                "shape": list(value.shape)}
    return {"value": value}


def describe(space):
    name = type(space).__name__
    if name == "Discrete":
        return {"type": name, "n": int(space.n), "start": int(space.start)}
    if name == "Box":
        return {"type": name, "low": pack(space.low), "high": pack(space.high)}
    if name == "MultiDiscrete":
        return {"type": name, "nvec": [int(n) for n in space.nvec]}
    if name == "MultiBinary":
        return {"type": name, "shape": list(space.shape)}
    if name == "Dict":
        return {"type": name, "spaces": {str(key): describe(item) for key, item in space.spaces.items()}}
    raise TypeError(f"Unsupported Gymnasium space: {space}")


def to_action(space, action):
    if type(space).__name__ == "Discrete":
        return int(action) + int(space.start)
    import numpy
    return numpy.asarray(action, dtype=space.dtype).reshape(space.shape)


def render_shape(env):
    """Kształt obrazu; pierwszy obraz istnieje dopiero po resecie."""
    if env.render_mode != "rgb_array":
        return None
    env.reset()
    return list(env.render().shape)


def handle(env, request):
    name = request["name"]
    if name == "spaces":
        return {"observation": describe(env.observation_space), "action": describe(env.action_space),
                "render_shape": render_shape(env)}
    if name == "render":
        return {"image": pack(env.render())}
    if name == "reset":
        observation, _ = env.reset(seed=request.get("seed"))
        return {"observation": pack(observation)}
    if name == "step":
        observation, reward, terminated, truncated, _ = env.step(to_action(env.action_space, request["action"]))
        return {"observation": pack(observation), "reward": float(reward), "terminated": bool(terminated),
                "truncated": bool(truncated)}
    raise ValueError(f"Unknown request: {name}")


def reply(message):
    REPLIES.write(json.dumps(message) + "\n")
    REPLIES.flush()


def main():
    env = None
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request["name"] == "make":
                for module in request["modules"]:
                    __import__(module)
                env = gymnasium.make(request["id"], **request["options"])
                reply({"ok": True})
            else:
                reply(handle(env, request))
        except Exception as error:  # Każdy błąd środowiska trafia do procesu Ruby.
            reply({"error": f"{type(error).__name__}: {error}"})
    if env is not None:
        env.close()


main()
