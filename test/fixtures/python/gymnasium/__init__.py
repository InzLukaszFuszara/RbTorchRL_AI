"""Atrapa pakietu gymnasium dla testów mostu: jedno środowisko o przewidywalnych odpowiedziach."""
import numpy


class Discrete:
    def __init__(self, n, start=0):
        self.n, self.start = n, start


class Box:
    def __init__(self, low, high, dtype=numpy.float32):
        self.low, self.high = numpy.asarray(low, dtype=dtype), numpy.asarray(high, dtype=dtype)
        self.dtype, self.shape = self.low.dtype, self.low.shape


class MultiDiscrete:
    def __init__(self, nvec):
        self.nvec, self.shape, self.dtype = numpy.asarray(nvec), (len(nvec),), numpy.int64


class MultiBinary:
    def __init__(self, n):
        self.shape, self.dtype = (n,), numpy.int8


class Dict:
    def __init__(self, spaces):
        self.spaces = spaces


class Echo:
    """Zwraca w obserwacji ziarno, numer kroku i otrzymaną akcję."""

    def __init__(self, action_space, limit=3, render_mode=None):
        self.action_space, self.limit, self.render_mode = action_space, limit, render_mode
        self.observation_space = Dict({
            "state": Dict({"position": Box([-numpy.inf, 0.0], [numpy.inf, 1.0]), "level": Discrete(5)}),
            "image": Box(numpy.zeros((2, 2, 3)), numpy.full((2, 2, 3), 255), numpy.uint8),
            "keys": MultiBinary(2)})

    def observe(self, first):
        return {"state": {"position": numpy.array([first, 0.5], dtype=numpy.float32), "level": numpy.int64(self.count)},
                "image": numpy.full((2, 2, 3), self.count, dtype=numpy.uint8), "keys": numpy.array([1, 0], numpy.int8)}

    def reset(self, seed=None):
        self.count = 0
        print("ten napis nie może trafić do odpowiedzi")
        return self.observe(-1 if seed is None else seed), {}

    def step(self, action):
        if self.count >= self.limit:
            raise RuntimeError("episode is over")
        self.count += 1
        total = float(numpy.sum(action))
        return self.observe(total), numpy.float64(total), self.count == self.limit, False, {}

    def render(self):
        return numpy.full((4, 6, 3), self.count, dtype=numpy.uint8)

    def close(self):
        pass


SPACES = {"Discrete": Discrete(3, start=10), "Box": Box([-1.0, -2.0], [1.0, 2.0]), "Multi": MultiDiscrete([2, 3])}


def make(name, **options):
    if name not in SPACES:
        raise ValueError(f"unknown environment {name}")
    return Echo(SPACES[name], **options)
