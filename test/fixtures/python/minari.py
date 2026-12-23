"""Atrapa pakietu minari dla testów: dwa epizody o przewidywalnych wartościach."""
from types import SimpleNamespace

import numpy


def episode(first, steps, truncated):
    ends = numpy.arange(steps) == steps - 1
    state = numpy.arange(first, first + steps + 1, dtype=numpy.float64)
    return SimpleNamespace(
        observations={"position": numpy.stack([state, -state], -1), "level": numpy.arange(steps + 1)},
        actions=numpy.arange(steps), rewards=state[1:], terminations=ends & (not truncated), truncations=ends & truncated)


class Dataset:
    total_steps = 5

    def iterate_episodes(self):
        return iter([episode(0, 3, False), episode(10, 2, True)])


def load_dataset(name, download):
    if name != "test/dataset-v0" and not download:
        raise FileNotFoundError(f"dataset {name} is not available")
    return Dataset()
