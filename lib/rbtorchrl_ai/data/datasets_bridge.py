"""Zapisuje zbiór danych offline w formacie LazyMemmapStorage. Uruchamia go RbTorchRLAI::Data::Datasets.

Użycie: datasets_bridge.py minari|d4rl ŹRÓDŁO KATALOG [download]
"""
import json
import os
import sys

import numpy

TYPES = ("float32", "int64", "int32", "uint8", "int8", "bool")


class Writer:
    """Pliki o znanej z góry liczbie wierszy, tworzone przy pierwszym zapisie i uzupełniane częściami."""

    def __init__(self, directory, rows):
        self.directory, self.rows, self.position, self.files, self.entries = directory, rows, 0, {}, []

    def write(self, columns):
        count = len(columns[("action",)])
        for key, values in columns.items():
            # Wagi sieci mają typ float32.
            values = values.astype(numpy.float32) if values.dtype == numpy.float64 else values
            if key not in self.files:
                self.create(key, values)
            self.files[key][self.position:self.position + count] = values
        self.position += count

    def create(self, key, values):
        if str(values.dtype) not in TYPES:
            raise TypeError(f"Unsupported type {values.dtype} of {key}")
        name = f"{len(self.entries)}.bin"
        shape = values.shape[1:]
        self.files[key] = numpy.memmap(os.path.join(self.directory, name), dtype=values.dtype, mode="w+",
                                       shape=(self.rows, *shape))
        self.entries.append({"key": list(key), "dtype": str(values.dtype), "shape": list(shape), "file": name})

    def close(self):
        if self.position != self.rows:
            raise ValueError(f"Expected {self.rows} rows, got {self.position}")
        for file in self.files.values():
            file.flush()
        numpy.array([self.rows], dtype=numpy.int64).tofile(os.path.join(self.directory, "size.bin"))
        with open(os.path.join(self.directory, "meta.json"), "w", encoding="utf-8") as file:
            json.dump({"max_size": self.rows, "batch_size": [], "entries": self.entries}, file)


def leaves(value, prefix):
    """Słowniki i krotki obserwacji lub akcji jako pary: klucz, tablica."""
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (tuple, list)):
        items = enumerate(value)
    else:
        yield prefix, numpy.asarray(value)
        return
    for key, item in items:
        yield from leaves(item, (*prefix, str(key)))


def transitions(observation, following, action, reward, terminated, truncated, episode):
    done = numpy.logical_or(terminated, truncated)
    columns = {**dict(observation), **dict(action), ("episode",): episode}
    columns.update({("next", *key): value for key, value in following})
    columns[("next", "reward")] = numpy.asarray(reward, dtype=numpy.float32).reshape(-1, 1)
    for name, value in (("done", done), ("terminated", terminated), ("truncated", truncated)):
        columns[("next", name)] = numpy.asarray(value, dtype=bool).reshape(-1, 1)
        columns[(name,)] = numpy.zeros((len(done), 1), dtype=bool)
    return columns


def minari(source, directory, download):
    import minari as library

    dataset = library.load_dataset(source, download=download)
    writer = Writer(directory, int(dataset.total_steps))
    for number, episode in enumerate(dataset.iterate_episodes()):
        observation = list(leaves(episode.observations, ("observation",)))
        writer.write(transitions(
            [(key, value[:-1]) for key, value in observation], [(key, value[1:]) for key, value in observation],
            leaves(episode.actions, ("action",)), episode.rewards, episode.terminations, episode.truncations,
            numpy.full(len(episode.rewards), number, dtype=numpy.int64)))
    writer.close()


def d4rl(source, directory, _download):
    import h5py

    with h5py.File(source, "r") as file:
        observation, action, reward = file["observations"], file["actions"][()], file["rewards"][()].reshape(-1)
        terminated = file["terminals"][()].reshape(-1).astype(bool)
        truncated = (file["timeouts"][()].reshape(-1).astype(bool) if "timeouts" in file
                     else numpy.zeros_like(terminated))
        observation = observation[()]
        episode = numpy.concatenate([[0], numpy.cumsum(terminated | truncated)[:-1]]).astype(numpy.int64)
        if "next_observations" in file:
            following, keep = file["next_observations"][()], numpy.ones(len(reward), dtype=bool)
        else:
            # Plik nie zawiera stanu po uciętym epizodzie, więc takie przejście jest pomijane, a poprzednie kończy epizod.
            following = numpy.concatenate([observation[1:], observation[-1:]])
            following[terminated] = observation[terminated]
            keep = terminated | ~truncated
            keep[-1] = terminated[-1]
            truncated = numpy.concatenate([~keep[1:], [False]]) & ~terminated
    columns = transitions([(("observation",), observation)], [(("observation",), following)], [(("action",), action)],
                          reward, terminated, truncated, episode)
    writer = Writer(directory, int(keep.sum()))
    writer.write({key: value[keep] for key, value in columns.items()})
    writer.close()


def main():
    kind, source, directory, *options = sys.argv[1:]
    {"minari": minari, "d4rl": d4rl}[kind](source, directory, "download" in options)


main()
