"""Atrapa pakietu h5py dla testów: plik .npz zamiast HDF5."""
import numpy


class File(dict):
    def __init__(self, path, _mode):
        super().__init__(numpy.load(path))

    def __enter__(self):
        return self

    def __exit__(self, *_error):
        return False
