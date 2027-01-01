#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Helpers shared by the readers with named arrays (``picnix.pic`` and
``picnix.hybrid``)."""

import re

import numpy as np

from .diag_storage import JsonDiagStorage, reinterpret_particle_id
from .run import Run

_SPECIES_PATTERN = re.compile(r"up(\d+)$")


def coordinates(data):
    """the cell-center coordinates ``xc``, ``yc`` and ``zc`` of ``data``"""
    return {key: data[key] for key in ("xc", "yc", "zc") if key in data}


def _species_items(data):
    items = []
    for name, value in data.items():
        match = _SPECIES_PATTERN.match(name)
        if match is not None:
            items.append((int(match.group(1)), name, value))
    return sorted(items)


def particles(run, prefix, step):
    """the particles of the diagnostic ``prefix`` at ``step``, one dict per species

    Each dict holds the position ``x`` and the velocity ``u``, both of shape
    ``(Np, 3)`` and views of the data read, and the particle IDs ``id`` of shape
    ``(Np,)`` (``uint64``). The list is ordered by species index.
    """
    handler = run.get_diag_handler(prefix)
    storage = getattr(handler, "storage", None)
    if isinstance(storage, JsonDiagStorage):
        # the rows hold the IDs in their last column: read the files once
        raw = storage.read_raw_at(step, ".*")
        return [
            {
                "x": rows[:, 0:3],
                "u": rows[:, 3:6],
                "id": reinterpret_particle_id(rows[:, -1]),
            }
            for _, _, rows in _species_items(raw)
        ]
    data = run.read_particle_at(prefix, step)
    ids = run.read_particle_id_at(prefix, step)
    return [
        {"x": rows[:, 0:3], "u": rows[:, 3:6], "id": ids[name]}
        for _, name, rows in _species_items(data)
    ]


def read_particles(run, prefix, step, data):
    """reader of the ``particle`` diagnostic for ``NamedRun._readers``"""
    return particles(run, prefix, step)


def _tracker_id(data, name):
    """IDs of the tracker particles of the dataset ``name`` without their mark"""
    rows = data[name]
    # single precision: the IDs have their own dataset
    stored = data[f"{name}_id"] if f"{name}_id" in data else rows[:, -1]
    return np.abs(reinterpret_particle_id(stored).view(np.int64)).view(np.uint64)


def tracker(run, prefix, step, data):
    """converter of the ``tracker`` diagnostic for ``NamedRun._converters``

    The same list as ``particles()``, with one dict for the species of the diagnostic.
    The stored IDs are negative, which marks the tracker particles; ``id`` holds the
    IDs without the sign, as they were before the particles were marked. With
    ``field = true`` the dict also holds the fields ``E`` and ``B`` at the particles.
    """
    result = []
    for species, name, rows in _species_items(data):
        item = {"x": rows[:, 0:3], "u": rows[:, 3:6], "id": _tracker_id(data, name)}
        field = data.get(f"eb{species:02d}")
        if field is not None:
            item.update({"E": field[:, 0:3], "B": field[:, 3:6]})
        result.append(item)
    return result


class NamedRun(Run):
    """Run whose ``read_at`` returns named arrays

    ``_converters`` maps a diagnostic name to a function ``(run, prefix, step, data)``
    that turns the data read by ``picnix.Run`` into named arrays; ``_readers`` maps a
    diagnostic name to a function with the same arguments (``data`` is ``None``) that
    reads the data itself. Any other diagnostic is returned as stored.
    """

    _converters = {}
    _readers = {}

    def read_at(self, prefix, step):
        """read the data of the diagnostic ``prefix`` at ``step``"""
        name = self.get_diag_handler(prefix).get_name()
        reader = self._readers.get(name)
        if reader is not None:
            return reader(self, prefix, step, None)
        data = super().read_at(prefix, step)
        converter = self._converters.get(name)
        return data if converter is None else converter(self, prefix, step, data)
