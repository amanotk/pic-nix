#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Restart handling for PIC-NIX append-only output streams.

``history.txt``, ``resource.msgpack``, and ``log.msgpack`` are appended to by
every run in the same output directory. A run restarted from the checkpoint at
step ``R`` first writes one restart marker and then its own records starting at
step ``R``. Records written earlier with a step at or after ``R`` belong to the
abandoned run and are dropped. Markers are:

- msgpack streams: a record ``{"step": R, "restart": {"restart_step": R, ...}}``;
- ``history.txt``: a comment line ``# restart_step = R``.
"""

import re

import numpy as np

RESTART_KEY = "restart"
HISTORY_RESTART_PATTERN = re.compile(r"#\s*restart_step\s*=\s*(-?\d+)")


def get_restart_step(record):
    """Return the restart step of a restart marker record, or ``None``."""
    if not isinstance(record, dict):
        return None
    restart = record.get(RESTART_KEY)
    if not isinstance(restart, dict) or restart.get("restart_step") is None:
        return None
    return int(restart["restart_step"])


def drop_restarted_records(records, restart_step, step_key="step"):
    """Keep records that precede ``restart_step`` or carry no step."""
    return [
        record
        for record in records
        if record.get(step_key) is None or record[step_key] < restart_step
    ]


def resolve_restarts(records, step_key="step"):
    """Apply restart markers to records read in file order.

    Each marker drops every earlier record whose step is at or after its
    restart step. Markers are removed from the result.
    """
    resolved = []
    for record in records:
        restart_step = get_restart_step(record)
        if restart_step is not None:
            resolved = drop_restarted_records(resolved, restart_step, step_key)
            continue
        if record is not None:
            resolved.append(record)
    return resolved


def read_history(filename):
    """Read ``history.txt`` with restart markers applied.

    Returns a two-dimensional array with one row per output step and the
    columns of the file: step, time, div(E), div(B), E^2/2, B^2/2, and the
    kinetic energy of each species.
    """
    rows = []
    with open(filename, "r") as fp:
        for line in fp:
            text = line.strip()
            if not text:
                continue
            if text.startswith("#"):
                match = HISTORY_RESTART_PATTERN.fullmatch(text)
                if match:
                    restart_step = int(match.group(1))
                    rows = [row for row in rows if row[0] < restart_step]
                continue
            rows.append([float(value) for value in text.split()])

    if not rows:
        return np.empty((0, 0), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)
