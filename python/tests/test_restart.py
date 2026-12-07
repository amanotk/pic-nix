#!/usr/bin/env python
# -*- coding: utf-8 -*-

import msgpack
import numpy as np

from picnix import log_analyzer
from picnix.restart import read_history, resolve_restarts
from picnix.utils import find_record_from_msgpack


def marker(step):
    return {"rank": 0, "step": step, "restart": {"restart_step": step}}


def write_msgpack_stream(path, records):
    with path.open("wb") as fp:
        for record in records:
            msgpack.pack(record, fp, use_bin_type=True)


def steps(records):
    return [record.get("step") for record in records]


def test_resolve_restarts_drops_abandoned_records():
    # fresh run 0-5, restart from 3 (3-6), restart from 3 again (3-4)
    records = [{"step": step} for step in range(6)]
    records += [marker(3)] + [{"step": step} for step in range(3, 7)]
    records += [marker(3)] + [{"step": step, "last": True} for step in range(3, 5)]

    resolved = resolve_restarts(records)

    assert steps(resolved) == [0, 1, 2, 3, 4]
    assert [record.get("last", False) for record in resolved] == [
        False,
        False,
        False,
        True,
        True,
    ]


def test_resolve_restarts_keeps_records_without_step_and_repeated_steps():
    # the logger can write two records for one step within a run
    records = [{"step": 0, "a": 1}, {"step": 0, "b": 1}, {"other": 1}, {"step": 1}]
    records += [marker(1), {"step": 1, "c": 1}]

    assert resolve_restarts(records) == [
        {"step": 0, "a": 1},
        {"step": 0, "b": 1},
        {"other": 1},
        {"step": 1, "c": 1},
    ]


def test_resolve_restarts_without_markers_is_unchanged():
    records = [{"step": 2}, {"step": 1}, {"step": 1}]

    assert resolve_restarts(records) == records


def write_history(path, lines):
    header = "#     step          time        div(E)  Particle #00"
    path.write_text("\n".join([header, *lines]) + "\n")


def history_line(step, value):
    return f"  {step:08d}  {step * 0.1:13.6e}  nan  {value:13.6e}"


def test_read_history_applies_restart_markers(tmp_path):
    path = tmp_path / "history.txt"
    lines = [history_line(step, step) for step in range(6)]
    lines += ["# restart_step = 3"] + [history_line(step, 10 + step) for step in (3, 4)]
    write_history(path, lines)

    history = read_history(path)

    assert history.shape == (5, 4)
    assert history[:, 0].tolist() == [0, 1, 2, 3, 4]
    assert history[:, 3].tolist() == [0, 1, 2, 13, 14]
    assert np.isnan(history[:, 2]).all()


def test_read_history_of_fresh_run_matches_loadtxt(tmp_path):
    path = tmp_path / "history.txt"
    write_history(path, [history_line(step, step) for step in range(3)])

    np.testing.assert_array_equal(read_history(path), np.loadtxt(path))


def test_read_history_of_one_step_is_two_dimensional(tmp_path):
    path = tmp_path / "history.txt"
    write_history(path, [history_line(0, 1.0)])

    assert read_history(path).shape == (1, 4)


def test_read_history_of_empty_file(tmp_path):
    path = tmp_path / "history.txt"
    write_history(path, [])

    assert read_history(path).size == 0


def test_find_record_from_msgpack_applies_restart_markers(tmp_path):
    path = tmp_path / "log.msgpack"
    records = [{"rank": 0, "step": step, "timestamp": {}} for step in range(4)]
    records += [marker(2)] + [{"rank": 0, "step": 2, "timestamp": {"new": 1}}]
    write_msgpack_stream(path, records)

    found = find_record_from_msgpack(str(path), rank=0)

    assert steps(found) == [0, 1, 2]
    assert found[-1]["timestamp"] == {"new": 1}
    assert find_record_from_msgpack(str(path), step=2, name="timestamp") == [{"new": 1}]


def test_log_analyzer_rows_apply_restart_markers():
    timing = [{"step": step, "push": {"elapsed": 1.0}} for step in range(5)]
    timing += [marker(2), {"step": 2, "push": {"elapsed": 2.0}}]

    rows = log_analyzer.extract_timing_rows(iter(timing))

    assert [row["step"] for row in rows] == [0, 1, 2]
    assert rows[-1]["push_elapsed"] == 2.0

    stats = {"min": 1.0, "mean": 1.0, "max": 1.0}
    resource = [
        {"step": step, "time": step, "node": {"memory": {"stats": stats}}}
        for step in range(5)
    ]
    resource += [
        marker(3),
        {"step": 3, "time": 3.0, "node": {"memory": {"stats": stats}}},
    ]

    resource_rows = log_analyzer.extract_resource_rows(iter(resource))

    assert [row["step"] for row in resource_rows] == [0, 1, 2, 3]
    assert resource_rows[-1]["time"] == 3.0
