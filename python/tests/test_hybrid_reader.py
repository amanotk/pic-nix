#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json

import msgpack
import numpy as np
import pytest

import picnix
from picnix import hdf5_converter

NX, CX, NS = 4, 2, 2


def write_step(path, diagnostic, step, arrays, chunk_id_range=True):
    """write the datasets of one step of a diagnostic"""
    path.mkdir(parents=True, exist_ok=True)
    raw = path / f"{step:08d}.data"
    dataset = {}
    offset = 0
    with raw.open("wb") as fp:
        for name, array in arrays.items():
            data = np.ascontiguousarray(array)
            fp.write(data.tobytes())
            dataset[name] = {
                "datatype": data.dtype.str[1:],
                "description": name,
                "offset": offset,
                "size": data.nbytes,
                "ndim": data.ndim,
                "shape": list(data.shape),
            }
            offset += data.nbytes
    meta = {
        "diagnostic": diagnostic,
        "endian": 1,
        "rawfile": raw.name,
        "layout": 1,
        "time": 0.5 * step,
        "step": step,
    }
    if chunk_id_range:
        meta["chunk_id_range"] = [0, CX - 1]
    (path / f"{step:08d}.json").write_text(
        json.dumps({"meta": meta, "dataset": dataset})
    )


def chunked(global_array):
    """split a global (1, 1, NX, ...) array into CX chunks along x"""
    return np.stack(np.split(global_array, CX, axis=2))


def particles(species, num_particles):
    """particles of a species as written: position and velocity, then the int64 ID"""
    values = species * 1000.0 + np.arange(num_particles)[:, None] * 10.0 + np.arange(6)
    ids = (species * 100 + np.arange(num_particles)).astype("<i8").view("<f8")
    return np.column_stack([values, ids])


def make_run(tmp_path, num_species, particle=False):
    """Hybrid run with CX chunks along x; every value encodes its cell and component"""
    data_dir = tmp_path / "data"
    ix = np.arange(NX)[None, None, :]

    field = ix[..., None] * 100.0 + np.arange(6)
    fluid = ix[..., None] * 100.0 + np.arange(10)
    write_step(data_dir / "field", "field", 2, {"field_cell": chunked(field)})
    arrays = {"fluid": chunked(fluid)}
    if num_species > 0:
        moment = (
            ix[..., None, None] * 100.0
            + np.arange(num_species)[:, None] * 10.0
            + np.arange(10) * 0.1
        )
        arrays["moment"] = chunked(moment)
    write_step(data_dir / "fluid", "fluid", 2, arrays)
    diagnostic = [{"name": "history"}, {"name": "field"}, {"name": "fluid"}]
    if particle:
        species = {f"up{s:02d}": particles(s, 3 + s) for s in range(num_species)}
        write_step(data_dir / "particle", "particle", 2, species, chunk_id_range=False)
        diagnostic.append({"name": "particle"})

    config = {
        "application": {"basedir": "data"},
        "parameter": {
            "Ns": num_species,
            "Nx": NX,
            "Ny": 1,
            "Nz": 1,
            "Cx": CX,
            "Cy": 1,
            "Cz": 1,
            "delt": 0.5,
            "delh": 0.25,
        },
        "diagnostic": diagnostic,
    }
    profile = data_dir / "profile.msgpack"
    with profile.open("wb") as fp:
        msgpack.pack(
            {
                "timestamp": {},
                "nprocess": 1,
                "chunkmap": {
                    "chunkid": [[list(range(CX))]],
                    "coord": [[c, 0, 0] for c in range(CX)],
                },
                "configuration": config,
            },
            fp,
        )
    return profile


def test_field_is_split_into_e_and_b(tmp_path):
    run = picnix.hybrid.Run(str(make_run(tmp_path, 0)))
    data = run.read_at("field", 2)

    assert set(data) == {"E", "B", "xc", "yc", "zc"}
    assert data["E"].shape == (1, 1, NX, 3)
    assert data["B"].shape == (1, 1, NX, 3)
    ix = np.arange(NX)
    np.testing.assert_array_equal(data["E"][0, 0], ix[:, None] * 100.0 + [0, 1, 2])
    np.testing.assert_array_equal(data["B"][0, 0], ix[:, None] * 100.0 + [3, 4, 5])
    np.testing.assert_allclose(data["xc"], 0.25 * (ix + 0.5))


def test_decimated_field_has_block_coordinates(tmp_path):
    profile = make_run(tmp_path, 0)
    average = np.arange(CX * 6.0).reshape((CX, 1, 1, 1, 6))
    write_step(tmp_path / "data/average", "field", 2, {"field_cell": average})
    config = msgpack.unpackb(profile.read_bytes())
    config["configuration"]["diagnostic"].append(
        {"name": "field", "prefix": "average", "decimate": 2}
    )
    profile.write_bytes(msgpack.packb(config))

    data = picnix.hybrid.Run(str(profile)).read_at("average", 2)
    assert data["E"].shape == (1, 1, NX // 2, 3)
    np.testing.assert_array_equal(data["B"][0, 0], [[3, 4, 5], [9, 10, 11]])
    np.testing.assert_allclose(data["xc"], [0.25, 0.75])
    np.testing.assert_allclose(data["yc"], [0.125])


def test_fluid_without_kinetic_species(tmp_path):
    run = picnix.hybrid.Run(str(make_run(tmp_path, 0)))
    data = run.read_at("fluid", 2)

    assert set(data) == {"ele", "ion", "xc", "yc", "zc"}
    ix = np.arange(NX)
    for name, first in (("ele", 0), ("ion", 5)):
        fluid = data[name]
        assert set(fluid) == {"den", "vel", "pre"}
        assert fluid["den"].shape == (1, 1, NX)
        assert fluid["vel"].shape == (1, 1, NX, 3)
        assert fluid["pre"].shape == (1, 1, NX)
        np.testing.assert_array_equal(fluid["den"][0, 0], ix * 100.0 + first)
        np.testing.assert_array_equal(
            fluid["vel"][0, 0], ix[:, None] * 100.0 + first + np.arange(1, 4)
        )
        np.testing.assert_array_equal(fluid["pre"][0, 0], ix * 100.0 + first + 4)
    assert run.get_step("fluid").tolist() == [2]
    assert run.get_time("fluid").tolist() == [1.0]


def test_fluid_with_kinetic_species(tmp_path):
    run = picnix.hybrid.Run(str(make_run(tmp_path, NS)))
    data = run.read_at("fluid", 2)

    assert set(data) == {"ele", "ion", "massflux", "momflux", "xc", "yc", "zc"}
    assert data["massflux"].shape == (1, 1, NX, NS, 4)
    assert data["momflux"].shape == (1, 1, NX, NS, 6)
    expected = 300.0 + 10.0 + np.arange(10) * 0.1
    np.testing.assert_allclose(data["massflux"][0, 0, 3, 1], expected[0:4])
    np.testing.assert_allclose(data["momflux"][0, 0, 3, 1], expected[4:10])
    for array in (data["massflux"], data["momflux"], data["ele"]["vel"]):
        assert not array.flags.owndata


def test_particle_is_returned_per_species(tmp_path):
    run = picnix.hybrid.Run(str(make_run(tmp_path, NS, particle=True)))
    data = run.read_at("particle", 2)

    assert len(data) == NS
    for species, particle in enumerate(data):
        assert set(particle) == {"x", "u", "id"}
        expected = particles(species, 3 + species)
        np.testing.assert_array_equal(particle["x"], expected[:, 0:3])
        np.testing.assert_array_equal(particle["u"], expected[:, 3:6])
        assert particle["id"].dtype == np.uint64
        np.testing.assert_array_equal(
            particle["id"], species * 100 + np.arange(3 + species)
        )
        assert not particle["x"].flags.owndata
        assert not particle["u"].flags.owndata


def test_raw_particle_reader_is_unchanged(tmp_path):
    run = picnix.Run(str(make_run(tmp_path, NS, particle=True)))
    data = run.read_at("particle", 2)
    ids = run.read_particle_id_at("particle", 2)

    assert set(data) == {"up00", "up01"}
    for species in range(NS):
        name = f"up{species:02d}"
        expected = particles(species, 3 + species)
        np.testing.assert_array_equal(data[name], expected[:, 0:6])
        np.testing.assert_array_equal(ids[name], species * 100 + np.arange(3 + species))


def test_raw_reader_is_unchanged(tmp_path):
    run = picnix.Run(str(make_run(tmp_path, 0)))

    assert set(run.diag_handlers) == {"field", "fluid"}
    assert set(run.read_at("field", 2)) == {"field_cell", "xc", "yc", "zc"}


@pytest.mark.parametrize("prefix", ["field", "fluid"])
def test_unknown_step_raises(tmp_path, prefix):
    run = picnix.hybrid.Run(str(make_run(tmp_path, 0)))
    with pytest.raises(Exception):
        run.read_at(prefix, 99)


def test_tracker_ids_have_no_mark(tmp_path):
    profile = make_run(tmp_path, NS)
    rows = particles(1, 4)
    ids = np.array([-7, -3, -(2**40) - 1, -12])
    rows[:, 6] = ids.astype("<i8").view("<f8")
    write_step(
        tmp_path / "data" / "orbit", "tracker", 2, {"up01": rows}, chunk_id_range=False
    )
    config = msgpack.unpackb(profile.read_bytes())
    config["configuration"]["diagnostic"].append(
        {"name": "tracker", "prefix": "orbit", "species": 1}
    )
    profile.write_bytes(msgpack.packb(config))

    data = picnix.hybrid.Run(str(profile)).read_at("orbit", 2)
    assert len(data) == 1
    assert set(data[0]) == {"x", "u", "id"}
    np.testing.assert_array_equal(data[0]["x"], rows[:, 0:3])
    np.testing.assert_array_equal(data[0]["u"], rows[:, 3:6])
    assert data[0]["id"].dtype == np.uint64
    np.testing.assert_array_equal(data[0]["id"], -ids)

    # the raw reader keeps the mark
    raw = picnix.Run(str(profile)).read_at("orbit", 2)["up01"]
    np.testing.assert_array_equal(raw[:, 6].copy().view(np.int64), ids)


@pytest.mark.parametrize("precision", ["double", "single"])
def test_tracker_field(tmp_path, precision):
    profile = make_run(tmp_path, NS)
    rows = particles(0, 3)
    ids = np.array([-7, -3, -(2**40) - 1], dtype="<i8")
    field = 0.1 + np.arange(18.0).reshape((3, 6))
    if precision == "double":
        rows[:, 6] = ids.view("<f8")
        arrays = {"up00": rows, "eb00": field}
    else:
        rows = rows[:, 0:6].astype("<f4")
        field = field.astype("<f4")
        arrays = {"up00": rows, "up00_id": ids, "eb00": field}
    write_step(tmp_path / "data" / "tracker", "tracker", 2, arrays, False)
    config = msgpack.unpackb(profile.read_bytes())
    config["configuration"]["diagnostic"].append({"name": "tracker"})
    profile.write_bytes(msgpack.packb(config))

    (data,) = picnix.hybrid.Run(str(profile)).read_at("tracker", 2)
    assert set(data) == {"x", "u", "id", "E", "B"}
    np.testing.assert_array_equal(data["x"], rows[:, 0:3])
    np.testing.assert_array_equal(data["u"], rows[:, 3:6])
    np.testing.assert_array_equal(data["E"], field[:, 0:3])
    np.testing.assert_array_equal(data["B"], field[:, 3:6])
    assert data["x"].dtype == data["E"].dtype == field.dtype
    assert data["id"].dtype == np.uint64
    np.testing.assert_array_equal(data["id"], -ids)

    raw = picnix.Run(str(profile)).read_at("tracker", 2)
    assert set(raw) == set(arrays)


def assert_same(actual, expected):
    """compare nested dicts and lists of arrays, with the types of the arrays"""
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_same(a, b)
    else:
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("num_tracker", [0, 3])
def test_converted_output_is_the_same(tmp_path, monkeypatch, num_tracker):
    profile = make_run(tmp_path, NS, particle=True)
    data_dir = tmp_path / "data"
    rows = particles(1, num_tracker)
    rows[:, 6] = (-1 - np.arange(num_tracker)).astype("<i8").view("<f8")
    field = 0.1 + np.arange(6.0 * num_tracker).reshape((num_tracker, 6))
    write_step(data_dir / "tracker", "tracker", 2, {"up01": rows, "eb01": field}, False)
    load = {
        "load": np.arange(CX * 2.0).reshape((CX, 2)),
        "rank": np.array([2**24 + 1, 7], dtype="<i4"),
    }
    write_step(data_dir / "load", "load", 2, load, False)
    config = msgpack.unpackb(profile.read_bytes())
    config["configuration"]["diagnostic"] += [{"name": "tracker"}, {"name": "load"}]
    profile.write_bytes(msgpack.packb(config))

    def read_all():
        run = picnix.hybrid.Run(str(profile))
        names = ("field", "fluid", "particle", "tracker", "load")
        kinds = {run.get_diag_handler(name).storage.kind for name in names}
        return kinds, {name: run.read_at(name, 2) for name in names}

    kinds, expected = read_all()
    assert kinds == {"json"}

    monkeypatch.setattr(
        "sys.argv",
        ["picnix-hdf5-convert", "--input-dir", str(data_dir)]
        + ["--field-dtype", "source", "--particle-dtype", "source"],
    )
    hdf5_converter.main()

    kinds, actual = read_all()
    assert kinds == {"hdf5-vds"}
    assert_same(actual, expected)
