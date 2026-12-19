#!/usr/bin/env python
# -*- coding: utf-8 -*-

import msgpack
import numpy as np

import picnix

from .test_hybrid_reader import CX, NS, NX, chunked, particles, write_step


def make_run(tmp_path):
    """PIC run with CX chunks along x; every value encodes its cell and component"""
    data_dir = tmp_path / "data"
    ix = np.arange(NX)[None, None, :]

    uf = ix[..., None] * 100.0 + np.arange(6)
    um = ix[..., None, None] * 100.0 + np.arange(NS)[:, None] * 20.0 + np.arange(14)
    write_step(data_dir / "field", "field", 2, {"uf": chunked(uf), "um": chunked(um)})
    species = {f"up{s:02d}": particles(s, 3 + s) for s in range(NS)}
    write_step(data_dir / "particle", "particle", 2, species, chunk_id_range=False)

    config = {
        "application": {"basedir": "data"},
        "parameter": {
            "Ns": NS,
            "Nx": NX,
            "Ny": 1,
            "Nz": 1,
            "Cx": CX,
            "Cy": 1,
            "Cz": 1,
            "delt": 0.5,
            "delh": 0.25,
        },
        "diagnostic": [{"name": "field"}, {"name": "particle"}],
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


def test_field_is_split_into_named_arrays(tmp_path):
    run = picnix.pic.Run(str(make_run(tmp_path)))
    data = run.read_at("field", 2)

    assert set(data) == {"E", "B", "massflux", "emtensor", "xc", "yc", "zc"}
    assert data["E"].shape == (1, 1, NX, 3)
    assert data["B"].shape == (1, 1, NX, 3)
    assert data["massflux"].shape == (1, 1, NX, NS, 4)
    assert data["emtensor"].shape == (1, 1, NX, NS, 10)
    ix = np.arange(NX)
    np.testing.assert_array_equal(data["E"][0, 0], ix[:, None] * 100.0 + [0, 1, 2])
    np.testing.assert_array_equal(data["B"][0, 0], ix[:, None] * 100.0 + [3, 4, 5])
    expected = 300.0 + 20.0 + np.arange(14)
    np.testing.assert_array_equal(data["massflux"][0, 0, 3, 1], expected[0:4])
    np.testing.assert_array_equal(data["emtensor"][0, 0, 3, 1], expected[4:14])
    np.testing.assert_allclose(data["xc"], 0.25 * (ix + 0.5))
    for name in ("E", "B", "massflux", "emtensor"):
        assert not data[name].flags.owndata


def test_particle_is_returned_per_species(tmp_path):
    run = picnix.pic.Run(str(make_run(tmp_path)))
    data = run.read_at("particle", 2)

    assert len(data) == NS
    for species, particle in enumerate(data):
        expected = particles(species, 3 + species)
        np.testing.assert_array_equal(particle["x"], expected[:, 0:3])
        np.testing.assert_array_equal(particle["u"], expected[:, 3:6])
        np.testing.assert_array_equal(
            particle["id"], species * 100 + np.arange(3 + species)
        )


def test_raw_reader_is_unchanged(tmp_path):
    run = picnix.Run(str(make_run(tmp_path)))

    assert set(run.read_at("field", 2)) == {"uf", "um", "xc", "yc", "zc"}
    assert set(run.read_at("particle", 2)) == {"up00", "up01"}
