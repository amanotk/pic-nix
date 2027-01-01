#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json

import h5py
import numpy as np
import pytest

from picnix import hdf5_converter
from picnix.diag_storage import JsonDiagStorage, create_diag_storage


def write_json(path, obj):
    with path.open("w") as fp:
        json.dump(obj, fp)


def write_step(path, prefix, stem, dataset_name, array, diagnostic=None):
    write_datasets(path, prefix, stem, {dataset_name: array}, diagnostic)


def write_datasets(path, prefix, stem, arrays, diagnostic=None):
    path.mkdir(parents=True, exist_ok=True)
    raw_path = path / f"{stem}.data"
    raw_path.write_bytes(b"".join(array.tobytes() for array in arrays.values()))
    meta = {
        "endian": 1,
        "rawfile": raw_path.name,
        "layout": 1,
        "time": 0.0,
        "step": int(stem),
    }
    if diagnostic is not None:
        meta["diagnostic"] = diagnostic
    dataset = {}
    offset = 0
    for name, array in arrays.items():
        dataset[name] = {
            "datatype": array.dtype.str[1:],
            "description": prefix,
            "offset": offset,
            "size": array.nbytes,
            "ndim": array.ndim,
            "shape": list(array.shape),
        }
        offset += array.nbytes
    write_json(path / f"{stem}.json", {"meta": meta, "dataset": dataset})


def make_posix_fixture(tmp_path):
    input_dir = tmp_path / "data"
    for node_index in range(2):
        node_dir = input_dir / f"node{node_index:06d}"

        field = (np.arange(4, dtype="<f8") + node_index * 10).reshape(2, 2)
        write_step(node_dir / "field", "field", "00000000", "uf", field)

        particle = np.array(
            [
                [1.0 + node_index, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0],
                [7.0 + node_index, 8.0, 9.0, 10.0, 11.0, 12.0, 0.0],
            ],
            dtype="<f8",
        )
        ids = np.array([100 + node_index * 10, 101 + node_index * 10], dtype="<u8")
        particle[:, -1] = ids.view("<f8")
        write_step(node_dir / "particle", "particle", "00000000", "up00", particle)
    (input_dir / "node000000" / "history.txt").write_text("history\n")
    return input_dir


def add_field_step(input_dir, stem):
    for node_index in range(2):
        node_dir = input_dir / f"node{node_index:06d}"
        field = (np.arange(4, dtype="<f8") + node_index * 10 + int(stem)).reshape(2, 2)
        write_step(node_dir / "field", "field", stem, "uf", field)


def run_converter(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["picnix-hdf5-convert", *map(str, args)])
    hdf5_converter.main()


def test_auto_prefix_conversion_writes_manifest_and_vds(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(monkeypatch, "--input-dir", input_dir, "--overwrite")

    output_dir = input_dir / "hdf5"
    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert [item["prefix"] for item in manifest["prefixes"]] == [
        "field",
        "particle",
    ]
    assert manifest["defaults"]["field_dtype"] == "float32"
    assert manifest["defaults"]["compression"] == "none"
    assert manifest["verification"]["status"] == "passed"
    assert manifest["verification"]["level"] == "fast"
    assert manifest["verification"]["raw_fingerprint"]["hdf5_files"] == 2
    assert "originals" not in manifest["verification"]["raw_fingerprint"]
    assert "raw_files" not in manifest["verification"]["raw_fingerprint"]

    with h5py.File(output_dir / "field.vds.h5", "r") as h5fp:
        field = h5fp["field/00000000/uf"][...]
    np.testing.assert_allclose(
        field,
        np.array([[0, 1], [2, 3], [10, 11], [12, 13]], dtype=np.float32),
    )
    assert field.dtype == np.dtype("float32")

    with h5py.File(output_dir / "particle.vds.h5", "r") as h5fp:
        values = h5fp["particle/00000000/up00"][...]
        ids = h5fp["particle/00000000/up00_id"][...]
    assert values.shape == (4, 6)
    assert values.dtype == np.dtype("float32")
    assert ids.dtype == np.dtype("uint64")
    assert ids.tolist() == [100, 101, 110, 111]


def test_particle_conversion_writes_bbox_index(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "particle",
        "--bbox-group-size",
        "2",
        "--overwrite",
    )

    with h5py.File(input_dir / "hdf5" / "particle.vds.h5", "r") as h5fp:
        bbox = h5fp["particle_bbox/00000000/up00"]
        assert bbox.attrs["schema_version"] == "particle-bbox-v1"
        assert bbox.attrs["group_size"] == 2
        assert bbox.attrs["position_columns"] == "x=0,y=1,z=2"
        assert bbox["start"][...].tolist() == [0, 2]
        assert bbox["stop"][...].tolist() == [2, 4]
        assert bbox["count"][...].tolist() == [2, 2]
        np.testing.assert_allclose(bbox["xmin"][...], [1.0, 2.0])
        np.testing.assert_allclose(bbox["xmax"][...], [7.0, 8.0])
        np.testing.assert_allclose(bbox["ymin"][...], [2.0, 2.0])
        np.testing.assert_allclose(bbox["ymax"][...], [8.0, 8.0])
        np.testing.assert_allclose(bbox["zmin"][...], [3.0, 3.0])
        np.testing.assert_allclose(bbox["zmax"][...], [9.0, 9.0])


def test_index_bbox_command_adds_missing_existing_hdf5_index(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "particle",
        "--bbox-group-size",
        "2",
        "--overwrite",
        "--no-verify",
    )
    vds_path = input_dir / "hdf5" / "particle.vds.h5"
    with h5py.File(vds_path, "r+") as h5fp:
        del h5fp["particle_bbox"]

    run_converter(
        monkeypatch,
        "index-bbox",
        "--hdf5-dir",
        input_dir / "hdf5",
        "--prefix",
        "particle",
        "--bbox-group-size",
        "2",
    )

    with h5py.File(vds_path, "r") as h5fp:
        bbox = h5fp["particle_bbox/00000000/up00"]
        assert bbox["start"][...].tolist() == [0, 2]
        assert bbox["stop"][...].tolist() == [2, 4]

    with pytest.raises(ValueError, match="incompatible particle bbox"):
        run_converter(
            monkeypatch,
            "index-bbox",
            "--hdf5-dir",
            input_dir / "hdf5",
            "--prefix",
            "particle",
            "--bbox-group-size",
            "3",
        )

    run_converter(
        monkeypatch,
        "index-bbox",
        "--hdf5-dir",
        input_dir / "hdf5",
        "--prefix",
        "particle",
        "--bbox-group-size",
        "3",
        "--overwrite",
    )
    with h5py.File(vds_path, "r") as h5fp:
        bbox = h5fp["particle_bbox/00000000/up00"]
        assert bbox.attrs["group_size"] == 3
        assert bbox["start"][...].tolist() == [0, 3]
        assert bbox["stop"][...].tolist() == [3, 4]


def test_index_bbox_discovers_up_particle_prefix_without_particle_name(
    tmp_path, monkeypatch
):
    input_dir = make_posix_fixture(tmp_path)
    for node_index in range(2):
        particle = np.array(
            [
                [1.0 + node_index, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0],
                [7.0 + node_index, 8.0, 9.0, 10.0, 11.0, 12.0, 0.0],
            ],
            dtype="<f8",
        )
        ids = np.array([300 + node_index * 10, 301 + node_index * 10], dtype="<u8")
        particle[:, -1] = ids.view("<f8")
        write_step(
            input_dir / f"node{node_index:06d}" / "electron",
            "electron",
            "00000000",
            "up00",
            particle,
        )

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "electron",
        "--bbox-group-size",
        "2",
        "--overwrite",
        "--no-verify",
    )
    vds_path = input_dir / "hdf5" / "electron.vds.h5"
    with h5py.File(vds_path, "r+") as h5fp:
        del h5fp["particle_bbox"]

    run_converter(
        monkeypatch,
        "index-bbox",
        "--hdf5-dir",
        input_dir / "hdf5",
        "--bbox-group-size",
        "2",
    )

    with h5py.File(vds_path, "r") as h5fp:
        assert h5fp["particle_bbox/00000000/up00/start"][...].tolist() == [0, 2]


def test_read_dataset_slab_preserves_singleton_rank1_shape(tmp_path):
    data_path = tmp_path / "singleton.data"
    data_path.write_bytes(np.array([42.0], dtype="<f8").tobytes())
    info = {"datatype": "f8", "shape": [1], "offset": 0}

    array = hdf5_converter.read_dataset_slab(data_path, info, "<", 1)

    assert array.shape == (1,)
    np.testing.assert_array_equal(array, np.array([42.0]))


def test_selected_prefix_and_resume(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    output_dir = tmp_path / "selected"

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--output-dir",
        output_dir,
        "--prefix",
        "field",
        "--overwrite",
    )
    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--output-dir",
        output_dir,
        "--prefix",
        "field",
        "--resume",
    )

    manifest = json.loads((output_dir / "manifest.json").read_text())
    assert [item["prefix"] for item in manifest["prefixes"]] == ["field"]
    assert (output_dir / "field" / "00000000.h5").exists()
    assert (output_dir / "field.vds.h5").exists()
    assert not (output_dir / "particle.vds.h5").exists()


def test_overwrite_no_vds_removes_stale_vds(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", "field")
    assert (input_dir / "hdf5" / "field.vds.h5").exists()

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--overwrite",
        "--no-vds",
        "--no-verify",
    )

    assert (input_dir / "hdf5" / "field" / "00000000.h5").exists()
    assert not (input_dir / "hdf5" / "field.vds.h5").exists()


def add_tracker_steps(input_dir, prefix, diagnostic=None, stem="00000000"):
    for node_index in range(2):
        tracker = np.array(
            [
                [1.0 + node_index, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0],
                [7.0 + node_index, 8.0, 9.0, 10.0, 11.0, 12.0, 0.0],
            ],
            dtype="<f8",
        )
        ids = np.array([200 + node_index * 10, 201 + node_index * 10], dtype="<u8")
        tracker[:, -1] = ids.view("<f8")
        write_step(
            input_dir / f"node{node_index:06d}" / prefix,
            prefix,
            stem,
            "up00",
            tracker,
            diagnostic=diagnostic,
        )


def assert_tracker_vds(input_dir, prefix):
    with h5py.File(input_dir / "hdf5" / f"{prefix}.vds.h5", "r") as h5fp:
        data = h5fp[f"{prefix}/00000000/up00"][...]
        assert "up00_id" not in h5fp[f"{prefix}/00000000"]
        assert h5fp[prefix].attrs["kind"] == "tracker"
    assert data.shape == (4, 7)
    assert data.dtype == np.dtype("float64")
    ids = np.frombuffer(data.tobytes(), dtype=np.uint64).reshape(data.shape)[:, -1]
    assert ids.tolist() == [200, 201, 210, 211]


@pytest.mark.parametrize("prefix", ["tracker", "tracer"])
def test_tracker_keeps_particle_id_column(tmp_path, monkeypatch, prefix):
    input_dir = make_posix_fixture(tmp_path)
    add_tracker_steps(input_dir, prefix)

    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", prefix)

    assert_tracker_vds(input_dir, prefix)


def test_custom_tracker_prefix_uses_diagnostic_metadata(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    add_tracker_steps(input_dir, "orbit", diagnostic="tracker")

    # convert every prefix, with full verification against the raw files
    run_converter(monkeypatch, "--input-dir", input_dir, "--verify-level", "full")

    assert_tracker_vds(input_dir, "orbit")
    assert hdf5_converter.discover_bbox_prefixes(input_dir / "hdf5") == ["particle"]


def test_restarted_run_converts_older_steps_by_newest_metadata(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    # step 0 from an older binary, step 2 from a restart with a newer one
    add_tracker_steps(input_dir, "orbit")
    add_tracker_steps(input_dir, "orbit", diagnostic="tracker", stem="00000002")

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "orbit",
        "--verify-level",
        "full",
    )

    with h5py.File(input_dir / "hdf5" / "orbit.vds.h5", "r") as h5fp:
        assert h5fp["orbit"].attrs["kind"] == "tracker"
        for stem in ("00000000", "00000002"):
            assert sorted(h5fp[f"orbit/{stem}"]) == ["up00"]
            assert h5fp[f"orbit/{stem}/up00"].shape == (4, 7)


def test_resume_rejects_steps_converted_as_another_kind(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    add_tracker_steps(input_dir, "orbit")
    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", "orbit")

    # a restart adds a step with metadata; step 0 was converted as particle data
    add_tracker_steps(input_dir, "orbit", diagnostic="tracker", stem="00000002")
    with pytest.raises(ValueError, match="converted as different kinds"):
        run_converter(
            monkeypatch, "--input-dir", input_dir, "--prefix", "orbit", "--resume"
        )

    run_converter(
        monkeypatch, "--input-dir", input_dir, "--prefix", "orbit", "--overwrite"
    )
    with h5py.File(input_dir / "hdf5" / "orbit.vds.h5", "r") as h5fp:
        assert h5fp["orbit"].attrs["kind"] == "tracker"
        assert "up00_id" not in h5fp["orbit/00000000"]


@pytest.mark.parametrize(
    ("prefix", "names", "meta", "expected"),
    [
        # the recorded diagnostic decides, whatever the prefix
        ("orbit", ["up00"], {"diagnostic": "tracker"}, "tracker"),
        ("tracker_sample", ["up00"], {"diagnostic": "particle"}, "particle"),
        ("tracker_load", ["load", "rank"], {"diagnostic": "load"}, "field"),
        ("emf", ["uf", "um"], {"diagnostic": "field"}, "field"),
        # files without it fall back to the prefix and dataset names
        ("orbit", ["up00"], {}, "particle"),
        ("tracer", ["up00"], None, "tracker"),
        ("emf", ["uf", "um"], {"step": 0}, "field"),
    ],
)
def test_detect_kind(prefix, names, meta, expected):
    assert hdf5_converter.detect_kind(prefix, names, meta) == expected


def test_index_bbox_discovers_particle_prefixes_in_older_vds(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    add_tracker_steps(input_dir, "orbit", diagnostic="tracker")
    run_converter(monkeypatch, "--input-dir", input_dir, "--no-verify")

    # VDS files written before the kind attribute existed
    for prefix in ("field", "particle", "orbit"):
        with h5py.File(input_dir / "hdf5" / f"{prefix}.vds.h5", "r+") as h5fp:
            del h5fp[prefix].attrs["kind"]

    assert hdf5_converter.discover_bbox_prefixes(input_dir / "hdf5") == ["particle"]


def test_standalone_verify_and_remove_original(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--overwrite",
        "--no-verify",
    )
    manifest_path = input_dir / "hdf5" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert "verification" not in manifest

    run_converter(monkeypatch, "verify", "--input-dir", input_dir, "--prefix", "field")
    manifest = json.loads(manifest_path.read_text())
    assert manifest["verification"]["status"] == "passed"

    with pytest.raises(ValueError, match="rerun verify --verify-level full"):
        run_converter(
            monkeypatch,
            "remove-original",
            "--input-dir",
            input_dir,
            "--prefix",
            "field",
            "--yes",
        )
    assert (input_dir / "node000000" / "field" / "00000000.json").exists()

    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--dry-run",
        "--trust-manifest",
    )
    assert (input_dir / "node000000" / "field" / "00000000.json").exists()

    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--yes",
        "--trust-manifest",
    )
    assert not (input_dir / "node000000" / "field").exists()
    assert not (input_dir / "node000001" / "field").exists()
    assert (input_dir / "history.txt").read_text() == "history\n"
    assert not (input_dir / "node000000" / "history.txt").exists()
    assert (input_dir / "node000000" / "particle").exists()
    assert (input_dir / "node000001" / "particle").exists()

    run_converter(
        monkeypatch, "verify", "--input-dir", input_dir, "--prefix", "particle"
    )
    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "particle",
        "--yes",
        "--trust-manifest",
    )
    assert not (input_dir / "node000000").exists()
    assert not (input_dir / "node000001").exists()


def test_remove_original_uses_verified_manifest_file_list(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--overwrite",
        "--no-verify",
    )
    run_converter(
        monkeypatch,
        "verify",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--verify-level",
        "full",
    )

    def fail_discovery(*args, **kwargs):
        raise AssertionError("remove-original should use the verified manifest")

    monkeypatch.setattr(hdf5_converter, "detect_iomode", fail_discovery)
    monkeypatch.setattr(hdf5_converter, "discover_nodes", fail_discovery)
    monkeypatch.setattr(hdf5_converter, "discover_steps", fail_discovery)
    monkeypatch.setattr(hdf5_converter, "load_json", fail_discovery)

    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--yes",
    )

    assert not (input_dir / "node000000" / "field").exists()
    assert not (input_dir / "node000001" / "field").exists()
    assert (input_dir / "node000000" / "particle").exists()


def test_remove_original_rejects_modified_raw_files_after_full_verify(
    tmp_path, monkeypatch
):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", "field")
    run_converter(
        monkeypatch,
        "verify",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--verify-level",
        "full",
    )
    raw_path = input_dir / "node000000" / "field" / "00000000.data"
    raw_path.write_bytes(raw_path.read_bytes() + b"stale")

    with pytest.raises(ValueError, match="current original files"):
        run_converter(
            monkeypatch,
            "remove-original",
            "--input-dir",
            input_dir,
            "--prefix",
            "field",
            "--yes",
        )

    assert raw_path.exists()


def test_remove_original_dry_run_skips_file_preflight(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)

    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", "field")
    run_converter(
        monkeypatch,
        "verify",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--verify-level",
        "full",
    )

    def fail_preflight(*args, **kwargs):
        raise AssertionError("dry-run should not stat-check original files")

    monkeypatch.setattr(hdf5_converter, "verify_removal_plan", fail_preflight)

    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--dry-run",
    )

    assert (input_dir / "node000000" / "field" / "00000000.json").exists()


def test_remove_original_respects_selected_steps(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    add_field_step(input_dir, "00000001")

    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", "field")
    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--steps",
        "0",
        "--yes",
        "--trust-manifest",
    )

    assert not (input_dir / "node000000" / "field" / "00000000.json").exists()
    assert not (input_dir / "node000000" / "field" / "00000000.data").exists()
    assert (input_dir / "node000000" / "field" / "00000001.json").exists()
    assert (input_dir / "node000000" / "field" / "00000001.data").exists()
    assert (input_dir / "node000001" / "field" / "00000001.json").exists()


def test_remove_original_respects_step_limit(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    add_field_step(input_dir, "00000001")

    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", "field")
    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--step-limit",
        "1",
        "--yes",
        "--trust-manifest",
    )

    assert not (input_dir / "node000000" / "field" / "00000000.json").exists()
    assert (input_dir / "node000000" / "field" / "00000001.json").exists()
    assert (input_dir / "node000001" / "field" / "00000001.json").exists()


def test_remove_original_preserves_unreferenced_data(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    stale_path = input_dir / "node000000" / "field" / "stale.data"
    stale_path.write_bytes(b"not referenced by json metadata")

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--overwrite",
    )
    run_converter(
        monkeypatch,
        "remove-original",
        "--input-dir",
        input_dir,
        "--prefix",
        "field",
        "--yes",
        "--trust-manifest",
    )

    assert not (input_dir / "node000000" / "field" / "00000000.json").exists()
    assert not (input_dir / "node000000" / "field" / "00000000.data").exists()
    assert stale_path.read_bytes() == b"not referenced by json metadata"


def make_interrupted_posix_step(tmp_path):
    # step 1 was interrupted after node 0 committed its JSON file but before node 1 did
    input_dir = make_posix_fixture(tmp_path)
    add_field_step(input_dir, "00000001")
    (input_dir / "node000001" / "field" / "00000001.json").unlink()
    return input_dir


def test_posix_conversion_skips_steps_missing_on_a_node(tmp_path, monkeypatch):
    input_dir = make_interrupted_posix_step(tmp_path)

    run_converter(monkeypatch, "--input-dir", input_dir, "--prefix", "field")

    with h5py.File(input_dir / "hdf5" / "field.vds.h5", "r") as h5fp:
        assert h5fp["field/step"][...].tolist() == [0]


def test_posix_json_storage_skips_steps_missing_on_a_node(tmp_path):
    input_dir = make_interrupted_posix_step(tmp_path)

    storage = JsonDiagStorage("field", "field", input_dir, "posix")
    storage.setup()

    assert storage.get_step().tolist() == [0]
    assert storage.file.shape == (2, 1)


def test_tracker_of_single_precision_with_fields(tmp_path, monkeypatch):
    input_dir = make_posix_fixture(tmp_path)
    values = np.arange(24, dtype="<f4").reshape((4, 6)) + 0.1
    ids = np.array([-(2**40) - 1, -3, -5, -7], dtype="<i8")
    arrays = {"up00": values, "up00_id": ids, "eb00": -values}
    for node in range(2):
        rows = slice(2 * node, 2 * node + 2)
        write_datasets(
            input_dir / f"node{node:06d}" / "tracker",
            "tracker",
            "00000000",
            {name: array[rows] for name, array in arrays.items()},
            diagnostic="tracker",
        )

    run_converter(
        monkeypatch,
        "--input-dir",
        input_dir,
        "--prefix",
        "tracker",
        "--verify-level",
        "full",
    )

    storage = create_diag_storage("tracker", "tracker", input_dir, "posix")
    assert storage.kind == "hdf5-vds"
    data = storage.read_at(0, ".*")
    assert set(data) == set(arrays)
    for name, array in arrays.items():
        assert data[name].dtype == array.dtype
        np.testing.assert_array_equal(data[name], array)


def test_adios_output_is_rejected_with_a_hint(tmp_path):
    (tmp_path / "field" / "0000.bp").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="ADIOS2 output is not converted"):
        hdf5_converter.discover_prefixes(tmp_path)


def test_default_dtype_keeps_integers():
    args = hdf5_converter.parse_args(["--input-dir", "data"])
    dtype = hdf5_converter.direct_dtype_for_kind
    assert dtype(args, "field", np.dtype("<f8")) == np.float32
    assert dtype(args, "field", np.dtype("<i4")) == np.int32
