#!/usr/bin/env python3
"""Compare a Hybrid quasi-neutral two-fluid example with a legacy Hybrid3D `fluid/*` run.

The legacy run writes every output to one HDF5 file (e.g. `circular.h5` or `riemann1d.h5`)
with the datasets `eb[t, z, y, x, 6]` and `up[t, z, y, x, 10]`. The port writes
`field/<step>.json` and its raw data file under its basedir. Legacy output
`k * legacy_stride` corresponds to step `k * stride` of the port.

Usage:

    python3 -I fluid_compare.py --legacy circular.h5 --port data [--stride 4]
        [--legacy-stride 1] [--rtol R]

The legacy code uses Gaussian units and the port rationalized Lorentz-Heaviside units, so
the legacy electric and magnetic fields are divided by sqrt(4 pi) before the comparison; the
fluid variables are the same in both. The difference of each array is reported relative to the
maximum absolute value of the legacy array, or as an absolute difference where the legacy array is zero (e.g. the initial
electric field). The script exits with status 1 if any difference exceeds `--rtol`.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import msgpack
import numpy as np


def load_chunkmap(basedir: Path) -> dict:
    with open(basedir / "profile.msgpack", "rb") as fp:
        content = fp.read()
    unpacker = msgpack.Unpacker(None, max_buffer_size=len(content))
    unpacker.feed(content)
    return next(iter(unpacker))["chunkmap"]


def assemble(array: np.ndarray, chunkmap: dict) -> np.ndarray:
    """Stitch chunked data `array[chunk, z, y, x, ...]` into a global array."""
    chunkid = np.array(chunkmap["chunkid"])
    coord = np.array(chunkmap["coord"])
    csh = array.shape[1:4]
    gsh = tuple(csh[i] * chunkid.shape[i] for i in range(3)) + array.shape[4:]
    result = np.zeros(gsh, array.dtype)
    for ii in range(array.shape[0]):
        cx, cy, cz = coord[ii]
        result[
            cz * csh[0] : (cz + 1) * csh[0],
            cy * csh[1] : (cy + 1) * csh[1],
            cx * csh[2] : (cx + 1) * csh[2],
            ...,
        ] = array[ii]
    return result


def load_port(basedir: Path, step: int, chunkmap: dict) -> dict:
    fn_json = basedir / "field" / f"{step:08d}.json"
    root = json.loads(fn_json.read_text())
    rawfile = fn_json.parent / root["meta"]["rawfile"]
    result = {"time": root["meta"]["time"]}
    with open(rawfile, "rb") as fp:
        for name in ("field_cell", "fluid"):
            entry = root["dataset"][name]
            fp.seek(entry["offset"])
            count = int(np.prod(entry["shape"]))
            array = np.fromfile(fp, "<f8", count).reshape(entry["shape"])
            result[name] = assemble(array, chunkmap)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--legacy", type=Path, required=True, help="legacy HDF5 output")
    parser.add_argument("--port", type=Path, required=True, help="port basedir")
    parser.add_argument(
        "--stride", type=int, default=4, help="port steps per legacy output"
    )
    parser.add_argument(
        "--legacy-stride", type=int, default=1, help="legacy outputs per comparison"
    )
    parser.add_argument("--rtol", type=float, default=1.0e-6, help="relative tolerance")
    args = parser.parse_args()

    chunkmap = load_chunkmap(args.port)
    status = True
    # legacy dataset, port dataset, components, and the factor from Gaussian to the port's units
    field_scale = 1 / np.sqrt(4 * np.pi)
    groups = {
        "E": ("eb", "field_cell", slice(0, 3), field_scale),
        "B": ("eb", "field_cell", slice(3, 6), field_scale),
        "electron": ("up", "fluid", slice(0, 5), 1.0),
        "ion": ("up", "fluid", slice(5, 10), 1.0),
    }

    with h5py.File(args.legacy, "r") as legacy:
        num_output = legacy["time"].shape[0]
        print(
            f"{'index':>5} {'step':>5} {'time':>12} "
            + " ".join(f"{g:>10}" for g in groups)
        )
        for count, index in enumerate(range(0, num_output, args.legacy_stride)):
            step = count * args.stride
            if not (args.port / "field" / f"{step:08d}.json").exists():
                break
            port = load_port(args.port, step, chunkmap)
            if not np.isclose(
                port["time"], legacy["time"][index], rtol=1.0e-12, atol=0
            ):
                print(
                    f"time differs at index {index}: {port['time']} vs {legacy['time'][index]}"
                )
                return 2
            errors = []
            for legacy_name, port_name, components, factor in groups.values():
                expected = legacy[legacy_name][index][..., components] * factor
                actual = port[port_name][..., components]
                if expected.shape != actual.shape:
                    print(f"shape differs: {actual.shape} vs {expected.shape}")
                    return 2
                scale = np.max(np.abs(expected))
                error = np.max(np.abs(actual - expected))
                errors.append(error / scale if scale > 0 else error)
            status = status and all(error <= args.rtol for error in errors)
            print(
                f"{index:5d} {step:5d} {port['time']:12.6e} "
                + " ".join(f"{error:10.3e}" for error in errors)
            )

    print("PASS" if status else f"FAIL: relative difference above {args.rtol}")
    return 0 if status else 1


if __name__ == "__main__":
    sys.exit(main())
