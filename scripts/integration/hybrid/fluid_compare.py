#!/usr/bin/env python3
"""Compare a Hybrid quasi-neutral two-fluid example with a legacy Hybrid3D `fluid/*` run.

The legacy run writes every output to one HDF5 file (e.g. `circular.h5` or `riemann1d.h5`)
with the datasets `eb[t, z, y, x, 6]` and `up[t, z, y, x, 10]`. The port's `field` and
`fluid` diagnostics are read with `picnix.hybrid.Run` from its basedir. Legacy output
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
import sys
from pathlib import Path

import h5py
import numpy as np

import picnix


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

    run = picnix.hybrid.Run(str(args.port / "profile.msgpack"))
    steps = set(run.get_step("field").tolist()) & set(run.get_step("fluid").tolist())
    status = True
    # legacy dataset and components, port diagnostic and key, and the factor from Gaussian to
    # the port's units
    field_scale = 1 / np.sqrt(4 * np.pi)
    groups = {
        "E": ("eb", slice(0, 3), "field", "E", field_scale),
        "B": ("eb", slice(3, 6), "field", "B", field_scale),
        "electron": ("up", slice(0, 5), "fluid", "ele", 1.0),
        "ion": ("up", slice(5, 10), "fluid", "ion", 1.0),
    }

    with h5py.File(args.legacy, "r") as legacy:
        num_output = legacy["time"].shape[0]
        print(
            f"{'index':>5} {'step':>5} {'time':>12} "
            + " ".join(f"{g:>10}" for g in groups)
        )
        for count, index in enumerate(range(0, num_output, args.legacy_stride)):
            step = count * args.stride
            if step not in steps:
                break
            port = {diag: run.read_at(diag, step) for diag in ("field", "fluid")}
            time = run.get_time_at("field", step)
            if not np.isclose(time, legacy["time"][index], rtol=1.0e-12, atol=0):
                print(
                    f"time differs at index {index}: {time} vs {legacy['time'][index]}"
                )
                return 2
            errors = []
            for legacy_name, components, diag, key, factor in groups.values():
                expected = legacy[legacy_name][index][..., components] * factor
                actual = port[diag][key]
                if isinstance(actual, dict):
                    # density, velocity and pressure of a fluid, in the legacy order
                    actual = np.concatenate(
                        [
                            actual["den"][..., None],
                            actual["vel"],
                            actual["pre"][..., None],
                        ],
                        axis=-1,
                    )
                if expected.shape != actual.shape:
                    print(f"shape differs: {actual.shape} vs {expected.shape}")
                    return 2
                scale = np.max(np.abs(expected))
                error = np.max(np.abs(actual - expected))
                errors.append(error / scale if scale > 0 else error)
            status = status and all(error <= args.rtol for error in errors)
            print(
                f"{index:5d} {step:5d} {time:12.6e} "
                + " ".join(f"{error:10.3e}" for error in errors)
            )

    print("PASS" if status else f"FAIL: relative difference above {args.rtol}")
    return 0 if status else 1


if __name__ == "__main__":
    sys.exit(main())
