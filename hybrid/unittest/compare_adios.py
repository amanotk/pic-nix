#!/usr/bin/env python
"""Compare the ADIOS2 output of a Hybrid run with the mpiio output of the same run.

Usage:

    compare_adios.py <adios_profile> <mpiio_profile> --steps 0 1 --prefixes field

Both outputs are read with ``picnix.hybrid.Run``; at every step, each array of each
prefix (for a particle prefix, the positions, velocities and IDs of every species) must
be bitwise identical.
Exit status: 0 if the outputs match, 1 if they differ, 2 on an error.
"""

import argparse
import sys

import numpy as np
import picnix.hybrid


def flatten(data, name=""):
    """the arrays of the nested dicts and lists returned by the reader, keyed by path"""
    if isinstance(data, dict):
        items = data.items()
    elif isinstance(data, list):
        items = enumerate(data)
    else:
        return {name: data}
    result = {}
    for key, value in items:
        result.update(flatten(value, f"{name}/{key}" if name else str(key)))
    return result


def read(run, prefix, step):
    return flatten(run.read_at(prefix, step))


def compare(adios, mpiio, prefix, step):
    a = read(adios, prefix, step)
    b = read(mpiio, prefix, step)
    status = True
    if set(a) != set(b):
        print(f"  FAIL  {prefix} step {step}: keys {sorted(a)} vs {sorted(b)}")
        return False
    if not a:
        print(f"  FAIL  {prefix} step {step}: no data")
        return False
    for key in sorted(a):
        x = np.asarray(a[key])
        y = np.asarray(b[key])
        if x.shape != y.shape:
            print(f"  FAIL  {prefix} step {step} {key}: shape {x.shape} vs {y.shape}")
            status = False
        elif x.tobytes() != y.tobytes():
            print(f"  FAIL  {prefix} step {step} {key}: values differ")
            status = False
        else:
            print(f"  ok    {prefix} step {step} {key}: {x.shape}")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("adios_profile")
    parser.add_argument("mpiio_profile")
    parser.add_argument("--steps", type=int, nargs="+", required=True)
    parser.add_argument("--prefixes", nargs="+", required=True)
    args = parser.parse_args()

    try:
        adios = picnix.hybrid.Run(args.adios_profile)
        mpiio = picnix.hybrid.Run(args.mpiio_profile)
        if adios.get_iomode() != "adios":
            print(f"error: {args.adios_profile} is not an ADIOS2 run")
            return 2
        status = True
        for prefix in args.prefixes:
            steps = adios.get_step(prefix).tolist()
            if steps != args.steps:
                print(f"  FAIL  {prefix}: steps {steps} vs {args.steps}")
                status = False
            for step in args.steps:
                status = compare(adios, mpiio, prefix, step) and status
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}")
        return 2
    return 0 if status else 1


if __name__ == "__main__":
    sys.exit(main())
