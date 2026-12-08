#!/usr/bin/env python3
"""Compare the growth of the ion cyclotron instability in a Hybrid anisotropy run with legacy.

The particles of the two codes come from different random sequences, so the comparison is
statistical: for both runs, the script sums the power of the transverse magnetic field
By + i Bz over the wavenumbers kmin <= |kx| <= kmax (averaged over y and z), prints it over
time, and fits its growth rate between tmin and tmax. The legacy run writes `eb[t, z, y, x, 6]`
to one HDF5 file (`field.h5`); the port writes `field/<step>.json` under its basedir. The legacy
magnetic field (Gaussian units) is divided by sqrt(4 pi) to match the port's rationalized
Lorentz-Heaviside units.

Usage:

    python3 -I anisotropy_compare.py --legacy field.h5 --port data
        [--kmin 0.4] [--kmax 1.0] [--tmin 4] [--tmax 12] [--delh 0.5]
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fluid_compare import assemble, load_chunkmap  # noqa: E402


def band_power(b: np.ndarray, delh: float, kmin: float, kmax: float) -> float:
    """Power of the transverse field b[z, y, x, 3] in kmin <= |kx| <= kmax."""
    nx = b.shape[2]
    k = np.abs(2 * np.pi * np.fft.fftfreq(nx, delh))
    spectrum = np.fft.fft(b[..., 1] + 1j * b[..., 2], axis=2) / nx
    mask = (k >= kmin) & (k <= kmax)
    return float(np.mean(np.sum(np.abs(spectrum[..., mask]) ** 2, axis=-1)))


def port_series(basedir: Path, args) -> tuple:
    chunkmap = load_chunkmap(basedir)
    time, power = [], []
    for fn_json in sorted((basedir / "field").glob("*.json")):
        root = json.loads(fn_json.read_text())
        entry = root["dataset"]["field_cell"]
        with open(fn_json.parent / root["meta"]["rawfile"], "rb") as fp:
            fp.seek(entry["offset"])
            count = int(np.prod(entry["shape"]))
            array = np.fromfile(fp, "<f8", count).reshape(entry["shape"])
        field = assemble(array, chunkmap)
        time.append(root["meta"]["time"])
        power.append(band_power(field[..., 3:6], args.delh, args.kmin, args.kmax))
    return np.array(time), np.array(power)


def legacy_series(filename: Path, args) -> tuple:
    with h5py.File(filename, "r") as legacy:
        time = legacy["time"][:]
        power = [
            band_power(
                legacy["eb"][i][..., 3:6] / np.sqrt(4 * np.pi),
                args.delh,
                args.kmin,
                args.kmax,
            )
            for i in range(time.shape[0])
        ]
    return time, np.array(power)


def growth_rate(time: np.ndarray, power: np.ndarray, tmin: float, tmax: float) -> float:
    mask = (time >= tmin) & (time <= tmax)
    return 0.5 * np.polyfit(time[mask], np.log(power[mask]), 1)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--legacy", type=Path, required=True, help="legacy field.h5")
    parser.add_argument("--port", type=Path, required=True, help="port basedir")
    parser.add_argument("--kmin", type=float, default=0.4, help="lower wavenumber")
    parser.add_argument("--kmax", type=float, default=1.0, help="upper wavenumber")
    parser.add_argument("--tmin", type=float, default=4.0, help="start of the fit")
    parser.add_argument("--tmax", type=float, default=12.0, help="end of the fit")
    parser.add_argument("--delh", type=float, default=0.5, help="grid spacing")
    args = parser.parse_args()

    port_time, port_power = port_series(args.port, args)
    legacy_time, legacy_power = legacy_series(args.legacy, args)

    print(f"{'time':>8} {'port':>12} {'legacy':>12}")
    for t, p in zip(port_time, port_power):
        index = np.argmin(np.abs(legacy_time - t))
        if np.isclose(legacy_time[index], t, rtol=0, atol=1.0e-6):
            print(f"{t:8.3f} {p:12.4e} {legacy_power[index]:12.4e}")

    port_rate = growth_rate(port_time, port_power, args.tmin, args.tmax)
    legacy_rate = growth_rate(legacy_time, legacy_power, args.tmin, args.tmax)
    print(
        f"growth rate for t in [{args.tmin}, {args.tmax}]: "
        f"port {port_rate:.3f}, legacy {legacy_rate:.3f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
