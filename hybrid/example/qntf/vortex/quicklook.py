#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Quicklook plot of the Hybrid vortex (Orszag-Tang) example

For the output nearest to a given time, one figure is written:

- <prefix>-snapshot-<step>.png: three maps in the x-y plane, the mass density, the total
  temperature and Bz, with the in-plane magnetic field lines drawn on the Bz map.

The mass density sums the ion and electron fluids. The total temperature is
(p_i + p_e) / n, with the number density n = rho_i / m_i and the ion mass m_i = 1.
The field lines are the contours of the vector potential Az.
"""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable

import picnix
from picnix.field import get_vector_potential2d

# global configuration
plt.rcParams.update({"font.size": 12})

# ion mass
ION_MASS = 1.0

# number of field-line contours
NUM_FIELD_LINES = 20

# spacing of the minor ticks in x and y
MINOR_TICK = 0.05


class Run(picnix.hybrid.Run):
    def find_step(self, time):
        """fluid output step nearest to time"""
        times = self.get_time("fluid")
        steps = self.get_step("fluid")
        return steps[np.argmin(np.abs(times - time))]

    def read_snapshot(self, step):
        """2D maps (y, x) at step: mass density, total temperature, Bz and Az"""
        field = self.read_at("field", step)
        fluid = self.read_at("fluid", step)
        ele = {key: value[0] for key, value in fluid["ele"].items()}
        ion = {key: value[0] for key, value in fluid["ion"].items()}
        B = field["B"][0]
        return {
            "t": self.get_time_at("fluid", step),
            "rho": ion["den"] + ele["den"],
            "T": (ion["pre"] + ele["pre"]) / (ion["den"] / ION_MASS),
            "Bz": B[..., 2],
            "Az": get_vector_potential2d(B[..., 0], B[..., 1], self.delh, self.delh),
        }

    def get_extent(self):
        """x-y range of the domain (cell edges)"""
        dh = 0.5 * self.delh
        return (self.xc[0] - dh, self.xc[-1] + dh, self.yc[0] - dh, self.yc[-1] + dh)

    def plot_snapshot(self, step):
        q = self.read_snapshot(step)
        bzmax = np.abs(q["Bz"]).max()
        panels = [
            (r"$\rho$", q["rho"], {"cmap": "viridis"}),
            (r"$T$", q["T"], {"cmap": "inferno"}),
            (r"$B_z$", q["Bz"], {"cmap": "RdBu_r", "vmin": -bzmax, "vmax": bzmax}),
        ]

        fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.6), dpi=120, sharey=True)
        fig.subplots_adjust(left=0.05, right=0.94, bottom=0.12, top=0.86, wspace=0.20)
        for ax, (label, value, style) in zip(axs, panels):
            im = ax.imshow(
                value,
                origin="lower",
                extent=self.get_extent(),
                aspect="equal",
                interpolation="none",
                **style,
            )
            cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.08)
            fig.colorbar(im, cax=cax)
            ax.set_title(label)
            ax.xaxis.set_minor_locator(MultipleLocator(MINOR_TICK))
            ax.yaxis.set_minor_locator(MultipleLocator(MINOR_TICK))
            ax.set_xlabel(r"$x$")
        axs[-1].contour(
            self.xc,
            self.yc,
            q["Az"],
            levels=NUM_FIELD_LINES,
            colors="k",
            linestyles="solid",
            linewidths=0.8,
        )
        axs[0].set_ylabel(r"$y$")
        fig.suptitle(r"$t = {:.3f}$".format(q["t"]))
        return fig


def doit_job(profile, prefix, time):
    run = Run(profile)
    step = run.find_step(time)
    print(
        "time {:.4f}: output at step {:d}, t = {:.4f}".format(
            time, step, run.get_time_at("fluid", step)
        )
    )

    fig = run.plot_snapshot(step)
    fig.savefig("{:s}-snapshot-{:08d}.png".format(prefix, step))
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    plt.switch_backend("Agg")

    parser = argparse.ArgumentParser(description="Quicklook Script")
    parser.add_argument(
        "-p",
        "--prefix",
        type=str,
        default="vortex",
        help="Prefix used for output image files",
    )
    parser.add_argument(
        "-t",
        "--time",
        type=float,
        default=0.5,
        help="Time of the snapshot (the nearest output is used)",
    )
    parser.add_argument("profile", nargs=1, help="run profile")

    args = parser.parse_args()
    doit_job(args.profile[0], args.prefix, args.time)
