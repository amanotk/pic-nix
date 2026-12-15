#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Quicklook plots of the Hybrid riemann1d (Brio-Wu shock tube) example

For the output nearest to a given time, two figures are written:

- <prefix>-mhd-<step>.png: ion density, ion pressure, ion velocities vx and vy, and By;
- <prefix>-velocity-<step>.png: ion and electron velocities vx, vy and vz.

The initial condition (the first output) is drawn with grey dashed lines.

The electrons are cold, so the ions carry the whole pressure.
"""

import numpy as np
from matplotlib import pyplot as plt

import picnix

# global configuration
plt.rcParams.update({"font.size": 12})

# initial condition
INITIAL_STYLE = {"color": "0.6", "ls": "--", "lw": 1.0}


class Run(picnix.hybrid.Run):
    def find_step(self, time):
        """field output step nearest to time"""
        times = self.get_time("field")
        steps = self.get_step("field")
        return steps[np.argmin(np.abs(times - time))]

    def read_profiles(self, step):
        """1D profiles along x at step: E and B (x, 3), and the fluids ele and ion, each
        a dict of den, vel (x, 3) and pre"""
        field = self.read_at("field", step)
        fluid = self.read_at("fluid", step)
        return {
            "x": field["xc"],
            "t": self.get_time_at("field", step),
            "E": field["E"][0, 0],
            "B": field["B"][0, 0],
            "ele": {key: value[0, 0] for key, value in fluid["ele"].items()},
            "ion": {key: value[0, 0] for key, value in fluid["ion"].items()},
        }

    def read_initial_profiles(self):
        """1D profiles at the first output (the initial condition)"""
        return self.read_profiles(self.get_step("field")[0])

    @staticmethod
    def mhd_panels(q):
        """label and profile of each panel of the MHD plot"""
        ion = q["ion"]
        return [
            (r"$\rho_i$", ion["den"]),
            (r"$p_i$", ion["pre"]),
            (r"$v_{x,i}$", ion["vel"][:, 0]),
            (r"$v_{y,i}$", ion["vel"][:, 1]),
            (r"$B_y$", q["B"][:, 1]),
        ]

    def get_xlim(self):
        """x range of the domain (cell edges)"""
        return (self.xc[0] - 0.5 * self.delh, self.xc[-1] + 0.5 * self.delh)

    def plot_mhd(self, step):
        q0 = self.read_initial_profiles()
        q = self.read_profiles(step)
        panels = self.mhd_panels(q)
        initial = self.mhd_panels(q0)

        fig, axs = plt.subplots(
            len(panels),
            1,
            figsize=(6.4, 9.0),
            dpi=120,
            sharex=True,
            layout="constrained",
        )
        for ax, (label, value), (_, value0) in zip(axs, panels, initial):
            ax.plot(q0["x"], value0, label=r"$t = 0$", **INITIAL_STYLE)
            ax.plot(q["x"], value, "k-", lw=1.0, label="")
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
        axs[0].legend(loc="best", fontsize=10)
        axs[0].set_title(r"$t = {:.3f}$".format(q["t"]))
        axs[-1].set_xlabel(r"$x$")
        axs[-1].set_xlim(self.get_xlim())
        return fig

    def plot_velocity(self, step):
        q0 = self.read_initial_profiles()
        q = self.read_profiles(step)

        fig, axs = plt.subplots(
            3, 1, figsize=(6.4, 6.4), dpi=120, sharex=True, layout="constrained"
        )
        for ax, k in zip(axs, (0, 1, 2)):
            ax.plot(q0["x"], q0["ion"]["vel"][:, k], label=r"$t = 0$", **INITIAL_STYLE)
            ax.plot(q0["x"], q0["ele"]["vel"][:, k], **INITIAL_STYLE)
            ax.plot(q["x"], q["ele"]["vel"][:, k], "b-", lw=1.0, label="electron")
            ax.plot(q["x"], q["ion"]["vel"][:, k], "r-", lw=1.0, label="ion")
            ax.set_ylabel(r"$v_{:s}$".format("xyz"[k]))
            ax.grid(alpha=0.3)
        axs[0].legend(loc="best", fontsize=10)
        axs[0].set_title(r"$t = {:.3f}$".format(q["t"]))
        axs[-1].set_xlabel(r"$x$")
        axs[-1].set_xlim(self.get_xlim())
        return fig


def doit_job(profile, prefix, time):
    run = Run(profile)
    step = run.find_step(time)
    print(
        "time {:.4f}: output at step {:d}, t = {:.4f}".format(
            time, step, run.get_time_at("field", step)
        )
    )

    fig = run.plot_mhd(step)
    fig.savefig("{:s}-mhd-{:08d}.png".format(prefix, step))
    plt.close(fig)

    fig = run.plot_velocity(step)
    fig.savefig("{:s}-velocity-{:08d}.png".format(prefix, step))
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    plt.switch_backend("Agg")

    parser = argparse.ArgumentParser(description="Quicklook Script")
    parser.add_argument(
        "-p",
        "--prefix",
        type=str,
        default="riemann1d",
        help="Prefix used for output image files",
    )
    parser.add_argument(
        "-t",
        "--time",
        type=float,
        default=0.1,
        help="Time of the snapshot (the nearest output is used)",
    )
    parser.add_argument("profile", nargs=1, help="run profile")

    args = parser.parse_args()
    doit_job(args.profile[0], args.prefix, args.time)
