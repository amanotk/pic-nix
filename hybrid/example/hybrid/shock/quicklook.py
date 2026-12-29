#!/usr/bin/env python
# -*- coding: utf-8 -*-

import matplotlib as mpl
import numpy as np

mpl.use("Agg") if __name__ == "__main__" else None
from matplotlib import pyplot as plt  # noqa: E402

# global configuration
plt.rcParams.update({"font.size": 12})

import picnix  # noqa: E402

# upstream magnetic field
B0 = 1.0


class Run(picnix.hybrid.Run):
    def __init__(self, profile):
        super().__init__(profile)

        # profiles along x (averaged along y and z) of all the outputs
        steps = self.get_step("field")
        tt = np.array([self.get_time_at("field", step) for step in steps])
        bb = [self.read_at("field", step)["B"].mean(axis=(0, 1)) for step in steps]
        fluid = [self.read_at("fluid", step)["ele"] for step in steps]
        ne = np.stack([ele["den"].mean(axis=(0, 1)) for ele in fluid])
        ne = ne * self.config["parameter"]["mie"]
        vx = np.stack([ele["vel"][..., 0].mean(axis=(0, 1)) for ele in fluid])
        xc = (np.arange(ne.shape[1]) + 0.5) * self.delh

        self.data = dict(tt=tt, xc=xc, bb=np.stack(bb) / B0, ne=ne, vx=vx)

    def history(self):
        """Density and magnetic field strength as functions of x and time"""
        xc, tt = self.data["xc"], self.data["tt"]
        panels = (
            (self.data["ne"], r"$n / n_0$"),
            (np.linalg.norm(self.data["bb"], axis=-1), r"$|B| / B_0$"),
        )

        fig, axs = plt.subplots(1, 2, figsize=(9, 5), sharey=True)
        fig.subplots_adjust(top=0.95, bottom=0.12, left=0.08, right=0.92, wspace=0.30)
        for ax, (value, title) in zip(axs, panels):
            img = ax.pcolormesh(xc, tt, value, shading="nearest", cmap="viridis")
            fig.colorbar(img, cax=ax.inset_axes([1.02, 0, 0.04, 1]), label=title)
            ax.set_xlabel(r"$x / d_i$")
        axs[0].set_ylabel(r"$\Omega_{ci} t$")

        return fig

    def snapshot(self, index):
        xc = self.data["xc"]
        bb = self.data["bb"][index]

        fig, axs = plt.subplots(3, figsize=(8, 7), sharex=True)
        fig.subplots_adjust(top=0.94, bottom=0.09, left=0.12, right=0.95, hspace=0.10)

        axs[0].plot(xc, self.data["ne"][index], lw=1.0)
        axs[0].set_ylabel(r"$n / n_0$")
        for c, label in enumerate((r"$B_x$", r"$B_y$", r"$B_z$")):
            axs[1].plot(xc, bb[:, c], lw=1.0, label=label)
        axs[1].set_ylabel(r"$B / B_0$")
        axs[1].legend(loc="upper right", ncol=3)
        axs[2].plot(xc, self.data["vx"][index], lw=1.0)
        axs[2].set_ylabel(r"$V_{e,x} / V_A$")
        axs[2].set_xlabel(r"$x / d_i$")
        axs[2].set_xlim(0, self.Nx * self.delh)
        axs[0].set_title(r"$\Omega_{{ci}} t = {:.1f}$".format(self.data["tt"][index]))
        for ax in axs:
            ax.grid()
        fig.align_ylabels(axs)

        return fig


def doit_job(profile, prefix, index):
    run = Run(profile)

    # propagation of the shock
    fig = run.history()
    fig.savefig("{:s}-history.png".format(prefix))
    plt.close(fig)

    # structure of the shock
    fig = run.snapshot(index)
    fig.savefig("{:s}-snapshot.png".format(prefix))
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quicklook Script")
    parser.add_argument(
        "-p",
        "--prefix",
        type=str,
        default="shock",
        help="Prefix used for output image files",
    )
    parser.add_argument(
        "-i",
        "--index",
        type=int,
        default=-1,
        help="Output shown in the snapshot (default: the last one)",
    )
    parser.add_argument("profile", nargs=1, help="run profile")

    args = parser.parse_args()
    profile = args.profile[0]
    doit_job(profile, args.prefix, args.index)
