#!/usr/bin/env python
# -*- coding: utf-8 -*-

import matplotlib as mpl
import numpy as np

mpl.use("Agg") if __name__ == "__main__" else None
from matplotlib import pyplot as plt  # noqa: E402

# global configuration
plt.rcParams.update({"font.size": 12})

import picnix  # noqa: E402

# asymptotic magnetic field
B0 = 1.0


class Run(picnix.hybrid.Run):
    def __init__(self, profile):
        super().__init__(profile)

        # time and magnetic field (averaged along z) of all the outputs
        steps = self.get_step("field")
        tt = np.array([self.get_time_at("field", step) for step in steps])
        bb = np.stack([self.read_at("field", step)["B"].mean(axis=0) for step in steps])

        self.data = dict(tt=tt, bb=bb)

    def reconnected_flux(self):
        """Flux reconnected on each sheet: the range of A_z along its midline"""
        bb = self.data["bb"]
        Ny = bb.shape[1]

        flux = np.zeros((bb.shape[0], 2))
        for sheet, iy in enumerate((Ny // 4, 3 * Ny // 4)):
            # B_y = -dA_z/dx on the face between the two rows next to the midline
            by = 0.5 * (bb[:, iy - 1, :, 1] + bb[:, iy, :, 1])
            az = -np.cumsum(by, axis=-1) * self.delh
            flux[:, sheet] = (az.max(axis=-1) - az.min(axis=-1)) / B0

        return flux

    def flux_history(self):
        tt = self.data["tt"]
        flux = self.reconnected_flux()

        # reconnection rate normalized by B0 and the Alfven speed of the background
        va = B0 / np.sqrt(self.config["parameter"]["nbg"])
        rate = np.gradient(flux, tt, axis=0) / (B0 * va)

        fig, axs = plt.subplots(2, figsize=(8, 6), sharex=True)
        fig.subplots_adjust(top=0.95, bottom=0.10, left=0.12, right=0.95, hspace=0.10)

        for sheet in range(2):
            label = "sheet {:d}".format(sheet + 1)
            axs[0].plot(tt, flux[:, sheet], label=label)
            axs[1].plot(tt, rate[:, sheet], label=label)

        axs[0].set_ylabel(r"$\psi / B_0 d_i$")
        axs[1].set_ylabel(r"$(d\psi/dt) / B_0 V_{A,bg}$")
        axs[1].set_xlabel(r"$\Omega_{ci} t$")
        axs[1].set_xlim(tt[0], tt[-1])
        axs[0].legend(loc="upper left")
        for ax in axs:
            ax.grid()

        return fig

    def snapshot(self, index):
        step = self.get_step("field")[index]
        bb = self.data["bb"][index]
        ne = self.read_at("fluid", step)["ele"]["den"].mean(axis=0)
        ne = ne * self.config["parameter"]["mie"]

        h = self.delh
        bx, by, bz = bb[..., 0], bb[..., 1], bb[..., 2]
        dbydx = (np.roll(by, -1, axis=1) - np.roll(by, 1, axis=1)) / (2 * h)
        dbxdy = (np.roll(bx, -1, axis=0) - np.roll(bx, 1, axis=0)) / (2 * h)
        jz = (dbydx - dbxdy) / B0

        # field lines: contours of A_z, with B_x = dA_z/dy and B_y = -dA_z/dx
        az = np.cumsum(bx[:, 0])[:, None] * h - np.cumsum(by, axis=1) * h

        Ny, Nx = ne.shape
        x = (np.arange(Nx) + 0.5) * h - 0.5 * Nx * h
        y = (np.arange(Ny) + 0.5) * h - 0.5 * Ny * h

        # figure height (inches) that fits three panels with the aspect ratio of the box
        width, left, right, top, bottom, gap = 6.0, 0.8, 1.2, 0.4, 0.6, 0.15
        panel = (width - left - right) * Ny / Nx
        height = 3 * panel + 2 * gap + top + bottom
        fig, axs = plt.subplots(3, figsize=(width, height), sharex=True)
        fig.subplots_adjust(
            top=1 - top / height,
            bottom=bottom / height,
            left=left / width,
            right=1 - right / width,
            hspace=gap / panel,
        )

        panels = (
            (ne, r"$n / n_0$", "viridis", None),
            (jz, r"$J_z$", "RdBu_r", np.abs(jz).max()),
            (bz / B0, r"$B_z / B_0$", "RdBu_r", np.abs(bz).max() / B0),
        )
        for ax, (value, title, cmap, vmax) in zip(axs, panels):
            vmin = None if vmax is None else -vmax
            img = ax.pcolormesh(
                x, y, value, shading="nearest", cmap=cmap, vmin=vmin, vmax=vmax
            )
            ax.contour(x, y, az, levels=20, colors="k", linewidths=0.5)
            fig.colorbar(img, cax=ax.inset_axes([1.02, 0, 0.03, 1]), label=title)
            ax.set_ylabel(r"$y / d_i$")
            ax.set_aspect("equal")
        axs[0].set_title(r"$\Omega_{{ci}} t = {:.1f}$".format(self.data["tt"][index]))
        axs[-1].set_xlabel(r"$x / d_i$")

        return fig


def doit_job(profile, prefix, index):
    run = Run(profile)

    # reconnected flux and reconnection rate
    fig = run.flux_history()
    fig.savefig("{:s}-flux.png".format(prefix))
    plt.close(fig)

    # two-dimensional structure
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
        default="mrx",
        help="Prefix used for output image files",
    )
    parser.add_argument(
        "-i",
        "--index",
        type=int,
        default=-1,
        help="Field output shown in the snapshot (default: the last one)",
    )
    parser.add_argument("profile", nargs=1, help="run profile")

    args = parser.parse_args()
    profile = args.profile[0]
    doit_job(profile, args.prefix, args.index)
