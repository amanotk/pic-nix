#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Quicklook plot of the Hybrid circular (circularly polarized wave) example

One figure is written, <prefix>-wave-<step>.png, with two panels that share the wave phase
k.x / 2 pi over one wavelength:

- top: the transverse magnetic field at the output nearest to a given time (default: five
  wave periods), with the analytic wave at that time. The two components are Bz and the
  in-plane component B_perp along ez x k / |k|. The title gives the relative L2 error;
- bottom: the t-(k.x) diagram of Bz over the whole run, with lines moving at the analytic
  phase speed.

The wave vector lies in the x-y plane, and the wave depends only on the phase k.x, so the
cells with the same phase are averaged into one profile point. The relative L2 error
compares (B_perp, Bz) of every cell with the analytic wave:
sqrt(sum |B - B_exact|^2 / sum |B_exact|^2). The analytic wave and its
frequency, the R-mode branch of the two-fluid dispersion relation for the ion inertial
length 1, are those of the setup in main.cpp.
"""

import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

import picnix

# global configuration
plt.rcParams.update({"font.size": 12})

# analytic wave
ANALYTIC_STYLE = {"color": "k", "ls": "--", "lw": 1.0}


def get_rmode_frequency(k, mie):
    """R-mode frequency of the two-fluid dispersion relation (main.cpp)"""
    a = k * k + mie + 1
    b = -k * k * (mie - 1)
    c = -k * k * mie
    return (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)


class Run(picnix.hybrid.Run):
    def __init__(self, profile):
        super().__init__(profile)
        parameter = self.config["parameter"]
        self.bp = parameter["bp"]
        self.mie = parameter["mie"]
        if self.Nz != 1:
            raise ValueError("the quicklook expects the wave vector in the x-y plane")

        # wave vector: one wavelength across the domain in each active direction
        length = self.delh * np.array([self.Nx, self.Ny, self.Nz])
        active = np.array([self.Nx, self.Ny, self.Nz]) > 1
        self.kvec = np.where(active, 2 * np.pi / length, 0.0)
        self.kk = np.linalg.norm(self.kvec)
        self.omega = get_rmode_frequency(self.kk, self.mie)
        self.period = 2 * np.pi / self.omega

        # transverse unit vectors of the setup: B = b0 ev1 + bp (cos ev2 - sin ev3)(k.x - wt)
        nmax = max(self.Nx, self.Ny, self.Nz)
        if nmax == self.Nx:
            ev0 = np.array([0.0, 0.0, 1.0])
        elif nmax == self.Ny:
            ev0 = np.array([1.0, 0.0, 0.0])
        else:
            ev0 = np.array([0.0, 1.0, 0.0])
        ev1 = self.kvec / self.kk
        ev2 = np.cross(ev0, ev1)
        ev2 /= np.linalg.norm(ev2)
        ev3 = np.cross(ev1, ev2)
        self.ev_setup = (ev2, ev3)

        # plotted components: B_perp (in plane, along ez x k) and Bz
        ez = np.array([0.0, 0.0, 1.0])
        self.ev_plot = (np.cross(ez, ev1), ez)

        # phase k.x / 2 pi of each cell in [0, 1), and the cells sharing one phase
        Y, X = np.meshgrid(self.yc, self.xc, indexing="ij")
        phase = np.mod((self.kvec[0] * X + self.kvec[1] * Y) / (2 * np.pi), 1.0)
        key = np.round(phase * 1.0e8).astype(np.int64)
        _, first, self.inverse = np.unique(
            key.ravel(), return_index=True, return_inverse=True
        )
        self.counts = np.bincount(self.inverse)
        self.phase = phase.ravel()[first]
        self.cell_phase = phase

    def find_step(self, time):
        """field output step nearest to time"""
        times = self.get_time("field")
        steps = self.get_step("field")
        return steps[np.argmin(np.abs(times - time))]

    def average_phase(self, value):
        """average of an (Ny, Nx) array over the cells with the same phase"""
        return np.bincount(self.inverse, weights=value.ravel()) / self.counts

    def read_transverse(self, step):
        """transverse components (B_perp, Bz) against the phase at step"""
        B = self.read_at("field", step)["B"][0]
        return [self.average_phase(B @ e) for e in self.ev_plot]

    def get_analytic(self, phase, time):
        """analytic transverse components (B_perp, Bz) at the phase k.x / 2 pi and time"""
        psi = 2 * np.pi * phase - self.omega * time
        ev2, ev3 = self.ev_setup
        return [
            self.bp * (np.cos(psi) * (ev2 @ e) - np.sin(psi) * (ev3 @ e))
            for e in self.ev_plot
        ]

    def get_error(self, step):
        """relative L2 error of (B_perp, Bz) of all cells against the analytic wave"""
        B = self.read_at("field", step)["B"][0]
        exact = self.get_analytic(self.cell_phase, self.get_time_at("field", step))
        diff = sum(np.sum((B @ e - b) ** 2) for e, b in zip(self.ev_plot, exact))
        norm = sum(np.sum(b**2) for b in exact)
        return np.sqrt(diff / norm)

    def get_bz_crest_phase(self):
        """phase k.x - wt at which the analytic Bz is largest"""
        ev2, ev3 = self.ev_setup
        ez = self.ev_plot[1]
        return -np.arctan2(ev3 @ ez, ev2 @ ez)

    def plot_wave(self, step):
        time = self.get_time_at("field", step)
        steps = self.get_step("field")
        times = self.get_time("field")
        phase = np.linspace(0, 1, 256)
        order = np.argsort(self.phase)

        fig, axs = plt.subplots(
            2, 1, figsize=(6.4, 8.0), dpi=120, sharex=True, height_ratios=(1.0, 1.4)
        )
        fig.subplots_adjust(left=0.14, right=0.84, bottom=0.08, top=0.95, hspace=0.08)
        # colorbar beside the bottom panel, and an empty slot of the same width beside the
        # top panel to keep the two panels aligned
        caxs = [
            make_axes_locatable(ax).append_axes("right", size="4%", pad=0.08)
            for ax in axs
        ]
        caxs[0].set_visible(False)

        # profile at the given time and the analytic wave
        ax = axs[0]
        bperp = self.read_transverse(step)
        exact = self.get_analytic(phase, time)
        labels = (r"$B_\perp$", r"$B_z$")
        for i, color in enumerate(("b", "r")):
            ax.plot(
                phase, exact[i], **ANALYTIC_STYLE, label="analytic" if i == 0 else ""
            )
            ax.plot(
                self.phase[order],
                bperp[i][order],
                color=color,
                marker="o",
                ms=3.0,
                lw=1.0,
                label=labels[i],
            )
        ax.set_ylim(-1.5 * self.bp, +1.5 * self.bp)
        ax.set_ylabel(r"$B$")
        ax.set_title(
            r"$t = {:.3f} = {:.2f} \, T$, $L_2$ error $= {:.2f} \%$".format(
                time, time / self.period, 100 * self.get_error(step)
            )
        )
        ax.legend(loc="upper center", ncol=3, fontsize=10)
        ax.grid(alpha=0.3)

        # t-(k.x) diagram of Bz
        ax = axs[1]
        data = np.array([self.read_transverse(s)[1][order] for s in steps])
        bmax = np.abs(data).max()
        im = ax.pcolormesh(
            self.phase[order],
            times / self.period,
            data,
            shading="nearest",
            cmap="RdBu_r",
            vmin=-bmax,
            vmax=bmax,
        )
        fig.colorbar(im, cax=caxs[1], label=r"$B_z$")
        # crests of the analytic Bz, k.x = wt + crest + 2 pi n
        tline = np.array([times[0], times[-1]])
        crest = self.get_bz_crest_phase()
        nmax = int(np.ceil(self.omega * times[-1] / (2 * np.pi))) + 1
        for n in range(-nmax, 2):
            ax.plot(
                (self.omega * tline + crest) / (2 * np.pi) + n,
                tline / self.period,
                **ANALYTIC_STYLE,
            )
        ax.set_ylim(times[0] / self.period, times[-1] / self.period)
        ax.set_ylabel(r"$t / T$")
        ax.set_xlabel(r"$\boldsymbol{k} \cdot \boldsymbol{x} / 2 \pi$")
        ax.set_xlim(0, 1)
        return fig


def doit_job(profile, prefix, time):
    run = Run(profile)
    if time is None:
        time = 5 * run.period
    step = run.find_step(time)
    print(
        "time {:.4f}: output at step {:d}, t = {:.4f} (wave period {:.4f})".format(
            time, step, run.get_time_at("field", step), run.period
        )
    )
    print(
        "relative L2 error against the analytic wave: {:.3e}".format(
            run.get_error(step)
        )
    )

    fig = run.plot_wave(step)
    fig.savefig("{:s}-wave-{:08d}.png".format(prefix, step))
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    plt.switch_backend("Agg")

    parser = argparse.ArgumentParser(description="Quicklook Script")
    parser.add_argument(
        "-p",
        "--prefix",
        type=str,
        default="circular",
        help="Prefix used for output image files",
    )
    parser.add_argument(
        "-t",
        "--time",
        type=float,
        default=None,
        help="Time of the profile (default: five wave periods; the nearest output is used)",
    )
    parser.add_argument("profile", nargs=1, help="run profile")

    args = parser.parse_args()
    doit_job(args.profile[0], args.prefix, args.time)
