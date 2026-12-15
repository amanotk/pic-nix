#!/usr/bin/env python
# -*- coding: utf-8 -*-

import pathlib

import matplotlib as mpl
import numpy as np

mpl.use("Agg") if __name__ == "__main__" else None
from matplotlib import pyplot as plt  # noqa: E402

# global configuration
plt.rcParams.update({"font.size": 12})

import picnix  # noqa: E402

# result of linear analysis
LINEAR_THEORY_NPZ = pathlib.Path(__file__).with_name("beam-linear-theory.npz")

# ambient magnetic field
B0 = 1.0


class Run(picnix.hybrid.Run):
    def __init__(self, profile):
        super().__init__(profile)

        # the core is kinetic (species 0, the beam is species 1) or, with
        # core = "fluid", the ion fluid (the beam is the only species)
        self.fluid_core = self.config["parameter"].get("core", "kinetic") == "fluid"

        # read and store all data
        Nstep = len(self.get_step("field"))
        Nx = self.Nx
        Ny = self.Ny
        Nz = self.Nz
        tt = np.zeros((Nstep,), dtype=np.float64)
        bb = np.zeros((Nstep, Nz, Ny, Nx, 3), dtype=np.float64)
        # diagonal momentum flux (xx, yy, zz) of the core and the beam
        core = np.zeros((Nstep, Nz, Ny, Nx, 3), dtype=np.float64)
        beam = np.zeros((Nstep, Nz, Ny, Nx, 3), dtype=np.float64)

        # read
        for i, step in enumerate(self.get_step("field")):
            tt[i] = self.get_time_at("field", step)
            bb[i, ...] = self.read_at("field", step)["B"]
            fluid = self.read_at("fluid", step)
            momflux = fluid["momflux"]
            beam[i, ...] = momflux[..., -1, 0:3]
            if self.fluid_core:
                ion = fluid["ion"]
                vel = ion["vel"]
                core[i, ...] = ion["den"][..., None] * vel**2 + ion["pre"][..., None]
            else:
                core[i, ...] = momflux[..., 0, 0:3]

        # store as dict
        self.data = dict(
            tt=tt,
            bb=bb,
            core=core,
            beam=beam,
        )

    def linear_theory(self):
        tt = self.data["tt"]
        bb = self.data["bb"]
        Nx = self.Nx
        delh = self.delh

        # take Fourier transform for transverse B-field in complex representation; the
        # right-hand mode propagating along +x appears at a positive wavenumber
        bt = (bb[..., 1] - 1j * bb[..., 2]).mean(axis=(1, 2)) / B0
        kk = np.fft.fftfreq(Nx, delh) * 2 * np.pi
        bk = np.fft.fft(bt, axis=-1) / Nx

        # result of linear dispersion analysis
        disp = np.load(LINEAR_THEORY_NPZ)

        tzero = 20.0
        mode_to_plot = [3, 4, 5, 6, 7]

        # plot
        fig, axs = plt.subplots(len(mode_to_plot), figsize=(6, 10), sharex=True)
        fig.subplots_adjust(
            top=0.95,
            bottom=0.05,
            left=0.15,
            right=0.95,
            hspace=0.20,
            wspace=0.10,
        )

        for imode, mode in enumerate(mode_to_plot):
            plt.sca(axs[imode])
            # plot simulation result
            gm = np.interp(kk[mode], disp["k"], disp["wim"])
            plt.plot(tt, np.abs(bk[:, +mode]), "b-", label="simulation")
            # plot theoretical growth curve
            izero = tt.searchsorted(tzero)
            bzero = np.abs(bk[izero, +mode])
            plt.plot(tt, bzero * np.exp(gm * (tt - tzero)), "r--", label="theory")
            # appearance
            plt.title(
                r"mode = {:d} ($k c/\omega_{{pi}}$ = {:5.3f}, $\gamma/\Omega_{{ci}}$ = {:5.3f})".format(
                    mode, kk[mode], gm
                )
            )
            plt.semilogy()
            plt.legend(loc="lower right")
            plt.ylabel(r"$|B_y - i B_z|/B_0$")
            plt.ylim(1e-4, 1e0)
            plt.grid()

        plt.sca(axs[-1])
        plt.xlim(tt[0], tt[-1])
        plt.xlabel(r"$\Omega_{ci} t$")

        return fig

    def energy_history(self):
        tt = self.data["tt"]
        bb = self.data["bb"]
        core = self.data["core"]
        beam = self.data["beam"]

        # parallel and perpendicular kinetic energies of the core and the beam, and the
        # energy of the transverse magnetic field, normalized to the initial beam energy
        Wpar = np.stack(
            [0.5 * np.sum(w[..., 0], axis=(1, 2, 3)) for w in (core, beam)], axis=-1
        )
        Wper = np.stack(
            [0.5 * np.sum(w[..., 1] + w[..., 2], axis=(1, 2, 3)) for w in (core, beam)],
            axis=-1,
        )
        Wb = 0.5 * np.sum(bb[..., 1] ** 2 + bb[..., 2] ** 2, axis=(1, 2, 3))
        W0 = Wpar[0, 1] + Wper[0, 1]

        fig, axs = plt.subplots(2, figsize=(8, 6), sharex=True)
        fig.subplots_adjust(
            top=0.95,
            bottom=0.12,
            left=0.12,
            right=0.68,
            hspace=0.10,
            wspace=0.10,
        )

        plt.sca(axs[0])
        plt.plot(tt, Wpar[:, 1] / W0, label="parallel")
        plt.plot(tt, Wper[:, 1] / W0, label="perpendicular")
        plt.plot(tt, (Wpar[:, 1] + Wper[:, 1]) / W0, "k-", label="total")
        plt.ylabel("Beam Energy")
        plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        plt.grid()

        plt.sca(axs[1])
        plt.plot(tt, (Wpar[:, 0] - Wpar[0, 0]) / W0, label="core parallel")
        plt.plot(tt, (Wper[:, 0] - Wper[0, 0]) / W0, label="core perpendicular")
        plt.plot(tt, Wb / W0, label="wave")
        plt.ylabel("Energy Change")
        plt.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
        plt.xlabel(r"$\Omega_{ci} t$")
        plt.xlim(tt[0], tt[-1])
        plt.grid()

        for ax in axs:
            ax.set_axisbelow(True)
        fig.align_ylabels(axs)

        return fig

    def helicity_decomposition(self):
        Nx = self.Nx
        xc = self.xc
        tt = self.data["tt"]
        bb = self.data["bb"]

        # show time evolution with helicity decomposition
        by = bb[..., 1].mean(axis=(1, 2)) / B0
        bz = bb[..., 2].mean(axis=(1, 2)) / B0
        bt = by - 1j * bz
        bk = np.fft.fft(bt, axis=-1)
        bp = np.zeros_like(bk)
        bm = np.zeros_like(bk)

        ip = np.arange(0, Nx // 2 + 1, 1)
        im = np.arange(Nx, Nx // 2 - 1, -1)
        im[0] = 0

        # positive helicity
        bp[...] = 0.0
        bp[..., ip] = bk[..., ip]
        bp = np.fft.ifft(bp, axis=-1)
        bpz = -bp.imag

        # negative helicity
        bm[...] = 0.0
        bm[..., im] = bk[..., im]
        bm = np.fft.ifft(bm, axis=-1)
        bmz = -bm.imag

        # plot
        fig = plt.figure(1, figsize=(8, 4), dpi=120)
        fig.subplots_adjust(
            top=0.85,
            bottom=0.15,
            left=0.10,
            right=0.95,
            hspace=0.10,
            wspace=0.20,
        )
        gridspec = fig.add_gridspec(
            2,
            3,
            height_ratios=[2, 50],
            width_ratios=[1, 1, 1],
            hspace=0.05,
            wspace=0.25,
        )

        axs = [0] * 3
        cxs = [0] * 3
        for i in range(3):
            axs[i] = fig.add_subplot(gridspec[1, i])
            cxs[i] = fig.add_subplot(gridspec[0, i])

        X, T = np.broadcast_arrays(xc[None, :], tt[:, None])

        plt.sca(axs[0])
        plt.pcolormesh(X, T, bz, shading="nearest", clim=[-1.0, +1.0])
        plt.colorbar(cax=cxs[0], orientation="horizontal")
        cxs[0].xaxis.set_ticks_position("top")
        cxs[0].set_title(r"$B_z$ (raw)")

        plt.sca(axs[1])
        plt.pcolormesh(X, T, bpz, shading="nearest", clim=[-1.0, +1.0])
        plt.colorbar(cax=cxs[1], orientation="horizontal")
        cxs[1].xaxis.set_ticks_position("top")
        cxs[1].set_title(r"$B_z^{+}$")

        plt.sca(axs[2])
        plt.pcolormesh(X, T, bmz, shading="nearest", clim=[-0.1, +0.1])
        plt.colorbar(cax=cxs[2], orientation="horizontal")
        cxs[2].xaxis.set_ticks_position("top")
        cxs[2].set_title(r"$B_z^{-}$")

        for ax in axs:
            ax.set_xlabel(r"$x / c/\omega_{pi}$")
            ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(10.0))
            ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(5.0))
        axs[0].set_ylabel(r"$\Omega_{ci} t$")

        return fig


def doit_job(profile, prefix):
    run = Run(profile)

    # comparison with linear theory
    fig = run.linear_theory()
    fig.savefig("{:s}-linear.png".format(prefix))
    plt.close(fig)

    # energy history
    fig = run.energy_history()
    fig.savefig("{:s}-energy.png".format(prefix))
    plt.close(fig)

    # time evolution with helicity decomposition
    fig = run.helicity_decomposition()
    fig.savefig("{:s}-helicity.png".format(prefix))
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quicklook Script")
    parser.add_argument(
        "-p",
        "--prefix",
        type=str,
        default="beam",
        help="Prefix used for output image files",
    )
    parser.add_argument("profile", nargs=1, help="run profile")

    args = parser.parse_args()
    profile = args.profile[0]
    doit_job(profile, args.prefix)
