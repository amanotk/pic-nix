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
LINEAR_THEORY_NPZ = pathlib.Path(__file__).with_name("anisotropy-linear-theory.npz")

# ambient magnetic field
B0 = 1.0


class Run(picnix.hybrid.Run):
    def __init__(self, profile):
        super().__init__(profile)

        # read and store all data
        Nstep = len(self.get_step("field"))
        Ns = self.Ns
        Nx = self.Nx
        Ny = self.Ny
        Nz = self.Nz
        tt = np.zeros((Nstep,), dtype=np.float64)
        bb = np.zeros((Nstep, Nz, Ny, Nx, 3), dtype=np.float64)
        massflux = np.zeros((Nstep, Nz, Ny, Nx, Ns, 4), dtype=np.float64)
        momflux = np.zeros((Nstep, Nz, Ny, Nx, Ns, 6), dtype=np.float64)

        # read
        for i, step in enumerate(self.get_step("field")):
            tt[i] = self.get_time_at("field", step)
            bb[i, ...] = self.read_at("field", step)["B"]
            fluid = self.read_at("fluid", step)
            massflux[i, ...] = fluid["massflux"]
            momflux[i, ...] = fluid["momflux"]

        # store as dict
        self.data = dict(
            tt=tt,
            bb=bb,
            massflux=massflux,
            momflux=momflux,
        )

    def linear_theory(self):
        tt = self.data["tt"]
        bb = self.data["bb"]
        Nx = self.Nx
        delh = self.delh

        # take Fourier transform for transverse B-field in complex representation; the
        # right-hand modes propagating along +x and -x appear at the wavenumbers +k and -k
        bt = (bb[..., 1] - 1j * bb[..., 2]).mean(axis=(1, 2)) / B0
        kk = np.fft.fftfreq(Nx, delh) * 2 * np.pi
        bk = np.fft.fft(bt, axis=-1) / Nx

        # result of linear dispersion analysis
        disp = np.load(LINEAR_THEORY_NPZ)

        tzero = 10.0
        mode_to_plot = [2, 3, 4, 5, 6]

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
            # plot simulation result: both propagation directions together
            gm = np.interp(kk[mode], disp["k"], disp["wim"])
            bm = np.sqrt(np.abs(bk[:, +mode]) ** 2 + np.abs(bk[:, -mode]) ** 2)
            plt.plot(tt, bm, "b-", label="simulation")
            # plot theoretical growth curve
            izero = tt.searchsorted(tzero)
            bzero = bm[izero]
            plt.plot(tt, bzero * np.exp(gm * (tt - tzero)), "r--", label="theory")
            # appearance
            plt.title(
                r"mode = {:d} ($k c/\omega_{{pi}}$ = {:5.3f}, $\gamma/\Omega_{{ci}}$ = {:5.3f})".format(
                    mode, kk[mode], gm
                )
            )
            plt.semilogy()
            plt.legend(loc="lower right")
            plt.ylabel(r"$|\delta B_k|/B_0$")
            plt.ylim(1e-3, 1e0)
            plt.grid()

        # the linear phase ends at about t = 20
        plt.sca(axs[-1])
        plt.xlim(tt[0], min(tt[-1], 50.0))
        plt.xlabel(r"$\Omega_{ci} t$")

        return fig

    def beta_history(self):
        tt = self.data["tt"]
        bb = self.data["bb"]
        massflux = self.data["massflux"]
        momflux = self.data["momflux"]

        # parallel and perpendicular ion betas from the pressure tensor in the rest frame of
        # the ions, and the energy of the transverse magnetic field, averaged over the domain
        pressure = picnix.moment.pressure(massflux[..., 0, :], momflux[..., 0, :])
        pxx = pressure[..., 0]
        pyy = pressure[..., 1]
        pzz = pressure[..., 2]
        bpar = 2 * pxx.mean(axis=(1, 2, 3)) / B0**2
        bper = (pyy + pzz).mean(axis=(1, 2, 3)) / B0**2
        db2 = (bb[..., 1] ** 2 + bb[..., 2] ** 2).mean(axis=(1, 2, 3)) / B0**2

        fig, axs = plt.subplots(2, figsize=(6, 6), sharex=True)
        fig.subplots_adjust(
            top=0.95,
            bottom=0.10,
            left=0.15,
            right=0.95,
            hspace=0.10,
            wspace=0.10,
        )

        plt.sca(axs[0])
        plt.plot(tt, bpar, "r-", label=r"$\beta_{\parallel}$")
        plt.plot(tt, bper, "b-", label=r"$\beta_{\perp}$")
        plt.ylabel(r"$\beta$")
        plt.ylim(0, None)
        plt.legend(loc="upper right")
        plt.grid()

        plt.sca(axs[1])
        plt.plot(tt, db2, "k-")
        plt.ylabel(r"$\delta B^2 / B_0^2$")
        plt.ylim(0, None)
        plt.xlabel(r"$\Omega_{ci} t$")
        plt.xlim(tt[0], tt[-1])
        plt.grid()

        for ax in axs:
            ax.set_axisbelow(True)
        fig.align_ylabels(axs)

        return fig

    def propagation_decomposition(self):
        Nx = self.Nx
        xc = self.xc
        tt = self.data["tt"]
        bb = self.data["bb"]

        # show time evolution, decomposed into the right-hand modes propagating along +x
        # (positive wavenumbers) and -x (negative wavenumbers)
        by = bb[..., 1].mean(axis=(1, 2)) / B0
        bz = bb[..., 2].mean(axis=(1, 2)) / B0
        bt = by - 1j * bz
        bk = np.fft.fft(bt, axis=-1)
        bp = np.zeros_like(bk)
        bm = np.zeros_like(bk)

        ip = np.arange(0, Nx // 2 + 1, 1)
        im = np.arange(Nx, Nx // 2 - 1, -1)
        im[0] = 0

        # right-hand modes propagating along +x
        bp[...] = 0.0
        bp[..., ip] = bk[..., ip]
        bp = np.fft.ifft(bp, axis=-1)
        bpz = -bp.imag

        # right-hand modes propagating along -x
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
        cxs[1].set_title(r"$B_z$ ($+x$)")

        plt.sca(axs[2])
        plt.pcolormesh(X, T, bmz, shading="nearest", clim=[-1.0, +1.0])
        plt.colorbar(cax=cxs[2], orientation="horizontal")
        cxs[2].xaxis.set_ticks_position("top")
        cxs[2].set_title(r"$B_z$ ($-x$)")

        for ax in axs:
            ax.set_xlabel(r"$x / c/\omega_{pi}$")
            ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(10.0))
            ax.yaxis.set_minor_locator(mpl.ticker.MultipleLocator(10.0))
        axs[0].set_ylabel(r"$\Omega_{ci} t$")

        return fig


def doit_job(profile, prefix):
    run = Run(profile)

    # comparison with linear theory
    fig = run.linear_theory()
    fig.savefig("{:s}-linear.png".format(prefix))
    plt.close(fig)

    # time evolution of the ion betas and the wave energy
    fig = run.beta_history()
    fig.savefig("{:s}-beta.png".format(prefix))
    plt.close(fig)

    # time evolution decomposed by the propagation direction
    fig = run.propagation_decomposition()
    fig.savefig("{:s}-propagation.png".format(prefix))
    plt.close(fig)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quicklook Script")
    parser.add_argument(
        "-p",
        "--prefix",
        type=str,
        default="anisotropy",
        help="Prefix used for output image files",
    )
    parser.add_argument("profile", nargs=1, help="run profile")

    args = parser.parse_args()
    profile = args.profile[0]
    doit_job(profile, args.prefix)
