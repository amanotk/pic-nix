#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np


def get_vector_potential2d(bx, by, delx=1.0, dely=1.0):
    r"""z component of the vector potential of an in-plane magnetic field (periodic)

    Returns $`A_z`$ with $`B_x = \partial A_z / \partial y`$ and
    $`B_y = - \partial A_z / \partial x`$, so that the contours of $`A_z`$ are the
    in-plane magnetic field lines. The input arrays have the shape (Ny, Nx) on a uniform
    grid that is periodic in both directions.

    The fluctuating part is obtained spectrally from
    $`\nabla^2 A_z = \partial B_x / \partial y - \partial B_y / \partial x`$; it is
    periodic with zero mean. A uniform field $`(B_{x0}, B_{y0})`$ adds the linear part
    $`B_{x0} y - B_{y0} x`$, measured from the first grid point. A divergent part of the
    input field, if any, is discarded.
    """
    bx = np.asarray(bx, dtype=np.float64)
    by = np.asarray(by, dtype=np.float64)
    if bx.ndim != 2 or bx.shape != by.shape:
        raise ValueError("bx and by must be 2D arrays of the same shape")
    ny, nx = bx.shape

    kx = 2 * np.pi * np.fft.fftfreq(nx, delx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, dely)
    KX, KY = np.meshgrid(kx, ky)
    k2 = KX**2 + KY**2
    k2[0, 0] = 1.0
    azk = -(1j * KY * np.fft.fft2(bx) - 1j * KX * np.fft.fft2(by)) / k2
    azk[0, 0] = 0.0
    az = np.fft.ifft2(azk).real

    x = delx * np.arange(nx)
    y = dely * np.arange(ny)
    return az + bx.mean() * y[:, None] - by.mean() * x[None, :]


def get_wk_spectrum(f, delt=1.0, delh=1.0):
    if f.ndim != 2:
        raise ValueError("Input must be a 2D array")
    if f.dtype == np.float32 or f.dtype == np.float64:
        # real
        Nt = f.shape[0]
        Nx = f.shape[1]
        P = np.abs(np.fft.fftshift(np.fft.rfft2(f, norm="ortho"), axes=(0,))) ** 2
        w = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nt, delt))
        k = 2 * np.pi * np.fft.rfftfreq(Nx, delh)
        W, K = np.broadcast_arrays(w[:, None], k[None, :])
        return P, W, K
    else:
        # complex
        Nt = f.shape[0]
        Nx = f.shape[1]
        P = np.abs(np.fft.fftshift(np.fft.fft2(f, norm="ortho"), axes=(0, 1))) ** 2
        w = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nt, delt))
        k = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(Nx, delh))
        W, K = np.broadcast_arrays(w[:, None], k[None, :])
        return P, W, K


def plot_wk_spectrum(P, W, K, filename, title, **kwargs):
    from matplotlib import pyplot as plt

    plt.figure()
    im = plt.pcolormesh(K, W, np.log10(P), shading="nearest")
    plt.colorbar(im)
    # xlim
    kmax = kwargs.get("kmax", 0.25 * K.max())
    kmin = kwargs.get("kmin", 0.25 * K.min())
    plt.xlim(kmin, kmax)
    plt.xlabel(r"$k$")
    # ylim
    wmax = kwargs.get("wmax", W.max())
    wmin = kwargs.get("wmin", W.min())
    plt.ylim(wmin, wmax)
    plt.ylabel(r"$\omega$")
    # clim
    cmax = kwargs.get("cmax", np.log10(P.max()))
    cmin = kwargs.get("cmin", cmax - 4)
    plt.clim(cmin, cmax)
    # save
    plt.title(title)
    plt.savefig(filename)
