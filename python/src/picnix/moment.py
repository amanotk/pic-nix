#!/usr/bin/env python
# -*- coding: utf-8 -*-

r"""Quantities derived from the kinetic moments read by ``picnix.pic.Run`` and
``picnix.hybrid.Run``.

The readers return raw moments in the simulation frame:

- ``massflux`` ``(..., 4)``: the mass density and the mass flux (momentum density),
  $`(\rho, \rho V_x, \rho V_y, \rho V_z)`$;
- ``momflux`` ``(..., 6)``: the momentum flux $`\sum m v_i v_j`$ (Hybrid) in the order
  xx, yy, zz, xy, yz, zx;
- ``emtensor`` ``(..., 10)``: the energy-momentum tensor (PIC) in the order tt, xx, yy,
  zz, tx, ty, tz, xy, yz, zx, where the components with a time index are divided by c.

The leading axes are arbitrary (for example ``(Nz, Ny, Nx, Ns)``), so the functions
apply to every species at once.
"""

import numpy as np

#: the components of ``emtensor`` that form its spatial part, ordered as ``momflux``
EMTENSOR_SPATIAL = (1, 2, 3, 7, 8, 9)

# row and column of each component xx, yy, zz, xy, yz, zx
_ROW = (0, 1, 2, 0, 1, 2)
_COLUMN = (0, 1, 2, 1, 2, 0)


def bulk_velocity(massflux):
    r"""bulk velocity $`V = (\rho V) / \rho`$ of shape ``(..., 3)``

    The result is NaN where the mass density is zero.
    """
    massflux = np.asarray(massflux)
    with np.errstate(divide="ignore", invalid="ignore"):
        return massflux[..., 1:4] / massflux[..., 0:1]


def momentum_flux(emtensor):
    r"""momentum flux: the spatial part of the energy-momentum tensor ``emtensor`` (PIC)

    The result has the shape ``(..., 6)`` and the order xx, yy, zz, xy, yz, zx of
    ``momflux`` of the Hybrid reader. For particles of mass m, four-velocity u and
    Lorentz factor $`\gamma`$, the components are $`\sum m u_i u_j / \gamma`$. The
    result is a copy.
    """
    return np.asarray(emtensor)[..., EMTENSOR_SPATIAL]


def pressure(massflux, momflux):
    r"""non-relativistic pressure tensor of shape ``(..., 6)`` (xx, yy, zz, xy, yz, zx)

    $`P_{ij} = \Pi_{ij} - \rho V_i V_j`$, where $`\Pi`$ is the momentum flux
    ``momflux`` and $`\rho V`$ the mass flux of ``massflux``. For PIC, pass
    ``momentum_flux(emtensor)``; the result is the pressure only for non-relativistic
    species. It is NaN where the mass density is zero.
    """
    massflux = np.asarray(massflux)
    momflux = np.asarray(momflux)
    flux = massflux[..., 1:4]
    with np.errstate(divide="ignore", invalid="ignore"):
        bulk = flux[..., _ROW] * flux[..., _COLUMN] / massflux[..., 0:1]
    return momflux - bulk
