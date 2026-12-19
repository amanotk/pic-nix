#!/usr/bin/env python
# -*- coding: utf-8 -*-

import numpy as np
import pytest

from picnix import moment

# row and column of each component xx, yy, zz, xy, yz, zx
ROW = (0, 1, 2, 0, 1, 2)
COLUMN = (0, 1, 2, 1, 2, 0)


def drifting_particles(num_particles=200, seed=1):
    """non-relativistic particles of mass m with a drift; returns m, v"""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(num_particles, 3)) * [0.1, 0.2, 0.3] + [0.5, -0.2, 0.1]
    m = rng.uniform(0.5, 1.5, size=num_particles)
    return m, v


def test_bulk_velocity_and_pressure_of_particles():
    m, v = drifting_particles()
    rho = m.sum()
    flux = (m[:, None] * v).sum(axis=0)
    momflux = np.array([(m * v[:, i] * v[:, j]).sum() for i, j in zip(ROW, COLUMN)])
    massflux = np.concatenate([[rho], flux])

    velocity = flux / rho
    expected = np.array(
        [
            (m * (v[:, i] - velocity[i]) * (v[:, j] - velocity[j])).sum()
            for i, j in zip(ROW, COLUMN)
        ]
    )
    np.testing.assert_allclose(moment.bulk_velocity(massflux), velocity)
    np.testing.assert_allclose(moment.pressure(massflux, momflux), expected, atol=1e-13)


def test_leading_axes_are_kept():
    massflux = np.arange(1.0, 1.0 + 2 * 3 * 4).reshape(2, 3, 4)
    momflux = np.ones((2, 3, 6))

    assert moment.bulk_velocity(massflux).shape == (2, 3, 3)
    assert moment.pressure(massflux, momflux).shape == (2, 3, 6)
    np.testing.assert_allclose(
        moment.bulk_velocity(massflux)[1, 2], massflux[1, 2, 1:4] / massflux[1, 2, 0]
    )


def test_zero_density_gives_nan_without_warning():
    massflux = np.zeros(4)
    with np.errstate(all="raise"):
        assert np.all(np.isnan(moment.bulk_velocity(massflux)))
        assert np.all(np.isnan(moment.pressure(massflux, np.zeros(6))))


def test_momentum_flux_is_the_spatial_part_of_the_pic_tensor():
    # PIC order: tt, xx, yy, zz, tx, ty, tz, xy, yz, zx
    emtensor = np.arange(10.0) + 100.0 * np.arange(3)[:, None]
    result = moment.momentum_flux(emtensor)

    np.testing.assert_array_equal(result[1], [101, 102, 103, 107, 108, 109])
    result[0, 0] = -1.0
    assert emtensor[0, 1] == 1.0


@pytest.mark.parametrize("seed", [1, 2])
def test_pic_moments_of_slow_particles_give_the_pressure(seed):
    # moments as PIC deposits them, with u = gamma v
    c = 1.0e3
    m, v = drifting_particles(seed=seed)
    gamma = 1.0 / np.sqrt(1.0 - (v**2).sum(axis=1) / c**2)
    u = gamma[:, None] * v
    massflux = np.concatenate([[m.sum()], (m[:, None] * v).sum(axis=0)])
    emtensor = np.zeros(10)
    emtensor[0] = (m * gamma * c).sum()
    for k, (i, j) in zip((1, 2, 3, 7, 8, 9), zip(ROW, COLUMN)):
        emtensor[k] = (m * u[:, i] * u[:, j] / gamma).sum()
    emtensor[4:7] = (m[:, None] * u).sum(axis=0)

    # the spatial part is sum m gamma v v, which differs from sum m v v by O(v^2 / c^2)
    spatial = np.array(
        [(m * gamma * v[:, i] * v[:, j]).sum() for i, j in zip(ROW, COLUMN)]
    )
    np.testing.assert_allclose(moment.momentum_flux(emtensor), spatial, rtol=1.0e-14)
    momflux = np.array([(m * v[:, i] * v[:, j]).sum() for i, j in zip(ROW, COLUMN)])
    np.testing.assert_allclose(
        moment.pressure(massflux, moment.momentum_flux(emtensor)),
        moment.pressure(massflux, momflux),
        atol=1.0e-5 * np.abs(momflux).max(),
    )
