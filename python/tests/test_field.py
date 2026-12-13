import numpy as np
import pytest

from picnix.field import get_vector_potential2d


def make_grid(nx, ny, lx, ly):
    delx = lx / nx
    dely = ly / ny
    x = delx * (np.arange(nx) + 0.5)
    y = dely * (np.arange(ny) + 0.5)
    X, Y = np.meshgrid(x, y)
    return X, Y, delx, dely


def assert_equal_up_to_constant(a, b, atol):
    diff = a - b
    assert np.abs(diff - diff.mean()).max() < atol


def test_vector_potential2d_periodic_field():
    # A_z = sin(2 pi x / lx) cos(4 pi y / ly)
    lx, ly = 1.0, 1.5
    X, Y, delx, dely = make_grid(32, 24, lx, ly)
    kx, ky = 2 * np.pi / lx, 4 * np.pi / ly
    az = np.sin(kx * X) * np.cos(ky * Y)
    bx = -ky * np.sin(kx * X) * np.sin(ky * Y)
    by = -kx * np.cos(kx * X) * np.cos(ky * Y)

    result = get_vector_potential2d(bx, by, delx, dely)

    assert result.shape == az.shape
    assert np.abs(result.mean()) < 1.0e-12
    assert_equal_up_to_constant(result, az, 1.0e-12)


def test_vector_potential2d_uniform_field():
    # A_z = sin(2 pi x) sin(2 pi y) + 0.3 y - 0.2 x
    X, Y, delx, dely = make_grid(16, 16, 1.0, 1.0)
    k = 2 * np.pi
    az = np.sin(k * X) * np.sin(k * Y) + 0.3 * Y - 0.2 * X
    bx = k * np.sin(k * X) * np.cos(k * Y) + 0.3
    by = -k * np.cos(k * X) * np.sin(k * Y) + 0.2

    result = get_vector_potential2d(bx, by, delx, dely)

    assert_equal_up_to_constant(result, az, 1.0e-12)


def test_vector_potential2d_discards_divergent_part():
    # a gradient field (bx, by) = grad(phi) has no vector potential
    X, Y, delx, dely = make_grid(16, 16, 1.0, 1.0)
    k = 2 * np.pi
    bx = k * np.cos(k * X) * np.cos(k * Y)
    by = -k * np.sin(k * X) * np.sin(k * Y)

    result = get_vector_potential2d(bx, by, delx, dely)

    assert np.abs(result).max() < 1.0e-12


def test_vector_potential2d_rejects_bad_shapes():
    with pytest.raises(ValueError):
        get_vector_potential2d(np.zeros((4, 4)), np.zeros((4, 5)))
    with pytest.raises(ValueError):
        get_vector_potential2d(np.zeros(4), np.zeros(4))
