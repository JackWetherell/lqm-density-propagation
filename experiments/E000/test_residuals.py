"""Tests for the residual metrics used in the E000 report."""

import numpy as np
import pytest

import residuals

DX = 0.2


def two_electrons_at(index: int) -> np.ndarray:
    """A two-electron density concentrated on one grid point, in bohr^-1."""
    n = np.zeros(79)
    n[index] = 2 / DX
    return n


def test_tv_is_zero_for_equal_and_one_for_disjoint_two_electron_densities():
    a, b = two_electrons_at(10), two_electrons_at(50)
    assert residuals.tv(a, a, DX) == pytest.approx(0.0, abs=1e-15)
    assert residuals.tv(a, b, DX) == pytest.approx(1.0, abs=1e-14)
    # Half the charge moved gives one half.
    assert residuals.tv(a, 0.5 * (a + b), DX) == pytest.approx(0.5, abs=1e-14)


def test_residual_table_pairs_each_sign_with_its_mirror():
    x = np.linspace(-7.8, 7.8, 79)
    signs = np.array([0, 1, -1])
    centred = np.exp(-(x**2))
    shifted = np.exp(-((x - 1.0) ** 2))
    scale = lambda n: 2 * n / (DX * n.sum())  # noqa: E731
    # One time sample per sign: symmetric, displaced right, displaced left.
    n = np.stack([scale(centred), scale(shifted), scale(shifted[::-1])])[:, None, :]
    table = residuals.residual_table(x, signs, n, n, n)
    np.testing.assert_allclose(table["tv_mirror"], 0.0, rtol=0, atol=1e-14)
    np.testing.assert_allclose(table["number_error"], 0.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(table["tv_vs_reference"], 0.0, rtol=0, atol=1e-15)
    assert table["first_moment_bohr"][1, 0] == pytest.approx(2.0, abs=1e-6)
    assert table["first_moment_bohr"][2, 0] == pytest.approx(-2.0, abs=1e-6)
