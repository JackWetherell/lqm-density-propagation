"""Tests of the density distance against values worked out by hand from the brief."""

import numpy as np
import pytest

from distance import density_distance


def test_disjoint_unit_densities_are_at_distance_one():
    dx = 0.2
    a = np.array([1 / dx, 0.0, 0.0, 0.0])
    b = np.array([0.0, 0.0, 1 / dx, 0.0])
    assert density_distance(a, b, dx, 1) == pytest.approx(1.0, abs=1e-15)
    assert density_distance(2 * a, 2 * b, dx, 2) == pytest.approx(1.0, abs=1e-15)


def test_value_by_hand_and_symmetry():
    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.5, 2.0, 1.0])
    # 0.1 * (0.5 + 0 + 2) / (2 * 2) = 0.0625
    assert density_distance(a, b, 0.1, 2) == pytest.approx(0.0625, abs=1e-16)
    assert density_distance(a, b, 0.1, 2) == density_distance(b, a, 0.1, 2)
    assert density_distance(a, a, 0.1, 2) == 0.0


def test_acts_along_the_last_axis_and_broadcasts_a_reference_frame():
    frames = np.array([[1.0, 1.0], [1.0, 3.0], [0.0, 1.0]])
    d = density_distance(frames, frames[0], 0.5, 1)
    assert d.shape == (3,)
    np.testing.assert_allclose(d, [0.0, 0.5, 0.25], rtol=0, atol=1e-16)


def test_rejects_a_non_positive_electron_count():
    with pytest.raises(ValueError):
        density_distance(np.ones(3), np.ones(3), 0.2, 0)
