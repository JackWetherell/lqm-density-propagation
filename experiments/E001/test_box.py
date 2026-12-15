"""Tests of the box comparisons (box.py), each with an input that must fail."""

from __future__ import annotations

import numpy as np
import pytest

import box
import observables

DX = 0.2


def grid(n_points: int) -> np.ndarray:
    return (np.arange(n_points) - (n_points - 1) / 2) * DX


def densities(frames: int, n_points: int, n_electrons: int, seed: int) -> np.ndarray:
    """Random non-negative densities, each frame holding exactly `n_electrons`."""
    values = np.random.default_rng(seed).random((frames, n_points)) + 0.01
    return n_electrons * values / (DX * values.sum(axis=1, keepdims=True))


# ------------------------------------------------------------------------------------------
# Nesting and extension
# ------------------------------------------------------------------------------------------

def test_padding_counts_the_sites_beyond_each_end():
    assert box.padding(grid(128), grid(168)) == 20
    assert box.padding(grid(128), grid(208)) == 40
    assert box.padding(grid(208), grid(408)) == 100
    assert box.padding(grid(128), grid(128)) == 0


@pytest.mark.parametrize("small, large, reason", [
    (grid(168), grid(128), "not the central block"),          # swapped box labels
    (grid(128), grid(169), "not the central block"),          # cannot be centred
    (grid(128) + DX, grid(168), "shared points differ"),      # shifted by one site
    (grid(128) * 1.01, grid(168), "shared points differ"),    # another spacing
])
def test_padding_refuses_grids_that_are_not_nested(small, large, reason):
    with pytest.raises(ValueError, match=reason):
        box.padding(small, large)


def test_zero_extend_keeps_the_values_and_adds_nothing():
    values = np.arange(12.0).reshape(3, 4)
    extended = box.zero_extend(values, 2)
    assert extended.shape == (3, 8)
    np.testing.assert_array_equal(extended[:, 2:6], values)
    assert extended[:, :2].sum() == 0 and extended[:, 6:].sum() == 0
    with pytest.raises(ValueError):
        box.zero_extend(values, -1)


# ------------------------------------------------------------------------------------------
# Distance, crossings and the response ratio
# ------------------------------------------------------------------------------------------

def test_pair_distance_counts_outside_mass_in_full():
    small = densities(5, 16, 2, seed=1)
    large = box.zero_extend(small, 4)
    large[:, 0] = 0.03          # mass 0.006 electrons beyond the smaller walls, inside unchanged
    d = box.pair_distance(small, large, 4, DX, 2)
    np.testing.assert_allclose(d, 0.03 * DX / (2 * 2), rtol=1e-12)
    np.testing.assert_allclose(box.outside_mass(large, 4, DX), 0.03 * DX, rtol=1e-12)


def test_pair_distance_of_a_shifted_extension_is_large():
    """An extension displaced by one site is caught at frame 0, long before any limit."""
    small = np.exp(-(grid(64) / 1.5) ** 2)[None, :]
    small = small / (DX * small.sum())
    aligned = box.zero_extend(small, 8)
    shifted = np.roll(aligned, 1, axis=1)
    assert box.pair_distance(small, aligned, 8, DX, 1)[0] == 0
    assert box.pair_distance(small, shifted, 8, DX, 1)[0] > 1e-2


def test_pair_distance_refuses_runs_of_different_length_or_width():
    small, large = densities(6, 16, 1, seed=2), densities(6, 24, 1, seed=3)
    with pytest.raises(ValueError, match="equal frames"):
        box.pair_distance(small[1:], large, 4, DX, 1)      # a one-frame misalignment
    with pytest.raises(ValueError, match="do not make"):
        box.pair_distance(small, large, 3, DX, 1)


def test_first_crossing_is_strict_and_reports_frame_and_time():
    t = np.arange(6) * 0.05
    d = np.array([0.0, 1e-7, 1e-6, 2e-6, 5e-5, 2e-4])
    assert box.first_crossing(d, t, 1e-6) == (3, pytest.approx(0.15))
    assert box.first_crossing(d, t, 1e-4) == (5, pytest.approx(0.25))
    assert box.first_crossing(d, t, 1e-3) == (None, None)


def test_first_crossing_moves_by_one_frame_when_a_run_is_shifted_by_one():
    t = np.arange(8) * 0.05
    d = np.array([0, 0, 0, 3e-6, 4e-6, 5e-6, 6e-6, 7e-6])
    step, _ = box.first_crossing(d, t, 1e-6)
    late, _ = box.first_crossing(np.concatenate([[0.0], d[:-1]]), t, 1e-6)
    assert (step, late) == (3, 4)


def test_first_crossing_treats_an_unmeasured_distance_as_a_crossing():
    t = np.arange(4) * 0.05
    assert box.first_crossing(np.array([0.0, np.nan, 0.0, 0.0]), t, 1e-6)[0] == 1
    with pytest.raises(ValueError):
        box.first_crossing(np.zeros(3), t, 1e-6)


def test_response_ratio_matches_a_hand_calculation():
    small = np.zeros((3, 4))
    small[1], small[2] = [0, 1, -1, 0], [0, 2, -2, 0]          # sum |dn_a| = 6
    large = box.zero_extend(small, 1)
    assert box.response_ratio(small, large, 1) == 0
    large[2, 0] += 0.5                                           # response the small box lacks
    large[1, 2] += 0.25                                          # and a change inside it
    assert box.response_ratio(small, large, 1) == pytest.approx(0.75 / 6)
    assert np.isnan(box.response_ratio(np.ones((3, 4)), np.ones((3, 6)), 1))


def test_largest_pointwise_and_first_moment_locate_a_planted_difference():
    x, t = grid(24), np.arange(4) * 0.05
    small = densities(4, 16, 1, seed=4)
    large = box.zero_extend(small, 4)
    large[2, 20] += 0.125
    found = box.largest_pointwise(small, large, 4, x, t)
    assert found == {"value_per_bohr": pytest.approx(0.125), "step": 2,
                     "time_au": pytest.approx(0.10), "x_bohr": pytest.approx(x[20])}
    moment = box.first_moment_difference(small, large, 4, x, DX)
    np.testing.assert_allclose(moment, [0, 0, 0.125 * DX * x[20], 0], atol=1e-15)


# ------------------------------------------------------------------------------------------
# The two exact relations
# ------------------------------------------------------------------------------------------

def test_triangle_inequality_holds_for_any_three_nested_densities():
    a, b, c = densities(40, 16, 2, seed=5), densities(40, 24, 2, seed=6), densities(40, 32, 2, seed=7)
    d_ab = box.pair_distance(a, b, 4, DX, 2)
    d_bc = box.pair_distance(b, c, 4, DX, 2)
    d_ac = box.pair_distance(a, c, 8, DX, 2)
    assert box.triangle_excess(d_ab, d_bc, d_ac).max() <= box.EXACT_SLACK


def test_triangle_inequality_exposes_a_comparison_made_with_the_wrong_box():
    """If the middle box is compared with itself by mistake, the direct distance has no cover."""
    a, b, c = densities(40, 16, 2, seed=5), densities(40, 24, 2, seed=6), densities(40, 32, 2, seed=7)
    d_bc = box.pair_distance(b, c, 4, DX, 2)
    d_ac = box.pair_distance(a, c, 8, DX, 2)
    d_bb = box.pair_distance(b, b, 0, DX, 2)                     # labelled as a|b
    assert box.triangle_excess(d_bb, d_bc, d_ac).max() > 1e-3


def test_mass_bound_holds_whatever_the_number_error():
    small, large = densities(30, 16, 2, seed=8), densities(30, 24, 2, seed=9)
    large[10:] *= 1.001                                          # number not conserved in b
    d = box.pair_distance(small, large, 4, DX, 2)
    assert box.mass_bound_deficit(d, small, large, 4, DX, 2).max() <= box.EXACT_SLACK


def test_mass_bound_exposes_a_distance_computed_for_the_wrong_electron_count():
    small = densities(5, 16, 2, seed=10)
    large = box.zero_extend(small, 4)
    large[:, -1] = 0.05                                          # only the outside mass differs
    right = box.pair_distance(small, large, 4, DX, 2)
    halved = box.pair_distance(small, large, 4, DX, 4)           # N doubled by mistake
    assert box.mass_bound_deficit(right, small, large, 4, DX, 2).max() <= box.EXACT_SLACK
    assert box.mass_bound_deficit(halved, small, large, 4, DX, 2).min() > 1e-4


# ------------------------------------------------------------------------------------------
# Mass beyond a radius and flux through a surface, on a wave packet that reflects off a wall
# ------------------------------------------------------------------------------------------

WALL_INNER = 4.1      # a site of the 80-point grid, whose own walls are at ±8.1 bohr


def wave_packet(momentum: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Propagate a free Gaussian packet exactly on an 80-point lattice. Reduced arrays only."""
    x, t = grid(80), np.arange(401) * 0.02
    kinetic = (np.diag(np.full(80, 1 / DX**2)) - np.diag(np.full(79, 0.5 / DX**2), 1)
               - np.diag(np.full(79, 0.5 / DX**2), -1))
    energy, vectors = np.linalg.eigh(kinetic)
    psi0 = np.exp(-(x**2) / 2 + 1j * momentum * x)
    psi0 /= np.sqrt(DX * (np.abs(psi0) ** 2).sum())
    psi_t = (np.exp(-1j * np.outer(t, energy)) * (vectors.T @ psi0)) @ vectors.T
    return x, t, observables.reduce(psi_t, x, "1e")


@pytest.mark.parametrize("momentum", [2.0, -2.0])
def test_outward_flux_integrates_to_the_mass_beyond_the_surface(momentum):
    x, t, reduced = wave_packet(momentum)
    beyond = box.mass_beyond(reduced["n"], x, WALL_INNER)
    net = box.cumulative(box.outward_flux(reduced["j_link"], x, WALL_INNER), t)
    assert beyond.max() > 0.8                                   # most of the packet leaves
    np.testing.assert_allclose(net, beyond - beyond[0], atol=2e-3)


def test_surface_links_point_at_the_wall_sites_and_refuse_a_radius_off_the_grid():
    x = grid(80)
    left, right = box.surface_links(x, WALL_INNER)
    assert x[left] == pytest.approx(-WALL_INNER) and x[right + 1] == pytest.approx(WALL_INNER)
    with pytest.raises(ValueError, match="not sites"):
        box.surface_links(x, 4.0)


def test_mass_beyond_includes_the_site_at_the_radius():
    x = grid(80)
    n = np.zeros((1, 80))
    n[0, np.argmin(np.abs(x - WALL_INNER))] = 1.0
    n[0, np.argmin(np.abs(x - WALL_INNER)) - 1] = 3.0
    assert box.mass_beyond(n, x, WALL_INNER)[0] == pytest.approx(DX)
    assert box.arrival_time(n, x, np.zeros(1), WALL_INNER, 0.5) is None
    assert box.arrival_time(n, x, np.array([0.25]), WALL_INNER, 0.1) == pytest.approx(0.25)


# ------------------------------------------------------------------------------------------
# The reference certificate
# ------------------------------------------------------------------------------------------

def test_restricted_distance_sums_the_inner_grid_only():
    inner = densities(4, 16, 2, seed=11)
    reference, certifier = box.zero_extend(inner, 4), box.zero_extend(inner, 12)
    reference[:, 0], certifier[:, 3] = 0.7, 0.9          # mass beyond the inner walls only
    assert box.restricted_distance(reference, certifier, 4, 12, DX, 2).max() == 0
    certifier[2, 12 + 5] += 0.25                         # one site inside the inner grid
    np.testing.assert_allclose(box.restricted_distance(reference, certifier, 4, 12, DX, 2),
                               [0, 0, 0.25 * DX / 4, 0], atol=1e-15)


def test_restricted_distance_refuses_boxes_without_a_common_inner_grid():
    reference, certifier = densities(4, 24, 1, seed=12), densities(4, 40, 1, seed=13)
    with pytest.raises(ValueError, match="share one inner grid"):
        box.restricted_distance(reference, certifier, 4, 11, DX, 1)   # paddings off by one
    with pytest.raises(ValueError, match="equal frames"):
        box.restricted_distance(reference[1:], certifier, 4, 12, DX, 1)
    with pytest.raises(ValueError, match="negative"):
        box.restricted_distance(reference, certifier, -1, 12, DX, 1)


def test_certificate_bound_covers_the_difference_of_the_two_distances():
    """The inequality of protocol section 5, on random densities that conserve number."""
    candidate = densities(60, 16, 2, seed=14)
    reference, certifier = densities(60, 24, 2, seed=15), densities(60, 40, 2, seed=16)
    to_reference = box.pair_distance(candidate, reference, 4, DX, 2)
    to_certifier = box.pair_distance(candidate, certifier, 12, DX, 2)
    bound = box.certificate_bound(reference, certifier, 4, 12, DX, 2)
    assert (np.abs(to_reference - to_certifier) - bound).max() <= box.EXACT_SLACK
    assert bound.min() > 0.01                            # the test is not passing on zeros


def test_certificate_bound_is_not_a_bound_when_the_wrong_inner_grid_is_used():
    """Summing over the reference's whole grid instead of the candidate's is a different claim:
    it stays a bound, but one that mass far outside the candidate inflates."""
    candidate = densities(5, 16, 1, seed=17)
    reference, certifier = box.zero_extend(candidate, 4), box.zero_extend(candidate, 12)
    certifier[:, 12 - 2] += 0.4                          # mass inside R, outside the candidate
    reference[:, 0] += 0.4                               # the same mass elsewhere: equal numbers
    assert box.certificate_bound(reference, certifier, 4, 12, DX, 1).max() <= box.EXACT_SLACK
    assert box.certificate_bound(reference, certifier, 0, 8, DX, 1).max() > 0.01


def test_certificate_bound_carries_the_number_gap_as_its_slack():
    candidate = densities(20, 16, 2, seed=18)
    reference, certifier = densities(20, 24, 2, seed=19), densities(20, 40, 2, seed=20)
    certifier *= 1.0005                                  # the certifier holds 0.001 electrons more
    to_reference = box.pair_distance(candidate, reference, 4, DX, 2)
    to_certifier = box.pair_distance(candidate, certifier, 12, DX, 2)
    bound = box.certificate_bound(reference, certifier, 4, 12, DX, 2)
    twice = 2 * box.restricted_distance(reference, certifier, 4, 12, DX, 2)
    np.testing.assert_allclose(bound - twice, 0.001 / 4, rtol=1e-9)
    assert (np.abs(to_reference - to_certifier) - bound).max() <= box.EXACT_SLACK


def test_first_return_time_is_the_round_trip_at_the_fastest_lattice_speed():
    # From within ±12.9 to ±80.9 and back inside ±20.9: 2 * 80.9 - 20.9 - 12.9 = 128 bohr at 5 per a.u.
    assert box.first_return_time(80.9, 20.9, 12.9, 0.2) == pytest.approx(25.6)
    assert box.first_return_time(80.9, 12.9, 12.9, 0.2) == pytest.approx(27.2)
    assert box.first_return_time(40.9, 20.9, 12.9, 0.2) == pytest.approx(9.6)
    with pytest.raises(ValueError):
        box.first_return_time(10.0, 20.9, 12.9, 0.2)


def test_return_bound_is_twice_the_square_root_of_the_mass_per_electron():
    assert box.return_bound(2.5e-9, 1) == pytest.approx(1e-4)
    assert box.return_bound(2.5e-13 * 2, 2) == pytest.approx(1e-6)
    assert box.return_bound(-1e-20, 1) == 0


def test_certificate_lapses_at_a_tenth_of_the_level():
    t = np.arange(6) * 0.05
    bound = np.array([0.0, 5e-9, 9e-8, 2e-7, 9e-6, 2e-5])
    assert box.certificate_lapse(bound, t, 1e-6) == (3, pytest.approx(0.15))
    assert box.certificate_lapse(bound, t, 1e-4) == (5, pytest.approx(0.25))
    assert box.certificate_lapse(bound[:3], t[:3], 1e-6) == (None, None)
    assert box.CERTIFICATE_MARGIN == 0.1


def test_cumulative_is_the_trapezoid_rule_and_refuses_mismatched_arrays():
    t = np.array([0.0, 1.0, 3.0])
    np.testing.assert_allclose(box.cumulative(np.array([1.0, 3.0, 3.0]), t), [0.0, 2.0, 8.0])
    with pytest.raises(ValueError):
        box.cumulative(np.ones(2), t)
