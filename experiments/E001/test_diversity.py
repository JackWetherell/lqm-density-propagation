"""Tests of the diversity measures, on synthetic arrays whose answers are known.

Every expected value is worked out here from the definitions in the task and in the docstring
of diversity.py: singular values that are planted, examples whose inner products can be
counted by hand, responses that are linear by construction. Each check is a function that is
run twice, on the array it must accept and on a deliberately broken one it must reject.

No solver output is read. Atomic units as in diversity.py.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction

import numpy as np
import pytest

import diversity
import windows

DT_AU = 0.05


def orthonormal(rows: int, columns: int, seed: int) -> np.ndarray:
    """Return a (rows, columns) array with orthonormal columns."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((rows, columns)))
    return q


def planted_response(squared_weights, n_intervals: int = 30, n_points: int = 12) -> np.ndarray:
    """Return dn of shape (K + 1, G) with row 0 zero and singular values sqrt(squared_weights)."""
    m = len(squared_weights)
    in_time = np.vstack([np.zeros((1, m)), orthonormal(n_intervals, m, seed=1)])
    in_space = orthonormal(n_points, m, seed=2)
    return in_time @ np.diag(np.sqrt(squared_weights)) @ in_space.T


# --- 1. modes per trajectory ---------------------------------------------------------------------

PLANTED = (0.9, 0.09, 0.009, 0.001)  # cumulative 0.9, 0.99, 0.999, 1.0


def assert_planted_modes(dn: np.ndarray) -> None:
    """Two modes hold 99 %, four hold 99.99 %, and the participation ratio is 1 / sum w^2."""
    counts = diversity.mode_counts(dn)
    assert counts["modes_99"] == 2, "modes at 99 %"
    assert counts["modes_9999"] == 4, "modes at 99.99 %"
    by_hand = 1.0 / (0.81 + 0.0081 + 0.000081 + 0.000001)
    assert counts["participation_ratio"] == pytest.approx(by_hand, rel=1e-12), "participation"


def test_mode_counts_of_planted_singular_values():
    dn = planted_response(PLANTED)
    weights = diversity.mode_weights(dn)
    assert weights.shape == (12,)  # min(K + 1, G) singular values, four of them planted
    np.testing.assert_allclose(weights[:4], PLANTED, rtol=1e-12)
    assert weights[4:].max() < 1e-24
    assert_planted_modes(dn)
    # The same through a density: n0 + dn with any n0.
    n = 3.0 + np.arange(12.0) + dn
    assert_planted_modes(diversity.induced_response(n))


@pytest.mark.parametrize("broken, what", [
    ((0.9, 0.0, 0.009, 0.001), "modes at 99"),         # the second mode removed
    ((0.9, 0.09, 0.009, 0.0), "modes at 99.99"),       # the weakest mode removed
    ((0.5, 0.49, 0.009, 0.001), "participation"),      # same counts, other spectrum
])
def test_planted_mode_check_rejects_another_spectrum(broken, what):
    weights = np.array(broken) / sum(broken)
    with pytest.raises(AssertionError, match=what):
        assert_planted_modes(planted_response(weights))


@pytest.mark.parametrize("m", [1, 3, 5])
def test_equal_modes_have_a_participation_ratio_of_m(m):
    counts = diversity.mode_counts(planted_response([1.0] * m))
    assert counts["participation_ratio"] == pytest.approx(m, rel=1e-12)
    assert counts["modes_99"] == counts["modes_9999"] == m


def test_participation_ratio_by_hand():
    # Weights need not be shares: (2 + 2)^2 / (4 + 4) = 2 and (3 + 1)^2 / (9 + 1) = 1.6.
    assert diversity.participation_ratio(np.array([2.0, 2.0])) == 2.0
    assert diversity.participation_ratio(np.array([3.0, 1.0])) == 1.6
    assert diversity.participation_ratio(np.array([5.0, 0.0, 0.0])) == 1.0
    for bad in ([], [1.0, -1.0], [0.0, 0.0]):
        with pytest.raises(ValueError):
            diversity.participation_ratio(np.array(bad))


def test_a_frozen_response_has_no_modes():
    with pytest.raises(ValueError, match="identically zero"):
        diversity.mode_counts(np.zeros((5, 4)))
    with pytest.raises(ValueError, match="identically zero"):
        diversity.mode_weights(diversity.induced_response(np.ones((5, 4))))


def test_modes_for_weight_by_hand():
    weights = np.array([0.5, 0.25, 0.25])
    assert diversity.modes_for_weight(weights, 0.5) == 1
    assert diversity.modes_for_weight(weights, 0.75) == 2
    assert diversity.modes_for_weight(weights, 0.76) == 3
    assert diversity.modes_for_weight(weights, 1.0) == 3
    # A cumulative weight that equals the share only to rounding has reached it.
    tenths = np.array([0.7, 0.1, 0.1, 0.1])
    assert np.cumsum(tenths)[2] != 0.9  # 0.7 + 0.1 + 0.1 is 0.8999999999999999
    assert diversity.modes_for_weight(tenths, 0.9) == 3


@pytest.mark.parametrize("weights, share", [
    ([0.25, 0.5, 0.25], 0.5),   # not largest first
    ([0.5, 0.25], 0.5),         # do not sum to one
    ([0.5, 0.5], 0.0), ([0.5, 0.5], 1.5), ([], 0.5),
])
def test_modes_for_weight_refuses_what_is_not_a_spectrum(weights, share):
    with pytest.raises(ValueError):
        diversity.modes_for_weight(np.array(weights), share)


def test_induced_response_subtracts_the_first_frame_only():
    n = np.array([[1.0, 2.0], [1.5, 2.5], [0.0, 4.0]])
    np.testing.assert_array_equal(diversity.induced_response(n), [[0, 0], [0.5, 0.5], [-1, 2]])
    with pytest.raises(ValueError, match="two frames"):
        diversity.induced_response(n[:1])
    with pytest.raises(ValueError, match="not finite"):
        diversity.induced_response(np.array([[1.0, np.nan], [1.0, 2.0]]))


# --- 2. redundancy in time -----------------------------------------------------------------------

K, G = 40, 40
HISTORY, HORIZON = 8, 8
N_STARTS = K - HORIZON + 1  # 33 starts, k = 0 ... 32
U_ANY = np.zeros((K, G))
U_ANY[:4] = np.linspace(-1.0, 1.0, G)


def marker_density(n_intervals: int = K, n_points: int = 3) -> np.ndarray:
    """n[j, g] = j^2 + g, so that every row names its frame."""
    return np.arange(n_intervals + 1.0)[:, None] ** 2 + np.arange(float(n_points))


def assert_examples_follow_the_contract(examples: np.ndarray, history: int, horizon: int,
                                        n_intervals: int = K, n_points: int = 3) -> None:
    """Example k holds frames k - history + 1 ... k + horizon of j^2, zero before frame 0."""
    assert examples.shape == (n_intervals - horizon + 1, (history + horizon) * n_points)
    for k in range(n_intervals - horizon + 1):
        frames = np.arange(k - history + 1, k + horizon + 1)
        by_hand = np.repeat(np.where(frames >= 0, frames, 0) ** 2.0, n_points)
        assert np.array_equal(examples[k], by_hand), f"example {k}"


@pytest.mark.parametrize("history, horizon", [(8, 8), (1, 1), (2, 5), (8, 1)])
def test_examples_are_the_windows_and_targets_of_the_contract(history, horizon):
    n = marker_density()
    examples = diversity.example_vectors(n, U_ANY[:, :3], dt_au=DT_AU, history=history,
                                         horizon=horizon)
    assert_examples_follow_the_contract(examples, history, horizon)
    # Written out once: start 3 of the eight-in, eight-out scheme sees frames -4 ... 11.
    if (history, horizon) == (8, 8):
        np.testing.assert_array_equal(
            examples[3].reshape(16, 3)[:, 0],
            [0, 0, 0, 0, 0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121])


def test_example_check_rejects_misbuilt_examples():
    n = marker_density()
    good = diversity.example_vectors(n, U_ANY[:, :3], dt_au=DT_AU)
    one_start_late = np.roll(good, -1, axis=0)
    targets_from_k = diversity.example_vectors(n, U_ANY[:, :3], dt_au=DT_AU, history=7,
                                               horizon=9)[:N_STARTS - 1]
    n0_kept = good + np.tile(n[0], 16)
    for broken in (one_start_late, n0_kept):
        with pytest.raises(AssertionError, match="example"):
            assert_examples_follow_the_contract(broken, 8, 8)
    with pytest.raises(AssertionError):
        assert_examples_follow_the_contract(targets_from_k, 8, 8)


def test_examples_need_a_whole_trajectory():
    n = marker_density()
    with pytest.raises(ValueError, match="K \\+ 1"):
        diversity.example_vectors(n[:-1], U_ANY[:, :3], dt_au=DT_AU)
    with pytest.raises(ValueError, match="no example"):
        diversity.example_vectors(n[:5], U_ANY[:4, :3], dt_au=DT_AU)


def orthogonal_frames() -> np.ndarray:
    """A density whose response at frame t >= 1 is one unit spike at grid point t - 1.

    No two frames overlap, so no two examples do: example k holds the frames
    max(1, k - 7) ... k + 8, that is c[k] = min(16, k + 8) unit rows, and the Gram matrix is
    diag(c).
    """
    n = np.ones((K + 1, G))
    n[np.arange(1, K + 1), np.arange(K)] += 1.0
    return n


# c = 8, 9, ..., 15 for k = 0 ... 7 and 16 for the other 25 starts.
C = [min(16, k + 8) for k in range(N_STARTS)]
assert sum(C) == 492 and sum(c * c for c in C) == 7500


def assert_orthogonal_frames_values(result: dict) -> None:
    assert result["n_starts"] == 33
    assert result["n_disjoint_targets"] == 5   # starts 0, 8, 16, 24, 32
    assert result["n_disjoint_blocks"] == 3    # starts 0, 16, 32
    # 1 + 2 * 39 changed elements over 40 unit frames.
    assert result["frame_step_ratio"] == pytest.approx(79 / 40, rel=1e-12), "frame step"
    # Each pair of examples differs in c[k] + c[k + 1] elements: 2 * 492 - 8 - 16 = 960,
    # against sum_{k >= 1} c[k] = 484.
    assert result["example_step_ratio"] == pytest.approx(960 / 484, rel=1e-12), "example step"
    assert result["consecutive_cosine"] == pytest.approx(0.0, abs=1e-12), "cosine"
    assert result["decorrelation_lag"] == 1
    assert result["n_effective"] == pytest.approx(492**2 / 7500, rel=1e-12), "n_effective"
    assert result["redundancy_factor"] == pytest.approx(33 * 7500 / 492**2, rel=1e-12)
    # The smallest weight is 8 / 492 = 1.6 %, more than the 1 % that may be left out.
    assert result["example_modes_99"] == result["example_modes_9999"] == 33


def test_orthogonal_frames_give_independent_examples():
    result = diversity.time_redundancy(orthogonal_frames(), U_ANY, dt_au=DT_AU)
    assert_orthogonal_frames_values(result)


def test_orthogonal_frames_check_rejects_other_trajectories_and_schemes():
    n = orthogonal_frames()
    half_speed = np.repeat(n, 2, axis=0)[: K + 1]  # every frame held twice
    with pytest.raises(AssertionError):
        assert_orthogonal_frames_values(diversity.time_redundancy(half_speed, U_ANY, dt_au=DT_AU))
    with pytest.raises(AssertionError):
        assert_orthogonal_frames_values(
            diversity.time_redundancy(n, U_ANY, dt_au=DT_AU, history=8, horizon=4))
    with pytest.raises(AssertionError):
        assert_orthogonal_frames_values(
            diversity.time_redundancy(n, U_ANY, dt_au=DT_AU, history=4, horizon=8))


def test_a_step_response_is_close_to_one_example():
    # The density jumps once and stays: every later frame is the same, and example k holds
    # c[k] copies of it in its last slots. Gram[k, l] = min(c[k], c[l]).
    n = np.ones((K + 1, G))
    n[1:, 5] += 1.0
    result = diversity.time_redundancy(n, U_ANY, dt_au=DT_AU)
    gram_squared = sum(min(a, b) ** 2 for a in C for b in C)
    by_hand = Fraction(sum(C) ** 2, gram_squared)
    assert result["n_effective"] == pytest.approx(float(by_hand), rel=1e-12)
    assert 1.0 < result["n_effective"] < 1.1
    assert result["frame_step_ratio"] == pytest.approx(1 / 40, rel=1e-12)
    # sum_{k < 32} c[k] / sqrt(sum_{k < 32} c[k] * sum_{k >= 1} c[k])
    assert result["consecutive_cosine"] == pytest.approx(476 / math.sqrt(476 * 484), rel=1e-12)
    # At the largest lag the cosine is sqrt(8 / 16), still above one half.
    assert result["decorrelation_lag"] is None
    # Starts with the same c are the same example, so the rank is the nine distinct values.
    assert len(set(C)) == 9 and result["example_modes_9999"] <= 9


def test_one_oscillating_shape_holds_two_examples():
    # dn[t] = sin(w t) g(x). Every example away from the start is a combination of the same
    # two vectors, a cosine block and a sine block, however many starts there are.
    n_intervals, n_points = 240, 16
    t = np.arange(n_intervals + 1.0)
    shape = np.exp(-np.linspace(-2, 2, n_points) ** 2)
    n = 1.0 + np.sin(0.37 * t)[:, None] * shape
    result = diversity.time_redundancy(n, np.zeros((n_intervals, n_points)), dt_au=DT_AU)
    assert result["n_starts"] == 233
    assert result["example_modes_99"] == 2
    assert 1.5 < result["n_effective"] < 2.1
    assert result["redundancy_factor"] > 100
    assert diversity.mode_counts(diversity.induced_response(n))["modes_9999"] == 1


def test_time_redundancy_refuses_a_frozen_density():
    with pytest.raises(ValueError, match="identically zero"):
        diversity.time_redundancy(np.ones((K + 1, G)), U_ANY, dt_au=DT_AU)


def spikes(first_point: int, n_points: int = 2 * K) -> np.ndarray:
    """`orthogonal_frames` on a wider grid, with the spike of frame t at first_point + t - 1."""
    n = np.ones((K + 1, n_points))
    n[np.arange(1, K + 1), first_point + np.arange(K)] += 1.0
    return n


def pooled_counts(*densities: np.ndarray) -> dict:
    u = np.zeros((K, densities[0].shape[1]))
    return diversity.covariance_mode_counts(sum(
        diversity.example_covariance(diversity.example_vectors(n, u, dt_au=DT_AU))
        for n in densities))


def assert_two_independent_trajectories(counts: dict) -> None:
    """Two trajectories that share no grid point: 66 examples with weights c / 984, twice each.

    Leaving out the smallest, 8 / 984, keeps 99.2 %, and leaving out both keeps 98.4 %.
    """
    assert counts["modes_99"] == 65 and counts["modes_9999"] == 66, "pooled modes"
    assert counts["participation_ratio"] == pytest.approx(2 * 492**2 / 7500, rel=1e-12), "pooled"


def test_example_covariance_by_hand():
    examples = np.array([[3.0, 0.0], [0.0, 4.0]])
    np.testing.assert_array_equal(diversity.example_covariance(examples),
                                  [[9 / 25, 0.0], [0.0, 16 / 25]])
    assert np.trace(diversity.example_covariance(np.arange(12.0).reshape(4, 3))) == pytest.approx(1)
    with pytest.raises(ValueError, match="identically zero"):
        diversity.example_covariance(np.zeros((3, 2)))
    with pytest.raises(ValueError, match="square"):
        diversity.covariance_mode_counts(np.ones((2, 3)))
    with pytest.raises(ValueError, match="identically zero"):
        diversity.covariance_mode_counts(np.zeros((3, 3)))


def test_covariance_route_agrees_with_the_gram_route():
    one = pooled_counts(orthogonal_frames())
    by_gram = diversity.time_redundancy(orthogonal_frames(), U_ANY, dt_au=DT_AU)
    assert one["modes_99"] == by_gram["example_modes_99"] == 33
    assert one["modes_9999"] == by_gram["example_modes_9999"] == 33
    assert one["participation_ratio"] == pytest.approx(by_gram["n_effective"], rel=1e-12)


def test_pooled_examples_of_independent_trajectories_add_and_copies_do_not():
    assert_two_independent_trajectories(pooled_counts(spikes(0), spikes(K)))
    # The same trajectory twice, or once at a thousand times the amplitude, is one trajectory.
    loud = 1.0 + 1000.0 * (spikes(0) - 1.0)
    for copies in ((spikes(0), spikes(0)), (spikes(0), loud)):
        assert pooled_counts(*copies) == pytest.approx(pooled_counts(spikes(0)), rel=1e-12)
        with pytest.raises(AssertionError, match="pooled"):
            assert_two_independent_trajectories(pooled_counts(*copies))


# --- 3. linearity --------------------------------------------------------------------------------

# Dyadic values, so the sums are exact. ODD is first order in the tilt and EVEN second order.
ODD = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 1.0], [2.0, 0.0, -2.0]])   # sum |.| = 8
EVEN = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [0.5, -1.0, 0.5]])  # sum |.| = 4


def tilt_pair(strength: float) -> tuple[np.ndarray, np.ndarray]:
    return strength * ODD + strength**2 * EVEN, -strength * ODD + strength**2 * EVEN


def assert_linear_in_the_tilt(dn_plus: np.ndarray, dn_minus: np.ndarray) -> None:
    assert diversity.tilt_even_ratio(dn_plus, dn_minus) == 0.0, "even part"


def test_tilt_even_ratio_by_hand():
    # sum |dn+ + dn-| = 2 F^2 * 4 and sum |dn+ - dn-| = 2 F * 8, so the ratio is F / 2.
    for strength in (0.5, 0.25, 0.125):
        assert diversity.tilt_even_ratio(*tilt_pair(strength)) == strength / 2
    assert_linear_in_the_tilt(0.5 * ODD, -0.5 * ODD)


def test_linearity_check_rejects_a_nonlinear_pair_and_identical_responses():
    with pytest.raises(AssertionError, match="even part"):
        assert_linear_in_the_tilt(*tilt_pair(0.5))
    plus, _ = tilt_pair(0.5)
    with pytest.raises(ValueError, match="identical"):
        diversity.tilt_even_ratio(plus, plus)  # T+ handed in twice
    with pytest.raises(ValueError, match="shape"):
        diversity.tilt_even_ratio(plus, plus[:, :2])


def test_mirror_residual_by_hand():
    plus = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 4.0]])
    assert diversity.mirror_residual(plus, plus[:, ::-1]) == 0.0
    # Not mirrored: |-1 - 4| + |-2 - 2| + |-4 - 1| = 14 over 1 + 2 + 4 = 7.
    assert diversity.mirror_residual(plus, -plus) == 2.0
    with pytest.raises(ValueError, match="identically zero"):
        diversity.mirror_residual(np.zeros((2, 3)), plus)


def linear_system(amplitude: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """dn[j] = sum_{k < j} amplitude[k] kernel[j - 1 - k]: linear and invariant in time."""
    n_intervals = amplitude.size
    dn = np.zeros((n_intervals + 1, kernel.shape[1]))
    for j in range(1, n_intervals + 1):
        for k in range(j):
            dn[j] += amplitude[k] * kernel[j - 1 - k]
    return dn


K_LIN, G_LIN, M_PULSE, Q_PULSE = 30, 6, 3, 11
X_LIN = (np.arange(G_LIN) - (G_LIN - 1) / 2) * 0.5
KERNEL = np.random.default_rng(7).standard_normal((K_LIN, G_LIN))
_P = (np.arange(K_LIN) < M_PULSE).astype(float)
_Q = ((np.arange(K_LIN) >= Q_PULSE) & (np.arange(K_LIN) < Q_PULSE + M_PULSE)).astype(float)
U_T = 0.25 * _P[:, None] * X_LIN
U_B = 0.25 * (_P - _Q)[:, None] * X_LIN
DN_T, DN_B = linear_system(_P, KERNEL), linear_system(_P - _Q, KERNEL)


def assert_superposes(dn_t, dn_b, u_t, u_b) -> None:
    result = diversity.superposition_residual(dn_t, dn_b, u_t, u_b)
    assert result["q"] == Q_PULSE, "second pulse start"
    assert result["residual_ratio"] < 1e-12, "residual"
    assert result["residual_ratio_all_frames"] < 1e-12, "residual"
    assert result["separation_ratio"] > 0.1, "B has not left T"


def test_a_linear_system_obeys_superposition():
    assert diversity.second_pulse_start(U_T, U_B) == Q_PULSE
    assert_superposes(DN_T, DN_B, U_T, U_B)
    # B and T share their past: identical up to frame q, different from frame q + 1.
    assert np.array_equal(DN_B[: Q_PULSE + 1], DN_T[: Q_PULSE + 1])
    assert not np.array_equal(DN_B[Q_PULSE + 1], DN_T[Q_PULSE + 1])


def test_superposition_residual_of_a_quadratic_response_by_hand():
    # With dn -> dn + eps dn^2 the residual is 2 eps T[j - q] (T[j - q] - T[j]) for j > q.
    eps = 0.03
    t_nl, b_nl = DN_T + eps * DN_T**2, DN_B + eps * DN_B**2
    result = diversity.superposition_residual(t_nl, b_nl, U_T, U_B)
    j = np.arange(Q_PULSE + 1, K_LIN + 1)
    by_hand = np.abs(2 * eps * DN_T[j - Q_PULSE] * (DN_T[j - Q_PULSE] - DN_T[j])).sum()
    assert result["residual_ratio"] == pytest.approx(by_hand / np.abs(b_nl[j]).sum(), rel=1e-10)
    assert result["residual_ratio"] > 1e-3
    assert result["residual_ratio_all_frames"] < result["residual_ratio"]
    with pytest.raises(AssertionError, match="residual"):
        assert_superposes(t_nl, b_nl, U_T, U_B)


def test_superposition_check_rejects_a_second_pulse_one_interval_late():
    # The response was made with q = 11. A drive array that says q = 12 is self-consistent,
    # so only the densities can show the misalignment.
    late = np.vstack([U_B[:Q_PULSE], np.zeros((1, G_LIN)), U_B[Q_PULSE:-1]])
    assert diversity.second_pulse_start(U_T, late) == Q_PULSE + 1
    result = diversity.superposition_residual(DN_T, DN_B, U_T, late)
    assert result["residual_ratio"] > 0.1
    with pytest.raises(AssertionError, match="second pulse start"):
        assert_superposes(DN_T, DN_B, U_T, late)


def test_superposition_refuses_drives_the_formula_does_not_cover():
    with pytest.raises(ValueError, match="never differ"):
        diversity.superposition_residual(DN_T, DN_T, U_T, U_T)
    same_sign = 0.25 * (_P + _Q)[:, None] * X_LIN  # a second pulse that is not a reversal
    with pytest.raises(ValueError, match="does not apply"):
        diversity.superposition_residual(DN_T, DN_B, U_T, same_sign)
    with pytest.raises(ValueError, match="does not apply"):
        diversity.superposition_residual(DN_B, DN_T, U_B, U_T)  # T and B exchanged
    with pytest.raises(ValueError, match="shape"):
        diversity.superposition_residual(DN_T[:-1], DN_B[:-1], U_T, U_B)


# --- 4. novelty ----------------------------------------------------------------------------------

SHAPES = orthonormal(12, 4, seed=3).T  # four orthonormal shapes on twelve points
BASIS = np.vstack([5.0 * SHAPES[0], 3.0 * SHAPES[1]])  # leading mode shape 0, then shape 1


def assert_new_shape(target: np.ndarray) -> None:
    """The target 3 g1 + 4 g2 has 16 / 25 of its weight on g2, which the basis lacks."""
    shares = diversity.outside_share(target, BASIS, ranks=(1, 2))
    assert shares["outside"][1] == pytest.approx(1.0, abs=1e-12), "rank 1"
    assert shares["outside"][2] == pytest.approx(16 / 25, rel=1e-12), "rank 2"


def test_outside_share_by_hand():
    target = (3.0 * SHAPES[1] + 4.0 * SHAPES[2])[None, :]
    assert_new_shape(target)
    # Several rows, each scaled: the share is of the summed squared weight.
    assert_new_shape(np.vstack([target, -2.0 * target, 0.5 * target]))
    shares = diversity.outside_share(target, BASIS, ranks=(1, 2))
    assert shares["basis_unexplained"][1] == pytest.approx(9 / 34, rel=1e-12)
    assert shares["basis_unexplained"][2] == pytest.approx(0.0, abs=1e-12)


def test_outside_share_check_rejects_a_target_inside_the_span():
    inside = (3.0 * SHAPES[0] + 4.0 * SHAPES[1])[None, :]
    assert diversity.outside_share(inside, BASIS, ranks=(2,))["outside"][2] < 1e-24
    with pytest.raises(AssertionError, match="rank 1"):
        assert_new_shape(inside)
    # Orthogonal to the leading mode, but with 9 / 25 on the new shape where 16 / 25 is asked.
    with pytest.raises(AssertionError, match="rank 2"):
        assert_new_shape((4.0 * SHAPES[1] + 3.0 * SHAPES[2])[None, :])


def test_outside_share_refuses_what_it_cannot_project():
    target = SHAPES[2][None, :]
    for ranks in ((0,), (3,)):  # the basis has two rows, so two modes
        with pytest.raises(ValueError, match="rank"):
            diversity.outside_share(target, BASIS, ranks=ranks)
    with pytest.raises(ValueError, match="identically zero"):
        diversity.outside_share(np.zeros((1, 12)), BASIS, ranks=(1,))
    with pytest.raises(ValueError, match="identically zero"):
        diversity.outside_share(target, np.zeros((2, 12)), ranks=(1,))
    with pytest.raises(ValueError, match="grid points"):
        diversity.outside_share(target[:, :5], BASIS, ranks=(1,))


def test_unit_response_gives_every_trajectory_the_same_weight():
    loud, quiet = 1000.0 * SHAPES[1][None, :], 0.001 * SHAPES[0][None, :]
    pooled = np.vstack([diversity.unit_response(loud), diversity.unit_response(quiet)])
    np.testing.assert_allclose(diversity.mode_weights(pooled), [0.5, 0.5], rtol=1e-12)
    np.testing.assert_allclose(diversity.mode_weights(np.vstack([loud, quiet])), [1.0, 0.0],
                               atol=1e-11)
    with pytest.raises(ValueError, match="identically zero"):
        diversity.unit_response(np.zeros((3, 4)))


# --- 5. one against two electrons ----------------------------------------------------------------

DN_ONE = np.array([[0.0, 0.0], [1.0, -1.0], [2.0, -2.0]])


def assert_same_per_electron(dn_one: np.ndarray, dn_two: np.ndarray) -> None:
    result = diversity.electron_comparison(dn_one, dn_two, 1, 2)
    assert result == {"difference_ratio": 0.0, "amplitude_ratio": 1.0, "cosine": 1.0}


def test_electron_comparison_by_hand():
    assert_same_per_electron(DN_ONE, 2.0 * DN_ONE)
    # Per electron 1.5 times the one-electron response.
    assert diversity.electron_comparison(DN_ONE, 3.0 * DN_ONE, 1, 2) == {
        "difference_ratio": 0.5, "amplitude_ratio": 1.5, "cosine": 1.0}
    # The mirror image: same size, opposite shape.
    assert diversity.electron_comparison(DN_ONE, 2.0 * DN_ONE[:, ::-1], 1, 2) == {
        "difference_ratio": 2.0, "amplitude_ratio": 1.0, "cosine": -1.0}


def test_per_electron_check_rejects_a_response_that_was_not_divided():
    with pytest.raises(AssertionError):
        assert_same_per_electron(DN_ONE, DN_ONE)  # the 2e response is not twice the 1e one
    with pytest.raises(ValueError, match="identically zero"):
        diversity.electron_comparison(DN_ONE, np.zeros_like(DN_ONE), 1, 2)
    with pytest.raises(ValueError, match="at least one electron"):
        diversity.electron_comparison(DN_ONE, DN_ONE, 0, 2)


# --- the whole set -------------------------------------------------------------------------------

K_SET, G_SET, M_SET, Q_SET = 40, 16, 4, 14
X_SET = (np.arange(G_SET) - (G_SET - 1) / 2) * 0.25
T_SET = np.arange(K_SET + 1) * DT_AU
N0_SET = np.exp(-X_SET**2 / 2)
N0_SET /= 0.25 * N0_SET.sum()  # one electron
SET_SHAPES = orthonormal(G_SET, 3, seed=11).T  # g0, g1, g2
_LAG = np.arange(1, K_SET + 1)
# Which shapes a family's response is made of, drive by drive: (shape, frequency per frame).
RECIPES = {
    "X1": {"tilt": [(0, 0.30), (1, 0.55)], "L": [(0, 0.30), (1, 0.55)]},
    "X2": {"tilt": [(0, 0.42), (1, 0.21)], "L": [(1, 0.21), (0, 0.42)]},
    "X4": {"tilt": [(1, 0.50), (0, 0.25)], "L": [(0, 0.50)]},
    "Y1": {"tilt": [(0, 0.33), (1, 0.61)], "L": [(2, 0.27)]},  # L moves a shape nobody else has
}
CLASS_OF = {"X1": "a", "X2": "a", "X4": "a", "Y1": "b"}


def _pulse(first: int, length: int) -> np.ndarray:
    k = np.arange(K_SET)
    return ((k >= first) & (k < first + length)).astype(float)


AMPLITUDES = {"Z": np.zeros(K_SET), "T+": _pulse(0, M_SET), "T-": -_pulse(0, M_SET),
              "B+": _pulse(0, M_SET) - _pulse(Q_SET, M_SET),
              "B-": -_pulse(0, M_SET) + _pulse(Q_SET, M_SET), "L": _pulse(0, M_SET)}


def set_trajectory(family: str, sector: str, drive: str, *, variant: str = "syn",
                   strength: float = 0.01, per_electron: float = 1.0) -> dict:
    """One trajectory of a toy world that is exactly linear and has no interaction.

    The response is `linear_system` with a kernel of sines, so T- is minus T+, B follows from
    T by superposition, and the two-electron density is `per_electron` times twice the
    one-electron one.
    """
    kind = "L" if drive == "L" else "tilt"
    kernel = sum(np.sin(w * _LAG)[:, None] * SET_SHAPES[g] * (1.0 + 0.5 * i)
                 for i, (g, w) in enumerate(RECIPES[family][kind]))
    dn = strength * linear_system(AMPLITUDES[drive], kernel)
    electrons = {"1e": 1, "2e": 2}[sector]
    scale = electrons * (per_electron if sector == "2e" else 1.0)
    profile = np.exp(-(X_SET - 1.0) ** 2) if drive == "L" else X_SET
    system_id = f"{family}.{sector}.{variant}"
    return {"trajectory_id": np.array(f"{system_id}.{drive}"), "family_id": np.array(family),
            "system_id": np.array(system_id), "sector": np.array(sector),
            "drive_id": np.array(drive), "x": X_SET, "t": T_SET,
            "n": electrons * N0_SET + scale * dn,
            "u": 0.02 * AMPLITUDES[drive][:, None] * profile}


def toy_set(changes: dict | None = None) -> dict:
    """Four families, two sectors, six drives: 48 trajectories.

    `changes` maps (family, sector) to keyword arguments of `set_trajectory`.
    """
    changes = changes or {}
    trajectories = {}
    for family in RECIPES:
        for sector in ("1e", "2e"):
            for drive in AMPLITUDES:
                record = set_trajectory(family, sector, drive, **changes.get((family, sector), {}))
                trajectories[str(record["trajectory_id"])] = record
    return trajectories


@pytest.fixture(scope="module")
def summary() -> dict:
    return diversity.summarise(toy_set(), class_of=CLASS_OF, ranks=(1, 2))


def assert_plain_json(value, path: str = "result") -> None:
    """Only str, int, float, bool, None, list and dict, with string keys and finite floats."""
    if isinstance(value, dict):
        for key, item in value.items():
            assert type(key) is str, f"{path}: key {key!r}"
            assert_plain_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_plain_json(item, f"{path}[{index}]")
    else:
        assert value is None or type(value) in (str, int, float, bool), f"{path}: {type(value)}"
        assert not (type(value) is float and not math.isfinite(value)), f"{path}: {value}"


def test_summary_is_plain_json(summary):
    assert_plain_json(summary)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary


@pytest.mark.parametrize("leaf", [np.float64(1.0), np.int64(1), np.bool_(True), float("nan"),
                                  (1, 2), np.array(1.0)])
def test_plain_json_check_rejects_a_value_that_is_not_plain(leaf):
    with pytest.raises(AssertionError):
        assert_plain_json({"a": [{"b": leaf}]})
    with pytest.raises(AssertionError):
        assert_plain_json({1: "integer key"})


def test_summary_counts_and_undriven_trajectories(summary):
    counts = summary["counts"]
    assert counts["trajectories"] == 48 and counts["driven"] == 40 and counts["resolved"] == 40
    assert counts["unresolved_driven"] == [] and counts["families"] == 4
    assert counts["sectors"] == ["1e", "2e"] and counts["class_of"] == CLASS_OF
    assert counts["floor"] == {"1e": 1e-12, "2e": 1e-12}  # the undriven densities do not move
    undriven = summary["trajectories"]["X1.1e.syn.Z"]
    assert undriven["driven"] is False and undriven["resolved"] is False
    assert undriven["modes"] is None and undriven["time"] is None and undriven["response_S"] == 0.0
    assert summary["settings"]["history"] == 8 and summary["settings"]["horizon"] == 8


def test_summary_per_trajectory_entries_are_the_single_measures(summary):
    record = set_trajectory("Y1", "2e", "L")
    entry = summary["trajectories"]["Y1.2e.syn.L"]
    assert entry["modes"] == diversity.mode_counts(diversity.induced_response(record["n"]))
    assert entry["time"] == diversity.time_redundancy(record["n"], record["u"], dt_au=DT_AU)
    assert entry["modes"]["modes_9999"] == 1  # one shape
    assert summary["trajectories"]["X1.1e.syn.T+"]["modes"]["modes_9999"] == 2  # two shapes
    assert entry["time"]["n_starts"] == K_SET - 8 + 1


def test_summary_linearity_of_a_linear_world(summary):
    for sector in ("1e", "2e"):
        for family in RECIPES:
            entry = summary["linearity"][sector][family]
            # Not exactly zero: n0 + dn - n0 rounds, and it rounds differently for -dn.
            assert entry["tilt_even_ratio"] < 1e-12 and entry["missing"] == []
            assert entry["mirror_residual"] > 0.1  # the toy shapes have no mirror symmetry
            for reversal in ("B+", "B-"):
                assert entry["superposition"][reversal]["q"] == Q_SET
                assert entry["superposition"][reversal]["residual_ratio"] < 1e-12
            row = summary["families"][sector][family]
            assert row["superposition_residual_ratio"] < 1e-12 and row["resolved_driven"] == 5


def test_summary_novelty_finds_the_one_new_shape(summary):
    for sector in ("1e", "2e"):
        novelty = summary["novelty"][sector]
        # X1, X2 and X4 are made of g0 and g1, which the other families span.
        for family in ("X1", "X2", "X4"):
            assert novelty[family]["across"]["outside"]["2"] < 1e-20
            assert novelty[family]["family_modes"]["modes_9999"] == 2
        # Y1 under L moves g2 alone. Four of its five trajectories lie in the span.
        assert novelty["Y1"]["across_by_drive"]["L"]["2"] == pytest.approx(1.0, abs=1e-12)
        assert novelty["Y1"]["across_by_drive"]["T+"]["2"] < 1e-20
        assert novelty["Y1"]["across"]["outside"]["2"] == pytest.approx(1 / 5, rel=1e-10)
        assert novelty["Y1"]["within"]["L"]["2"] == pytest.approx(1.0, abs=1e-12)
        assert novelty["Y1"]["within"]["T-"]["2"] < 1e-20
        assert novelty["Y1"]["family_modes"]["modes_9999"] == 3
        assert novelty["all families"]["modes_9999"] == 3
        assert summary["families"][sector]["Y1"]["novelty_across_r2"] == pytest.approx(0.2)
        assert summary["families"][sector]["Y1"]["novelty_within_r2"] < 1e-20  # median of five


def test_summary_electrons_of_a_world_without_interaction(summary):
    for family in RECIPES:
        assert sorted(summary["electrons"]["pairs"][family]) == ["B+", "B-", "L", "T+", "T-"]
        for comparison in summary["electrons"]["pairs"][family].values():
            assert comparison["difference_ratio"] < 1e-12
            assert comparison["amplitude_ratio"] == pytest.approx(1.0, rel=1e-12)
            assert comparison["initial_density_distance"] < 1e-15
    stronger = diversity.summarise(toy_set({("X2", "2e"): {"per_electron": 1.5}}),
                                   class_of=CLASS_OF, ranks=(1, 2))["electrons"]
    assert stronger["families"]["X2"]["difference_ratio"] == pytest.approx(0.5, rel=1e-9)
    assert stronger["families"]["X1"]["difference_ratio"] < 1e-12
    in_class = stronger["classes"]["a"]["difference_ratio"]
    assert in_class["max_family"] == "X2" and in_class["max"] == pytest.approx(0.5, rel=1e-9)
    # Three families, two of them at rounding level: the median is one of those, not a mean.
    assert in_class["median"] < 1e-12 and in_class["n_families"] == 3


def test_class_table_is_the_median_and_range_over_families(summary):
    for sector in ("1e", "2e"):
        rows, table = summary["families"][sector], summary["classes"][sector]
        assert sorted(table) == ["a", "b"]
        for measure in ("modes_9999", "n_effective", "frame_step_ratio", "novelty_across_r2",
                        "family_example_modes_9999"):
            values = sorted(rows[family][measure] for family in ("X1", "X2", "X4"))
            entry = table["a"][measure]
            assert entry["n_families"] == 3
            assert entry["median"] == values[1]  # the middle one of three, not their mean
            assert entry["min"] == values[0] and entry["max"] == values[2]
            assert rows[entry["min_family"]][measure] == entry["min"]
            assert rows[entry["max_family"]][measure] == entry["max"]
            assert table["b"][measure]["median"] == rows["Y1"][measure]
            assert table["b"][measure]["min_family"] == table["b"][measure]["max_family"] == "Y1"


def test_example_space_of_the_set(summary, monkeypatch):
    for sector in ("1e", "2e"):
        space = summary["example_space"][sector]
        assert sorted(space["families"]) == sorted(space["without_family"]) == sorted(RECIPES)
        counts = [space["families"][family]["modes_9999"] for family in RECIPES]
        assert space["sum_over_families"]["modes_9999"] == sum(counts)
        assert max(counts) <= space["all families"]["modes_9999"] <= sum(counts)
        for family in RECIPES:
            row = summary["families"][sector][family]
            assert row["family_example_modes_9999"] == space["families"][family]["modes_9999"]
            assert row["family_example_modes_99"] == space["families"][family]["modes_99"]
    # Add a family that is a copy of X1 under a new name. Leaving out the copy, or X1 itself,
    # gives back the set without the copy. (The pooled count with it may differ: the
    # span is the same, but X1 now has twice the weight and the counts are shares of weight.)
    monkeypatch.setitem(RECIPES, "X3", RECIPES["X1"])
    with_copy = diversity.summarise(toy_set(), class_of={**CLASS_OF, "X3": "a"}, ranks=(1, 2))
    for sector in ("1e", "2e"):
        space, before = with_copy["example_space"][sector], summary["example_space"][sector]
        assert space["families"]["X3"] == pytest.approx(space["families"]["X1"], rel=1e-9)
        for left_out in ("X3", "X1"):
            assert space["without_family"][left_out] == pytest.approx(before["all families"],
                                                                      rel=1e-9)
        assert with_copy["novelty"][sector]["X3"]["across"]["outside"]["2"] < 1e-20
        # Leaving out the one family with a shape of its own does lose dimensions.
        assert (space["without_family"]["Y1"]["modes_9999"] < space["all families"]["modes_9999"])


def test_without_classes_every_family_is_in_one(summary):
    plain = diversity.summarise(toy_set(), ranks=(1, 2))
    assert sorted(plain["classes"]["1e"]) == ["all"]
    assert plain["classes"]["1e"]["all"]["modes_9999"]["n_families"] == 4
    assert plain["families"] == summary["families"]


def test_an_unresolved_driven_trajectory_is_kept_and_counted_out():
    # A tilt response at 1e-16 of the others: below ten floors of 1e-12.
    trajectories = toy_set()
    weak = set_trajectory("X1", "1e", "T+", strength=1e-18)
    trajectories["X1.1e.syn.T+"] = weak
    result = diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(1, 2))
    assert result["counts"]["unresolved_driven"] == ["X1.1e.syn.T+"]
    assert result["counts"]["resolved"] == 39
    entry = result["trajectories"]["X1.1e.syn.T+"]
    assert entry["driven"] is True and entry["resolved"] is False and entry["modes"] is None
    line = result["linearity"]["1e"]["X1"]
    assert line["tilt_even_ratio"] is None and line["superposition"]["B+"] is None
    assert line["superposition"]["B-"] is not None
    assert line["missing"] == ["T+ is unresolved"]
    assert result["families"]["1e"]["X1"]["resolved_driven"] == 4
    assert "T+" not in result["electrons"]["pairs"]["X1"]
    assert_plain_json(result)


def test_a_missing_drive_is_reported_and_not_invented():
    trajectories = toy_set()
    del trajectories["Y1.2e.syn.B+"], trajectories["Y1.2e.syn.T-"]
    result = diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(1, 2))
    line = result["linearity"]["2e"]["Y1"]
    assert line["missing"] == ["B+ was not given", "T- was not given"]
    assert line["tilt_even_ratio"] is None and line["superposition"] == {"B+": None, "B-": None}
    assert result["classes"]["2e"]["b"]["tilt_even_ratio"]["n_families"] == 0
    assert result["classes"]["2e"]["b"]["tilt_even_ratio"]["median"] is None


def test_the_floor_is_the_largest_undriven_drift():
    trajectories = toy_set()
    drifting = set_trajectory("X1", "2e", "Z")
    drifting["n"] = drifting["n"].copy()
    drifting["n"][-1, 3] += 1e-3  # D = 0.25 * 1e-3 / (2 * 2) at the last frame
    trajectories["X1.2e.syn.Z"] = drifting
    result = diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(1, 2))
    assert result["counts"]["floor"]["2e"] == pytest.approx(0.25e-3 / 4, rel=1e-9)
    assert result["counts"]["floor"]["1e"] == 1e-12
    assert result["trajectories"]["X1.2e.syn.Z"]["driven"] is False


def test_driven_is_read_from_the_drive_array_and_not_from_the_label():
    trajectories = toy_set()
    # A trajectory labelled as a tilt whose drive array is zero is an undriven trajectory:
    # it enters no measure, and its drift (here D = 0.25 * 1e-3 / 2 at one frame) is floor.
    mislabelled = dict(set_trajectory("X1", "1e", "Z"))
    mislabelled.update(trajectory_id=np.array("X1.1e.syn.T+"), drive_id=np.array("T+"))
    mislabelled["n"] = mislabelled["n"].copy()
    mislabelled["n"][7, 2] += 1e-3
    trajectories["X1.1e.syn.T+"] = mislabelled
    result = diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(1, 2))
    entry = result["trajectories"]["X1.1e.syn.T+"]
    assert entry["driven"] is False and entry["resolved"] is False and entry["modes"] is None
    assert result["counts"]["driven"] == 39 and result["counts"]["unresolved_driven"] == []
    assert result["counts"]["floor"]["1e"] == pytest.approx(0.25e-3 / 2, rel=1e-9)
    assert result["linearity"]["1e"]["X1"]["missing"] == ["T+ is unresolved"]


def test_family_rows_are_medians_over_the_family_and_the_worst_superposition(summary):
    for sector in ("1e", "2e"):
        own = [entry for entry in summary["trajectories"].values()
               if entry["sector"] == sector and entry["family"] == "Y1" and entry["resolved"]]
        assert len(own) == 5
        row = summary["families"][sector]["Y1"]
        for group, key in (("modes", "modes_9999"), ("modes", "participation_ratio"),
                           ("time", "n_effective"), ("time", "frame_step_ratio"),
                           ("time", "example_modes_9999")):
            values = sorted(entry[group][key] for entry in own)
            assert row[key] == values[2], key  # the middle one of five
        # The local drive moves one shape and the tilts two, so a maximum would differ.
        assert row["modes_9999"] == 2 and min(e["modes"]["modes_9999"] for e in own) == 1
    # One reversed pulse made nonlinear: the family reports the larger of its two residuals.
    trajectories = toy_set()
    record = dict(trajectories["X1.1e.syn.B-"])
    dn = record["n"] - N0_SET
    record["n"] = N0_SET + dn + 30.0 * dn**2
    trajectories["X1.1e.syn.B-"] = record
    result = diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(1, 2))
    pulses = result["linearity"]["1e"]["X1"]["superposition"]
    assert pulses["B+"]["residual_ratio"] < 1e-12 < 1e-3 < pulses["B-"]["residual_ratio"]
    assert (result["families"]["1e"]["X1"]["superposition_residual_ratio"]
            == pulses["B-"]["residual_ratio"])


def test_electron_family_value_is_the_median_over_drives():
    trajectories = toy_set()
    trajectories["X2.2e.syn.L"] = set_trajectory("X2", "2e", "L", per_electron=1.5)
    electrons = diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(1, 2))["electrons"]
    assert electrons["pairs"]["X2"]["L"]["difference_ratio"] == pytest.approx(0.5, rel=1e-9)
    assert electrons["families"]["X2"]["difference_ratio"] < 1e-12  # four of five drives agree
    assert electrons["families"]["X2"]["amplitude_ratio"] == pytest.approx(1.0, rel=1e-9)


def test_novelty_never_projects_a_response_on_itself(monkeypatch):
    # P1 moves g2. Q1 moves g0 under both of its drives. R1 moves g0 and g1 under the tilt
    # and g2 under the local drive. With one leading mode:
    #   Q1 against the others (g2 twice, g0 and g1 once between them): the mode is g2, so
    #   all of Q1 is outside. Were Q1 in its own basis, g0 would lead and nothing would be.
    #   R1's local drive against its tilt (g0, g1): all of it is outside. Were it in its own
    #   basis, g2 would lead (weight one against a tilt split over two shapes).
    recipes = {"P1": {"tilt": [(2, 0.30)]},
               "Q1": {"tilt": [(0, 0.40)], "L": [(0, 0.20)]},
               "R1": {"tilt": [(0, 0.30), (1, 0.55)], "L": [(2, 0.27)]}}
    for family, recipe in recipes.items():
        monkeypatch.setitem(RECIPES, family, recipe)
    trajectories = {}
    for family, drives in (("P1", ("Z", "T+")), ("Q1", ("Z", "T+", "L")), ("R1", ("Z", "T+", "L"))):
        for drive in drives:
            record = set_trajectory(family, "1e", drive)
            trajectories[str(record["trajectory_id"])] = record
    novelty = diversity.summarise(trajectories, ranks=(1,))["novelty"]["1e"]
    assert novelty["Q1"]["across"]["outside"]["1"] == pytest.approx(1.0, abs=1e-12)
    assert novelty["Q1"]["across_by_drive"]["L"]["1"] == pytest.approx(1.0, abs=1e-12)
    assert novelty["R1"]["within"]["L"]["1"] == pytest.approx(1.0, abs=1e-12)
    assert novelty["Q1"]["within"]["L"]["1"] < 1e-20  # the same shape as its tilt
    assert novelty["P1"]["within"]["T+"] is None      # nothing else in the family


def test_summarise_refuses_sets_it_cannot_measure():
    with pytest.raises(ValueError, match="No trajectory"):
        diversity.summarise({})
    trajectories = toy_set()
    with pytest.raises(ValueError, match="carries the ID"):
        diversity.summarise({**trajectories, "X1.1e.syn.W": trajectories["X1.1e.syn.L"]})
    second_variant = set_trajectory("X1", "1e", "T+", variant="wide")
    with pytest.raises(ValueError, match="one variant only"):
        diversity.summarise({**trajectories, "X1.1e.wide.T+": second_variant})
    other_grid = dict(set_trajectory("X2", "1e", "T+"))
    other_grid["x"] = X_SET + 0.5
    with pytest.raises(ValueError, match="not on one grid"):
        diversity.summarise({**trajectories, "X2.1e.syn.T+": other_grid})
    with pytest.raises(ValueError, match="No class"):
        diversity.summarise(trajectories, class_of={"X1": "a", "X2": "a", "X4": "a"})
    with pytest.raises(ValueError, match="rank"):
        diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(G_SET + 1,))
    uneven = dict(set_trajectory("X2", "2e", "L"))
    uneven["t"] = T_SET**2
    with pytest.raises(ValueError, match="not uniformly spaced"):
        diversity.summarise({**trajectories, "X2.2e.syn.L": uneven})


def test_summarise_leaves_its_input_alone():
    trajectories = toy_set()
    for record in trajectories.values():
        for key in ("x", "t", "n", "u"):
            record[key] = record[key].copy()
            record[key].setflags(write=False)
    diversity.summarise(trajectories, class_of=CLASS_OF, ranks=(1, 2))


def test_windows_module_is_the_one_that_builds_examples(monkeypatch):
    # The examples must come from the shared builder: count its calls.
    calls = {"window": 0, "target": 0}
    real_window, real_target = windows.window, windows.target

    def counting_window(*args, **kwargs):
        calls["window"] += 1
        return real_window(*args, **kwargs)

    def counting_target(*args, **kwargs):
        calls["target"] += 1
        return real_target(*args, **kwargs)

    monkeypatch.setattr(windows, "window", counting_window)
    monkeypatch.setattr(windows, "target", counting_target)
    diversity.example_vectors(marker_density(), U_ANY[:, :3], dt_au=DT_AU)
    assert calls == {"window": N_STARTS, "target": N_STARTS * 8}
