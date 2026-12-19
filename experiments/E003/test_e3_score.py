"""Tests of the E003 scores and diagnostics, each with a case it must catch."""
from __future__ import annotations

import numpy as np
import pytest

import e3_score as S


def solver_like(trajectories: int = 4, intervals: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 0.1 + 0.01 * rng.random((trajectories, intervals + 1, 128))
    j = 0.001 * rng.standard_normal((trajectories, intervals + 1, 127))
    j[:, 0] = 0.0
    return n, j


def test_exact_scores_zero_and_frozen_scores_one():
    n, j = solver_like()
    assert np.all(S.ratio(n, n, 1e-8)["R"] == 0.0)
    frozen = np.repeat(n[:, :1], n.shape[1], axis=1)
    np.testing.assert_allclose(S.ratio(frozen, n, 1e-8)["R"], 1.0, rtol=1e-13)
    frozen_j = np.zeros_like(j)
    np.testing.assert_allclose(S.ratio(frozen_j, j, 1e-8)["R"], 1.0, rtol=1e-13)


def test_nonfinite_prediction_counts_as_infinite_and_is_kept():
    n, _ = solver_like()
    pred = n.copy()
    pred[1, 5, 3] = np.nan
    result = S.ratio(pred, n, 1e-8)
    assert result["R"][1] == np.inf and not result["finite"][1] and result["R"].size == 4


def test_unresolved_trajectory_has_no_ratio_but_keeps_absolute_error_and_drift():
    n, _ = solver_like()
    still = np.repeat(n[:, :1], n.shape[1], axis=1)
    pred = still + 1e-3
    result = S.ratio(pred, still, 1e-8)
    assert np.isnan(result["R"]).all() and not result["resolved"].any()
    np.testing.assert_allclose(result["absolute"], 128e-3)
    assert np.all(result["drift"] < 1e-12)


def test_selection_takes_the_worse_field_so_one_field_cannot_hide_the_other():
    families = ["A"] * 5 + ["B"] * 5
    drives = ["Z", "C", "P", "L", "D"] * 2
    good = {"R": np.array([np.nan, 0.1, 0.1, 0.1, 0.1] * 2), "finite": np.ones(10, bool)}
    bad = {"R": np.array([np.nan, 2.0, 2.0, 2.0, 2.0] * 2), "finite": np.ones(10, bool)}
    result = S.selection_score({"n": good, "j": bad}, families, drives)
    assert result["score"] == pytest.approx(2.0) and result["median_R_n"] == pytest.approx(0.1)


def test_median_of_an_even_number_of_families_is_the_mean_of_the_central_two():
    families = [f"F{i}" for i in range(4) for _ in range(2)]
    drives = ["C", "P"] * 4
    r = {"R": np.repeat([0.1, 0.2, 0.4, 0.8], 2), "finite": np.ones(8, bool)}
    assert S.selection_score({"n": r, "j": r}, families, drives)["score"] == pytest.approx(0.3)


def test_bootstrap_interval_contains_the_point_and_resamples_within_strata():
    values = np.r_[np.full(12, 0.2), np.full(12, 0.8)]
    strata = ["single"] * 12 + ["double"] * 12
    low, high = S.bootstrap(values, strata, statistic=np.mean, resamples=500)
    assert low == pytest.approx(0.5) and high == pytest.approx(0.5)  # strata sizes fixed, so no spread
    rng = np.random.default_rng(1)
    noisy = rng.random(24)
    low, high = S.bootstrap(noisy, strata, resamples=2000)
    assert low <= np.median(noisy) <= high


def test_phase_labels_by_hand():
    u = np.zeros((5, 8, 3))
    u[1, :] = 1.0                       # C: onset at 0, then free
    u[2, 2:5] = 1.0                     # P: quiet 0-1, onset 2, free 3-4, switch 5, free 6-7
    u[3, 3:6] = 1.0
    u[3, 6:] = 2.0                      # D: quiet 0-2, onset 3, free 4-5, switch 6, free 7
    q, o, s, f = (S.PHASES.index(p) for p in ("quiet", "onset", "switch", "free"))
    labels = S.phase_labels(u)
    assert labels[0].tolist() == [q] * 8
    assert labels[1].tolist() == [o] + [f] * 7
    assert labels[2].tolist() == [q, q, o, f, f, s, f, f]
    assert labels[3].tolist() == [q, q, q, o, f, f, s, f]
    shifted = np.roll(u, 1, axis=1)
    assert not np.array_equal(S.phase_labels(shifted), labels)


def test_switch_share_sees_errors_placed_only_at_switches():
    u = np.zeros((1, 10, 3))
    u[0, 4:7] = 1.0
    labels = S.phase_labels(u)
    targets = np.zeros((1, 10, 255))
    z = targets.copy()
    z[0, 4, :128] = 1.0   # onset row, density only
    z[0, 7, 128:] = 1.0   # second switch row, current only
    result = S.phase_losses(z, targets, labels)
    assert result["n"]["share_switch_intervals"] == pytest.approx(1.0)
    assert result["j"]["share_switch"] == pytest.approx(1.0) and result["j"]["share_onset"] == 0.0
    z[0, 2, :128] = 1.0   # an error before the drive halves the density share
    assert S.phase_losses(z, targets, labels)["n"]["share_switch_intervals"] == pytest.approx(0.5)


def test_tail_masks_partition_and_links_touch_a_tail_site():
    n = np.array([[1e-6, 0.5, 1.0, 0.5, 1e-6]])
    sites, links = S.tail_masks(n, 1e-3)
    assert sites.tolist() == [[True, False, False, False, True]]
    assert links.tolist() == [[True, False, False, True]]


def test_continuity_residual_vanishes_for_an_exact_lattice_flow_and_sees_a_reversed_current():
    # build n_{k+1} = n_k - h D_x(j_mid) with a fixed current, so the trapezoid residual is zero
    rng = np.random.default_rng(2)
    h, dx = 0.1, 0.2
    j = np.repeat(0.01 * rng.standard_normal((1, 1, 127)), 6, axis=1)
    n = np.empty((1, 6, 128))
    n[:, 0] = 0.1
    for k in range(5):
        n[:, k + 1] = n[:, k] - h * S.divergence(j[:, k], dx)
    assert np.abs(S.continuity_residual(n, j, h, dx)).max() < 1e-14
    assert np.abs(S.continuity_residual(n, -j, h, dx)).max() > 1e-3


def test_physical_reports_bulk_and_tail_violations_apart():
    n_ref = np.full((1, 3, 128), 1.0 / (128 * 0.2))
    n_ref[..., :10] = 1e-9
    n = n_ref.copy()
    n[0, 1, 2] = -1e-3                  # negative density in the tail
    n[0, 2, 60] = -2e-3                 # and in the bulk
    j = np.zeros((1, 3, 127))
    j[0, 1, 1] = 1.0                    # infeasible current on a tail link
    result = S.physical(n, j, n_ref, 0.1, 0.2, 1e-3)
    assert result["negative_mass_tail"][0] == pytest.approx(2e-4)
    assert result["negative_mass_bulk"][0] == pytest.approx(4e-4)
    # a negative density also breaks feasibility on its two links, dx^2 j^2 >= 0 > n_i n_i+1:
    # links 1 and 2 in the tail (link 1 also carries the planted current), 59 and 60 in the bulk
    assert result["feasibility_violations_tail"][0] == 2 and result["feasibility_violations_bulk"][0] == 2
    clean = S.physical(n_ref, j, n_ref, 0.1, 0.2, 1e-3)
    assert clean["feasibility_violations_tail"][0] == 1 and clean["feasibility_violations_bulk"][0] == 0
    assert clean["negative_mass_bulk"][0] == 0.0 and clean["negative_mass_tail"][0] == 0.0
