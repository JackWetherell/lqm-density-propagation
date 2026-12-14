"""Tests of the copy and linear baselines.

Expected values are written out by hand from section 7 of brief.md (`n[k]` and
`2 n[k] - n[k - 1]`, with the stationary past at k = 0) for a toy trajectory whose values are
dyadic, so that every comparison is exact. Windows come from `windows.window`, the one
builder, so the tests also pin the row order the baselines rely on. Each check is run against
a deliberately broken predictor that it has to reject.
"""

from __future__ import annotations

import numpy as np
import pytest

import baselines
import synthetic
import windows

DT_AU = 0.05

# Four frames on two grid points, and the drive of the three intervals between them.
N = np.array([[0.5, 0.5],
              [0.75, 0.25],
              [0.25, 0.5],
              [0.125, 1.0]])
U = np.array([[1.0, -1.0],
              [2.0, -2.0],
              [3.0, -3.0]])
# Read-only, so a predictor that wrote to the trajectory would raise.
N.setflags(write=False)
U.setflags(write=False)

# Interval k -> the prediction of frame k + 1, by hand.
COPY_BY_HAND = {0: [0.5, 0.5],      # n[0]
                1: [0.75, 0.25],    # n[1]
                2: [0.25, 0.5]}     # n[2]
LINEAR_BY_HAND = {0: [0.5, 0.5],    # 2 n[0] - n[0], the stationary past
                  1: [1.0, 0.0],    # 2 (0.75, 0.25) - (0.5, 0.5)
                  2: [-0.25, 0.75]}  # 2 (0.25, 0.5) - (0.75, 0.25): negative, and kept so


def assert_by_hand(predictor, by_hand: dict, history: int) -> None:
    for k, expected in by_hand.items():
        got = predictor(windows.window(N, U, k, history, dt_au=DT_AU))
        np.testing.assert_array_equal(got, np.array(expected), err_msg=f"interval {k}")


@pytest.mark.parametrize("history", [1, 2, 8, 32])
def test_copy_by_hand(history):
    assert_by_hand(baselines.copy, COPY_BY_HAND, history)


@pytest.mark.parametrize("history", [2, 8, 32])
def test_linear_by_hand(history):
    assert_by_hand(baselines.linear, LINEAR_BY_HAND, history)


@pytest.mark.parametrize("name, broken, by_hand", [
    ("copies the oldest row", lambda w: w.n_in[0].copy(), COPY_BY_HAND),
    ("copies the frame before the newest", lambda w: w.n_in[-2].copy(), COPY_BY_HAND),
    ("extrapolates backwards", lambda w: 2 * w.n_in[-2] - w.n_in[-1], LINEAR_BY_HAND),
    ("uses the oldest row of a long window", lambda w: 2 * w.n_in[-1] - w.n_in[0],
     LINEAR_BY_HAND),
    ("clips at zero", lambda w: np.maximum(baselines.linear(w), 0.0), LINEAR_BY_HAND),
    ("renormalises to the newest frame", lambda w: baselines.linear(w)
     * w.n_in[-1].sum() / baselines.linear(w).sum(), LINEAR_BY_HAND),
    ("is copy", baselines.copy, LINEAR_BY_HAND),
])
def test_by_hand_check_rejects_a_broken_baseline(name, broken, by_hand):
    with pytest.raises(AssertionError):
        assert_by_hand(broken, by_hand, history=8)


def test_linear_goes_negative_and_changes_the_particle_number():
    prediction = baselines.linear(windows.window(N, U, 2, 2, dt_au=DT_AU))
    assert prediction.min() == -0.25
    # 2 * 0.75 - 1.0 = 0.5, neither the 0.75 of n[2] nor the 1.0 of n[1]
    assert prediction.sum() == 0.5


def test_linear_at_k0_is_n0_exactly():
    # 2 x - x is x in floating point for every finite x, so this holds bit for bit on
    # values that are not round numbers too.
    trajectory = synthetic.make_trajectory("2e", n_points=16, n_intervals=12, seed=3)
    n, u = trajectory["n"], trajectory["u"]
    assert np.any(u[0] != 0), "the drive is on at k = 0, and linear must not see it"
    for history in (2, 8, 32):
        prediction = baselines.linear(windows.window(n, u, 0, history, dt_au=DT_AU))
        assert np.array_equal(prediction, n[0])
    # The check can fail: one interval later the true past is not stationary.
    assert not np.array_equal(baselines.linear(windows.window(n, u, 1, 2, dt_au=DT_AU)), n[1])


def test_linear_needs_two_frames():
    with pytest.raises(ValueError, match="history of 2"):
        baselines.linear(windows.window(N, U, 2, 1, dt_au=DT_AU))


@pytest.mark.parametrize("name", ["copy", "linear"])
def test_baselines_ignore_the_drive(name):
    predictor, history = baselines.BASELINES[name]
    drives = [U, np.zeros_like(U), 1e6 * U, U[::-1].copy(), -U]
    for k in range(3):
        predictions = [predictor(windows.window(N, drive, k, history, dt_au=DT_AU))
                       for drive in drives]
        for prediction in predictions[1:]:
            assert np.array_equal(prediction, predictions[0])


def test_drive_check_detects_a_predictor_that_reads_the_drive():
    def drive_aware(window):
        return window.n_in[-1] + window.u_in[-1]

    with_drive = drive_aware(windows.window(N, U, 1, 2, dt_au=DT_AU))
    without = drive_aware(windows.window(N, np.zeros_like(U), 1, 2, dt_au=DT_AU))
    assert not np.array_equal(with_drive, without)


def assert_new_float64_array(predictor, history: int) -> None:
    window = windows.window(N, U, 2, history, dt_au=DT_AU)
    kept = window.n_in.copy()
    prediction = predictor(window)
    assert isinstance(prediction, np.ndarray)
    assert prediction.shape == (2,) and prediction.dtype == np.float64
    assert not np.shares_memory(prediction, window.n_in)
    prediction[:] = -99.0
    assert np.array_equal(window.n_in, kept)
    assert np.array_equal(N[2], [0.25, 0.5])


@pytest.mark.parametrize("name", ["copy", "linear"])
def test_prediction_is_a_new_float64_array(name):
    assert_new_float64_array(*baselines.BASELINES[name])


@pytest.mark.parametrize("name, broken", [
    ("returns a view of the window", lambda w: w.n_in[-1]),
    ("returns float32", lambda w: w.n_in[-1].astype(np.float32)),
    ("returns every row", lambda w: w.n_in.copy()),
])
def test_new_array_check_rejects_a_broken_predictor(name, broken):
    with pytest.raises(AssertionError):
        assert_new_float64_array(broken, history=2)


def test_registry_names_each_baseline_with_the_history_it_needs():
    assert baselines.BASELINES == {"copy": (baselines.copy, 1), "linear": (baselines.linear, 2)}
    for predictor, history in baselines.BASELINES.values():
        assert predictor(windows.window(N, U, 2, history, dt_au=DT_AU)).shape == (2,)
    # One frame fewer than declared is refused, or is no window at all.
    with pytest.raises(ValueError):
        baselines.linear(windows.window(N, U, 2, baselines.BASELINES["linear"][1] - 1,
                                        dt_au=DT_AU))
    with pytest.raises(ValueError):
        windows.window(N, U, 2, baselines.BASELINES["copy"][1] - 1, dt_au=DT_AU)


def test_float32_window_still_gives_float64():
    window = windows.window(N, U, 2, 2, dt_au=DT_AU)
    narrow = window._replace(n_in=window.n_in.astype(np.float32))
    for predictor in (baselines.copy, baselines.linear):
        assert predictor(narrow).dtype == np.float64
