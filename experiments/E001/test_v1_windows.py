"""Tests of v1_windows: the crop, the compatibility checks, the counts and the report.

Every check is shown one input it accepts and at least one planted fault it has to catch: an
off-centre crop, a builder that leaks the next frame, a drive one row late, a family in two
splits, and so on. Marker arrays make every cell state where it came from, as in
test_windows.py: `n[j, i] = 100 + j + i / 1000` and `u[j, i] = 1000 + j + i / 1000`.

Expected counts are written out by hand from the scheme: K intervals, history 8, horizon 8.
The report is run on the tiny stage-v1 run of conftest.py (64 stored points, 28 intervals),
cropped to its central 32 points.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import families
import manifest
import schema
import v1_sampling
import v1_windows
import windows
from v1_windows import Verdict

DT_AU = 0.05
TABLE = Path(__file__).with_name("v1_families.csv")
TINY_POINTS = 32  # the central half of the tiny grid


def marker_trajectory(n_intervals: int = 40, n_points: int = 128) -> tuple[np.ndarray, np.ndarray]:
    columns = np.arange(n_points) / 1000
    n = 100.0 + np.arange(n_intervals + 1)[:, None] + columns
    u = 1000.0 + np.arange(n_intervals)[:, None] + columns
    return n, u


def stored_grid(n_points: int = 408, dx_bohr: float = 0.2) -> np.ndarray:
    return (np.arange(n_points) - (n_points - 1) / 2) * dx_bohr


# ---- builders with one fault each

def reads_the_next_density(n, u, k, history=8, *, dt_au):
    """The newest input row is n[k + 1], the first target."""
    good = windows.window(n, u, k, history, dt_au=dt_au)
    n_in = good.n_in.copy()
    n_in[-1] = np.asarray(n)[k + 1]
    return good._replace(n_in=n_in)


def drive_one_row_late(n, u, k, history=8, *, dt_au):
    """Pairs n[j] with u[j + 1], so the newest row is the drive of the interval after k."""
    u = np.asarray(u)
    later = np.vstack([u[1:], np.zeros((1, u.shape[1]))])
    return windows.window(n, u, k, history, dt_au=dt_au)._replace(
        u_in=windows.window(n, later, k, history, dt_au=dt_au).u_in)


def drive_one_row_early(n, u, k, history=8, *, dt_au):
    """Pairs n[j] with u[j - 1]."""
    u = np.asarray(u)
    earlier = np.vstack([np.zeros((1, u.shape[1])), u[:-1]])
    return windows.window(n, u, k, history, dt_au=dt_au)._replace(
        u_in=windows.window(n, earlier, k, history, dt_au=dt_au).u_in)


def pads_with_zero_density(n, u, k, history=8, *, dt_au):
    good = windows.window(n, u, k, history, dt_au=dt_au)
    n_in = good.n_in.copy()
    n_in[: good.n_padded] = 0.0
    return good._replace(n_in=n_in)


def pads_with_the_first_drive(n, u, k, history=8, *, dt_au):
    good = windows.window(n, u, k, history, dt_au=dt_au)
    u_in = good.u_in.copy()
    u_in[: good.n_padded] = np.asarray(u)[0]
    return good._replace(u_in=u_in)


def one_row_short(n, u, k, history=8, *, dt_au):
    good = windows.window(n, u, k, history, dt_au=dt_au)
    return good._replace(n_in=good.n_in[1:], u_in=good.u_in[1:])


def wraps_round(n, u, k, history=8, *, dt_au):
    """Takes any interval modulo K, as plain indexing of a concatenated array would."""
    return windows.window(n, u, k % np.asarray(u).shape[0], history, dt_au=dt_au)


def counts_from_the_end(n, u, k, history=8, *, dt_au):
    """Takes a negative interval as NumPy takes a negative index."""
    return windows.window(n, u, k if k >= 0 else k + np.asarray(u).shape[0], history,
                          dt_au=dt_au)


def target_wraps_round(n, k, horizon=1):
    n = np.asarray(n)
    return n[(k + horizon) % n.shape[0]].copy()


def target_one_frame_early(n, k, horizon=1):
    return np.asarray(n)[k + horizon - 1].copy()


# ---- the crop

def test_the_central_128_of_408_points_are_columns_140_to_267():
    x = stored_grid()
    crop = v1_windows.central_slice(x)
    assert (crop.start, crop.stop) == (140, 268)
    x_c = v1_windows.central(x, x)
    assert x_c.shape == (128,)
    assert x_c[0] == pytest.approx(-12.7) and x_c[-1] == pytest.approx(12.7)
    np.testing.assert_allclose(x_c, -x_c[::-1], atol=1e-12)  # still symmetric about zero

    n, u = marker_trajectory(6, 408)
    np.testing.assert_array_equal(v1_windows.central(n, x), n[:, 140:268])
    np.testing.assert_array_equal(v1_windows.central(u, x), u[:, 140:268])
    np.testing.assert_array_equal(v1_windows.central(n[0], x), n[0, 140:268])
    assert v1_windows.central(n, x).dtype == np.float64
    assert v1_windows.central(n.astype(np.float32), x).dtype == np.float32  # never promoted


def test_the_crop_is_a_copy_and_not_a_view():
    x = stored_grid()
    n, _ = marker_trajectory(3, 408)
    cropped = v1_windows.central(n, x)
    assert not np.shares_memory(cropped, n)
    cropped[:] = -1.0
    assert n.min() == 100.0
    assert not np.shares_memory(v1_windows.central(x, x), x)  # a slice of a 1-d array too


@pytest.mark.parametrize("x, n_points, message", [
    (stored_grid() + 0.2, 128, "not symmetric"),      # the grid shifted by one point
    (stored_grid(), 127, "do not centre"),            # 281 points left over
    (stored_grid(), 129, "do not centre"),
    (stored_grid(409), 128, "do not centre"),
    (stored_grid(), 410, "Cannot take"),
    (stored_grid(), 0, "Cannot take"),
    (stored_grid() ** 3, 128, "not uniform"),
    (-stored_grid(), 128, "not uniform"),             # decreasing
])
def test_the_crop_refuses_a_grid_or_a_count_it_cannot_centre(x, n_points, message):
    with pytest.raises(ValueError, match=message):
        v1_windows.central_slice(x, n_points)
    with pytest.raises(ValueError, match=message):
        v1_windows.central(np.zeros((2, x.size)), x, n_points)


def test_the_crop_refuses_an_array_that_is_not_on_the_grid():
    with pytest.raises(ValueError, match="not the grid"):
        v1_windows.central(np.zeros((5, 407)), stored_grid())
    with pytest.raises(TypeError):
        v1_windows.central_slice(stored_grid(), 128.0)


def test_an_odd_count_centres_on_an_odd_grid():
    crop = v1_windows.central_slice(stored_grid(9), 3)
    assert (crop.start, crop.stop) == (3, 6)


def test_the_share_outside_the_crop_by_hand():
    # Eight points at spacing 0.5 bohr, the central four kept. One electron.
    x = stored_grid(8, 0.5)
    n = np.array([[0.02, 0.0, 0.5, 0.48, 0.5, 0.48, 0.0, 0.02],   # 0.04 outside, times dx
                  [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],       # nothing outside
                  [0.2, 0.2, 0.4, 0.4, 0.4, 0.2, 0.1, 0.1]])      # 0.6 outside, times dx
    share = v1_windows.outside_share(n, x, 4, n_electrons=1)
    np.testing.assert_allclose(share, [0.02, 0.0, 0.3], atol=1e-15)
    # Two electrons: the same density is half the share.
    np.testing.assert_allclose(v1_windows.outside_share(n, x, 4, n_electrons=2),
                               [0.01, 0.0, 0.15], atol=1e-15)
    # The crop is not renormalised: what is inside is the rest, not the electron count.
    inside = 0.5 * v1_windows.central(n, x, 4).sum(axis=1)
    np.testing.assert_allclose(inside + share, 0.5 * n.sum(axis=1), atol=1e-15)
    assert v1_windows.outside_share(n, x, 8, n_electrons=1).tolist() == [0.0, 0.0, 0.0]


def test_the_crop_check_passes_the_crop_and_catches_an_off_centre_one():
    x = stored_grid()
    n, _ = marker_trajectory(4, 408)
    good = v1_windows.check_crop(v1_windows.central(n, x), n, x)
    assert good.ok and good.detail["first"] == 140 and good.detail["last"] == 267
    assert v1_windows.check_crop(v1_windows.central(x, x), x, x).ok

    # Planted faults: one column off centre, the wrong width, a renormalised crop.
    assert not v1_windows.check_crop(n[:, 141:269], n, x).ok
    assert not v1_windows.check_crop(n[:, 139:267], n, x).ok
    assert not v1_windows.check_crop(x[141:269], x, x).ok
    assert not v1_windows.check_crop(n[:, 140:267], n, x).ok
    assert not v1_windows.check_crop(1.0001 * n[:, 140:268], n, x).ok
    # A grid that is itself off centre fails whatever was cut from it.
    assert not v1_windows.check_crop(n[:, 140:268], n, x + 0.2).ok


def test_an_off_centre_crop_of_a_zero_drive_is_caught_on_the_grid_and_not_on_the_drive():
    # Why the report checks the crop of x as well: zeros look the same wherever they are cut.
    x = stored_grid()
    zero = np.zeros((4, 408))
    assert v1_windows.check_crop(zero[:, 141:269], zero, x).ok
    assert not v1_windows.check_crop(x[141:269], x, x).ok


# ---- assembly

def test_every_start_gives_eight_inputs_and_eight_targets_of_128_points():
    n, u = marker_trajectory(40)
    verdict = v1_windows.check_assembly(n, u, dt_au=DT_AU)
    assert verdict.ok, verdict.reason
    # K = 40, H = 8: k = 0 ... 32.
    assert verdict.detail["n_starts"] == 33
    assert (verdict.detail["first_start"], verdict.detail["last_start"]) == (0, 32)
    assert verdict.detail["input_shape"] == [8, 128] == verdict.detail["target_shape"]


def test_the_examples_the_assembly_check_accepts_written_out_by_hand():
    n, u = marker_trajectory(40)
    # Start 3: four padded rows, then frames 0 to 3. Targets are frames 4 to 11.
    found = windows.window(n, u, 3, 8, dt_au=DT_AU)
    assert found.n_in[:, 0].tolist() == [100, 100, 100, 100, 100, 101, 102, 103]
    assert found.u_in[:, 0].tolist() == [0, 0, 0, 0, 1000, 1001, 1002, 1003]
    targets = np.stack([windows.target(n, 3, h) for h in range(1, 9)])
    assert targets.shape == (8, 128)
    assert targets[:, 0].tolist() == [104, 105, 106, 107, 108, 109, 110, 111]
    # The last start, 32: frames 25 to 32 in, frames 33 to 40 out, and 40 is the last frame.
    found = windows.window(n, u, 32, 8, dt_au=DT_AU)
    assert found.n_in[:, 0].tolist() == list(range(125, 133))
    assert windows.target(n, 32, 8)[0] == 140 == n[-1, 0]


@pytest.mark.parametrize("broken", [reads_the_next_density, drive_one_row_late,
                                    drive_one_row_early, pads_with_zero_density,
                                    pads_with_the_first_drive, one_row_short])
def test_the_assembly_check_catches_each_broken_builder(broken):
    n, u = marker_trajectory(40)
    verdict = v1_windows.check_assembly(n, u, dt_au=DT_AU, build=broken)
    assert verdict.ok is False and verdict.detail["problems"]


def test_the_assembly_check_catches_a_wrong_target_and_a_short_trajectory():
    n, u = marker_trajectory(40)
    assert not v1_windows.check_assembly(n, u, dt_au=DT_AU, target=target_one_frame_early).ok
    # Seven intervals cannot hold eight targets.
    n, u = marker_trajectory(7)
    assert not v1_windows.check_assembly(n, u, dt_au=DT_AU).ok


# ---- nothing from the future

def test_no_input_depends_on_a_later_frame_or_drive_row():
    n, u = marker_trajectory(40)
    verdict = v1_windows.check_no_future(n, u, dt_au=DT_AU)
    assert verdict.ok and verdict.detail["n_starts"] == 33 and verdict.detail["n_dependent"] == 0


def test_the_future_check_catches_a_leaked_future_frame():
    n, u = marker_trajectory(40)
    verdict = v1_windows.check_no_future(n, u, dt_au=DT_AU, build=reads_the_next_density)
    assert verdict.ok is False
    assert verdict.detail["n_dependent"] == 33 and verdict.detail["first_dependent"][0] == 0


def test_the_future_check_catches_a_leaked_future_drive_row():
    n, u = marker_trajectory(40)
    verdict = v1_windows.check_no_future(n, u, dt_au=DT_AU, build=drive_one_row_late)
    assert verdict.ok is False and verdict.detail["n_dependent"] == 33


def test_the_future_check_is_blind_to_a_fault_that_is_not_in_the_future():
    # A drive one row early reads the past. It is the assembly check that has to catch it.
    n, u = marker_trajectory(40)
    assert v1_windows.check_no_future(n, u, dt_au=DT_AU, build=drive_one_row_early).ok
    assert not v1_windows.check_assembly(n, u, dt_au=DT_AU, build=drive_one_row_early).ok


# ---- the stationary start

def test_the_counts_the_brief_and_the_proposal_state():
    # Section 6 of brief.md: K = 640 gives 640 one-step windows with a stationary start and
    # 633 without for eight frames; the first seven contain padding; k <= K - H.
    # Page 12 of the proposal: 633 full eight-step windows or 632 pairs.
    counts = v1_windows._scheme_counts(640, 8, 8)
    assert counts == {"stationary_start": 633, "exact_history": 626, "padded": 7,
                      "pairs_stationary_start": 632, "pairs_exact_history": 625,
                      "one_step": 640, "one_step_exact": 633}
    assert list(windows.valid_intervals(640, 8, 8))[-1] == 632 == 640 - 8
    assert list(windows.valid_intervals(640, 8, 8, stationary_start=False))[0] == 7


def test_the_stationary_start_check_on_markers():
    n, u = marker_trajectory(40)
    verdict = v1_windows.check_stationary_start(n, u, dt_au=DT_AU)
    assert verdict.ok, verdict.reason
    # K = 40: starts 0 ... 32, without padding 7 ... 32, pairs 0 ... 31.
    assert verdict.detail["counts"]["stationary_start"] == 33
    assert verdict.detail["counts"]["exact_history"] == 26
    assert verdict.detail["counts"]["pairs_stationary_start"] == 32
    assert verdict.detail["counts"]["padded"] == 7
    assert verdict.detail["stated_for_640_intervals"] == {
        "one_step": 640, "one_step_exact": 633, "padded": 7, "eight_step": 633, "pairs": 632}


@pytest.mark.parametrize("broken", [pads_with_zero_density, pads_with_the_first_drive,
                                    drive_one_row_early, reads_the_next_density])
def test_the_stationary_start_check_catches_wrong_padding(broken):
    n, u = marker_trajectory(40)
    assert v1_windows.check_stationary_start(n, u, dt_au=DT_AU, build=broken).ok is False


def test_the_stationary_start_check_catches_a_wrong_count(monkeypatch):
    # A rule that dropped the padded starts would give 626 where the proposal states 633.
    n, u = marker_trajectory(40)
    real = windows.valid_intervals

    def never_padded(n_intervals, history=8, horizon=1, *, stationary_start=True):
        return real(n_intervals, history, horizon, stationary_start=False)

    monkeypatch.setattr(windows, "valid_intervals", never_padded)
    assert v1_windows.check_stationary_start(n, u, dt_au=DT_AU).ok is False


# ---- the drive rows of a forecast

def test_the_window_holds_no_drive_row_after_k_and_the_later_rows_are_stored():
    _, u = marker_trajectory(40)
    verdict = v1_windows.check_forecast_drive(u, dt_au=DT_AU)
    assert verdict.ok, verdict.reason
    detail = verdict.detail
    assert detail["window_rows_relative_to_k"] == [-7, 0]
    assert detail["window_holds_a_row_after_k"] is False
    assert detail["rows_the_caller_slices_relative_to_k"] == [1, 7]
    # The last start is k = 32 and its eighth forecast needs row 32 + 7 = 39, the last of 40.
    assert (detail["last_row_needed"], detail["last_row_stored"]) == (39, 39)
    assert detail["pairs_with_all_rows"] == 32
    # One start too far, a plain slice hands back six rows where seven were wanted.
    assert detail["plain_slice_one_start_too_far"] == {"start": 33, "rows_wanted": 7,
                                                       "rows_returned": 6}
    assert u[34:41].shape[0] == 6  # the slice itself, with no error


def test_the_finding_is_about_the_window_and_not_about_this_check():
    # The existing Window has no field that could hold a later drive row.
    assert windows.Window._fields == ("n_in", "u_in", "relative_time_au", "n_padded")
    n, u = marker_trajectory(40)
    found = windows.window(n, u, 10, 8, dt_au=DT_AU)
    assert found.u_in[:, 0].tolist() == list(range(1003, 1011))  # rows 3 ... 10 and no more


@pytest.mark.parametrize("broken", [drive_one_row_late, drive_one_row_early])
def test_the_forecast_drive_check_catches_a_window_with_shifted_drive_rows(broken):
    _, u = marker_trajectory(40)
    verdict = v1_windows.check_forecast_drive(u, dt_au=DT_AU, build=broken)
    assert verdict.ok is False
    assert verdict.detail["window_holds_a_row_after_k"] is (broken is drive_one_row_late)


# ---- alignment read from the density

def kicked(slopes: np.ndarray, *, n_points: int = 64, dx_bohr: float = 0.2):
    """One electron whose centre accelerates by -slope[j] during interval j. Returns x, n, u."""
    x = stored_grid(n_points, dx_bohr)
    velocity = np.concatenate([[0.0], np.cumsum(-slopes * DT_AU)])
    centre = np.concatenate([[0.0], np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * DT_AU)])
    shape = np.exp(-((x[None, :] - centre[:, None]) ** 2) / 2)
    n = shape / (dx_bohr * shape.sum(axis=1, keepdims=True))
    return x, n, slopes[:, None] * x[None, :]


def pulse(n_intervals: int, spans: list[tuple[int, int, float]]) -> np.ndarray:
    slopes = np.zeros(n_intervals)
    for start, stop, slope in spans:
        slopes[start:stop] = slope
    return slopes


def late(u: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, u.shape[1])), u[:-1]])


def early(u: np.ndarray) -> np.ndarray:
    return np.vstack([u[1:], np.zeros((1, u.shape[1]))])


@pytest.mark.parametrize("spans, rows", [
    ([(0, 5, 0.05)], [0, 2, 5, 7]),                      # on at 0, off at 5
    ([(4, 9, -0.03)], [4, 6, 9, 11]),                    # the other sign, starting later
    ([(0, 4, 0.05), (20, 24, -0.05)], [0, 2, 4, 6, 20, 22, 24, 26]),  # a reversal
    ([(0, 1, 0.05)], [0, 1, 2, 3]),                      # a pulse of one interval
    ([(0, 2, 0.05)], [0, 2, 4]),                         # two: row 2 holds both switches
    ([(0, 3, 0.05)], [0, 2, 3, 5]),
])
def test_the_density_places_every_switch_where_the_drive_array_has_it(spans, rows):
    x, n, u = kicked(pulse(40, spans))
    verdict = v1_windows.check_drive_alignment(n, u, x)
    assert verdict.ok, verdict.reason
    assert verdict.detail["rows_from_density"] == rows == verdict.detail["rows_from_drive"]
    # One electron: the fitted amplitude is -N dt^2, and nothing is left over.
    assert verdict.detail["amplitude_bohr2_per_hartree"] == pytest.approx(-DT_AU**2, rel=1e-6)
    assert verdict.detail["mismatch"] < 1e-6


@pytest.mark.parametrize("spans", [[(0, 5, 0.05)], [(4, 9, -0.03)], [(4, 5, 0.05)],
                                   [(4, 6, 0.05)], [(4, 7, 0.05)], [(4, 8, 0.05)],
                                   [(0, 4, 0.05), (20, 24, -0.05)], [(3, 36, 0.02)]])
def test_a_drive_shifted_by_one_row_either_way_is_caught_from_the_density(spans):
    x, n, u = kicked(pulse(40, spans))
    assert v1_windows.check_drive_alignment(n, u, x).ok
    for shifted in (late(u), early(u), late(late(u)), early(early(u))):
        verdict = v1_windows.check_drive_alignment(n, shifted, x)
        assert verdict.ok is False
        assert verdict.detail["rows_from_density"] != verdict.detail["rows_from_drive"]


def test_a_drive_of_the_wrong_sign_and_a_frozen_density_are_caught():
    x, n, u = kicked(pulse(40, [(0, 5, 0.05)]))
    wrong_sign = v1_windows.check_drive_alignment(n, -u, x)
    assert wrong_sign.ok is False and "does not accelerate against" in wrong_sign.reason
    # The amplitude is fitted, so this check does not test the size of the tilt.
    assert v1_windows.check_drive_alignment(n, 2 * u, x).ok
    frozen = np.broadcast_to(n[0], n.shape)
    assert v1_windows.check_drive_alignment(frozen, u, x).ok is False


def test_the_density_check_does_not_apply_to_a_drive_without_a_net_force():
    x, n, u = kicked(pulse(40, [(0, 5, 0.05)]))
    zero = v1_windows.check_drive_alignment(n, np.zeros_like(u), x)
    assert zero.ok is None and zero.detail == {"applicable": False}
    bump = (np.arange(40) < 5)[:, None] * np.exp(-(x - 1.0) ** 2)[None, :]
    assert v1_windows.check_drive_alignment(n, bump, x).ok is None


def test_the_rows_of_each_drive_from_the_pulse_parameters():
    # Section 4 of the brief with m = 20, q = 160.
    assert not v1_windows.drive_on("Z", 20, 160, 640).any()
    for drive_id in ("T+", "T-", "L", "W"):
        on = v1_windows.drive_on(drive_id, 20, 160, 640)
        assert np.nonzero(on)[0].tolist() == list(range(20))
    for drive_id in ("B+", "B-"):
        assert np.nonzero(v1_windows.drive_on(drive_id, 20, 160, 640))[0].tolist() == (
            list(range(20)) + list(range(160, 180)))
    with pytest.raises(ValueError, match="do not fit"):
        v1_windows.drive_on("B+", 20, 630, 640)
    with pytest.raises(ValueError, match="Unknown drive"):
        v1_windows.drive_on("T+U", 20, 160, 640)


def test_the_table_check_passes_the_tables_rows_and_catches_a_shifted_row():
    x = stored_grid(16)
    u = v1_windows.drive_on("B+", 4, 20, 40)[:, None] * (0.05 * x)[None, :]
    good = v1_windows.check_drive_table(u, "B+", 4, 20)
    assert good.ok and good.detail["rows_on"] == [[0, 3], [20, 23]]
    shifted = v1_windows.check_drive_table(late(u), "B+", 4, 20)
    assert shifted.ok is False and shifted.detail["rows_on"] == [[1, 4], [21, 24]]
    assert v1_windows.check_drive_table(u, "T+", 4, 20).ok is False  # not the drive it names
    assert v1_windows.check_drive_table(u, "B+", 4, 24).ok is False  # not the table's q


def test_two_drives_part_one_frame_after_the_first_row_in_which_they_differ():
    q = 20
    x, n_t, u_t = kicked(pulse(40, [(0, 4, 0.05)]))
    _, n_b, u_b = kicked(pulse(40, [(0, 4, 0.05), (q, q + 4, -0.05)]))
    verdict = v1_windows.check_branch(n_t, u_t, n_b, u_b, 0.2, 1)
    assert verdict.ok, verdict.reason
    assert verdict.detail["first_row_that_differs"] == q
    assert verdict.detail["first_frame_parted"] == q + 1
    assert verdict.detail["largest_distance_through_q"] == 0.0
    assert verdict.detail["distance_at_q_plus_1"] > 1e-6

    # Planted: the B drive stored one row late, then one row early, with the same densities.
    assert v1_windows.check_branch(n_t, u_t, n_b, late(u_b), 0.2, 1).ok is False
    second_only = u_b - u_t  # shift the second pulse alone, so that row q - 1 differs first
    assert v1_windows.check_branch(n_t, u_t, n_b, u_t + early(second_only), 0.2, 1).ok is False
    # Planted: a density that has already departed at frame q.
    leaked = n_b.copy()
    leaked[q] = n_b[q + 2]
    assert v1_windows.check_branch(n_t, u_t, leaked, u_b, 0.2, 1).ok is False
    assert v1_windows.check_branch(n_t, u_t, n_t, u_t, 0.2, 1).ok is False  # nothing differs


# ---- the ends of a trajectory

def test_a_window_cannot_reach_past_either_end_of_its_trajectory():
    n, u = marker_trajectory(40)
    verdict = v1_windows.check_boundaries(n, u, dt_au=DT_AU)
    assert verdict.ok, verdict.reason
    assert verdict.detail == {"last_start": 32, "last_target_frame": 40, "last_frame_stored": 40}


def test_the_boundary_check_catches_a_builder_or_a_target_that_wraps_round():
    n, u = marker_trajectory(40)
    wrapped = v1_windows.check_boundaries(n, u, dt_au=DT_AU, build=wraps_round)
    assert wrapped.ok is False and "the window of interval 40" in wrapped.detail["answered"]
    wrapped = v1_windows.check_boundaries(n, u, dt_au=DT_AU, target=target_wraps_round)
    assert wrapped.ok is False and len(wrapped.detail["answered"]) == 3
    negative = v1_windows.check_boundaries(n, u, dt_au=DT_AU, build=counts_from_the_end)
    assert negative.ok is False and negative.detail["answered"] == ["the window of interval -1"]


# ---- families and splits

def isolation_inputs() -> tuple[list[dict], dict[str, str], dict[str, str]]:
    split_of = {"V1S001": "train", "V1S002": "validation", "V1D001": "test"}
    group_of = {"V1S001": "g1:a", "V1S002": "g1:b", "V1D001": "g1:c"}
    index = [{"trajectory_id": f"{family}.1e.g408.{drive}", "family_id": family,
              "split": split_of[family], "group": group_of[family], "first_start": 0,
              "last_start": 632, "n_intervals": 640}
             for family in split_of for drive in ("Z", "T+", "B+")]
    return index, split_of, group_of


def test_every_window_carries_the_split_of_its_family():
    index, split_of, group_of = isolation_inputs()
    verdict = v1_windows.check_isolation(index, split_of, group_of)
    assert verdict.ok, verdict.reason
    assert verdict.detail["n_trajectories"] == 9 and verdict.detail["n_families"] == 3


def test_a_family_assigned_to_two_splits_is_caught():
    index, split_of, group_of = isolation_inputs()
    index[1]["split"] = "validation"  # one trajectory of the train family V1S001
    verdict = v1_windows.check_isolation(index, split_of, group_of)
    assert verdict.ok is False
    assert "family V1S001 carries the splits ['train', 'validation']" in verdict.detail["problems"]


def test_a_family_in_another_split_than_the_tables_is_caught():
    index, split_of, group_of = isolation_inputs()
    for record in index[:3]:
        record["split"] = "test"  # the whole family moved, consistently
    verdict = v1_windows.check_isolation(index, split_of, group_of)
    assert verdict.ok is False and "the table says 'train'" in verdict.reason


def test_one_potential_under_two_family_ids_in_two_splits_is_caught():
    # V1S002 is the mirror image of V1S001 and so has its group key, in another split.
    index, split_of, group_of = isolation_inputs()
    group_of["V1S002"] = group_of["V1S001"]
    for record in index:
        record["group"] = group_of[record["family_id"]]
    verdict = v1_windows.check_isolation(index, split_of, group_of)
    assert verdict.ok is False and "is in the splits ['train', 'validation']" in verdict.reason
    # The same holds for a family of the table that has no trajectory here yet.
    index, split_of, group_of = isolation_inputs()
    split_of["V1S099"], group_of["V1S099"] = "test", group_of["V1S001"]
    assert v1_windows.check_isolation(index, split_of, group_of).ok is False


@pytest.mark.parametrize("change, message", [
    (lambda index: index.append(dict(index[0])), "listed twice"),
    (lambda index: index[0].update(family_id="V1S002"), "filed under family"),
    (lambda index: index[0].update(family_id="V1X001", trajectory_id="V1X001.1e.g408.Z"),
     "not in the table"),
    (lambda index: index[0].update(split="training"), "carries the split 'training'"),
    (lambda index: index[0].update(group="g1:z"), "group key"),
    (lambda index: index[0].update(last_start=633), "do not keep 8 targets"),
])
def test_the_isolation_check_catches_each_bookkeeping_fault(change, message):
    index, split_of, group_of = isolation_inputs()
    change(index)
    verdict = v1_windows.check_isolation(index, split_of, group_of)
    assert verdict.ok is False
    assert any(message in problem for problem in verdict.detail["problems"])


# ---- dtype and units

def test_windows_of_the_crop_are_float64_and_hold_the_stored_values():
    x = stored_grid()
    n, u = marker_trajectory(40, 408)
    cropped = {"n": v1_windows.central(n, x), "u": v1_windows.central(u, x)}
    verdict = v1_windows.check_dtype_units({"n": n, "u": u}, cropped, dt_au=DT_AU)
    assert verdict.ok, verdict.reason
    assert verdict.detail["units"] == {"n": "bohr^-1", "u": "hartree"}
    assert set(verdict.detail["dtypes"].values()) == {"<f8"}


def test_the_dtype_check_catches_float32_and_a_rescaled_crop():
    x = stored_grid()
    n, u = marker_trajectory(40, 408)
    cropped = {"n": v1_windows.central(n, x), "u": v1_windows.central(u, x)}
    # A float32 archive: windows.window would promote it without a word.
    assert windows.window(n.astype(np.float32), u, 5, dt_au=DT_AU).n_in.dtype == np.float64
    single = v1_windows.check_dtype_units({"n": n.astype(np.float32), "u": u}, cropped,
                                          dt_au=DT_AU)
    assert single.ok is False and "float32" in single.reason
    single = v1_windows.check_dtype_units({"n": n, "u": u},
                                          {**cropped, "u": cropped["u"].astype(np.float32)},
                                          dt_au=DT_AU)
    assert single.ok is False
    # A crop renormalised to the electron count is no longer the stored density.
    rescaled = {**cropped, "n": cropped["n"] * 1.0001}
    assert v1_windows.check_dtype_units({"n": n, "u": u}, rescaled, dt_au=DT_AU).ok is False
    # Probabilities per point instead of a density per bohr: the unit changed.
    per_point = {**cropped, "n": cropped["n"] * 0.2}
    assert v1_windows.check_dtype_units({"n": n, "u": u}, per_point, dt_au=DT_AU).ok is False


def test_the_input_quality_check_holds_the_briefs_tolerances():
    x = stored_grid(64)
    _, n, _ = kicked(pulse(10, [(0, 5, 0.05)]))
    assert v1_windows.check_input_quality(n, x, 1).ok
    lost = n.copy()
    lost[4] *= 1 - 1e-7  # particle number off by 1e-7
    assert v1_windows.check_input_quality(lost, x, 1).ok is False
    negative = n.copy()
    negative[2, 0] = -1e-11
    assert v1_windows.check_input_quality(negative, x, 1).ok is False
    broken = n.copy()
    broken[1, 1] = np.nan
    assert v1_windows.check_input_quality(broken, x, 1).ok is False
    assert v1_windows.check_input_quality(n, x, 2).ok is False  # one electron is not two


# ---- counts from the pulse parameters alone

def test_counts_of_each_drive_by_hand():
    # m = 20, q = 160, K = 640, eight in and eight out. Starts k = 0 ... 632.
    def counts(drive_id, symmetric=False):
        return v1_windows.trajectory_counts(drive_id, 20, 160, 640, centred_symmetric=symmetric)

    # T+. Window k covers rows max(0, k - 7) ... k, and rows 0 ... 19 are on: driven for
    # k = 0 ... 26. After the pulse: k - 7 > 19, k = 27 ... 632.
    tilt = counts("T+")
    assert tilt["stationary_start"] == {
        "windows": 633, "padded": 7, "driven": 27, "zero_drive": 606, "post_pulse": 606,
        "unique": 633, "within": 0, "shared_past": 0, "mirror": 0, "direct_repeats": 0,
        "padded_repeats": 0, "identical_to_initial": 0, "pairs": 632, "pairs_shared_past": 0}
    # Without the stationary start k = 7 ... 632: 626 windows, driven for k = 7 ... 26.
    assert tilt["exact_history"]["windows"] == 626 and tilt["exact_history"]["padded"] == 0
    assert tilt["exact_history"]["driven"] == 20 and tilt["exact_history"]["pairs"] == 625
    assert counts("L") == tilt == counts("W")

    # Z. Every example is the initial density sixteen times with zero drive: one example.
    zero = counts("Z")["stationary_start"]
    assert (zero["windows"], zero["identical_to_initial"]) == (633, 633)
    assert (zero["unique"], zero["within"], zero["direct_repeats"]) == (1, 632, 632)
    assert (zero["padded"], zero["padded_repeats"]) == (7, 6)  # k = 0 leads, k = 1 ... 6 repeat
    assert (zero["driven"], zero["zero_drive"], zero["post_pulse"]) == (0, 633, 0)
    cold = counts("Z")["exact_history"]
    assert (cold["windows"], cold["unique"], cold["within"]) == (626, 1, 625)

    # B+. The second pulse is rows 160 ... 179: driven also for k = 160 ... 186. After the
    # last pulse: k - 7 > 179, k = 187 ... 632. Shared with T+ while k + 8 <= 160: k <= 152.
    reversal = counts("B+")["stationary_start"]
    assert (reversal["driven"], reversal["zero_drive"], reversal["post_pulse"]) == (54, 579, 446)
    assert (reversal["shared_past"], reversal["unique"]) == (153, 480)
    assert (reversal["padded_repeats"], reversal["mirror"]) == (7, 0)
    # A pair needs frame k + 9 as well: shared while k + 9 <= 160.
    assert (reversal["pairs"], reversal["pairs_shared_past"]) == (632, 152)
    # Without the stationary start the shared examples are k = 7 ... 152.
    assert counts("B+")["exact_history"]["shared_past"] == 146

    # On a potential that is symmetric about the grid centre the opposite tilt is the mirror
    # image: all of T-, and what B- does not already share with T-.
    assert counts("T-")["stationary_start"]["mirror"] == 0
    mirrored = counts("T-", symmetric=True)["stationary_start"]
    assert (mirrored["mirror"], mirrored["unique"], mirrored["padded_repeats"]) == (633, 0, 7)
    mirrored = counts("B-", symmetric=True)["stationary_start"]
    assert (mirrored["shared_past"], mirrored["mirror"], mirrored["unique"]) == (153, 480, 0)
    assert counts("T+", symmetric=True) == tilt  # the positive tilt leads

    for drive_id in v1_windows.DRIVES:
        for start in counts(drive_id, symmetric=True).values():
            assert (start["unique"] + start["within"] + start["shared_past"] + start["mirror"]
                    == start["windows"])


def test_a_potential_is_symmetric_about_the_centre_only_if_its_wells_are():
    assert v1_windows.is_centred_symmetric(((2.3, -1.6, 1.05), (2.3, 1.6, 1.05)))
    assert v1_windows.is_centred_symmetric(((2.4, 0.0, 1.1),))
    assert v1_windows.is_centred_symmetric(((2.4, -0.0, 1.1),))
    assert not v1_windows.is_centred_symmetric(((2.4, -0.19, 1.1),))          # off centre
    assert not v1_windows.is_centred_symmetric(((2.3, -1.6, 1.05), (2.3, 1.7, 1.05)))
    assert not v1_windows.is_centred_symmetric(((2.3, -1.6, 1.05), (2.2, 1.6, 1.05)))


def table_rows() -> list[dict]:
    """The frozen table read with the csv module, independently of v1_sampling."""
    with TABLE.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_window_totals_of_the_one_electron_dataset_from_the_frozen_table():
    rows, split_of = v1_sampling.read_table(TABLE)
    counts = v1_windows.dataset_counts(rows, split_of, 640)
    assert counts["scheme"] == {"history": 8, "horizon": 8, "stride": 1, "n_intervals": 640}
    assert counts["per_trajectory"]["stationary_start"] == 633

    # 168, 36 and 36 families of seven trajectories: 1,176, 252 and 252.
    by_hand = {"train": (168, 1176, 744_408, 736_176, 743_232),
               "validation": (36, 252, 159_516, 157_752, 159_264),
               "test": (36, 252, 159_516, 157_752, 159_264)}
    assert 1176 * 633 == 744_408 and 1176 * 626 == 736_176 and 1176 * 632 == 743_232
    assert 252 * 633 == 159_516 and 252 * 626 == 157_752 and 252 * 632 == 159_264
    table = table_rows()
    for split, (n_families, n_trajectories, with_start, without, pairs) in by_hand.items():
        found = counts["by_split"][split]
        assert (found["families"], found["trajectories"]) == (n_families, n_trajectories)
        start = found["stationary_start"]
        assert (start["windows"], start["pairs"]) == (with_start, pairs)
        assert found["exact_history"]["windows"] == without
        assert start["padded"] == 7 * n_trajectories
        # One undriven trajectory a family: 633 identical examples, 632 of them repeats.
        assert start["identical_to_initial"] == 633 * n_families
        assert start["within"] == 632 * n_families
        # Two B drives a family, each sharing k = 0 ... q - 8 with its T drive.
        of_split = [row for row in table if row["split"] == split]
        shared = sum(2 * (int(row["q"]) - 7) for row in of_split)
        assert start["shared_past"] == shared
        assert found["exact_history"]["shared_past"] == sum(2 * (int(row["q"]) - 14)
                                                            for row in of_split)
        assert start["pairs_shared_past"] == sum(2 * (int(row["q"]) - 8) for row in of_split)
        # Mirror images: T- and the rest of B-, on the symmetric double wells. No single
        # well of the table sits at the centre.
        assert not any(row["class"] == "single" and float(row["c1"]) == 0 for row in table)
        mirror = sum(633 + 633 - (int(row["q"]) - 7) for row in of_split
                     if row["class"] == "symmetric")
        assert start["mirror"] == mirror
        assert start["unique"] == with_start - 632 * n_families - shared - mirror
        # Padded repeats: six of Z, seven of each B, and on a symmetric well seven of T-.
        assert start["padded_repeats"] == 20 * n_families + 7 * sum(
            row["class"] == "symmetric" for row in of_split)
        # Driven: m + 7 starts for each pulse, one pulse in T+, T-, L, W and two in B+, B-.
        assert start["driven"] == sum(8 * (int(row["m"]) + 7) for row in of_split)

    total = counts["total"]
    assert (total["families"], total["trajectories"]) == (240, 1680)
    assert total["stationary_start"]["windows"] == 1_063_440 == 1680 * 633
    assert total["exact_history"]["windows"] == 1_051_680 == 1680 * 626
    for key in ("windows", "unique", "within", "shared_past", "mirror", "padded"):
        assert total["stationary_start"][key] == sum(
            counts["by_split"][split]["stationary_start"][key] for split in by_hand)
        assert total["stationary_start"][key] == sum(
            group["stationary_start"][key] for group in counts["by_drive"].values())
    assert list(counts["by_drive"]) == list(v1_windows.DRIVES)
    assert counts["by_drive"]["Z"]["stationary_start"]["unique"] == 240
    assert counts["by_split_and_drive"]["test/B+"]["trajectories"] == 36
    assert {name: group["families"] for name, group in counts["by_class"].items()} == {
        "single": 80, "symmetric": 80, "asymmetric": 80}


# ---- the table, split by split

def test_split_summary_of_a_small_table_by_hand():
    def row(family_id, cls, wells, tilt, m, q):
        return v1_sampling.Row(family_id, cls, wells, tilt, m, q)

    rows = [row("V1S001", "single", ((2.0, 0.1, 1.0),), 0.02, 8, 120),
            row("V1S002", "single", ((2.4, -0.3, 1.1),), 0.03, 12, 160),
            row("V1S003", "single", ((2.8, 0.5, 1.4),), 0.05, 40, 240),
            row("V1S004", "single", ((3.0, 0.0, 1.2),), 0.04, 16, 200),
            row("V1S005", "single", ((2.2, 0.2, 1.3),), 0.03, 20, 180),
            row("V1S006", "single", ((2.9, 0.6, 1.0),), 0.06, 24, 100),
            row("V1D001", "symmetric", ((2.1, -1.6, 1.0), (2.1, 1.6, 1.0)), 0.02, 8, 120)]
    split_of = {"V1S001": "train", "V1S002": "train", "V1S003": "train", "V1S004": "train",
                "V1S005": "validation", "V1S006": "test", "V1D001": "train"}
    summary = v1_windows.split_summary(rows, split_of)
    assert summary["families"] == {
        "by_class": {"single": {"train": 4, "validation": 1, "test": 1},
                     "symmetric": {"train": 1, "validation": 0, "test": 0}},
        "by_split": {"train": 5, "validation": 1, "test": 1}, "total": 7}
    single = summary["parameters"]["by_class"]["single"]
    # Train depths 2.0, 2.4, 2.8, 3.0: quartiles by linear interpolation at ranks 0.75,
    # 1.5 and 2.25.
    assert single["A1"]["train"] == pytest.approx(
        {"count": 4, "min": 2.0, "q1": 2.3, "median": 2.6, "q3": 2.85, "max": 3.0})
    assert single["m"]["train"] == pytest.approx(
        {"count": 4, "min": 8, "q1": 11, "median": 14, "q3": 22, "max": 40})
    assert single["A1"]["test"] == {"count": 1, "min": 2.9, "q1": 2.9, "median": 2.9,
                                    "q3": 2.9, "max": 2.9}
    assert "A2" not in single  # a single well has no second well
    assert summary["parameters"]["by_class"]["symmetric"]["c1"]["train"]["min"] == -1.6
    assert summary["parameters"]["all_classes"]["F"]["train"]["count"] == 5
    assert summary["parameters"]["units"]["F"] == "hartree/bohr"

    # Validation lies inside the training range in every column. The test family does not:
    # its centre 0.6 is above 0.5, its tilt 0.06 above 0.05, its q = 100 below 120.
    outside = {(item["split"], item["parameter"]) for item in summary["outside_training_range"]}
    assert outside == {("test", "c1"), ("test", "F"), ("test", "q")}
    centre = next(item for item in summary["outside_training_range"]
                  if item["parameter"] == "c1")
    assert (centre["max"], centre["train_max"], centre["class"]) == (0.6, 0.5, "single")
    json.dumps(summary, allow_nan=False)


def test_split_summary_of_the_frozen_table():
    rows, split_of = v1_sampling.read_table(TABLE)
    summary = v1_windows.split_summary(rows, split_of)
    assert summary["families"]["by_split"] == {"train": 168, "validation": 36, "test": 36}
    for cls in families.CLASS_ORDER:
        assert summary["families"]["by_class"][cls] == {"train": 56, "validation": 12, "test": 12}
    # Spot check against the csv module: the tilt of the asymmetric test families.
    tilts = sorted(float(row["F"]) for row in table_rows()
                   if row["class"] == "asymmetric" and row["split"] == "test")
    found = summary["parameters"]["by_class"]["asymmetric"]["F"]["test"]
    assert (found["count"], found["min"], found["max"]) == (12, tilts[0], tilts[-1])
    assert found["median"] == pytest.approx(0.5 * (tilts[5] + tilts[6]))
    # Every exception that is reported is real, and none is left out.
    table = table_rows()
    columns = ("A1", "c1", "w1", "A2", "c2", "w2", "F", "m", "q")
    expected = set()
    for cls in families.CLASS_ORDER:
        for column in columns:
            def values(split):
                return [float(row[column]) for row in table
                        if row["class"] == cls and row["split"] == split and row[column]]
            train = values("train")
            for split in ("validation", "test"):
                held = values(split)
                if held and (min(held) < min(train) or max(held) > max(train)):
                    expected.add((cls, column, split))
    assert {(item["class"], item["parameter"], item["split"])
            for item in summary["outside_training_range"]} == expected


# ---- stored archives and the seal

def test_a_sealed_archive_gives_its_grids_and_drive_and_refuses_its_density(tiny_v1):
    path = tiny_v1["run_dir"] / "trajectories" / schema.archive_name("V1S001.1e.g408.T+")
    sealed = v1_windows.Stored(path, sealed=True)
    assert sealed["trajectory_id"] == "V1S001.1e.g408.T+" and sealed["sector"] == "1e"
    assert sealed["x"].shape == (64,) and sealed["u"].shape == (28, 64) and sealed["t"].size == 29
    for key in ("n", "v0", "j_link", "X", "X2", "norm2", "N_left", "E_kin", "E_int"):
        with pytest.raises(v1_windows.Sealed):
            sealed[key]
    # The shape and dtype come from the header, with no array read.
    assert sealed.header("n") == ("<f8", (29, 64))
    assert set(sealed) == set(schema.expected_keys("1e"))

    open_ = v1_windows.Stored(path, sealed=False)
    assert open_["n"].shape == (29, 64) and open_["n"].dtype == np.float64

    cropped = v1_windows.Stored(path, sealed=False, n_points=TINY_POINTS)
    assert list(cropped) == list(v1_windows.CROPPED_KEYS) and len(cropped) == 12
    assert cropped["n"].shape == (29, 32) and cropped["u"].shape == (28, 32)
    assert cropped["x"].shape == (32,) == cropped["v0"].shape and cropped["t"].size == 29
    np.testing.assert_array_equal(cropped["n"], open_["n"][:, 16:48])
    with pytest.raises(KeyError):
        cropped["X"]  # a moment of the whole grid is not a moment of the crop
    with pytest.raises(KeyError):
        open_["psi"]
    with pytest.raises(v1_windows.Sealed):
        v1_windows.Stored(path, sealed=True, n_points=TINY_POINTS)["n"]


# ---- the report on the tiny run

def tiny_table(tiny_v1: dict) -> Path:
    return tiny_v1["root"] / "v1_families.csv"


def without_times(summary: dict) -> dict:
    return {key: value for key, value in summary.items() if key not in ("wall_time_s",
                                                                        "timings_s")}


def resplit(tiny_v1: dict, tmp_path: Path, split_of: dict[str, str]) -> Path:
    """Write the tiny table again with other splits. Returns the new table."""
    rows, _ = v1_sampling.read_table(tiny_table(tiny_v1))
    table = tmp_path / "resplit.csv"
    table.write_text(v1_sampling.table_text(rows, split_of), encoding="utf-8")
    return table


def name_table(run_dir: Path, table: Path) -> None:
    """Make a copied run's manifest name `table`, as a run generated from it would."""
    document = manifest.load(run_dir / "manifest.json")
    document["header"]["families_sha256"] = hashlib.sha256(table.read_bytes()).hexdigest()
    (run_dir / "manifest.json").unlink()
    manifest.write(run_dir / "manifest.json",
                   manifest.build(document["header"], document["trajectories"]))


@pytest.fixture(scope="module")
def tiny_report(tiny_v1) -> dict:
    return v1_windows.report([tiny_v1["run_dir"]], tiny_table(tiny_v1), n_points=TINY_POINTS)


def test_the_report_passes_every_check_on_the_tiny_run(tiny_report):
    statuses = {name: check["status"] for name, check in tiny_report["checks"].items()}
    assert statuses == dict.fromkeys(statuses, "PASS"), tiny_report["checks"]
    assert tiny_report["verdict"] == "PASS"
    assert set(statuses) == {
        "integrity", "crop", "assembly", "no_future", "stationary_start", "forecast_drive",
        "drive_table", "drive_alignment", "branch", "boundaries", "dtype_units",
        "input_quality", "census_matches_table", "isolation", "table_matches_run",
        "repeats_match_table"}
    json.dumps(tiny_report, allow_nan=False)  # plain JSON data
    assert tiny_report["wall_time_s"] > 0 and tiny_report["timings_s"]["total"] > 0
    assert "/" not in json.dumps(tiny_report["sources"])  # no path, only IDs and hashes

    scheme = tiny_report["scheme"]
    assert (scheme["history"], scheme["horizon"], scheme["stride"]) == (8, 8, 1)
    assert (scheme["n_central_points"], scheme["n_stored_points"]) == (32, 64)
    assert (scheme["crop_first"], scheme["crop_last"], scheme["n_intervals"]) == (16, 47, 28)
    # One electron only: 3 families of 7 drives, although the run may hold both sectors.
    assert tiny_report["sector"] == "1e" and tiny_report["n_trajectories"] == 21
    assert tiny_report["families_by_split"] == {"train": 3, "validation": 0, "test": 0}
    checks = tiny_report["checks"]
    assert checks["assembly"]["n_checked"] == 21 and checks["integrity"]["n_checked"] == 21
    # The density places the switches of the four tilt drives of each family, and each B
    # drive is compared with its T drive.
    assert checks["drive_alignment"]["n_checked"] == 12
    assert checks["drive_alignment"]["n_not_applicable"] == 9
    assert checks["branch"]["n_checked"] == 6
    assert checks["forecast_drive"]["example"]["window_holds_a_row_after_k"] is False
    assert set(checks["forecast_drive"]["alignment"]) == {"drive_table", "drive_alignment",
                                                         "branch"}


def test_the_reports_counts_on_the_tiny_run_by_hand(tiny_report, tiny_v1):
    # K = 28: starts k = 0 ... 20 with the stationary start, 7 ... 20 without, pairs 0 ... 19.
    stored = tiny_report["counts"]["stored"]
    assert stored["per_trajectory"] == {
        "stationary_start": 21, "exact_history": 14, "padded": 7, "pairs_stationary_start": 20,
        "pairs_exact_history": 13, "one_step": 28, "one_step_exact": 21}
    assert stored["total"]["trajectories"] == 21
    assert stored["total"]["stationary_start"]["windows"] == 21 * 21
    assert stored["total"]["exact_history"]["windows"] == 21 * 14
    # The three families have q = 20, 16 and 22: each B drive shares k = 0 ... q - 8.
    rows, _ = v1_sampling.read_table(tiny_table(tiny_v1))
    assert sorted(row.second_pulse_start for row in rows) == [16, 20, 22]
    shared = 2 * ((20 - 7) + (16 - 7) + (22 - 7))
    assert stored["total"]["stationary_start"]["shared_past"] == shared
    from_table = tiny_report["counts"]["from_table"]["total"]["stationary_start"]
    assert from_table["shared_past"] == shared and from_table["within"] == 3 * 20
    # Found again from the cropped densities, by repeats.py.
    content = tiny_report["counts"]["by_content"]
    assert content["total"]["examples"] == 441 and content["total"]["shared_past"] == shared
    assert content["total"]["within"] == 60
    # Only V1D001 is symmetric about the centre: T- (21) and the rest of B- (21 - 9).
    assert content["total"]["mirror"] == 21 + 12 == from_table["mirror"]
    assert content["total"]["unique"] == 441 - 60 - shared - 33 == from_table["unique"]
    assert content["reflection"]["centre"] == 1
    assert content["splits_counted"] == ["train"]


def test_the_report_is_the_same_twice_and_without_the_two_electron_archives(tiny_report, tiny_v1,
                                                                            copy_run):
    again = v1_windows.report(tiny_v1["run_dir"], tiny_table(tiny_v1), n_points=TINY_POINTS)
    assert without_times(again) == without_times(tiny_report)
    copy = copy_run(tiny_v1["run_dir"])
    for path in (copy / "trajectories").glob("*.2e.*.npz"):
        path.unlink()
    alone = v1_windows.report([copy], tiny_table(tiny_v1), n_points=TINY_POINTS)
    assert without_times(alone) == without_times(tiny_report)


def test_scaling_by_hand_on_the_training_families(tiny_report, tiny_v1):
    scaling = tiny_report["scaling"]
    assert (scaling["split"], scaling["fitted_on"], scaling["n_points"]) == ("train", "train", 32)
    fields = scaling["sectors"]["1e"]["fields"]
    assert list(scaling["sectors"]) == ["1e"]
    assert scaling["sectors"]["1e"]["n_trajectories"] == 21
    directory = tiny_v1["run_dir"] / "trajectories"
    n, u, v0 = [], [], []
    for path in sorted(directory.glob("*.1e.*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            n.append(archive["n"][:, 16:48])
            u.append(archive["u"][:, 16:48])
            if path.name.endswith(".Z.npz"):
                v0.append(archive["v0"][16:48])
    for name, arrays, units in (("n", n, "bohr^-1"), ("u", u, "hartree"), ("v0", v0, "hartree")):
        pooled = np.concatenate([array.ravel() for array in arrays])
        found = fields[name]
        assert found["count"] == pooled.size and found["units"] == units
        assert found["mean"] == pytest.approx(pooled.mean(), rel=1e-12, abs=1e-15)
        assert found["rms"] == pytest.approx(np.sqrt(np.mean(pooled**2)), rel=1e-12)
        assert found["std"] == pytest.approx(pooled.std(), rel=1e-9)
        assert (found["min"], found["max"]) == (pooled.min(), pooled.max())
    assert fields["n"]["count"] == 21 * 29 * 32 and fields["v0"]["count"] == 3 * 32


def test_held_out_extremes_leave_the_scaling_unchanged_and_the_test_split_unread(
        tiny_v1, tmp_path, copy_run, rewrite_archive, refresh_manifest):
    split_of = {"V1S001": "train", "V1D001": "validation", "V1A002": "test"}
    table = resplit(tiny_v1, tmp_path, split_of)
    clean = copy_run(tiny_v1["run_dir"], "clean")
    name_table(clean, table)
    before = v1_windows.report([clean], table, n_points=TINY_POINTS)
    assert before["verdict"] == "PASS", before["checks"]
    assert before["scaling"]["sectors"]["1e"]["families"] == ["V1S001"]
    assert before["scaling"]["sectors"]["1e"]["n_trajectories"] == 7

    # Planted: an enormous density in every validation trajectory, and a density that is not
    # even finite in every test trajectory. The manifest is rewritten to match the files.
    planted = copy_run(tiny_v1["run_dir"], "planted")
    for drive_id in v1_windows.DRIVES:
        rewrite_archive(planted, f"V1D001.1e.g408.{drive_id}",
                        lambda fields: fields["n"].__setitem__((3, 20), 1e6))
        rewrite_archive(planted, f"V1A002.1e.g408.{drive_id}",
                        lambda fields: fields.update(n=np.full_like(fields["n"], np.nan),
                                                     X=np.full_like(fields["X"], np.nan)))
    refresh_manifest(planted)
    name_table(planted, table)
    after = v1_windows.report([planted], table, n_points=TINY_POINTS)

    assert after["scaling"] == before["scaling"]
    assert after["scaling"]["sectors"]["1e"]["fields"]["n"]["max"] < 10
    # The validation family is read, and its planted value is found where it should be.
    assert after["checks"]["input_quality"]["status"] == "FAIL"
    assert after["checks"]["input_quality"]["n_failed"] == 7
    assert "V1D001" in after["checks"]["input_quality"]["reason"]
    # The test family is not: nothing that read its density could have passed or stayed finite.
    json.dumps(after, allow_nan=False)
    assert after["sealed"]["n_trajectories"] == 7 == before["sealed"]["n_trajectories"]
    for name in ("assembly", "no_future", "stationary_start", "boundaries", "dtype_units"):
        assert after["checks"][name]["status"] == "PASS"
        assert after["checks"][name]["n_checked"] == 14  # train and validation only
    assert after["checks"]["input_quality"]["n_checked"] == 14
    assert after["checks"]["integrity"]["n_checked"] == 21  # bytes and headers of all three
    assert after["checks"]["forecast_drive"]["n_checked"] == 21
    assert after["checks"]["census_matches_table"]["n_checked"] == 21
    assert after["outside_share"]["splits"] == ["train", "validation"]
    assert not any(key.startswith("V1A002") for key in after["outside_share"]["by_trajectory"])
    assert after["counts"]["by_content"]["splits_counted"] == ["train", "validation"]
    assert after["counts"]["stored"]["by_split"]["test"]["stationary_start"]["windows"] == 7 * 21
    assert after["families_by_split"] == {"train": 1, "validation": 1, "test": 1}


def test_the_report_catches_a_drive_stored_one_row_late(tiny_v1, copy_run, rewrite_archive,
                                                        refresh_manifest):
    copy = copy_run(tiny_v1["run_dir"])
    rewrite_archive(copy, "V1A002.1e.g408.B+", lambda fields: fields.update(u=late(fields["u"])))
    refresh_manifest(copy)  # stored honestly: only a check of the content can notice
    summary = v1_windows.report([copy], tiny_table(tiny_v1), n_points=TINY_POINTS)
    checks = summary["checks"]
    assert summary["verdict"] == "FAIL" and checks["integrity"]["status"] == "PASS"
    for name in ("drive_table", "drive_alignment", "branch", "census_matches_table",
                 "forecast_drive", "repeats_match_table"):
        assert checks[name]["status"] == "FAIL", name
        assert "V1A002.1e.g408.B+" in checks[name]["reason"], name
    assert checks["drive_alignment"]["n_failed"] == 1 == checks["branch"]["n_failed"]
    # The window builder itself is as sound as before.
    for name in ("assembly", "no_future", "stationary_start", "boundaries", "dtype_units",
                 "isolation"):
        assert checks[name]["status"] == "PASS", name


def test_the_report_catches_a_density_that_leaves_its_branch_early(tiny_v1, copy_run,
                                                                   rewrite_archive,
                                                                   refresh_manifest):
    # B- of V1S001 departs from T- two frames before its drive does.
    copy = copy_run(tiny_v1["run_dir"])

    def depart(fields):
        fields["n"][19] = fields["n"][23]

    rewrite_archive(copy, "V1S001.1e.g408.B-", depart)
    refresh_manifest(copy)
    checks = v1_windows.report([copy], tiny_table(tiny_v1), n_points=TINY_POINTS)["checks"]
    assert checks["branch"]["status"] == "FAIL"
    assert checks["repeats_match_table"]["status"] == "FAIL"
    assert checks["repeats_match_table"]["failures"][0]["trajectory_id"] == "V1S001.1e.g408.B-"


def test_the_report_catches_changed_bytes_and_a_missing_archive(tiny_v1, copy_run):
    copy = copy_run(tiny_v1["run_dir"])
    directory = copy / "trajectories"
    damaged = directory / schema.archive_name("V1S001.1e.g408.L")
    data = bytearray(damaged.read_bytes())
    data[-200] ^= 1
    damaged.write_bytes(bytes(data))
    (directory / schema.archive_name("V1D001.1e.g408.W")).unlink()
    summary = v1_windows.report([copy], tiny_table(tiny_v1), n_points=TINY_POINTS)
    integrity = summary["checks"]["integrity"]
    assert summary["verdict"] == "FAIL" and integrity["status"] == "FAIL"
    assert integrity["n_failed"] == 2 and integrity["n_checked"] == 21
    assert {failure["trajectory_id"] for failure in integrity["failures"]} == {
        "V1S001.1e.g408.L", "V1D001.1e.g408.W"}
    assert summary["checks"]["assembly"]["n_checked"] == 19  # neither is used any further


def test_the_report_catches_a_table_the_run_was_not_generated_from(tiny_v1, tmp_path):
    table = resplit(tiny_v1, tmp_path, {"V1S001": "train", "V1D001": "train",
                                        "V1A002": "validation"})
    summary = v1_windows.report([tiny_v1["run_dir"]], table, n_points=TINY_POINTS)
    assert summary["checks"]["table_matches_run"]["status"] == "FAIL"
    assert summary["verdict"] == "FAIL"


def test_the_report_catches_an_off_centre_crop_request(tiny_v1):
    # 31 of 64 points cannot be centred: every trajectory fails the crop and nothing is built.
    summary = v1_windows.report([tiny_v1["run_dir"]], tiny_table(tiny_v1), n_points=31)
    assert summary["checks"]["crop"]["status"] == "FAIL"
    assert summary["checks"]["crop"]["n_failed"] == 21
    assert "do not centre" in summary["checks"]["crop"]["reason"]
    assert summary["checks"]["assembly"]["status"] == "NOT RUN"
    assert summary["verdict"] == "FAIL"


def test_a_run_of_sealed_families_only_is_incomplete_and_not_a_pass(tiny_v1, tmp_path, copy_run):
    table = resplit(tiny_v1, tmp_path, dict.fromkeys(("V1S001", "V1D001", "V1A002"), "test"))
    copy = copy_run(tiny_v1["run_dir"])
    name_table(copy, table)
    summary = v1_windows.report([copy], table, n_points=TINY_POINTS)
    assert summary["sealed"]["n_trajectories"] == 21
    assert summary["checks"]["assembly"]["status"] == "NOT RUN"
    assert summary["checks"]["integrity"]["status"] == "PASS"
    assert summary["checks"]["forecast_drive"]["status"] == "PASS"
    assert summary["verdict"] == "INCOMPLETE"
    assert summary["scaling"]["sectors"] == {} and summary["counts"]["by_content"] is None
    assert summary["outside_share"]["n_trajectories"] == 0


def test_the_report_refuses_what_it_cannot_place(tiny_v1, tmp_path):
    table = tiny_table(tiny_v1)
    with pytest.raises(ValueError, match="is in the runs"):
        v1_windows.report([tiny_v1["run_dir"], tiny_v1["run_dir"]], table, n_points=TINY_POINTS)
    with pytest.raises(ValueError, match="Unknown sector"):
        v1_windows.report([tiny_v1["run_dir"]], table, sector="3e")
    rows, split_of = v1_sampling.read_table(table)
    fewer = tmp_path / "fewer.csv"
    fewer.write_text(v1_sampling.table_text(rows[:2], split_of), encoding="utf-8")
    with pytest.raises(ValueError, match="is not in the table"):
        v1_windows.report([tiny_v1["run_dir"]], fewer, n_points=TINY_POINTS)


def test_verdicts_are_named_tuples_of_plain_data():
    verdict = Verdict(True, "fine", {"n": 1})
    assert verdict.ok and verdict.reason == "fine" and verdict.detail == {"n": 1}
