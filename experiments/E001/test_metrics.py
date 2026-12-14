"""Tests of the forecast metrics.

Expected values are worked out by hand from section 7 of brief.md on a three-point grid with
dyadic numbers, so that every comparison is exact:

    D(a, b) = dx sum_i |a_i - b_i| / (2 N),   and for frames 1 ... h
    S = mean_t D(n[t], n[0]),   E = mean_t D(prediction[t], n[t]),   R = E / S.

With dx = 0.5 bohr and N = 1, D is a quarter of the summed absolute difference. Each
diagnostic is tested on a forecast with one planted fault, and each check on an input that it
has to reject.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import baselines
import metrics
import rollout
import synthetic

X = np.array([-0.5, 0.0, 0.5])  # bohr, dx = 0.5
DT_AU = 0.5
FLOOR = 2.0**-10  # S of the toy is far above ten of these

# Three frames. One electron: dx * sum n = 1 at every frame.
TRUTH = np.array([[0.5, 1.0, 0.5],
                  [0.25, 1.0, 0.75],    # D to n[0]: (0.25 + 0.25) / 4 = 0.125
                  [0.0, 1.0, 1.0]])     # D to n[0]: (0.5 + 0.5) / 4 = 0.25
FORECAST = np.array([[0.5, 1.0, 0.5],
                     [0.5, 1.0, 0.5],        # D to n[1]: (0.25 + 0.25) / 4 = 0.125
                     [0.125, 1.0, 0.875]])   # D to n[2]: (0.125 + 0.125) / 4 = 0.0625
# Read-only, so a metric that wrote to its arguments would raise.
for _array in (X, TRUTH, FORECAST):
    _array.setflags(write=False)

KEYS = ["horizon_au", "frames", "S", "E", "R", "resolved", "mean_d", "max_d", "final_d",
        "first_moment_error_bohr", "number_drift", "min_density_per_bohr", "negative_mass"]

# First moments dx sum x n. Truth: 0.125 and 0.25. Forecast: 0 and 0.5 (-0.0625 + 0.4375)
# = 0.1875. Errors 0.125 and 0.0625.
BY_HAND = [
    {"horizon_au": 0.5, "frames": 1, "S": 0.125, "E": 0.125, "R": 1.0, "resolved": True,
     "mean_d": 0.125, "max_d": 0.125, "final_d": 0.125, "first_moment_error_bohr": 0.125,
     "number_drift": 0.0, "min_density_per_bohr": 0.5, "negative_mass": 0.0},
    # S = (0.125 + 0.25) / 2, E = (0.125 + 0.0625) / 2, R = 0.09375 / 0.1875
    {"horizon_au": 1.0, "frames": 2, "S": 0.1875, "E": 0.09375, "R": 0.5, "resolved": True,
     "mean_d": 0.09375, "max_d": 0.125, "final_d": 0.0625, "first_moment_error_bohr": 0.125,
     "number_drift": 0.0, "min_density_per_bohr": 0.125, "negative_mass": 0.0},
]


def toy_score(forecast: np.ndarray = FORECAST, truth: np.ndarray = TRUTH, n_electrons: int = 1,
              floor: float | None = FLOOR) -> list[dict]:
    return metrics.score(forecast, truth, X, n_electrons, DT_AU, floor, horizons_au=(0.5, 1.0))


# --- S, E and R ------------------------------------------------------------------------------


def test_constants_are_those_of_section_7():
    assert metrics.HORIZONS_AU == (1.0, 4.0, 8.0, 16.0, 32.0)
    assert metrics.FLOOR_MIN == 1e-12
    assert metrics.RESOLVED_FACTOR == 10.0


def test_s_e_and_r_by_hand():
    assert metrics.response_size(TRUTH, 0.5, 1, 1) == 0.125
    assert metrics.response_size(TRUTH, 0.5, 1, 2) == 0.1875
    assert metrics.forecast_error(FORECAST, TRUTH, 0.5, 1, 1) == 0.125
    assert metrics.forecast_error(FORECAST, TRUTH, 0.5, 1, 2) == 0.09375
    assert metrics.relative_error(0.09375, 0.1875, FLOOR) == 0.5


def test_score_by_hand():
    rows = toy_score()
    assert rows == BY_HAND
    assert all(list(row) == KEYS for row in rows)


@pytest.mark.parametrize("name, forecast, truth", [
    ("forecast one frame early", np.vstack([FORECAST[1:], FORECAST[-1:]]), TRUTH),
    ("truth one frame early", FORECAST, np.vstack([TRUTH[1:], TRUTH[-1:]])),
    ("forecast and truth swapped", TRUTH, FORECAST),
    ("frames reversed", FORECAST[::-1], TRUTH[::-1]),
    ("grid reversed", FORECAST[:, ::-1], TRUTH),
])
def test_by_hand_check_rejects_a_misaligned_input(name, forecast, truth):
    assert toy_score(forecast, truth) != BY_HAND


def test_electron_count_normalises_d():
    # Twice the density for two electrons: the same D, S, E and R, twice the moment error.
    doubled = toy_score(2 * FORECAST, 2 * TRUTH, n_electrons=2)
    for row, by_hand in zip(doubled, BY_HAND):
        assert {key: row[key] for key in ("S", "E", "R", "max_d", "final_d", "number_drift")} \
            == {key: by_hand[key] for key in ("S", "E", "R", "max_d", "final_d", "number_drift")}
        assert row["first_moment_error_bohr"] == 2 * by_hand["first_moment_error_bohr"]
        assert row["min_density_per_bohr"] == 2 * by_hand["min_density_per_bohr"]
    # The wrong count shows: one-electron arrays scored as two electrons.
    wrong = toy_score(n_electrons=2)
    assert wrong[0]["S"] == 0.0625 and wrong[0]["number_drift"] == 1.0


def test_r_is_zero_for_a_perfect_forecast():
    for row in toy_score(TRUTH.copy()):
        assert row["E"] == 0.0 and row["R"] == 0.0 and row["resolved"] is True
        assert row["max_d"] == row["final_d"] == row["first_moment_error_bohr"] == 0.0


def test_r_is_one_for_a_forecast_that_stays_at_n0():
    for row in toy_score(np.tile(TRUTH[0], (3, 1))):
        assert row["E"] == row["S"] > 0
        assert row["R"] == 1.0
    assert all(row["R"] != 1.0 for row in toy_score()[1:])  # and not for any forecast


def test_frame_zero_enters_nothing():
    # Frame 0 is given, not forecast. A wild row 0 in the forecast changes no number.
    wild = FORECAST.copy()
    wild[0] = [-50.0, 3.0, 99.0]
    assert toy_score(wild) == BY_HAND


def test_score_agrees_with_the_single_functions():
    floor = 2.0**-8
    for row in metrics.score(FORECAST, TRUTH, X, 1, DT_AU, floor, horizons_au=(0.5, 1.0)):
        h = row["frames"]
        assert row["S"] == metrics.response_size(TRUTH, 0.5, 1, h)
        assert row["E"] == metrics.forecast_error(FORECAST, TRUTH, 0.5, 1, h)
        assert row["mean_d"] == row["E"]
        assert row["R"] == metrics.relative_error(row["E"], row["S"], floor)


# --- the floor and the resolved rule -----------------------------------------------------------


def test_numerical_floor_is_the_largest_of_its_arguments_and_the_minimum():
    assert metrics.numerical_floor(3e-9, 2e-10) == 3e-9
    assert metrics.numerical_floor(2e-10, 3e-9) == 3e-9
    assert metrics.numerical_floor(5e-13, 2e-12) == 2e-12
    assert metrics.numerical_floor(5e-13, 1e-14) == 1e-12
    assert metrics.numerical_floor(0.0, 0.0) == 1e-12
    assert metrics.numerical_floor(1e-12, 0.0) == 1e-12
    assert type(metrics.numerical_floor(np.float64(3e-9), np.float64(0.0))) is float


def test_numerical_floor_never_goes_below_the_minimum():
    rng = np.random.default_rng(20261213)
    for a, b in 10.0 ** rng.uniform(-20, -3, size=(200, 2)):
        floor = metrics.numerical_floor(a, b)
        assert floor >= 1e-12 and floor >= a and floor >= b
        assert floor in (a, b, 1e-12)
    # The property is not empty: a plain maximum does go below.
    assert max(5e-13, 1e-14) < 1e-12


@pytest.mark.parametrize("a, b", [(-1e-9, 1e-9), (1e-9, -1e-9), (math.nan, 1e-9),
                                  (1e-9, math.nan), (math.inf, 1e-9)])
def test_numerical_floor_refuses_what_is_not_a_distance(a, b):
    with pytest.raises(ValueError):
        metrics.numerical_floor(a, b)


def test_relative_error_at_and_around_ten_floors():
    # floor = 1 makes ten floors exactly 10.0, with a neighbour on each side.
    above, below = math.nextafter(10.0, 11.0), math.nextafter(10.0, 9.0)
    assert metrics.relative_error(1.0, 10.0, 1.0) is None  # S must exceed ten floors
    assert metrics.relative_error(1.0, below, 1.0) is None
    assert metrics.relative_error(1.0, above, 1.0) == 1.0 / above
    assert metrics.relative_error(3.0, 12.0, 1.0) == 0.25
    assert metrics.relative_error(3.0, 12.0, 1.5) is None
    assert metrics.relative_error(3.0, 12.0, None) is None
    assert metrics.relative_error(0.0, 0.0, 1e-12) is None  # zero response: no division
    assert type(metrics.relative_error(np.float64(3.0), np.float64(12.0), 1.0)) is float


def test_resolved_rule_in_score_at_and_around_ten_floors():
    # One frame with D(n[1], n[0]) = (0.3125 + 0.3125) / 4 = 0.15625 = 10 * 2^-6 exactly.
    truth = np.array([[0.5, 1.0, 0.5], [0.1875, 1.0, 0.8125]])
    forecast = np.tile(truth[0], (2, 1))
    at = 2.0**-6
    just_below, just_above = at * (1 - 2.0**-20), at * (1 + 2.0**-20)

    def one(floor):
        (row,) = metrics.score(forecast, truth, X, 1, DT_AU, floor, horizons_au=(0.5,))
        assert row["S"] == 0.15625 and row["E"] == 0.15625
        return row["resolved"], row["R"]

    assert one(just_below) == (True, 1.0)
    assert one(at) == (False, None)
    assert one(just_above) == (False, None)
    assert one(None) == (False, None)
    assert one(1e-12) == (True, 1.0)


def test_unresolved_trajectory_keeps_its_absolute_error():
    # A zero-drive trajectory: the truth does not move and S is zero.
    still = np.tile(TRUTH[0], (3, 1))
    for floor in (1e-12, None):
        rows = toy_score(FORECAST, still, floor=floor)
        for row in rows:
            assert row["S"] == 0.0 and row["R"] is None and row["resolved"] is False
        # The forecast's frame 1 is n[0] and its frame 2 is (0.375 + 0.375) / 4 away from it.
        assert [row["E"] for row in rows] == [0.0, 0.09375]
        assert [row["final_d"] for row in rows] == [0.0, 0.1875]
    # No floor: S and E are still measured, and R is withheld even for a large response.
    without = toy_score(floor=None)
    assert [row["S"] for row in without] == [0.125, 0.1875]
    assert [row["E"] for row in without] == [0.125, 0.09375]
    assert all(row["R"] is None and row["resolved"] is False for row in without)


# --- diagnostics, one planted fault each -------------------------------------------------------


def test_negative_density_and_negative_mass():
    forecast = TRUTH.copy()
    forecast[1] = [-0.25, 1.5, 0.75]    # dx * 0.25 = 0.125 of negative mass, number still 1
    forecast[2] = [-0.5, -0.25, 2.75]   # dx * 0.75 = 0.375, number still 1
    first, second = toy_score(forecast)
    assert first["min_density_per_bohr"] == -0.25 and first["negative_mass"] == 0.125
    # The largest single frame, not the 0.5 that summing over frames would give.
    assert second["min_density_per_bohr"] == -0.5 and second["negative_mass"] == 0.375
    assert first["number_drift"] == second["number_drift"] == 0.0
    # Without the fault there is none.
    clean = toy_score()
    assert all(row["negative_mass"] == 0.0 and row["min_density_per_bohr"] > 0 for row in clean)


def test_number_drift():
    forecast = TRUTH.copy()
    forecast[1] = TRUTH[1] - [0.0, 0.25, 0.0]  # dx * 1.75 = 0.875: a deficit of 0.125
    forecast[2] = TRUTH[2] + [0.0, 0.5, 0.0]   # dx * 2.5 = 1.25: an excess of 0.25
    first, second = toy_score(forecast)
    assert first["number_drift"] == 0.125  # absolute value
    assert second["number_drift"] == 0.25
    assert first["first_moment_error_bohr"] == second["first_moment_error_bohr"] == 0.0
    assert all(row["number_drift"] == 0.0 for row in toy_score())


def test_first_moment_error():
    forecast = TRUTH.copy()
    forecast[1] = TRUTH[1] + [0.25, 0.0, -0.25]    # dx (0.5 * 0.25 + 0.5 * 0.25) = 0.125, leftwards
    forecast[2] = TRUTH[2] + [-0.125, 0.0, 0.125]  # 0.0625, rightwards
    first, second = toy_score(forecast)
    assert first["first_moment_error_bohr"] == 0.125
    assert second["first_moment_error_bohr"] == 0.125  # the largest, not the last
    assert first["number_drift"] == second["number_drift"] == 0.0


def test_a_zero_dipole_error_need_not_mean_a_good_forecast():
    # A symmetric breathing error leaves the first moment alone and D sees it.
    forecast = TRUTH.copy()
    forecast[1] = TRUTH[1] + [0.25, -0.5, 0.25]
    first = toy_score(forecast)[0]
    assert first["first_moment_error_bohr"] == 0.0
    assert first["max_d"] == 0.25


def test_max_and_final_d_are_different_things():
    second = toy_score()[1]
    assert second["max_d"] == 0.125 and second["final_d"] == 0.0625 and second["E"] == 0.09375


# --- horizons ----------------------------------------------------------------------------------


@pytest.mark.parametrize("dt_au, n_intervals, frames", [
    (0.05, 640, [20, 80, 160, 320, 640]),
    (0.025, 1280, [40, 160, 320, 640, 1280]),
])
def test_horizons_map_to_frame_counts(dt_au, n_intervals, frames):
    # n[t] = n[0] + t * 2^-12 * (-1, 0, 1), so D(n[t], n[0]) = t * 2^-13 and its mean over
    # frames 1 ... h is (h + 1) * 2^-14. The frame count can be read off S.
    t = np.arange(n_intervals + 1)[:, None]
    truth = TRUTH[0] + t * 2.0**-12 * np.array([-1.0, 0.0, 1.0])
    assert truth.min() > 0
    at_rest = np.tile(TRUTH[0], (n_intervals + 1, 1))
    floor = 2.0**-20  # the smallest S here, 21 * 2^-14, is far above ten of these
    rows = metrics.score(at_rest, truth, X, 1, dt_au, floor)
    assert [row["horizon_au"] for row in rows] == [1.0, 4.0, 8.0, 16.0, 32.0]
    assert [row["frames"] for row in rows] == frames
    assert [row["S"] for row in rows] == [(h + 1) * 2.0**-14 for h in frames]
    assert [row["final_d"] for row in rows] == [h * 2.0**-13 for h in frames]
    assert all(row["R"] == 1.0 and row["max_d"] == row["final_d"] for row in rows)
    # Under a coarser floor the short horizons are not resolved: 2^-10 needs S > 0.0098,
    # which is h + 1 > 160.
    coarse = metrics.score(at_rest, truth, X, 1, dt_au, 2.0**-10)
    assert [row["resolved"] for row in coarse] == [h + 1 > 160 for h in frames]
    assert [row["R"] for row in coarse] == [1.0 if h + 1 > 160 else None for h in frames]


def test_horizons_are_scored_in_the_order_given():
    rows = metrics.score(FORECAST, TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(1.0, 0.5))
    assert rows == BY_HAND[::-1]
    assert metrics.score(FORECAST, TRUTH, X, 1, DT_AU, FLOOR, horizons_au=()) == []


def test_a_horizon_longer_than_the_trajectory_is_refused():
    with pytest.raises(ValueError, match="longer than the trajectory"):
        metrics.score(FORECAST, TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(0.5, 1.5))
    with pytest.raises(ValueError, match="longer than the trajectory"):
        metrics.score(FORECAST, TRUTH, X, 1, DT_AU, FLOOR)  # the default horizons
    # A forecast that stops early ends the trajectory for scoring.
    assert metrics.score(FORECAST[:2], TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(0.5,)) \
        == BY_HAND[:1]
    with pytest.raises(ValueError, match="longer than the trajectory"):
        metrics.score(FORECAST[:2], TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(1.0,))
    for frames in (3, 4):
        with pytest.raises(ValueError, match="longer than the trajectory"):
            metrics.response_size(TRUTH, 0.5, 1, frames)
        with pytest.raises(ValueError, match="longer than the trajectory"):
            metrics.forecast_error(FORECAST, TRUTH, 0.5, 1, frames)


@pytest.mark.parametrize("horizon_au", [0.7, 0.25, 1.0 + 1e-8, 1.0 - 1e-8, 0.999])
def test_a_horizon_that_is_not_a_whole_number_of_intervals_is_refused(horizon_au):
    with pytest.raises(ValueError, match="whole number"):
        metrics.score(FORECAST, TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(horizon_au,))


def test_a_horizon_within_rounding_of_a_whole_number_is_accepted():
    for horizon_au in (1.0 + 1e-12, 1.0 - 1e-12, 0.1 * 10):
        (row,) = metrics.score(FORECAST, TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(horizon_au,))
        assert row["frames"] == 2 and row["S"] == 0.1875
    # 0.07 a.u. is 1.4 intervals of 0.05 a.u.
    with pytest.raises(ValueError, match="whole number"):
        metrics.score(FORECAST, TRUTH, X, 1, 0.05, FLOOR, horizons_au=(0.07,))


@pytest.mark.parametrize("horizon_au", [0.0, -0.5, math.nan, math.inf])
def test_a_horizon_without_an_interval_is_refused(horizon_au):
    with pytest.raises(ValueError):
        metrics.score(FORECAST, TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(horizon_au,))


@pytest.mark.parametrize("dt_au", [0.0, -0.5, math.nan, math.inf])
def test_a_time_step_that_is_not_positive_is_refused(dt_au):
    with pytest.raises(ValueError):
        metrics.score(FORECAST, TRUTH, X, 1, dt_au, FLOOR, horizons_au=(0.5,))


@pytest.mark.parametrize("frames, error", [(0, ValueError), (-1, ValueError), (1.0, TypeError),
                                           (True, TypeError)])
def test_a_frame_count_that_is_not_a_count_is_refused(frames, error):
    with pytest.raises(error):
        metrics.response_size(TRUTH, 0.5, 1, frames)
    with pytest.raises(error):
        metrics.forecast_error(FORECAST, TRUTH, 0.5, 1, frames)


# --- refusals ----------------------------------------------------------------------------------


@pytest.mark.parametrize("x", [X[:2], np.array([-0.5, 0.0, 0.6]), X[::-1], np.zeros(3),
                               X[None, :]],
                         ids=["too short", "uneven", "decreasing", "constant", "two-dimensional"])
def test_a_grid_that_is_not_the_uniform_grid_of_the_densities_is_refused(x):
    with pytest.raises(ValueError):
        metrics.score(FORECAST, TRUTH, x, 1, DT_AU, FLOOR, horizons_au=(0.5,))


def test_grid_spacing_is_taken_from_the_positions():
    # The same densities on a grid twice as wide: D and the particle number double, the
    # moment error quadruples.
    (row,) = metrics.score(FORECAST, TRUTH, 2 * X, 1, DT_AU, FLOOR, horizons_au=(0.5,))
    assert row["S"] == 0.25 and row["E"] == 0.25
    assert row["number_drift"] == 1.0 and row["first_moment_error_bohr"] == 0.5
    # The production grid's rounding is within the uniformity tolerance.
    x = (np.arange(128) - 63.5) * 0.2
    n = np.full((2, 128), 2 / (128 * 0.2))
    (row,) = metrics.score(n, n, x, 2, 0.05, FLOOR, horizons_au=(0.05,))
    assert row["number_drift"] < 1e-14


def test_arrays_that_do_not_share_a_grid_are_refused():
    with pytest.raises(ValueError, match="grid points"):
        metrics.score(FORECAST[:, :2], TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(0.5,))
    with pytest.raises(ValueError):
        metrics.score(FORECAST[1], TRUTH, X, 1, DT_AU, FLOOR, horizons_au=(0.5,))
    with pytest.raises(ValueError, match="grid points"):
        metrics.forecast_error(FORECAST[:, :2], TRUTH, 0.5, 1, 1)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_values_that_are_not_finite_are_refused(bad):
    forecast, truth = FORECAST.copy(), TRUTH.copy()
    forecast[2, 1] = bad
    truth[2, 1] = bad
    with pytest.raises(ValueError, match="not finite"):
        toy_score(forecast)
    with pytest.raises(ValueError, match="not finite"):
        toy_score(FORECAST, truth)
    with pytest.raises(ValueError, match="not finite"):
        metrics.response_size(truth, 0.5, 1, 1)
    with pytest.raises(ValueError, match="not finite"):
        metrics.forecast_error(forecast, TRUTH, 0.5, 1, 1)


def test_an_electron_count_below_one_is_refused():
    with pytest.raises(ValueError):
        toy_score(n_electrons=0)


# --- output ------------------------------------------------------------------------------------


def assert_strict_json(rows: list[dict]) -> None:
    """Every value is a plain float, int, bool or None, and the rows survive strict JSON."""
    plain = {"horizon_au": (float,), "frames": (int,), "R": (float, type(None)),
             "resolved": (bool,)}
    for row in rows:
        assert list(row) == KEYS
        for key, value in row.items():
            assert type(value) in plain.get(key, (float,)), f"{key} is {type(value).__name__}"
    assert json.loads(json.dumps(rows, allow_nan=False)) == rows


def test_output_is_strict_json_of_plain_values():
    assert_strict_json(toy_score())
    assert_strict_json(toy_score(floor=None))
    # NumPy scalars and arrays as arguments still give plain values.
    assert_strict_json(metrics.score(FORECAST, TRUTH, X, np.int64(1), np.float64(DT_AU),
                                     np.float64(FLOOR), horizons_au=np.array([0.5, 1.0])))


@pytest.mark.parametrize("key, value", [("S", np.float64(0.125)), ("frames", np.int64(1)),
                                        ("resolved", np.bool_(True)), ("R", math.nan),
                                        ("E", math.inf), ("frames", 1.0)])
def test_strict_json_check_rejects_a_value_that_is_not_plain(key, value):
    rows = toy_score()
    rows[0][key] = value
    with pytest.raises((AssertionError, ValueError, TypeError)):
        assert_strict_json(rows)


def test_score_leaves_its_arguments_alone():
    forecast, truth, x = FORECAST.copy(), TRUTH.copy(), X.copy()
    toy_score(forecast, truth)
    assert np.array_equal(forecast, FORECAST) and np.array_equal(truth, TRUTH)
    assert np.array_equal(x, X)


# --- the baselines, scored on a synthetic trajectory ------------------------------------------


def test_baselines_on_a_driven_synthetic_trajectory():
    trajectory = synthetic.make_trajectory("2e", n_points=16, n_intervals=640)
    n, u, x = trajectory["n"], trajectory["u"], trajectory["x"]
    dt_au = float(trajectory["t"][1] - trajectory["t"][0])
    floor = metrics.numerical_floor(1e-9, 1e-10)  # made up: the trajectory is synthetic

    scores = {}
    for name, (predictor, history) in baselines.BASELINES.items():
        one_step = rollout.exact_history(n, u, predictor, history=history, dt_au=dt_au)
        cold = rollout.rollout(n[:1], u, predictor, history=history, dt_au=dt_au)
        scores[name] = {"exact": metrics.score(one_step, n, x, 2, dt_au, floor),
                        "cold": metrics.score(cold, n, x, 2, dt_au, floor)}
        assert_strict_json(scores[name]["exact"] + scores[name]["cold"])

    # From rest the two baselines are one comparator, and it scores R = 1 at every horizon.
    assert scores["copy"]["cold"] == scores["linear"]["cold"]
    assert [row["frames"] for row in scores["copy"]["cold"]] == [20, 80, 160, 320, 640]
    for row in scores["copy"]["cold"]:
        assert row["resolved"] is True and row["R"] == 1.0 and row["E"] == row["S"]
    # One step ahead on exact frames they differ, and both beat standing still.
    for exact_copy, exact_linear in zip(scores["copy"]["exact"], scores["linear"]["exact"]):
        assert 0 < exact_linear["R"] < exact_copy["R"] < 1
    # Copy conserves the particle number of the frame it copies. Linear need not stay positive.
    assert all(row["number_drift"] < 1e-12 for row in scores["copy"]["exact"])


def test_baselines_on_an_undriven_synthetic_trajectory():
    trajectory = synthetic.make_trajectory("1e", n_points=16, n_intervals=640,
                                           tilt_ha_per_bohr=0.0, drive_id="Z")
    n, u, x = trajectory["n"], trajectory["u"], trajectory["x"]
    assert not u.any()
    for predictor, history in baselines.BASELINES.values():
        cold = rollout.rollout(n[:1], u, predictor, history=history, dt_au=0.05)
        for row in metrics.score(cold, n, x, 1, 0.05, metrics.numerical_floor(0.0, 0.0)):
            # Nothing moves: no response to divide by, so the absolute error stands alone.
            assert row["S"] == 0.0 and row["E"] == 0.0
            assert row["R"] is None and row["resolved"] is False
