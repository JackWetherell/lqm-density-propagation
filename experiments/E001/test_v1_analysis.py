"""Tests of the Dataset v1 analysis, on toy archives whose answers are known and on the tiny run.

The toy archives hold dyadic numbers (multiples of a power of two), so sums, means and ratios
are exact and most expected values are compared with `==`. Every expected value is worked out
here from the definitions in the task and in the docstrings of v1_analysis.py, by slicing the
toy arrays directly: the module itself may only reach a frame through `windows.window` and
`windows.target`, and the tests are the independent route.

Each check is a function that is run twice: on the input it must accept, and on a deliberately
broken one it must reject. No stored trajectory of Dataset v1 is read. The tiny run is the
session fixture of conftest.py. Atomic units as in v1_analysis.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import baselines
import diversity
import metrics
import rollout
import schema
import v1_analysis
import v1_sampling
import windows

DX, DT = 0.5, 0.25
POINTS, CENTRAL = 16, 8
X_GRID = (np.arange(POINTS) - (POINTS - 1) / 2) * DX  # -3.75 ... 3.75 bohr, symmetric
CENTRE = slice(4, 12)  # by hand: (16 - 8) / 2 = 4 points left on either side
N0 = (1.0 + np.arange(POINTS) % 4) / 32.0
TILT = X_GRID / 32.0
WELLS = {"single": ((2.5, 0.0, 1.0),),
         "symmetric": ((2.2, -1.8, 1.0), (2.2, 1.8, 1.0)),
         "asymmetric": ((2.2, -1.8, 1.0), (2.0, 1.7, 1.1))}
# Family -> (class, split) of the toy table. TS9 is the sealed family.
FAMILIES = {"TS1": ("single", "train"), "TS2": ("single", "train"),
            "TD1": ("symmetric", "train"), "TA1": ("asymmetric", "validation"),
            "TS9": ("single", "test")}
for constant in (X_GRID, N0, TILT):
    constant.setflags(write=False)


class Toy:
    """A run directory of toy archives and its family table, in a temporary directory."""

    def __init__(self, root: Path, intervals: int = 40, families: dict | None = None) -> None:
        self.run_dir = root / "runs" / "toy-001"
        (self.run_dir / "trajectories").mkdir(parents=True)
        self.intervals = intervals
        self.t = np.arange(intervals + 1) * DT
        self.table = root / "toy_families.csv"
        families = FAMILIES if families is None else families
        rows = [v1_sampling.Row(family, cls, WELLS[cls], 0.03, 12, 20)
                for family, (cls, _) in families.items()]
        split_of = {family: split for family, (_, split) in families.items()}
        self.table.write_text(v1_sampling.table_text(rows, split_of), encoding="utf-8")

    def path(self, family: str, drive: str) -> Path:
        system = schema.make_system_id(family, "1e", "g408")
        return (self.run_dir / "trajectories"
                / schema.archive_name(schema.make_trajectory_id(system, drive)))

    def add(self, family: str, drive: str, dn: np.ndarray | None = None,
            u: np.ndarray | None = None, *, X: np.ndarray | None = None,
            X2: np.ndarray | None = None, stated_family: str | None = None) -> Path:
        """Store n = N0 + dn with drive u. `stated_family` plants a different ID inside."""
        frames = self.intervals + 1
        n = N0 + (np.zeros((frames, POINTS)) if dn is None else dn)
        u = np.zeros((self.intervals, POINTS)) if u is None else u
        system = schema.make_system_id(stated_family or family, "1e", "g408")
        np.savez(self.path(family, drive), schema_version=np.array(schema.SCHEMA_VERSION),
                 run_id=np.array("toy-001"), family_id=np.array(stated_family or family),
                 system_id=np.array(system), drive_id=np.array(drive), sector=np.array("1e"),
                 trajectory_id=np.array(schema.make_trajectory_id(system, drive)),
                 x=X_GRID, v0=np.zeros(POINTS), t=self.t, u=u, n=n,
                 X=DX * (n @ X_GRID) if X is None else X,
                 X2=DX * (n @ X_GRID**2) if X2 is None else X2)
        return self.path(family, drive)

    def pulse(self, length: int, start: int = 0) -> np.ndarray:
        """A tilt on the intervals start ... start + length - 1, zero elsewhere."""
        u = np.zeros((self.intervals, POINTS))
        u[start:start + length] = TILT
        return u

    def call(self, function, **options):
        return function(self.run_dir, self.table, central_points=CENTRAL, **options)


@pytest.fixture
def toy(tmp_path: Path) -> Toy:
    return Toy(tmp_path)


def zero_sum(values: dict[int, float]) -> np.ndarray:
    """A shape on the toy grid, in units of 1/64 bohr^-1, that must sum to zero."""
    shape = np.zeros(POINTS)
    for index, value in values.items():
        shape[index] = value / 64.0
    assert shape.sum() == 0.0
    return shape


def frames_times(time_course: np.ndarray, shape: np.ndarray) -> np.ndarray:
    return np.asarray(time_course, dtype=np.float64)[:, None] * shape[None, :]


def half_sum(shape: np.ndarray, region: slice = slice(None)) -> float:
    """D of a density change `shape` for one electron: dx sum |shape| / 2 over a region."""
    return DX * float(np.abs(shape[region]).sum()) / 2.0


# --- the sealed split ----------------------------------------------------------------------------

PARTS = (v1_analysis.response_magnitudes, v1_analysis.baseline_forecasts, v1_analysis.timescales,
         v1_analysis.effective_diversity, v1_analysis.analyse)
ROLLS_OUT = (v1_analysis.baseline_forecasts, v1_analysis.analyse)


def refuses(call) -> bool:
    """Whether a call is refused because of the sealed split."""
    try:
        call()
    except ValueError as error:
        assert "sealed" in str(error), "refused for another reason"
        return True
    return False


def populate(toy: Toy) -> None:
    """Driven and undriven trajectories of a train and a validation family."""
    ramp = frames_times(np.arange(toy.intervals + 1) ** 2, zero_sum({5: 1, 6: -1}) / 64.0)
    for family in ("TS1", "TA1"):
        toy.add(family, "Z")
        toy.add(family, "T+", ramp, toy.pulse(12))


def test_every_entry_point_refuses_the_test_split(toy):
    populate(toy)
    for part in PARTS:
        # The toy run lasts 10 a.u., so the two parts that roll out are given a horizon inside it.
        options = {"horizons_au": (1.0,)} if part in ROLLS_OUT else {}
        assert not refuses(lambda: toy.call(part, **options)), part.__name__
        assert refuses(lambda: toy.call(part, splits=("test",), **options)), part.__name__
        assert refuses(lambda: toy.call(part, splits=("train", "test"), **options)), part.__name__
        assert refuses(lambda: toy.call(part, families=["TS1", "TS9"], **options)), part.__name__
    assert refuses(lambda: v1_analysis.select(toy.run_dir, toy.table, splits=("test",)))
    with pytest.raises(ValueError, match="Unknown or missing splits"):
        v1_analysis.select(toy.run_dir, toy.table, splits=("holdout",))
    with pytest.raises(TypeError, match="sequence of split names"):
        v1_analysis.select(toy.run_dir, toy.table, splits="train")
    with pytest.raises(ValueError, match="not in"):
        v1_analysis.select(toy.run_dir, toy.table, families=["TS7"])


def test_a_test_archive_in_a_run_directory_is_never_opened(toy):
    populate(toy)
    sealed = [toy.path("TS9", drive) for drive in ("Z", "T+")]
    for path in sealed:
        path.write_bytes(b"opening this as an archive fails")
    with pytest.raises(Exception):  # the planted bytes do stop a reader that opens them
        np.load(sealed[0], allow_pickle=False)
    summary, _ = toy.call(v1_analysis.analyse, horizons_au=(1.0,))
    assert summary["selection"]["n_sealed_archives_passed_over"] == 2
    assert summary["selection"]["n_families"] == {"train": 1, "validation": 1}
    assert "TS9" not in json.dumps(summary)
    cases = v1_analysis.select(toy.run_dir, toy.table)
    assert [(case.family, case.drive, case.split) for case in cases] == [
        ("TS1", "T+", "train"), ("TS1", "Z", "train"),
        ("TA1", "T+", "validation"), ("TA1", "Z", "validation")]
    # Naming the archive is a request for it, and is refused without opening it.
    assert refuses(lambda: v1_analysis.select([toy.run_dir, sealed[0]], toy.table))
    assert refuses(lambda: v1_analysis.response_magnitudes(sealed[1], toy.table,
                                                           central_points=CENTRAL))


def test_a_test_trajectory_under_a_training_name_is_refused_before_its_arrays(toy):
    populate(toy)
    assert not refuses(lambda: toy.call(v1_analysis.response_magnitudes))
    # Broken input: the archive named TS1 ... L states family TS9 inside.
    toy.add("TS1", "L", stated_family="TS9")
    for part in PARTS[:4]:
        assert refuses(lambda: toy.call(part)), part.__name__
    # An archive whose IDs disagree with its name, without the sealed family, is an error too.
    toy.add("TS1", "L", stated_family="TS2")
    with pytest.raises(ValueError, match="do not match its name"):
        toy.call(v1_analysis.response_magnitudes)


def test_selection_by_split_family_sector_and_duplicates(toy, tmp_path):
    populate(toy)
    only_train = v1_analysis.select(toy.run_dir, toy.table, splits=("train",))
    assert {case.family for case in only_train} == {"TS1"}
    one = v1_analysis.select(toy.run_dir, toy.table, families=["TA1"])
    assert {case.family for case in one} == {"TA1"}
    with pytest.raises(ValueError, match="No 2e trajectory"):
        v1_analysis.select(toy.run_dir, toy.table, sector="2e")
    with pytest.raises(ValueError, match="same family, sector and drive"):
        v1_analysis.select([toy.run_dir, toy.path("TS1", "Z")], toy.table)
    with pytest.raises(ValueError, match="neither a run directory nor"):
        v1_analysis.select(tmp_path / "missing", toy.table)


def test_central_slice_is_the_middle_of_the_grid():
    assert v1_analysis.central_slice(X_GRID, CENTRAL) == CENTRE
    production = -40.9 + 0.2 * np.arange(1, 409)  # 408 points between walls at +-40.9 bohr
    centre = v1_analysis.central_slice(production, 128)
    assert (centre.start, centre.stop) == (140, 268)
    assert production[centre][[0, -1]] == pytest.approx([-12.7, 12.7], abs=1e-12)
    for broken, message in ((7, "Cannot take"), (18, "Cannot take")):
        with pytest.raises(ValueError, match=message):
            v1_analysis.central_slice(X_GRID, broken)
    with pytest.raises(ValueError, match="not symmetric"):
        v1_analysis.central_slice(X_GRID + 1.0, CENTRAL)


# --- 1. baselines --------------------------------------------------------------------------------

SLOPE = zero_sum({3: 4, 4: 2, 11: -1, 12: -5}) / 16.0  # reaches outside the central points
C_SLOPE = half_sum(SLOPE, CENTRE)
STARTS = np.arange(7, 33)  # K = 40: eight exact inputs need k >= 7, eight targets k <= 32
STEPS = np.arange(1, 9)
HORIZONS_AU = (1.0, 5.0, 10.0)  # 4, 20 and 40 intervals of 0.25 a.u.


def baseline_toy(toy: Toy) -> None:
    """Z static, T+ linear in time, T- quadratic in time, for TS1 (train) and TA1 (validation)."""
    j = np.arange(toy.intervals + 1)
    for family in ("TS1", "TA1"):
        toy.add(family, "Z")
        toy.add(family, "T+", frames_times(j, SLOPE), toy.pulse(20))
        toy.add(family, "T-", frames_times(j**2, SLOPE), -toy.pulse(20))


def assert_linear_in_time(d_copy: np.ndarray, d_linear: np.ndarray) -> None:
    """n[j] = n0 + j s: linear extrapolation is exact, and copy is h steps of the slope behind."""
    assert d_linear.shape == (STARTS.size, 8), "shape (windows, forecast steps)"
    assert np.all(d_linear == 0.0), "linear extrapolation of a density linear in time"
    assert np.array_equal(d_copy, np.broadcast_to(STEPS * C_SLOPE, d_copy.shape)), "copy error"


def assert_quadratic_in_time(d_copy: np.ndarray, d_linear: np.ndarray) -> None:
    """n[j] = n0 + j^2 s: copy misses (k + h)^2 - k^2, linear misses h^2 + h, whatever k is."""
    by_hand = (2 * STARTS[:, None] * STEPS + STEPS**2) * C_SLOPE
    assert np.array_equal(d_copy, by_hand), "copy error against the window start"
    by_hand = np.broadcast_to((STEPS**2 + STEPS) * C_SLOPE, d_linear.shape)
    assert np.array_equal(d_linear, by_hand), "linear-extrapolation error"


def test_baselines_on_static_linear_and_quadratic_densities(toy):
    baseline_toy(toy)
    summary, arrays = toy.call(v1_analysis.baseline_forecasts, horizons_au=HORIZONS_AU)
    row = {trajectory: index for index, trajectory in enumerate(summary["order"])}
    assert np.array_equal(arrays["start"], STARTS)
    for family in ("TS1", "TA1"):
        static = row[f"{family}.1e.g408.Z"]
        assert np.all(arrays["d_copy"][static] == 0.0) and np.all(arrays["d_linear"][static] == 0.0)
        linear, quadratic = row[f"{family}.1e.g408.T+"], row[f"{family}.1e.g408.T-"]
        assert_linear_in_time(arrays["d_copy"][linear], arrays["d_linear"][linear])
        assert_quadratic_in_time(arrays["d_copy"][quadratic], arrays["d_linear"][quadratic])
        # Broken inputs: each trajectory fails the other's check.
        with pytest.raises(AssertionError, match="linear extrapolation of a density linear"):
            assert_linear_in_time(arrays["d_copy"][quadratic], arrays["d_linear"][quadratic])
        with pytest.raises(AssertionError, match="copy error against the window start"):
            assert_quadratic_in_time(arrays["d_copy"][linear], arrays["d_linear"][linear])


def test_the_windows_scored_are_stated_and_counted(toy):
    baseline_toy(toy)
    summary, arrays = toy.call(v1_analysis.baseline_forecasts, horizons_au=HORIZONS_AU)
    counted = summary["windows"]
    assert (counted["history"], counted["horizon"]) == (8, 8)
    assert (counted["stride"], counted["padded"]) == (1, 0)
    assert (counted["first_start"], counted["last_start"]) == (7, 32)
    assert counted["per_trajectory"] == 26 == len(
        windows.valid_intervals(40, 8, 8, stationary_start=False))
    assert counted["total"] == 26 * 6
    # A pulse on intervals 0 ... 19 switches off at frame 20. Window k spans the intervals
    # k - 7 ... k + 7: all on for k <= 12, all off for k >= 27, the switch inside for 13 ... 26.
    by_hand = np.array([1] * 6 + [2] * 14 + [0] * 6)
    driven = [index for index, trajectory in enumerate(summary["order"])
              if not trajectory.endswith(".Z")]
    assert len(driven) == 4
    for index in driven:
        assert np.array_equal(arrays["window_kind"][index], by_hand)
    assert counted["by_kind_driven"] == {"free": 24, "constant_drive": 24, "switch": 56}
    assert counted["by_kind"] == {"free": 24 + 2 * 26, "constant_drive": 24, "switch": 56}
    assert summary["trajectories"]["TS1.1e.g408.T+"]["windows"] == {
        "free": 6, "constant_drive": 6, "switch": 14}


def test_a_drive_outside_the_centre_and_an_undriven_drift_are_read_correctly(toy):
    baseline_toy(toy)
    j = np.arange(toy.intervals + 1)
    edge_only = toy.pulse(20)
    edge_only[:, 1:] = 0.0  # a drive that is zero on every central point
    toy.add("TS2", "L", u=edge_only)
    # Undriven and not static: it flickers by far less than the floor.
    toy.add("TS2", "Z", frames_times((j % 2) * 2.0**-40, SLOPE))
    summary, arrays = toy.call(v1_analysis.baseline_forecasts, horizons_au=HORIZONS_AU)
    order = summary["order"]
    # The kind of a window comes from the whole drive array, as "driven" does.
    kinds = arrays["window_kind"][order.index("TS2.1e.g408.L")]
    assert kinds.tolist() == [1] * 6 + [2] * 14 + [0] * 6
    assert summary["trajectories"]["TS2.1e.g408.L"]["driven"] is True
    assert summary["windows"]["by_kind_driven"] == {"free": 30, "constant_drive": 30, "switch": 70}
    assert summary["windows"]["by_kind"]["free"] == 30 + 3 * 26
    # No ratio is quoted on a change below ten floors, though the change is not zero.
    undriven = summary["forecast"]["train"]["by_drive"]["Z"]
    assert undriven["n_trajectories"] == 2 and undriven["copy"]["D"]["max"][0] > 0.0
    assert undriven["copy"]["D"]["max"][0] < 10 * summary["floor"]["D"]
    for name in ("copy", "linear"):
        assert undriven[name]["relative"]["n"] == [0] * 8
        assert undriven[name]["relative"]["median"] == [None] * 8
        assert undriven[name]["ratio_of_means"] == [None] * 8
    json.dumps(summary, allow_nan=False)


def test_window_kinds_by_hand():
    u = np.zeros((40, POINTS))
    u[0:4] = TILT
    u[20:24] = -TILT  # switches at frames 4, 20 and 24
    kinds = v1_analysis.window_kinds(u, STARTS)
    # Span k - 7 ... k + 7 holds a switch s when k - 7 < s <= k + 7: frame 4 for k = 7 ... 10,
    # frame 20 for k = 13 ... 26, frame 24 for k = 17 ... 30. Free are k = 11, 12, 31 and 32.
    by_hand = [2] * 4 + [0] * 2 + [2] * 18 + [0] * 2
    assert kinds.tolist() == by_hand
    assert by_hand == [2 if any(k - 7 < s <= k + 7 for s in (4, 20, 24)) else 0 for k in STARTS]
    constant = np.broadcast_to(TILT, (40, POINTS))
    assert set(v1_analysis.window_kinds(constant, STARTS).tolist()) == {1}
    with pytest.raises(ValueError, match="outside the drive array"):
        v1_analysis.window_kinds(u, np.array([33]))


def test_forecast_tables_by_hand(toy):
    baseline_toy(toy)
    summary, _ = toy.call(v1_analysis.baseline_forecasts, horizons_au=HORIZONS_AU)
    tables = summary["forecast"]
    for split in ("train", "validation"):
        quadratic = tables[split]["by_drive"]["T-"]
        assert (quadratic["n_trajectories"], quadratic["n_families"]) == (1, 1)
        assert quadratic["n_windows"] == 26
        copy_by_hand = (2 * STARTS[:, None] * STEPS + STEPS**2) * C_SLOPE
        for key, value in (("mean", copy_by_hand.mean(axis=0)), ("max", copy_by_hand[-1]),
                           ("median", np.percentile(copy_by_hand, 50, axis=0)),
                           ("p90", np.percentile(copy_by_hand, 90, axis=0)),
                           ("p99", np.percentile(copy_by_hand, 99, axis=0))):
            assert quadratic["copy"]["D"][key] == pytest.approx(value.tolist(), rel=1e-14), key
        assert quadratic["copy"]["D"]["mean"] == pytest.approx(
            ((39 * STEPS + STEPS**2) * C_SLOPE).tolist(), rel=1e-14)  # mean k is 19.5
        for key in ("mean", "median", "p90", "p99", "max", "min"):
            assert quadratic["linear"]["D"][key] == ((STEPS**2 + STEPS) * C_SLOPE).tolist()
            assert quadratic["copy"]["relative"][key] == [1.0] * 8  # copy error is the true change
        assert quadratic["copy"]["ratio_of_means"] == [1.0] * 8
        assert quadratic["linear"]["ratio_of_means"] == pytest.approx(
            ((STEPS + 1) / (39 + STEPS)).tolist(), rel=1e-14)
        # (h^2 + h) / (2 k h + h^2) is largest at the first start, k = 7.
        assert quadratic["linear"]["relative"]["max"] == pytest.approx(
            ((STEPS + 1) / (14 + STEPS)).tolist(), rel=1e-14)
        assert quadratic["linear"]["relative"]["n"] == [26] * 8
        family = "TS1" if split == "train" else "TA1"
        own = summary["trajectories"][f"{family}.1e.g408.T-"]["forecast"]
        assert own["linear"]["mean_d"] == ((STEPS**2 + STEPS) * C_SLOPE).tolist()
        assert own["copy"]["max_d"] == ((64 * STEPS + STEPS**2) * C_SLOPE).tolist()  # k = 32
        assert own["copy"]["mean_d"] == pytest.approx(quadratic["copy"]["D"]["mean"], rel=1e-14)

        # The driven group pools T+ (linear error zero) and T-, and leaves the undriven Z out.
        pooled = tables[split]["driven"]
        assert (pooled["n_trajectories"], pooled["n_windows"]) == (2, 52)
        assert pooled["linear"]["D"]["mean"] == ((STEPS**2 + STEPS) * C_SLOPE / 2).tolist()
        cls = "single" if split == "train" else "asymmetric"
        assert tables[split]["by_class"] == {cls: pooled}
        # An undriven trajectory has no resolved change, so no ratio is quoted for it.
        undriven = tables[split]["by_drive"]["Z"]
        assert undriven["linear"]["relative"]["n"] == [0] * 8
        assert undriven["linear"]["relative"]["max"] == [None] * 8
        assert undriven["linear"]["ratio_of_means"] == [None] * 8
        kinds = tables[split]["by_window_kind"]
        assert [kinds[name]["n_windows"]
                for name in ("free", "constant_drive", "switch")] == [12, 12, 28]
        # Constant-drive windows are k = 7 ... 12 of both driven trajectories.
        early = (2 * np.arange(7, 13)[:, None] * STEPS + STEPS**2) * C_SLOPE
        assert kinds["constant_drive"]["copy"]["D"]["max"] == early[-1].tolist()


def test_free_rollout_of_both_baselines_stays_at_rest(toy):
    baseline_toy(toy)
    summary, arrays = toy.call(v1_analysis.baseline_forecasts, horizons_au=HORIZONS_AU)
    result = summary["rollout"]
    assert result["every_prediction_stays_at_n0"] is True
    assert result["copy_and_linear_identical"] is True
    assert result["horizons_au"] == [1.0, 5.0, 10.0]
    # T+: D(n[t], n0) = t C on the central points, so its mean over frames 1 ... h is C (h + 1) / 2.
    for name in ("copy", "linear"):
        rows = summary["trajectories"]["TS1.1e.g408.T+"]["rollout"][name]
        assert [row["frames"] for row in rows] == [4, 20, 40]
        assert [row["E"] for row in rows] == [C_SLOPE * (h + 1) / 2 for h in (4, 20, 40)]
        assert [row["final_d"] for row in rows] == [C_SLOPE * h for h in (4, 20, 40)]
        assert all(row["R"] == 1.0 and row["resolved"] and row["E"] == row["S"] for row in rows)
        undriven = summary["trajectories"]["TS1.1e.g408.Z"]["rollout"][name]
        assert all(row["E"] == 0.0 and row["R"] is None and not row["resolved"] for row in undriven)
    table = result["tables"]["train"]["by_drive"]["T+"]
    assert table["copy"]["E"]["mean"] == [C_SLOPE * (h + 1) / 2 for h in (4, 20, 40)]
    assert table["copy"]["final_d"]["mean"] == [C_SLOPE * h for h in (4, 20, 40)]
    assert table["copy"]["n_resolved"] == [1, 1, 1]
    assert result["tables"]["train"]["by_drive"]["Z"]["linear"]["n_resolved"] == [0, 0, 0]
    index = summary["order"].index("TS1.1e.g408.T+")
    assert arrays["rollout_e"][index].tolist() == [C_SLOPE * (h + 1) / 2 for h in (4, 20, 40)]
    with pytest.raises(ValueError, match="longer than the trajectory"):
        toy.call(v1_analysis.baseline_forecasts, horizons_au=(10.25,))


def wiggly_trajectory(intervals: int = 30, points: int = 10, seed: int = 7):
    """A trajectory with no structure a baseline could reproduce, and a drive with no zero row."""
    generator = np.random.default_rng(seed)
    n = generator.uniform(0.1, 1.0, (intervals + 1, points))
    u = generator.uniform(0.5, 1.0, (intervals, points))
    n.setflags(write=False)
    u.setflags(write=False)
    return n, u


def real_forecaster(n: np.ndarray, u: np.ndarray) -> dict:
    return v1_analysis.block_forecasts(n, u, dt_au=DT)


def assert_forecast_reads_only_its_window(forecaster) -> None:
    """Changing any frame after k, or any drive, leaves the forecasts from window k unchanged."""
    n, u = wiggly_trajectory()
    reference = forecaster(n, u)
    for row, k in enumerate(reference["start"]):
        later = n.copy()
        later[k + 1:] += 1.0
        changed = forecaster(later, u)
        for name in ("copy", "linear", "newest"):
            assert np.array_equal(changed[name][row], reference[name][row]), \
                f"{name} forecast from window {k} read a later frame"
        assert not np.array_equal(changed["truth"][row], reference["truth"][row])
        other_drive = forecaster(n, u[::-1].copy())
        assert np.array_equal(other_drive["linear"][row], reference["linear"][row]), "drive-blind"
        for back, moves in ((0, ("copy", "linear")), (1, ("linear",)), (2, ())):
            earlier = n.copy()
            earlier[k - back] += 1.0
            changed = forecaster(earlier, u)
            for name in ("copy", "linear"):
                same = np.array_equal(changed[name][row], reference[name][row])
                assert same != (name in moves), f"{name} forecast and frame k - {back}"


def test_a_future_frame_changes_no_input_and_no_forecast():
    assert_forecast_reads_only_its_window(real_forecaster)

    def cheat(n: np.ndarray, u: np.ndarray) -> dict:  # broken: its copy forecast is the target
        block = real_forecaster(n, u)
        return {**block, "copy": block["truth"]}

    with pytest.raises(AssertionError, match="copy forecast from window 7 read a later frame"):
        assert_forecast_reads_only_its_window(cheat)


def assert_block_is_the_seeded_rollout(n: np.ndarray, u: np.ndarray, block: dict,
                                       dt_au: float) -> None:
    """Each block forecast is `rollout.rollout` from the exact frames 0 ... k, bit for bit."""
    assert block["start"].tolist() == list(windows.valid_intervals(u.shape[0], 8, 8,
                                                                   stationary_start=False))
    for row, k in enumerate(block["start"]):
        assert np.array_equal(block["truth"][row], n[k + 1:k + 9]), f"targets of window {k}"
        assert np.array_equal(block["newest"][row], n[k]), f"newest input of window {k}"
        for name, (predictor, _) in baselines.BASELINES.items():
            rolled = rollout.rollout(n[:k + 1], u, predictor, history=8, dt_au=dt_au, steps=8)
            assert np.array_equal(block[name][row], rolled[k + 1:]), f"{name} from window {k}"


def test_block_forecasts_equal_the_seeded_rollout_of_the_one_step_baselines():
    n, u = wiggly_trajectory()
    block = real_forecaster(n, u)
    assert block["linear"].shape == (16, 8, 10)  # K = 30: starts 7 ... 22, sixteen of them
    assert_block_is_the_seeded_rollout(n, u, block, DT)
    # The closed form, to rounding: n[k] + h (n[k] - n[k - 1]).
    k = 11
    np.testing.assert_allclose(block["linear"][k - 7],
                               n[k] + STEPS[:, None] * (n[k] - n[k - 1]), rtol=0, atol=1e-13)
    # Broken input: forecasts that slipped by one window.
    slipped = {**block, "linear": np.roll(block["linear"], 1, axis=0)}
    with pytest.raises(AssertionError, match="linear from window 7"):
        assert_block_is_the_seeded_rollout(n, u, slipped, DT)
    late = {**block, "copy": block["truth"][:, :1].repeat(8, axis=1)}  # copies frame k + 1
    with pytest.raises(AssertionError, match="copy from window 7"):
        assert_block_is_the_seeded_rollout(n, u, late, DT)


def test_block_forecasts_refuse_what_they_cannot_score():
    n, u = wiggly_trajectory()
    with pytest.raises(ValueError, match="history of 2 frames"):
        v1_analysis.block_forecasts(n, u, dt_au=DT, history=1)
    with pytest.raises(ValueError, match="no window of 8 exact frames"):
        v1_analysis.block_forecasts(n[:15], u[:14], dt_au=DT)
    with pytest.raises(ValueError, match="Need n of shape"):
        v1_analysis.block_forecasts(n[:-1], u, dt_au=DT)


# --- 2. response magnitudes ----------------------------------------------------------------------

PEAK = zero_sum({3: 4, 4: 2, 11: -1, 12: -5})  # 4 and 5 lie one point outside the centre
INSIDE, OUTSIDE = zero_sum({5: 1, 6: -1}), zero_sum({1: 4, 14: -4})
DRIFT = 2.0**-30


def response_toy(toy: Toy) -> None:
    j = np.arange(toy.intervals + 1)
    tent = np.clip(13 - np.abs(j - 13), 0, None) / 16.0  # largest, 13 / 16, at frame 13
    toy.add("TS1", "T+", frames_times(tent, PEAK), toy.pulse(12))
    toy.add("TS1", "T-", frames_times(j / 16.0, PEAK), -toy.pulse(12))
    # Undriven, with a drift above the smallest floor: every frame after the first is moved.
    moved = (j > 0).astype(float)
    toy.add("TS1", "Z", frames_times(moved * DRIFT, PEAK), X=1.0 + moved * 2.0**-20,
            X2=np.full(j.size, 3.0))
    # Driven, and weaker than ten times that drift.
    toy.add("TS1", "W", frames_times(moved * 2 * DRIFT, PEAK), toy.pulse(12))
    # Inside the centre the change peaks at frame 13, outside it, and larger, at frame 25.
    late = np.clip(8 - np.abs(j - 25), 0, None) / 16.0
    toy.add("TS2", "T+", frames_times(tent, INSIDE) + frames_times(late, OUTSIDE), toy.pulse(12))
    # Labels that disagree with the drive arrays: an "L" that is not driven, a "B+" that is.
    toy.add("TA1", "L", frames_times(moved * DRIFT / 2, PEAK), X=1.0 + moved * 2.0**-22,
            X2=np.full(j.size, 3.0))
    toy.add("TA1", "B+", frames_times(j / 16.0, PEAK), toy.pulse(4, start=30))


def assert_response_by_hand(row: dict) -> None:
    assert row["max_d_full"] == 13 / 16 * half_sum(PEAK), "largest D on the whole grid"
    assert row["max_d_central"] == 13 / 16 * half_sum(PEAK, CENTRE), "largest D on the centre"
    assert half_sum(PEAK) == 4 * half_sum(PEAK, CENTRE)  # the toy does tell the two apart
    assert row["t_max_full_au"] == 13 * DT == row["t_max_central_au"], "time of the largest D"
    assert row["max_at_last_sample"] is False


def test_response_magnitudes_by_hand(toy):
    response_toy(toy)
    summary, arrays = toy.call(v1_analysis.response_magnitudes)
    rows = summary["trajectories"]
    assert_response_by_hand(rows["TS1.1e.g408.T+"])
    growing = rows["TS1.1e.g408.T-"]
    assert growing["max_at_last_sample"] is True and growing["t_max_full_au"] == 40 * DT
    assert growing["max_d_full"] == 40 / 16 * half_sum(PEAK)
    assert growing["mean_d_full"] == 20.5 / 16 * half_sum(PEAK)  # mean of 1 ... 40 is 20.5
    with pytest.raises(AssertionError, match="largest D on the whole grid"):
        assert_response_by_hand(growing)  # broken input: the other trajectory
    index = summary["order"].index("TS1.1e.g408.T+")
    tent = np.clip(13 - np.abs(np.arange(41) - 13), 0, None) / 16.0
    assert np.array_equal(arrays["d_full"][index], tent * half_sum(PEAK))
    assert np.array_equal(arrays["d_central"][index], tent * half_sum(PEAK, CENTRE))
    assert np.array_equal(arrays["t_au"], np.arange(41) * DT)
    table = summary["tables"]["train"]
    assert table["driven"]["n_trajectories"] == 4 and table["by_drive"]["Z"]["n_trajectories"] == 1
    # Two regions, two peaks: the whole grid is led by the part outside the centre.
    split_peaks = rows["TS2.1e.g408.T+"]
    assert split_peaks["max_d_central"] == 13 / 16 * half_sum(INSIDE)
    assert split_peaks["t_max_central_au"] == 13 * DT
    assert split_peaks["max_d_full"] == 1 / 16 * half_sum(INSIDE) + 8 / 16 * half_sum(OUTSIDE)
    assert split_peaks["t_max_full_au"] == 25 * DT
    assert table["driven"]["max_d_full"]["max"] == 40 / 16 * half_sum(PEAK)
    assert table["by_class"]["single"] == table["driven"]
    assert table["by_class_and_drive"]["single"]["T+"]["t_max_full_au"]["median"] == 19 * DT
    assert table["by_class_and_drive"]["single"]["T-"]["t_max_full_au"]["median"] == 40 * DT


def test_the_floor_is_the_largest_undriven_drift_and_driven_is_read_from_the_drive(toy):
    response_toy(toy)
    summary, _ = toy.call(v1_analysis.response_magnitudes)
    rows, floor = summary["trajectories"], summary["floor"]
    # The drive arrays decide, not the labels.
    assert rows["TA1.1e.g408.L"]["driven"] is False and rows["TA1.1e.g408.B+"]["driven"] is True
    assert floor["n_undriven"] == 2
    assert floor["D"] == DRIFT * half_sum(PEAK) > metrics.FLOOR_MIN
    assert floor["X_bohr"] == 2.0**-20  # the larger of the two undriven excursions
    assert floor["X2_bohr2"] == v1_analysis.MOMENT_FLOOR_MIN  # X2 never moved
    weak = rows["TS1.1e.g408.W"]
    assert weak["mean_d_full"] == 2 * DRIFT * half_sum(PEAK) > 10 * metrics.FLOOR_MIN
    assert weak["driven"] is True and weak["resolved"] is False  # above 1e-11, below ten drifts
    assert rows["TS1.1e.g408.T+"]["resolved"] is True
    assert rows["TS1.1e.g408.Z"]["resolved"] is False
    # Without the undriven trajectories the floor falls to its lower bound and W is resolved.
    alone = v1_analysis.response_magnitudes(
        [toy.path("TS1", "W"), toy.path("TS1", "T+")], toy.table, central_points=CENTRAL)[0]
    assert alone["floor"]["D"] == metrics.FLOOR_MIN and alone["floor"]["n_undriven"] == 0
    assert alone["trajectories"]["TS1.1e.g408.W"]["resolved"] is True
    with pytest.raises(ValueError, match="floor D must be finite and at least"):
        toy.call(v1_analysis.effective_diversity, floor={**floor, "D": 0.0})


def test_trajectories_on_another_grid_are_refused(toy, tmp_path):
    response_toy(toy)
    other = Toy(tmp_path / "other", intervals=20)
    other.add("TS2", "Z")
    with pytest.raises(ValueError, match="differ in t"):
        v1_analysis.response_magnitudes([toy.run_dir, other.run_dir], toy.table,
                                        central_points=CENTRAL)


# --- 3. timescales -------------------------------------------------------------------------------


def sinusoid(t: np.ndarray, period: float, phase: float = 0.4, amplitude: float = 0.1,
             offset: float = 3.0) -> np.ndarray:
    return offset + amplitude * np.sin(2 * np.pi * t / period + phase)


RECORD = np.arange(601) * 0.05  # 30 a.u.


def assert_period_found(estimate: dict, period: float, rel: float = 1e-4) -> None:
    assert estimate["status"] == "ok", "status of the estimate"
    assert estimate["period_au"] == pytest.approx(period, rel=rel), "period"
    assert estimate["periods_in_record"] == pytest.approx(30.0 / estimate["period_au"])
    assert estimate["period_resolution_au"] == pytest.approx(estimate["period_au"] ** 2 / 30.0)
    assert estimate["frequency_resolution_per_au"] == pytest.approx(1 / 30.0)
    assert estimate["explained_share"] > 0.99


@pytest.mark.parametrize("period", [0.9, 2.0, 6.2, 13.0, 25.0, 29.0])
@pytest.mark.parametrize("phase", [0.0, 1.0, 2.5])
def test_the_period_of_a_sinusoid_is_recovered(period, phase):
    estimate = v1_analysis.dominant_period(RECORD, sinusoid(RECORD, period, phase))
    assert_period_found(estimate, period)
    assert estimate["record_au"] == pytest.approx(30.0) and estimate["n_samples"] == 601
    with pytest.raises(AssertionError, match="period"):
        assert_period_found(estimate, 1.001 * period)  # broken: one in a thousand is told apart


@pytest.mark.parametrize("period", [30.5, 31.0, 40.0, 75.0, 300.0])
@pytest.mark.parametrize("phase", [0.0, 1.0, 2.5])
def test_a_record_shorter_than_one_period_returns_no_period(period, phase):
    estimate = v1_analysis.dominant_period(RECORD, sinusoid(RECORD, period, phase))
    assert estimate["status"] == "longer_than_record"
    assert estimate["period_au"] is None and estimate["periods_in_record"] is None
    assert estimate["period_lower_bound_au"] == pytest.approx(30.0)
    with pytest.raises(AssertionError, match="status of the estimate"):
        assert_period_found(estimate, period)


def test_the_dominant_period_is_that_of_the_larger_oscillation():
    slow, fast = sinusoid(RECORD, 11.0, offset=0.0), sinusoid(RECORD, 2.0, offset=0.0)
    mostly_slow = v1_analysis.dominant_period(RECORD, 3 * slow + fast)
    mostly_fast = v1_analysis.dominant_period(RECORD, slow + 3 * fast)
    assert mostly_slow["period_au"] == pytest.approx(11.0, rel=0.02)
    assert mostly_fast["period_au"] == pytest.approx(2.0, rel=0.02)
    # The power is a share of the variance about the mean: nine tenths for amplitudes three to
    # one, however large the constant the signal sits on.
    raised = v1_analysis.dominant_period(RECORD, 50.0 + slow + 3 * fast)
    assert raised["period_au"] == pytest.approx(2.0, rel=0.02)
    assert raised["explained_share"] == pytest.approx(0.9, abs=0.03)
    # A drift that outweighs an oscillation leaves no period, by the rule stated.
    drifting = fast + 0.1 * RECORD
    assert v1_analysis.dominant_period(RECORD, drifting)["status"] == "longer_than_record"


def test_signals_without_a_period_are_named():
    constant = v1_analysis.dominant_period(RECORD, np.full(RECORD.size, 2.0))
    assert constant["status"] == "below_floor" and constant["period_au"] is None
    signal = sinusoid(RECORD, 2.0, amplitude=0.5)  # range 1.0
    # Ten floors of 0.11 are above the range, ten of 0.09 below it.
    under = v1_analysis.dominant_period(RECORD, signal, amplitude_floor=0.11)
    over = v1_analysis.dominant_period(RECORD, signal, amplitude_floor=0.09)
    assert (under["status"], over["status"]) == ("below_floor", "ok")
    short = v1_analysis.dominant_period(RECORD[:15], signal[:15])
    assert short["status"] == "record_too_short" and short["n_samples"] == 15
    assert v1_analysis.dominant_period(RECORD[:16], signal[:16])["status"] != "record_too_short"
    with pytest.raises(ValueError, match="not uniform"):
        v1_analysis.dominant_period(RECORD**2, signal)
    with pytest.raises(ValueError, match="vectors of one length"):
        v1_analysis.dominant_period(RECORD, signal[:-1])


def test_last_switch_by_hand():
    u = np.zeros((40, POINTS))
    assert v1_analysis.last_switch(u) is None
    assert v1_analysis.last_switch(np.broadcast_to(TILT, (40, POINTS))) == 0
    u[0:12] = TILT
    assert v1_analysis.last_switch(u) == 12
    u[20:32] = -TILT
    assert v1_analysis.last_switch(u) == 32
    u[32:] = -TILT  # the reversed tilt now stays on to the end: its last switch is its start
    assert v1_analysis.last_switch(u) == 20


def timescale_toy(root: Path) -> Toy:
    """Moments that oscillate with one period before the last switch and another after it."""
    toy = Toy(root, intervals=160)  # 40 a.u.
    t = toy.t
    after_60 = np.where(t < 15.0, sinusoid(t, 3.0, amplitude=1.0), sinusoid(t, 5.0))
    after_100 = np.where(t < 25.0, sinusoid(t, 3.0, amplitude=1.0), sinusoid(t, 2.5))
    still = np.full(t.size, 1.0) + 1e-14 * np.sin(t)
    toy.add("TS1", "Z", X=np.full(t.size, 1.0), X2=np.full(t.size, 2.0))
    toy.add("TS1", "T+", u=toy.pulse(60), X=after_60, X2=sinusoid(t, 7.0))
    toy.add("TS1", "B+", u=toy.pulse(60) - toy.pulse(60, start=40), X=after_100, X2=still)
    toy.add("TA1", "T+", u=toy.pulse(60), X=sinusoid(t, 90.0), X2=after_60)
    toy.add("TA1", "W", u=toy.pulse(150), X=after_60, X2=after_60)
    return toy


def test_timescales_use_the_record_after_the_last_switch(tmp_path):
    toy = timescale_toy(tmp_path)
    gaps = {"TS1.1e.g408": 0.5}
    summary, arrays = toy.call(v1_analysis.timescales, gaps=gaps)
    rows = summary["trajectories"]
    tilt = rows["TS1.1e.g408.T+"]
    assert (tilt["last_switch_frame"], tilt["record_start_au"]) == (60, 15.0)
    assert tilt["X"]["status"] == "ok" and tilt["X"]["period_au"] == pytest.approx(5.0, rel=1e-3)
    assert tilt["X"]["record_au"] == 25.0 and tilt["X"]["n_samples"] == 101
    assert tilt["X2"]["period_au"] == pytest.approx(7.0, rel=5e-3)
    # The toy does tell the two records apart: on the whole run the earlier oscillation wins.
    stored = np.where(toy.t < 15.0, sinusoid(toy.t, 3.0, amplitude=1.0), sinusoid(toy.t, 5.0))
    whole = v1_analysis.dominant_period(toy.t, stored)
    assert whole["period_au"] is None or abs(whole["period_au"] - 5.0) > 0.5
    # The reversed pulse 40 ... 99 ends at frame 100, the last change of the drive.
    reversal = rows["TS1.1e.g408.B+"]
    assert (reversal["last_switch_frame"], reversal["record_start_au"]) == (100, 25.0)
    assert reversal["X"]["period_au"] == pytest.approx(2.5, rel=1e-3)
    assert reversal["X2"]["status"] == "below_floor"  # a moment that moves by 1e-14
    assert rows["TA1.1e.g408.T+"]["X"]["status"] == "longer_than_record"
    assert rows["TA1.1e.g408.W"]["X"]["status"] == "record_too_short"  # 11 samples are left
    undriven = rows["TS1.1e.g408.Z"]
    assert undriven["last_switch_frame"] is None
    assert undriven["X"] is None and undriven["X2"] is None

    table = summary["tables"]
    assert table["train"]["driven"]["X"]["status"] == {"ok": 2}
    assert table["train"]["driven"]["X2"]["status"] == {"below_floor": 1, "ok": 1}
    assert table["train"]["driven"]["X"]["period_au"]["n"] == 2
    assert table["train"]["driven"]["X"]["period_au"]["max"] == tilt["X"]["period_au"]
    assert table["validation"]["driven"]["X"]["status"] == {"longer_than_record": 1,
                                                            "record_too_short": 1}
    assert table["validation"]["driven"]["X"]["period_au"]["n"] == 0
    assert "Z" not in summary["families"]["TS1"]["periods_au"]["X"]
    assert summary["families"]["TS1"]["periods_au"]["X"]["B+"] == reversal["X"]["period_au"]
    order = summary["order"]
    assert arrays["period_X_au"][order.index("TS1.1e.g408.T+")] == tilt["X"]["period_au"]
    assert np.isnan(arrays["period_X_au"][order.index("TS1.1e.g408.Z")])
    assert np.isnan(arrays["period_X_au"][order.index("TA1.1e.g408.T+")])


def test_the_period_implied_by_the_gap(tmp_path):
    toy = timescale_toy(tmp_path)
    summary, arrays = toy.call(v1_analysis.timescales, gaps={"TS1.1e.g408": 0.5})
    family = summary["families"]["TS1"]
    assert family["gap_ha"] == 0.5 and family["gap_period_au"] == 4 * math.pi
    assert family["gap_periods_in_run"] == pytest.approx(40.0 / (4 * math.pi))
    assert summary["families"]["TA1"]["gap_period_au"] is None
    assert summary["families_without_gap"] == ["TA1"] and summary["gaps_given"] is True
    order = summary["order"]
    assert arrays["gap_period_au"][order.index("TS1.1e.g408.Z")] == 4 * math.pi
    assert np.isnan(arrays["gap_period_au"][order.index("TA1.1e.g408.W")])
    without, _ = toy.call(v1_analysis.timescales)
    assert without["gaps_given"] is False
    assert all(row["gap_period_au"] is None for row in without["families"].values())
    assert without["trajectories"] == summary["trajectories"]  # the gap changes no estimate
    for broken in (0.0, -0.5, math.inf):
        with pytest.raises(ValueError, match="positive and finite"):
            toy.call(v1_analysis.timescales, gaps={"TS1.1e.g408": broken})


# --- 4. effective diversity ----------------------------------------------------------------------


def unit(index: int) -> np.ndarray:
    """The shape that is one at central point `index` (0 ... 7) and zero elsewhere."""
    shape = np.zeros(POINTS)
    shape[CENTRE.start + index] = 1.0
    return shape


def time_courses(intervals: int, count: int) -> np.ndarray:
    """Orthonormal time courses as columns, shape (K + 1, count), zero at frame 0."""
    q, _ = np.linalg.qr(np.random.default_rng(3).standard_normal((intervals, count)))
    return np.vstack([np.zeros((1, count)), q])


def response(courses: np.ndarray, weights: dict[int, float]) -> np.ndarray:
    """dn = sum_i sqrt(weight_i) course_i shape_i / 64: squared weights as given, on unit shapes.

    A part outside the central points, with a time course of its own, is always added. It
    would be one more mode if the whole grid were analysed.
    """
    dn = sum(math.sqrt(weight) * np.outer(courses[:, position], unit(index))
             for position, (index, weight) in enumerate(weights.items()))
    outside = np.zeros(POINTS)
    outside[1] = 3.0
    return (dn + np.outer(courses[:, -1], outside)) / 64.0


def diversity_toy(toy: Toy) -> None:
    """Three training families on shapes 0 ... 4 and a validation family half outside them.

    Shares of squared weight on the unit shapes, each trajectory having unit weight:

        TS1  T+ {0: 1/2, 1: 1/2}      T- {2: 3/4, 3: 1/4}
        TS2  T+ {0: 1/2, 1: 1/2}      T- {2: 3/4, 3: 1/4}
        TD1  T+ {2: 1/2, 4: 1/2}      W  {7: 1}, unresolved
        TA1  T+ {0: 1}                L  {1: 1/2, 6: 1/2}       (validation)
    """
    courses = time_courses(toy.intervals, 3)
    for family in ("TS1", "TS2"):
        toy.add(family, "Z")
        toy.add(family, "T+", response(courses, {0: 0.5, 1: 0.5}), toy.pulse(12))
        # TS2 moves four times as far: each trajectory still pools with unit weight.
        size = 4.0 if family == "TS2" else 1.0
        toy.add(family, "T-", size * response(courses, {2: 0.75, 3: 0.25}), -toy.pulse(12))
    toy.add("TD1", "T+", response(courses, {2: 0.5, 4: 0.5}), toy.pulse(12))
    # Driven, on a shape of its own, and far below the floor: it must enter nothing.
    toy.add("TD1", "W", frames_times(np.arange(toy.intervals + 1) > 0, unit(7) * 2.0**-46),
            toy.pulse(12))
    toy.add("TA1", "T+", response(courses, {0: 1.0}), toy.pulse(12))
    toy.add("TA1", "L", response(courses, {1: 0.5, 6: 0.5}), toy.pulse(12))


def assert_modes(counts: dict, modes_99: int, modes_9999: int, participation: float) -> None:
    assert counts["modes_99"] == modes_99, "modes at 99 %"
    assert counts["modes_9999"] == modes_9999, "modes at 99.99 %"
    assert counts["participation_ratio"] == pytest.approx(participation, rel=1e-9), "participation"


def test_mode_counts_per_trajectory_family_and_training_set(toy):
    diversity_toy(toy)
    summary, arrays = toy.call(v1_analysis.effective_diversity)
    rows = summary["trajectories"]
    # Per trajectory, on the central points only: the part outside them adds no mode.
    assert_modes(rows["TS1.1e.g408.T+"]["modes"], 2, 2, 2.0)
    assert_modes(rows["TS1.1e.g408.T-"]["modes"], 2, 2, 1 / (0.75**2 + 0.25**2))
    assert_modes(rows["TA1.1e.g408.T+"]["modes"], 1, 1, 1.0)
    with pytest.raises(AssertionError, match="modes at 99 %"):
        assert_modes(rows["TA1.1e.g408.T+"]["modes"], 2, 2, 2.0)  # broken: one shape is not two
    assert rows["TS1.1e.g408.Z"] == {"family": "TS1", "class": "single", "split": "train",
                                     "drive": "Z", "driven": False, "resolved": False,
                                     "modes": None}
    assert summary["n_resolved"] == 7 and summary["unresolved_driven"] == ["TD1.1e.g408.W"]
    assert rows["TD1.1e.g408.W"]["driven"] is True and rows["TD1.1e.g408.W"]["modes"] is None
    assert summary["families"]["TD1"]["resolved_driven"] == 1
    # A family pools its trajectories with unit weight: TS1 holds 1/4, 1/4, 3/8, 1/8.
    families = summary["families"]
    assert families["TS1"]["resolved_driven"] == 2
    assert_modes(families["TS1"]["modes"], 4, 4, 1 / (2 / 16 + 9 / 64 + 1 / 64))
    assert_modes(families["TD1"]["modes"], 2, 2, 2.0)
    # The training set: 5 trajectories, weights 1/5, 1/5, 2/5, 1/10, 1/10 on shapes 0 ... 4.
    assert_modes(summary["sets"]["train"], 5, 5, 1 / (0.04 + 0.04 + 0.16 + 0.01 + 0.01))
    assert summary["sets"]["train"]["n_families"] == 3
    # The validation set is TA1 alone: 1/2, 1/4, 1/4 on shapes 0, 1 and 6.
    assert_modes(summary["sets"]["validation"], 3, 3, 1 / (0.5**2 + 0.25**2 + 0.25**2))
    np.testing.assert_allclose(arrays["train_weights"][:5], [0.4, 0.2, 0.2, 0.1, 0.1], rtol=1e-9)
    assert arrays["train_weights"][5:].max() < 1e-20
    assert summary["train_families_in_growth_order"] == ["TS1", "TS2", "TD1"]
    assert arrays["train_growth_modes_9999"].tolist() == [4, 4, 5]
    table = summary["tables"]["train"]["by_drive"]
    assert table["T+"]["n_resolved"] == 3 and table["Z"]["n_resolved"] == 0
    assert table["T+"]["modes_99"]["max"] == 2.0 and table["Z"]["modes_99"]["n"] == 0
    assert summary["family_tables"]["train"]["single"]["modes_9999"]["median"] == 4.0
    assert summary["family_tables"]["train"]["single"]["n_families"] == 2


def assert_novelty(families: dict) -> None:
    """Shares outside the training span, by hand from the docstring of `diversity_toy`."""
    # Validation TA1 against all training families (shapes 0 ... 4): only shape 6 is new,
    # half of one of its two unit-weight trajectories.
    held_out = families["TA1"]["novelty"]
    assert held_out["basis"] == "all training families" and held_out["n_basis_families"] == 3
    assert held_out["outside"]["5"] == pytest.approx(0.25, abs=1e-12), "validation family"
    assert held_out["outside"]["8"] == pytest.approx(0.0, abs=1e-12)
    assert held_out["basis_unexplained"]["5"] == pytest.approx(0.0, abs=1e-12)
    # Training TD1 against the other two (shapes 0 ... 3): its shape 4 is its own.
    own = families["TD1"]["novelty"]
    assert own["basis"] == "the other training families" and own["n_basis_families"] == 2
    assert own["outside"]["4"] == pytest.approx(0.5, abs=1e-12), "training family held out"
    # TS1 against TS2 and TD1, which hold every shape of TS1.
    assert families["TS1"]["novelty"]["outside"]["5"] == pytest.approx(0.0, abs=1e-12)


def test_distance_from_the_training_span(toy):
    diversity_toy(toy)
    summary, _ = toy.call(v1_analysis.effective_diversity)
    assert summary["ranks"] == [4, 5, 8]  # the ranks asked for that fit 8 points, and the count 5
    assert_novelty(summary["families"])
    # Broken input: with TD1 also in the validation split it is measured against a span that
    # lacks its shape, and TA1 against a smaller training set.
    moved = Toy(toy.run_dir.parent.parent / "moved",
                families={**FAMILIES, "TD1": ("symmetric", "validation")})
    diversity_toy(moved)
    changed, _ = moved.call(v1_analysis.effective_diversity)
    with pytest.raises(AssertionError):
        assert_novelty(changed["families"])
    table = summary["family_tables"]["validation"]["asymmetric"]["novelty_outside"]
    assert table["5"]["max"] == pytest.approx(0.25, abs=1e-12) and table["5"]["n"] == 1
    # One training family alone has no other to be measured against.
    alone, _ = toy.call(v1_analysis.effective_diversity, families=["TS1", "TA1"])
    assert alone["families"]["TS1"]["novelty"] is None
    assert alone["families"]["TA1"]["novelty"]["n_basis_families"] == 1


def test_the_square_root_of_a_covariance_stands_for_its_samples():
    generator = np.random.default_rng(5)
    targets = [generator.standard_normal((30, 8)) for _ in range(2)]
    basis = [generator.standard_normal((30, 8)) * np.linspace(1.0, 0.1, 8) for _ in range(3)]
    pool = lambda samples: sum(diversity.example_covariance(s) for s in samples)  # noqa: E731
    stack = lambda samples: np.vstack([diversity.unit_response(s) for s in samples])  # noqa: E731
    ranks = (1, 3, 6)
    direct = diversity.outside_share(stack(targets), stack(basis), ranks)
    rooted = diversity.outside_share(v1_analysis._root(pool(targets)),
                                     v1_analysis._root(pool(basis)), ranks)
    for name in ("outside", "basis_unexplained"):
        for r in ranks:
            assert rooted[name][r] == pytest.approx(direct[name][r], rel=1e-10), (name, r)
    root = v1_analysis._root(pool(basis))
    np.testing.assert_allclose(root.T @ root, pool(basis), rtol=0, atol=1e-14)


def superposition_toy(toy: Toy) -> tuple[float, float]:
    """B follows from T exactly for TS1, and with a planted extra part for TA1.

    Returns the two ratios the extra part gives, by hand.
    """
    j = np.arange(toy.intervals + 1)
    q, m = 20, 8
    shape, other = zero_sum({5: 2, 6: -2}), zero_sum({8: 1, 9: -1})
    course = np.minimum(j, 16) / 16.0  # grows during and after the pulse, then stays
    dn_t = frames_times(course, shape)
    delayed = np.zeros_like(dn_t)
    delayed[q:] = dn_t[:-q]
    extra = frames_times((j > q) / 32.0, other)
    u_t = toy.pulse(m)
    u_b = u_t - toy.pulse(m, start=q)
    for family, dn_b in (("TS1", dn_t - delayed), ("TA1", dn_t - delayed + extra)):
        toy.add(family, "Z")
        toy.add(family, "T+", dn_t, u_t)
        toy.add(family, "B+", dn_b, u_b)
        toy.add(family, "T-", -dn_t, -u_t)
    dn_b = (dn_t - delayed + extra)[:, CENTRE]
    size_extra = float(np.abs(extra[q + 1:, CENTRE]).sum())
    return (size_extra / float(np.abs(dn_b[q + 1:]).sum()),
            size_extra / float(np.abs(dn_b[q + 1:] - dn_t[q + 1:, CENTRE]).sum()))


def test_how_much_of_the_reversal_follows_by_superposition(toy):
    residual, unexplained = superposition_toy(toy)
    summary, _ = toy.call(v1_analysis.effective_diversity)
    exact = summary["families"]["TS1"]["superposition"]
    assert exact["B+"]["q"] == 20
    assert exact["B+"]["residual_ratio"] == 0.0 == exact["B+"]["unexplained_separation"]
    assert exact["B+"]["separation_ratio"] > 0.5  # B does differ from T after the second pulse
    assert exact["B-"] is None  # no B- was stored
    planted = summary["families"]["TA1"]["superposition"]["B+"]
    assert planted["residual_ratio"] == pytest.approx(residual, rel=1e-12) and residual > 0.01
    assert planted["unexplained_separation"] == pytest.approx(unexplained, rel=1e-12)
    table = summary["family_tables"]["validation"]["asymmetric"]["superposition B+"]
    assert table["residual_ratio"]["max"] == planted["residual_ratio"]
    absent = summary["family_tables"]["train"]["single"]["superposition B-"]
    assert absent["residual_ratio"]["n"] == 0


# --- 5. the whole analysis -----------------------------------------------------------------------

TINY_CENTRAL = 32
TINY_HORIZONS_AU = (0.5, 1.0, 1.4)


def comparable(summary: dict) -> dict:
    return {key: value for key, value in summary.items() if key != "wall_time_s"}


@pytest.fixture(scope="module")
def tiny_analysis(tiny_v1) -> dict:
    run_dir, table = tiny_v1["run_dir"], tiny_v1["root"] / "v1_families.csv"
    before = sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                    for path in run_dir.rglob("*"))
    cases = v1_analysis.select(run_dir, table)
    gaps = {case.trajectory_id.rsplit(".", 1)[0]: 0.25 for case in cases}
    summary, arrays = v1_analysis.analyse(run_dir, table, gaps=gaps, central_points=TINY_CENTRAL,
                                          horizons_au=TINY_HORIZONS_AU)
    after = sorted((path.name, path.stat().st_size, path.stat().st_mtime_ns)
                   for path in run_dir.rglob("*"))
    return {"run_dir": run_dir, "table": table, "cases": cases, "gaps": gaps, "summary": summary,
            "arrays": arrays, "untouched": before == after}


def test_analyse_runs_every_part_on_the_tiny_run_and_writes_nothing(tiny_analysis):
    summary, arrays = tiny_analysis["summary"], tiny_analysis["arrays"]
    assert tiny_analysis["untouched"]
    parts = {"response", "baselines", "timescales", "diversity"}
    assert parts <= set(summary) and set(arrays) == parts
    wall = summary["wall_time_s"]
    assert set(wall) == parts | {"total"} and all(seconds > 0 for seconds in wall.values())
    assert wall["total"] == pytest.approx(sum(wall[part] for part in parts))
    assert set(summary["threads"]) == set(v1_analysis.THREAD_VARIABLES)
    text = json.dumps(summary, allow_nan=False)  # plain JSON data, no NaN, no NumPy scalar
    assert json.loads(text) == summary
    assert all(isinstance(array, np.ndarray) for part in arrays.values() for array in part.values())
    assert summary["selection"]["sector"] == "1e"
    assert summary["selection"]["n_trajectories"] == 21 == len(tiny_analysis["cases"])
    assert summary["selection"]["n_families"] == {"train": 3, "validation": 0}
    for part in parts:  # one selection, one order, in every part
        assert summary[part]["order"] == [case.trajectory_id for case in tiny_analysis["cases"]]
    assert {case.cls for case in tiny_analysis["cases"]} == {"single", "symmetric", "asymmetric"}
    # The same call again gives the same data.
    again, arrays_again = v1_analysis.analyse(
        tiny_analysis["run_dir"], tiny_analysis["table"], gaps=tiny_analysis["gaps"],
        central_points=TINY_CENTRAL, horizons_au=TINY_HORIZONS_AU)
    assert comparable(again) == comparable(summary)
    for part in parts:
        for name, array in arrays[part].items():
            assert np.array_equal(array, arrays_again[part][name], equal_nan=True), (part, name)


def test_tiny_forecasts_against_the_stored_frames(tiny_analysis):
    """Every number of part 1 on solver data, recomputed here by slicing the archives."""
    summary, arrays = tiny_analysis["summary"]["baselines"], tiny_analysis["arrays"]["baselines"]
    response = tiny_analysis["arrays"]["response"]
    assert summary["windows"]["per_trajectory"] == 14  # K = 28: starts 7 ... 20
    assert arrays["start"].tolist() == list(range(7, 21))
    assert arrays["d_copy"].shape == arrays["d_linear"].shape == (21, 14, 8)
    assert summary["rollout"]["every_prediction_stays_at_n0"] is True
    assert summary["rollout"]["copy_and_linear_identical"] is True
    for index, case in enumerate(tiny_analysis["cases"]):
        with np.load(case.path, allow_pickle=False) as archive:
            x, t, n, u = (archive[key] for key in ("x", "t", "n", "u"))
        centre = slice((x.size - TINY_CENTRAL) // 2, (x.size + TINY_CENTRAL) // 2)
        dx, dt = float(x[1] - x[0]), float(t[1] - t[0])
        n_c, u_c = np.ascontiguousarray(n[:, centre]), np.ascontiguousarray(u[:, centre])
        block = v1_analysis.block_forecasts(n_c, u_c, dt_au=dt)
        assert_block_is_the_seeded_rollout(n_c, u_c, block, dt)
        for row, k in enumerate(range(7, 21)):
            for h in range(1, 9):
                change = dx * np.abs(n_c[k + h] - n_c[k]).sum() / 2
                assert arrays["d_copy"][index, row, h - 1] == pytest.approx(change, rel=1e-12,
                                                                           abs=1e-18)
                missed = dx * np.abs(n_c[k] + h * (n_c[k] - n_c[k - 1]) - n_c[k + h]).sum() / 2
                assert arrays["d_linear"][index, row, h - 1] == pytest.approx(missed, rel=1e-9,
                                                                             abs=1e-16)
        # From rest both baselines stay at n0, so E is the mean distance of the truth from n0:
        # the central D curve of part 2, averaged over frames 1 ... h.
        for position, frames in enumerate((10, 20, 28)):
            assert arrays["rollout_e"][index, position] == pytest.approx(
                response["d_central"][index, 1:frames + 1].mean(), rel=1e-12, abs=1e-18)
        full = dx * np.abs(n - n[0]).sum(axis=1) / 2
        assert response["d_full"][index] == pytest.approx(full, rel=1e-12, abs=1e-18)
        row = tiny_analysis["summary"]["response"]["trajectories"][case.trajectory_id]
        assert row["driven"] == bool(np.any(u != 0)) == (case.drive != "Z")
        assert row["resolved"] == row["driven"]
        assert row["max_d_full"] == pytest.approx(full.max(), rel=1e-12)
    floor = tiny_analysis["summary"]["response"]["floor"]
    assert floor["n_undriven"] == 3 and metrics.FLOOR_MIN <= floor["D"] < 1e-9


def test_tiny_timescales_and_diversity_are_complete(tiny_analysis):
    summary = tiny_analysis["summary"]
    statuses = {"ok", "longer_than_record", "shorter_than_band", "below_floor", "record_too_short"}
    for case in tiny_analysis["cases"]:
        row = summary["timescales"]["trajectories"][case.trajectory_id]
        if case.drive == "Z":
            assert row["X"] is None and row["last_switch_frame"] is None
        else:
            assert row["X"]["status"] in statuses and row["X2"]["status"] in statuses
            assert 1 <= row["last_switch_frame"] <= 28
    for family in summary["timescales"]["families"].values():
        assert family["gap_period_au"] == 8 * math.pi
    spread = summary["diversity"]
    assert spread["n_resolved"] == 18 and spread["sets"]["train"]["n_families"] == 3
    for family in spread["families"].values():
        assert family["resolved_driven"] == 6 and family["modes"]["modes_99"] >= 1
        assert family["novelty"]["basis"] == "the other training families"
        assert all(0.0 <= share <= 1.0 for share in family["novelty"]["outside"].values())
        for reversal in ("B+", "B-"):
            assert 0.0 <= family["superposition"][reversal]["residual_ratio"] < 1.0
    assert tiny_analysis["arrays"]["diversity"]["train_weights"].shape == (TINY_CENTRAL,)
    assert tiny_analysis["arrays"]["diversity"]["train_weights"].sum() == pytest.approx(1.0)


def test_the_parts_alone_agree_with_analyse(toy):
    """A part that measures the floor itself gives what `analyse` gives it."""
    baseline_toy(toy)
    summary, _ = toy.call(v1_analysis.analyse, horizons_au=HORIZONS_AU)
    for name, part, options in (
            ("response", v1_analysis.response_magnitudes, {}),
            ("baselines", v1_analysis.baseline_forecasts, {"horizons_au": HORIZONS_AU}),
            ("timescales", v1_analysis.timescales, {}),
            ("diversity", v1_analysis.effective_diversity, {})):
        assert toy.call(part, **options)[0] == summary[name], name
