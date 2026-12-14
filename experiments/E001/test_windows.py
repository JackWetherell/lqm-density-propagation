"""Tests of the window builder against the window contract in section 6 of brief.md.

Expected values are written out from the brief. Marker arrays make every cell state where it
came from: `n[j, i] = 100 + j + i / 1000` and `u[j, i] = 1000 + j + i / 1000`, so a density
row names its frame, a drive row names its interval, the initial density (100) cannot be
mistaken for zero padding, and a real drive (1000 and up) cannot be mistaken for a padded one.

Each check is also run on a deliberately broken builder or input, which it has to catch.
"""

import numpy as np
import pytest

import synthetic
import windows
from windows import Window

DT_AU = 0.05
HISTORIES = (1, 2, 8, 32)


def marker_trajectory(n_intervals: int = 40, n_points: int = 3) -> tuple[np.ndarray, np.ndarray]:
    columns = np.arange(n_points) / 1000
    n = 100.0 + np.arange(n_intervals + 1)[:, None] + columns
    u = 1000.0 + np.arange(n_intervals)[:, None] + columns
    return n, u


def contract_violations(build, n: np.ndarray, u: np.ndarray, history: int) -> list[str]:
    """Compare every row of every window with the row the contract names, spelled out again.

    "For interval k, fetch eight pairs (n[j], u[j]) for j = k-7...k. For j < 0 use (n0, 0).
    Relative time is (j-k) dt."
    """
    violations = []
    for k in range(u.shape[0]):
        found = build(n, u, k, history, dt_au=DT_AU)
        for row in range(history):
            j = k - (history - 1) + row
            n_row = n[j] if j >= 0 else n[0]
            u_row = u[j] if j >= 0 else np.zeros(u.shape[1])
            if not np.array_equal(found.n_in[row], n_row):
                violations.append(f"k={k} row {row}: density is not that of j={j}")
            if not np.array_equal(found.u_in[row], u_row):
                violations.append(f"k={k} row {row}: drive is not that of j={j}")
            if abs(found.relative_time_au[row] - (j - k) * DT_AU) > 1e-15:
                violations.append(f"k={k} row {row}: relative time is not (j-k) dt")
        if found.n_padded != max(0, history - 1 - k):
            violations.append(f"k={k}: wrong number of padded rows")
    return violations


def future_dependence(build, n: np.ndarray, u: np.ndarray, history: int) -> list[int]:
    """Return every k whose inputs change when the target, later densities or later drives do."""
    dependent = []
    for k in range(u.shape[0]):
        before = build(n, u, k, history, dt_au=DT_AU)
        n_changed, u_changed = n.copy(), u.copy()
        n_changed[k + 1:] = -777.0  # the target n[k+1] and every later density
        u_changed[k + 1:] = -888.0  # every drive after the interval about to begin
        after = build(n_changed, u_changed, k, history, dt_au=DT_AU)
        if not all(np.array_equal(a, b) for a, b in zip(before[:3], after[:3])):
            dependent.append(k)
    return dependent


# Deliberately broken builders. Each differs from the contract in one way.

def reads_the_next_density(n, u, k, history=8, *, dt_au):
    good = windows.window(n, u, k, history, dt_au=dt_au)
    n_in = good.n_in.copy()
    n_in[-1] = n[min(k + 1, n.shape[0] - 1)]
    return Window(n_in, good.u_in, good.relative_time_au, good.n_padded)


def drive_one_row_late(n, u, k, history=8, *, dt_au):
    """Pairs n[j] with u[j-1], which is how iDEA's own perturbation array is laid out."""
    shifted = np.zeros_like(u)
    shifted[1:] = u[:-1]
    return windows.window(n, shifted, k, history, dt_au=dt_au)


def drive_one_row_early(n, u, k, history=8, *, dt_au):
    """Pairs n[j] with u[j+1], the drive of the interval after the one about to begin."""
    shifted = np.zeros_like(u)
    shifted[:-1] = u[1:]
    return windows.window(n, shifted, k, history, dt_au=dt_au)


def pads_with_zero_density(n, u, k, history=8, *, dt_au):
    good = windows.window(n, u, k, history, dt_au=dt_au)
    n_in = good.n_in.copy()
    n_in[: good.n_padded] = 0.0
    return Window(n_in, good.u_in, good.relative_time_au, good.n_padded)


def pads_from_a_subtrajectory(n, u, k, history=8, *, dt_au):
    """Treats a slice starting at frame 2 as the trajectory, so its first frame replaces n0."""
    start = min(k, 2)
    return windows.window(n[start:], u[start:], k - start, history, dt_au=dt_au)


def newest_row_first(n, u, k, history=8, *, dt_au):
    good = windows.window(n, u, k, history, dt_au=dt_au)
    return Window(good.n_in[::-1], good.u_in[::-1], good.relative_time_au[::-1], good.n_padded)


BROKEN_BUILDERS = [reads_the_next_density, drive_one_row_late, drive_one_row_early,
                   pads_with_zero_density, pads_from_a_subtrajectory, newest_row_first]


@pytest.mark.parametrize("history", HISTORIES)
def test_every_row_of_every_window_is_the_row_the_contract_names(history):
    n, u = marker_trajectory()
    assert contract_violations(windows.window, n, u, history) == []


@pytest.mark.parametrize("broken", BROKEN_BUILDERS)
def test_the_contract_check_catches_each_broken_builder(broken):
    n, u = marker_trajectory()
    assert contract_violations(broken, n, u, 8) != []


def test_first_windows_written_out_by_hand():
    n, u = marker_trajectory(n_intervals=12, n_points=2)
    first = windows.window(n, u, 0, 8, dt_au=DT_AU)
    # Seven copies of n0 with zero drive, then (n0, u0).
    np.testing.assert_array_equal(first.n_in[:, 0], [100.0] * 8)
    np.testing.assert_array_equal(first.u_in[:, 0], [0.0] * 7 + [1000.0])
    np.testing.assert_allclose(first.relative_time_au,
                               [-0.35, -0.30, -0.25, -0.20, -0.15, -0.10, -0.05, 0.0],
                               rtol=0, atol=1e-15)
    assert first.relative_time_au[-1] == 0.0 and first.n_padded == 7

    second = windows.window(n, u, 1, 8, dt_au=DT_AU)
    np.testing.assert_array_equal(second.n_in[:, 0], [100.0] * 7 + [101.0])
    np.testing.assert_array_equal(second.u_in[:, 0], [0.0] * 6 + [1000.0, 1001.0])
    assert second.n_padded == 6

    tenth = windows.window(n, u, 9, 8, dt_au=DT_AU)
    np.testing.assert_array_equal(tenth.n_in[:, 0], np.arange(102.0, 110.0))
    np.testing.assert_array_equal(tenth.u_in[:, 0], np.arange(1002.0, 1010.0))
    np.testing.assert_array_equal(tenth.n_in[:, 1], np.arange(102.0, 110.0) + 0.001)
    assert tenth.n_padded == 0
    assert first.n_in.shape == first.u_in.shape == (8, 2) and first.relative_time_au.shape == (8,)
    assert first.n_in.dtype == first.u_in.dtype == first.relative_time_au.dtype == np.float64


@pytest.mark.parametrize("history", HISTORIES)
def test_future_density_target_and_later_drives_leave_the_inputs_unchanged(history):
    n, u = marker_trajectory()
    assert future_dependence(windows.window, n, u, history) == []


def test_the_future_check_catches_a_builder_that_reads_the_next_density():
    n, u = marker_trajectory()
    assert future_dependence(reads_the_next_density, n, u, 8) == list(range(u.shape[0]))
    # A drive read one row early leaks at every interval but the last, which has no later row.
    assert future_dependence(drive_one_row_early, n, u, 8) == list(range(u.shape[0] - 1))


def test_the_newest_pair_is_an_input():
    # The other side of the future check: frame k and interval k must reach the window.
    n, u = marker_trajectory()
    k = 20
    before = windows.window(n, u, k, 8, dt_au=DT_AU)
    n_changed, u_changed = n.copy(), u.copy()
    n_changed[k] = -1.0
    u_changed[k] = -2.0
    after = windows.window(n_changed, u_changed, k, 8, dt_au=DT_AU)
    assert (after.n_in[-1] == -1.0).all() and (after.u_in[-1] == -2.0).all()
    np.testing.assert_array_equal(after.n_in[:-1], before.n_in[:-1])
    np.testing.assert_array_equal(after.u_in[:-1], before.u_in[:-1])


@pytest.mark.parametrize("history", HISTORIES)
def test_a_rollout_in_progress_gives_the_same_window_as_the_full_trajectory(history):
    n, u = marker_trajectory()
    for k in range(u.shape[0]):
        full = windows.window(n, u, k, history, dt_au=DT_AU)
        partial = windows.window(n[: k + 1], u[: k + 1], k, history, dt_au=DT_AU)
        only_n_partial = windows.window(n[: k + 1], u, k, history, dt_au=DT_AU)
        for other in (partial, only_n_partial):
            assert all(np.array_equal(a, b) for a, b in zip(full[:3], other[:3]))
            assert other.n_padded == full.n_padded


def test_a_window_needs_frame_k_and_drive_row_k():
    n, u = marker_trajectory(n_intervals=12)
    with pytest.raises(ValueError):
        windows.window(n[:5], u, 5, 8, dt_au=DT_AU)  # frames 0 to 4 only
    with pytest.raises(ValueError):
        windows.window(n, u[:5], 5, 8, dt_au=DT_AU)
    with pytest.raises(ValueError):
        windows.window(n, u, 12, 8, dt_au=DT_AU)  # K = 12: there is no interval 12
    with pytest.raises(ValueError):
        windows.window(n, u, -1, 8, dt_au=DT_AU)  # a negative index must not wrap round
    with pytest.raises(ValueError):
        windows.window(n, u, 3, 0, dt_au=DT_AU)
    with pytest.raises(TypeError):
        windows.window(n, u, 3.0, 8, dt_au=DT_AU)
    with pytest.raises(ValueError):
        windows.window(n, u[:, :2], 3, 8, dt_au=DT_AU)


def test_n0_survives_when_later_frames_are_altered():
    n, u = marker_trajectory()
    changed = n.copy()
    changed[1:] += 5.0
    for k in range(7):
        found = windows.window(changed, u, k, 8, dt_au=DT_AU)
        padded = found.n_in[: found.n_padded]
        assert found.n_padded == 7 - k
        np.testing.assert_array_equal(padded, np.tile(n[0], (7 - k, 1)))
    # Broken input: altering frame 0 itself does reach the padding.
    changed[0] += 5.0
    assert not np.array_equal(windows.window(changed, u, 0, 8, dt_au=DT_AU).n_in[0], n[0])


@pytest.mark.parametrize("history, k", [(1, 5), (8, 0), (8, 20), (32, 3)])
def test_returned_arrays_are_copies(history, k):
    n, u = marker_trajectory()
    n_original, u_original = n.copy(), u.copy()
    found = windows.window(n, u, k, history, dt_au=DT_AU)
    assert not np.shares_memory(found.n_in, n) and not np.shares_memory(found.u_in, u)
    found.n_in[:] = -1.0
    found.u_in[:] = -1.0
    goal = windows.target(n, k)
    assert not np.shares_memory(goal, n)
    goal[:] = -1.0
    np.testing.assert_array_equal(n, n_original)
    np.testing.assert_array_equal(u, u_original)
    # A view is what the copies guard against: writing through one does alter the trajectory.
    view = n[k: k + 1]
    view[:] = -1.0
    assert not np.array_equal(n, n_original)


def test_window_counts_of_the_brief():
    # "K = 640 gives 640 one-step windows with a stationary start, 633 without it for eight
    # input frames. The first seven contain padding."
    assert windows.valid_intervals(640) == range(0, 640)
    assert len(windows.valid_intervals(640)) == 640
    assert windows.valid_intervals(640, 8, stationary_start=False) == range(7, 640)
    assert len(windows.valid_intervals(640, 8, stationary_start=False)) == 633

    n, u = marker_trajectory(n_intervals=640, n_points=2)
    padded = [k for k in windows.valid_intervals(640)
              if windows.window(n, u, k, 8, dt_au=DT_AU).n_padded > 0]
    assert padded == [0, 1, 2, 3, 4, 5, 6]
    assert all(windows.window(n, u, k, 8, dt_au=DT_AU).n_padded == 0
               for k in windows.valid_intervals(640, 8, stationary_start=False))
    # Broken input: one interval fewer gives one window fewer.
    assert len(windows.valid_intervals(639)) != 640


@pytest.mark.parametrize("history, without_padding", [(1, 640), (2, 639), (8, 633), (32, 609)])
def test_counts_for_each_history_length(history, without_padding):
    assert len(windows.valid_intervals(640, history)) == 640
    assert len(windows.valid_intervals(640, history, stationary_start=False)) == without_padding
    assert windows.census(np.zeros((640, 2)), history)["padded"] == history - 1


@pytest.mark.parametrize("horizon", [1, 4, 32])
def test_horizon_rule(horizon):
    # "For a horizon of H predicted steps, k <= K - H. Never cross a trajectory boundary."
    n, _ = marker_trajectory(n_intervals=640, n_points=2)
    ks = windows.valid_intervals(640, 8, horizon)
    assert ks[0] == 0 and ks[-1] == 640 - horizon and len(ks) == 640 - horizon + 1
    # The target h steps on is frame k + h, and the last valid window's last target is frame K.
    assert windows.target(n, ks[-1], horizon)[0] == 100.0 + 640
    assert windows.target(n, 10, horizon)[0] == 100.0 + 10 + horizon
    with pytest.raises(ValueError):
        windows.target(n, ks[-1] + 1, horizon)
    assert windows.valid_intervals(640, 8, horizon, stationary_start=False)[0] == 7


def test_target_is_the_next_frame_and_never_wraps():
    n, _ = marker_trajectory(n_intervals=12, n_points=2)
    np.testing.assert_array_equal(windows.target(n, 0), n[1])
    np.testing.assert_array_equal(windows.target(n, 11), n[12])
    for k, horizon in [(12, 1), (-1, 1), (5, 0), (11, 2)]:
        with pytest.raises(ValueError):
            windows.target(n, k, horizon)
    assert len(windows.valid_intervals(3, 8, 5)) == 0  # shorter than the horizon: no window


def pulse_drive(on_rows: list[range], n_intervals: int = 640) -> np.ndarray:
    u = np.zeros((n_intervals, 4))
    for rows in on_rows:
        u[rows.start:rows.stop, 1] = 0.02
    return u


def test_census_of_a_tilt_pulse():
    # Family S1: m = 20, so rows 0...19 are on. Window k covers rows max(0, k-7)...k.
    # Driven: k - 7 <= 19, so k = 0...26, 27 windows. Post-pulse: k - 7 > 19, k = 27...639, 613.
    tilt = pulse_drive([range(0, 20)])
    expected = {"n_intervals": 640, "history": 8, "horizon": 1, "stationary_start": True,
                "windows": 640, "padded": 7, "driven": 27, "zero_drive": 613, "post_pulse": 613}
    assert windows.census(tilt) == expected
    # Without the stationary start k = 7...639: 633 windows, driven k = 7...26.
    cold = windows.census(tilt, stationary_start=False)
    assert (cold["windows"], cold["padded"]) == (633, 0)
    assert (cold["driven"], cold["post_pulse"]) == (20, 613)
    # One frame of history: driven exactly while the pulse is on.
    single = windows.census(tilt, 1)
    assert (single["padded"], single["driven"], single["post_pulse"]) == (0, 20, 620)
    # Broken input: a pulse one interval longer cannot give the same counts.
    assert windows.census(pulse_drive([range(0, 21)])) != expected


def test_census_of_a_zero_drive():
    counts = windows.census(np.zeros((640, 4)))
    assert (counts["windows"], counts["padded"], counts["driven"]) == (640, 7, 0)
    # There is no pulse to come after, so nothing is post-pulse and everything is zero-drive.
    assert (counts["zero_drive"], counts["post_pulse"]) == (640, 0)
    assert "shared_prefix" not in counts


def test_census_of_a_reversal_and_its_shared_prefix():
    # B+ of family S1: m = 20, q = 160. Rows 0...19 and 160...179 are on.
    # Driven: k = 0...26 and k = 160...186, 54 windows. Post-pulse: k - 7 > 179, k = 187...639,
    # 453 windows. Zero-drive: 640 - 54 = 586, of which k = 27...159 lie between the pulses.
    reversal = pulse_drive([range(0, 20), range(160, 180)])
    counts = windows.census(reversal, shared_prefix_until=160)
    assert (counts["driven"], counts["post_pulse"], counts["zero_drive"]) == (54, 453, 586)
    # Same inputs and target as T+ while k + 1 <= q: k = 0...159.
    assert counts["shared_prefix"] == 160
    # Four steps ahead: k <= 636 gives 637 windows, shared while k + 4 <= 160: k = 0...156.
    ahead = windows.census(reversal, 8, 4, shared_prefix_until=160)
    assert (ahead["windows"], ahead["shared_prefix"]) == (637, 157)
    # Without the stationary start the shared windows are k = 7...159.
    assert windows.census(reversal, stationary_start=False,
                          shared_prefix_until=160)["shared_prefix"] == 153
    with pytest.raises(ValueError):
        windows.census(reversal, shared_prefix_until=641)


def test_shared_prefix_count_matches_windows_that_really_coincide():
    # Two marker trajectories that agree in drive before q and in density up to frame q.
    q = 9
    n_t, u_t = marker_trajectory(n_intervals=30)
    n_b, u_b = n_t.copy(), u_t.copy()
    u_b[q:] += 0.5
    n_b[q + 1:] += 0.5
    same = []
    for k in windows.valid_intervals(30):
        in_t = windows.window(n_t, u_t, k, dt_au=DT_AU)
        in_b = windows.window(n_b, u_b, k, dt_au=DT_AU)
        same_inputs = all(np.array_equal(a, b) for a, b in zip(in_t[:3], in_b[:3]))
        if same_inputs and np.array_equal(windows.target(n_t, k), windows.target(n_b, k)):
            same.append(k)
    assert same == list(range(q))
    assert windows.census(u_b, shared_prefix_until=q)["shared_prefix"] == q


# Alignment read from the density. For a tilt F x the first moment X obeys Ehrenfest's
# theorem, X'' = -N F while the drive is on. The second difference of X at frame j is then
# -N F dt^2 (on[j] + on[j-1]) / 2: full inside the pulse, half at each switch, zero outside.
# That places the first and last driven interval without looking at the drive array.

def kicked_density(on: np.ndarray, *, n_points: int = 64, dx_bohr: float = 0.2,
                   force_ha_per_bohr: float = 0.05, n_electrons: int = 2):
    """A Gaussian density whose centre accelerates only during the intervals that are on."""
    x = (np.arange(n_points) - (n_points - 1) / 2) * dx_bohr
    velocity = np.concatenate([[0.0], np.cumsum(-force_ha_per_bohr * on * DT_AU)])
    centre = np.concatenate([[0.0], np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * DT_AU)])
    shape = np.exp(-((x[None, :] - centre[:, None]) ** 2) / 2)
    n = n_electrons * shape / (dx_bohr * shape.sum(axis=1, keepdims=True))
    return x, n, on[:, None] * force_ha_per_bohr * x[None, :]


def driven_span_from_density(n: np.ndarray, x: np.ndarray) -> tuple[int, int]:
    """Return the first and last driven interval, from the density alone."""
    moment = (x[1] - x[0]) * (n @ x)
    past = np.concatenate([[moment[0]], moment])  # at rest before frame 0
    second = past[2:] - 2 * past[1:-1] + past[:-2]  # frames j = 0 ... K-1
    strong = np.nonzero(np.abs(second) > 0.25 * np.abs(second).max())[0]
    return int(strong[0]), int(strong[-1]) - 1


def driven_span_from_windows(build, n: np.ndarray, u: np.ndarray) -> tuple[int, int]:
    """Return the first and last k whose newest cell, the one paired with n[k], has a drive."""
    on = [k for k in range(u.shape[0]) if build(n, u, k, 8, dt_au=DT_AU).u_in[-1].any()]
    return on[0], on[-1]


@pytest.mark.parametrize("first, last, n_intervals", [(5, 24, 40), (0, 19, 80), (3, 3, 20)])
def test_drive_alignment_agrees_with_the_density_and_a_one_row_shift_is_detected(first, last,
                                                                                n_intervals):
    on = np.zeros(n_intervals)
    on[first: last + 1] = 1.0
    x, n, u = kicked_density(on)
    assert driven_span_from_density(n, x) == (first, last)
    assert driven_span_from_windows(windows.window, n, u) == (first, last)

    # The allowed drive shifted by one row, either way, no longer agrees with the density.
    late, early = np.zeros_like(u), np.zeros_like(u)
    late[1:], early[:-1] = u[:-1], u[1:]
    assert driven_span_from_windows(windows.window, n, late) == (first + 1, last + 1)
    assert driven_span_from_windows(drive_one_row_late, n, u) == (first + 1, last + 1)
    if first > 0:
        assert driven_span_from_windows(windows.window, n, early) == (first - 1, last - 1)


def test_drive_alignment_on_the_shared_synthetic_trajectory():
    payload = synthetic.make_trajectory("1e", n_points=64, n_intervals=40, pulse_intervals=12)
    span = driven_span_from_density(payload["n"], payload["x"])
    assert span == (0, 11)
    assert driven_span_from_windows(windows.window, payload["n"], payload["u"]) == span
    assert driven_span_from_windows(drive_one_row_late, payload["n"], payload["u"]) != span


def scaling_inputs() -> tuple[list[dict], dict[str, str]]:
    split_of = {"X1": "train", "X2": "train", "X3": "validation", "X4": "test"}
    trajectories = [synthetic.make_trajectory(sector, family_id=family, drive_id=drive, seed=seed)
                    for seed, family in enumerate(split_of, start=1)
                    for sector in ("1e", "2e") for drive in ("Z", "T+")]
    return trajectories, split_of


class Sealed(dict):
    """A held-out trajectory whose arrays raise if anything reads them."""

    def __getitem__(self, key):
        if key in ("n", "u", "v0"):
            raise AssertionError(f"held-out field {key!r} was read")
        return super().__getitem__(key)


def test_scaling_statistics_by_hand():
    train = synthetic.make_trajectory("1e", n_points=4, n_intervals=2, family_id="X1")
    train["n"] = np.array([[0.0, 1.0, 2.0, 1.0], [0.0, 1.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    train["u"] = np.array([[-3.0, -1.0, 1.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
    train["v0"] = np.array([-2.0, -4.0, -4.0, -2.0])
    fitted = windows.fit_scaling([train], {"X1": "train"})
    assert fitted["split"] == "train" and list(fitted["sectors"]) == ["1e"]
    sector = fitted["sectors"]["1e"]
    assert (sector["families"], sector["n_systems"], sector["n_trajectories"]) == (["X1"], 1, 1)
    assert {name: field.pop("units") for name, field in sector["fields"].items()} == {
        "n": "bohr^-1", "u": "hartree", "v0": "hartree"}
    # n: twelve values summing to 12, squares summing to 16.
    assert sector["fields"]["n"] == pytest.approx(
        {"count": 12, "mean": 1.0, "std": (16 / 12 - 1) ** 0.5, "rms": (16 / 12) ** 0.5,
         "min": 0.0, "max": 2.0}, abs=1e-15)
    # u: eight values summing to 0, squares summing to 20.
    assert sector["fields"]["u"] == pytest.approx(
        {"count": 8, "mean": 0.0, "std": 2.5**0.5, "rms": 2.5**0.5, "min": -3.0, "max": 3.0},
        abs=1e-15)
    # v0: four values summing to -12, squares summing to 40.
    assert sector["fields"]["v0"] == pytest.approx(
        {"count": 4, "mean": -3.0, "std": 1.0, "rms": 10**0.5, "min": -4.0, "max": -2.0},
        abs=1e-15)


def test_scaling_ignores_an_extreme_held_out_value():
    trajectories, split_of = scaling_inputs()
    reference = windows.fit_scaling(trajectories, split_of)
    assert reference["sectors"]["2e"]["families"] == ["X1", "X2"]
    assert reference["sectors"]["2e"]["n_trajectories"] == 4

    extreme = [dict(item) for item in trajectories]
    for item in extreme:
        if split_of[str(item["family_id"])] != "train":
            item["n"] = item["n"] * 1e9
            item["u"] = item["u"] + 1e9
            item["v0"] = item["v0"] - 1e9
    assert windows.fit_scaling(extreme, split_of) == reference

    # Held-out arrays are not even read.
    sealed = [item if split_of[str(item["family_id"])] == "train" else Sealed(item)
              for item in trajectories]
    assert windows.fit_scaling(sealed, split_of) == reference
    # With no held-out trajectory present at all, the statistics are the same again.
    train_only = [item for item in trajectories if split_of[str(item["family_id"])] == "train"]
    assert windows.fit_scaling(train_only, split_of) == reference

    # Broken input: the same extreme values under a training label do change the statistics.
    leaked = windows.fit_scaling(extreme, split_of | {"X3": "train"})
    assert leaked["sectors"]["2e"]["fields"]["n"]["max"] > 1e6
    assert leaked != reference


def test_scaling_keeps_sectors_apart_and_does_not_depend_on_order():
    trajectories, split_of = scaling_inputs()
    reference = windows.fit_scaling(trajectories, split_of)
    one, two = reference["sectors"]["1e"]["fields"], reference["sectors"]["2e"]["fields"]
    # The synthetic 2e density integrates to two and the 1e density to one.
    assert two["n"]["max"] > 1.5 * one["n"]["max"]

    changed = [dict(item) for item in trajectories]
    for item in changed:
        if str(item["sector"]) == "1e":
            item["n"] = item["n"] * 3.0
    refitted = windows.fit_scaling(changed, split_of)
    assert refitted["sectors"]["2e"] == reference["sectors"]["2e"]
    assert refitted["sectors"]["1e"]["fields"]["n"]["max"] == pytest.approx(3 * one["n"]["max"])
    assert windows.fit_scaling(trajectories[::-1], split_of) == reference


def test_scaling_counts_v0_once_per_system_and_n_once_per_trajectory():
    trajectories, split_of = scaling_inputs()
    fields = windows.fit_scaling(trajectories, split_of)["sectors"]["1e"]["fields"]
    # Two training families, each one system with two drives, on 16 points and 12 intervals.
    assert fields["v0"]["count"] == 2 * 16
    assert fields["n"]["count"] == 4 * 13 * 16
    assert fields["u"]["count"] == 4 * 12 * 16


def test_scaling_refuses_what_it_cannot_place():
    trajectories, split_of = scaling_inputs()
    with pytest.raises(ValueError):
        windows.fit_scaling(trajectories, {"X1": "train"})  # families with no split
    with pytest.raises(ValueError):
        windows.fit_scaling(trajectories + trajectories[:1], split_of)  # counted twice
    with pytest.raises(ValueError):
        windows.fit_scaling(trajectories, split_of, fields=("n", "psi"))
    # Two trajectories of one system must share its static potential.
    altered = [dict(item) for item in trajectories]
    altered[1]["v0"] = altered[1]["v0"] + 0.1
    assert str(altered[0]["system_id"]) == str(altered[1]["system_id"])
    with pytest.raises(ValueError, match="two different v0"):
        windows.fit_scaling(altered, split_of)
    assert windows.fit_scaling(trajectories, {family: "test" for family in split_of}) == {
        "split": "train", "sectors": {}}
