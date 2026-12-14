"""Tests of exact-history scoring and the autonomous rollout.

The trajectories are marker arrays whose values name their own row, so an off-by-one shows as
a wrong number and not as a small error. Expected values are written from sections 6 and 7 of
brief.md, not taken from rollout.py. Every check is also run on a deliberately broken input
(a predictor that reads its target, a drive shifted by one row, a seed that is a slice of the
trajectory) which it has to reject.
"""

from __future__ import annotations

import numpy as np
import pytest

import baselines
import rollout
import synthetic
import windows

DT_AU = 0.05
K, G = 40, 3  # more intervals than the longest history, so unpadded windows of 32 exist
HISTORIES = (1, 2, 8, 32)

_J = np.arange(K + 1, dtype=np.float64)[:, None]
_G = np.arange(G, dtype=np.float64)
# n[j, g] = j^2 + g. Not linear in j, so neither baseline reproduces it by accident.
N_MARK = _J**2 + _G
# u[j, g] = -(1000 (j + 1) + g). No row is zero, so no row can pass for padding.
U_MARK = -(1000.0 * (_J[:K] + 1) + _G)
# Read-only, so a function under test that wrote to its inputs would raise.
N_MARK.setflags(write=False)
U_MARK.setflags(write=False)


def whole_window(window: windows.Window) -> np.ndarray:
    """A predictor that changes when any element of its window changes, or any row moves."""
    history = window.n_in.shape[0]
    weights = np.arange(1, history + 1)[:, None] / (history * (history + 1) / 2)
    return ((weights * window.n_in).sum(axis=0) + (weights * window.u_in).sum(axis=0) / 1024
            + window.relative_time_au.sum())


class DriveAware:
    """n[k + 1] = n[k] + u[k]: the density moves by the drive of the interval that begins at
    frame k and by nothing else. Keeps the newest drive row of every window it is shown."""

    def __init__(self) -> None:
        self.newest_drive: list[np.ndarray] = []

    def __call__(self, window: windows.Window) -> np.ndarray:
        self.newest_drive.append(window.u_in[-1].copy())
        return window.n_in[-1] + window.u_in[-1]


class Teacher:
    """Returns the true next frame, so that a rollout's frames equal the true ones, and keeps
    every window it is shown with the interval it belongs to."""

    def __init__(self, n_true: np.ndarray, first_interval: int = 0, offset: int = 1) -> None:
        self.n_true, self.k, self.offset = n_true, first_interval, offset
        self.seen: list[tuple[int, windows.Window]] = []

    def __call__(self, window: windows.Window) -> np.ndarray:
        self.seen.append((self.k, window))
        answer = self.n_true[min(self.k + self.offset, len(self.n_true) - 1)].copy()
        self.k += 1
        return answer


class ReadsTarget:
    """A cheat: returns the true frame k + 1, which no window holds."""

    def __init__(self, n: np.ndarray) -> None:
        self.n, self.k = n, 0

    def __call__(self, window: windows.Window) -> np.ndarray:
        self.k += 1
        return self.n[self.k].copy()


class ReadsNextDrive:
    """A cheat: adds the drive of interval k + 1, one row later than a window may hold."""

    def __init__(self, u: np.ndarray) -> None:
        self.u, self.k = u, 0

    def __call__(self, window: windows.Window) -> np.ndarray:
        self.k += 1
        return window.n_in[-1] + self.u[min(self.k, len(self.u) - 1)]


# --- exact history ---------------------------------------------------------------------------


def assert_copy_rows(prediction: np.ndarray) -> None:
    """Row 0 is n[0] = g and row k + 1 is n[k] = k^2 + g."""
    k = np.arange(K)[:, None]
    assert prediction.shape == (K + 1, G) and prediction.dtype == np.float64
    np.testing.assert_array_equal(prediction[0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(prediction[4], [9.0, 10.0, 11.0])  # k = 3
    np.testing.assert_array_equal(prediction[1:], k**2 + _G)


def assert_linear_rows(prediction: np.ndarray) -> None:
    """Row 0 is n[0], row 1 is n[0] again (stationary past) and row k + 1 is
    2 k^2 - (k - 1)^2 + g = k^2 + 2 k - 1 + g for k >= 1."""
    k = np.arange(1, K)[:, None]
    assert prediction.shape == (K + 1, G) and prediction.dtype == np.float64
    np.testing.assert_array_equal(prediction[0], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(prediction[1], [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(prediction[4], [14.0, 15.0, 16.0])  # k = 3: 2 * 9 - 4
    np.testing.assert_array_equal(prediction[2:], k**2 + 2 * k - 1 + _G)


def test_exact_history_rows_by_hand():
    assert_copy_rows(rollout.exact_history(N_MARK, U_MARK, baselines.copy, history=1,
                                           dt_au=DT_AU))
    assert_linear_rows(rollout.exact_history(N_MARK, U_MARK, baselines.linear, history=2,
                                             dt_au=DT_AU))


def test_by_hand_checks_reject_misaligned_rows():
    copied = rollout.exact_history(N_MARK, U_MARK, baselines.copy, history=1, dt_au=DT_AU)
    extrapolated = rollout.exact_history(N_MARK, U_MARK, baselines.linear, history=2,
                                         dt_au=DT_AU)
    one_row_early = np.vstack([copied[1:], copied[-1:]])  # row k holds the forecast of k + 1
    for check, broken in [(assert_copy_rows, one_row_early),
                          (assert_copy_rows, N_MARK),  # the truth itself: a leaked target
                          (assert_copy_rows, extrapolated),
                          (assert_linear_rows, copied),
                          (assert_linear_rows, N_MARK),
                          (assert_linear_rows, np.vstack([extrapolated[:1], extrapolated[:-1]]))]:
        with pytest.raises(AssertionError):
            check(broken)


@pytest.mark.parametrize("history", HISTORIES)
def test_exact_history_row_uses_only_true_frames_up_to_k(history):
    prediction = rollout.exact_history(N_MARK, U_MARK, whole_window, history=history,
                                       dt_au=DT_AU)
    assert np.array_equal(prediction[0], N_MARK[0])
    for k in range(K):
        # The builder is handed nothing after frame k and interval k, so it cannot read it.
        past = windows.window(N_MARK[: k + 1], U_MARK[: k + 1], k, history, dt_au=DT_AU)
        assert np.array_equal(prediction[k + 1], whole_window(past)), f"interval {k}"


def test_exact_history_of_linear_at_k0_is_n0():
    trajectory = synthetic.make_trajectory("2e", n_points=16, n_intervals=12)
    n, u = trajectory["n"], trajectory["u"]
    prediction = rollout.exact_history(n, u, baselines.linear, history=2, dt_au=DT_AU)
    assert np.array_equal(prediction[1], n[0])
    assert not np.array_equal(prediction[2], n[0])  # one interval later the past has moved


def rows_that_see_the_future(run) -> dict[str, list[int]]:
    """Return, for each kind of later change, every k for which a row up to k + 1 changes.

    `run(n, u)` returns the aligned predictions of a trajectory. Rows 0 ... k + 1 are
    forecasts from intervals up to k, so they may depend on nothing after frame k and nothing
    after drive row k.
    """
    base = run(N_MARK.copy(), U_MARK.copy())
    seen: dict[str, list[int]] = {"target": [], "later frames": [], "later drives": []}
    for k in range(K):
        for what in seen:
            n, u = N_MARK.copy(), U_MARK.copy()
            if what == "target":
                n[k + 1] += 7777.0
            elif what == "later frames":
                n[k + 2 :] += 7777.0
            else:
                u[k + 1 :] += 5555.0
            if not np.array_equal(run(n, u)[: k + 2], base[: k + 2]):
                seen[what].append(k)
    return seen


NOTHING_SEEN = {"target": [], "later frames": [], "later drives": []}


@pytest.mark.parametrize("predictor, history", [
    (baselines.copy, 1), (baselines.linear, 2),
    (whole_window, 1), (whole_window, 2), (whole_window, 8), (whole_window, 32),
])
def test_exact_history_is_causal(predictor, history):
    def run(n, u):
        return rollout.exact_history(n, u, predictor, history=history, dt_au=DT_AU)

    assert rows_that_see_the_future(run) == NOTHING_SEEN


def test_causality_check_detects_a_predictor_that_reads_the_target():
    def run(n, u):
        return rollout.exact_history(n, u, ReadsTarget(n), history=2, dt_au=DT_AU)

    seen = rows_that_see_the_future(run)
    assert seen["target"] == list(range(K))
    assert seen["later drives"] == []


def test_causality_check_detects_a_predictor_that_reads_the_next_drive():
    def run(n, u):
        return rollout.exact_history(n, u, ReadsNextDrive(u), history=2, dt_au=DT_AU)

    seen = rows_that_see_the_future(run)
    assert seen["later drives"] == list(range(K - 1))  # the last interval has no later drive
    assert seen["target"] == []


def test_causality_check_detects_a_scorer_that_is_one_interval_late():
    def late(n, u):
        """Row k + 1 from the window of interval k + 1, whose newest frame is the target."""
        prediction = np.empty_like(n)
        prediction[0] = n[0]
        for k in range(K):
            prediction[k + 1] = whole_window(
                windows.window(n, u, min(k + 1, K - 1), 8, dt_au=DT_AU))
        return prediction

    seen = rows_that_see_the_future(late)
    assert seen["target"] == list(range(K - 1))
    assert seen["later drives"] == list(range(K - 1))


def test_newest_frame_and_its_drive_do_change_the_prediction():
    base = rollout.exact_history(N_MARK, U_MARK, whole_window, history=8, dt_au=DT_AU)
    copied = rollout.exact_history(N_MARK, U_MARK, baselines.copy, history=1, dt_au=DT_AU)
    for k in range(K):
        n, u = N_MARK.copy(), U_MARK.copy()
        n[k] += 7777.0
        assert not np.array_equal(
            rollout.exact_history(n, U_MARK, whole_window, history=8, dt_au=DT_AU)[k + 1],
            base[k + 1])
        assert not np.array_equal(
            rollout.exact_history(n, U_MARK, baselines.copy, history=1, dt_au=DT_AU)[k + 1],
            copied[k + 1])
        u[k] += 5555.0
        assert not np.array_equal(
            rollout.exact_history(N_MARK, u, whole_window, history=8, dt_au=DT_AU)[k + 1],
            base[k + 1])


# --- the rollout's windows are the dataset's windows -------------------------------------------


def assert_same_windows(seen: list[tuple[int, windows.Window]], n: np.ndarray, u: np.ndarray,
                        history: int) -> None:
    """Every window a rollout built equals the dataset's window of the same interval."""
    assert seen, "the rollout built no window"
    for k, built in seen:
        stored = windows.window(n, u, k, history, dt_au=DT_AU)
        assert np.array_equal(built.n_in, stored.n_in), f"densities of interval {k}"
        assert np.array_equal(built.u_in, stored.u_in), f"drives of interval {k}"
        assert np.array_equal(built.relative_time_au, stored.relative_time_au), f"times of {k}"
        assert built.n_padded == stored.n_padded, f"padding of interval {k}"


@pytest.mark.parametrize("history", HISTORIES)
@pytest.mark.parametrize("last_seed", [0, 1, 5, 35])
def test_rollout_windows_equal_dataset_windows_on_exact_frames(history, last_seed):
    teacher = Teacher(N_MARK, first_interval=last_seed)
    frames = rollout.rollout(N_MARK[: last_seed + 1], U_MARK, teacher, history=history,
                             dt_au=DT_AU)
    assert np.array_equal(frames, N_MARK)
    assert [k for k, _ in teacher.seen] == list(range(last_seed, K))
    assert_same_windows(teacher.seen, N_MARK, U_MARK, history)


@pytest.mark.parametrize("history", HISTORIES)
def test_window_comparison_rejects_a_drive_shifted_by_one_row(history):
    teacher = Teacher(N_MARK)
    rollout.rollout(N_MARK[:1], U_MARK, teacher, history=history, dt_au=DT_AU)
    late = np.vstack([np.zeros((1, G)), U_MARK[:-1]])
    early = np.vstack([U_MARK[1:], np.zeros((1, G))])
    for shifted in (late, early):
        with pytest.raises(AssertionError, match="drives"):
            assert_same_windows(teacher.seen, N_MARK, shifted, history)


@pytest.mark.parametrize("history", HISTORIES)
def test_window_comparison_rejects_an_interval_off_by_one(history):
    teacher = Teacher(N_MARK)
    rollout.rollout(N_MARK[:1], U_MARK, teacher, history=history, dt_au=DT_AU, steps=K - 1)
    one_late = [(k + 1, built) for k, built in teacher.seen]
    with pytest.raises(AssertionError):
        assert_same_windows(one_late, N_MARK, U_MARK, history)


@pytest.mark.parametrize("history", HISTORIES)
def test_window_comparison_rejects_frames_that_are_not_the_true_ones(history):
    teacher = Teacher(N_MARK, offset=2)  # answers with frame k + 2 where k + 1 was asked
    rollout.rollout(N_MARK[:1], U_MARK, teacher, history=history, dt_au=DT_AU)
    with pytest.raises(AssertionError, match="densities"):
        assert_same_windows(teacher.seen, N_MARK, U_MARK, history)


@pytest.mark.parametrize("history", [2, 8, 32])
def test_window_comparison_rejects_a_seed_that_is_a_slice(history):
    # A rollout started from frame 3 as if it were frame 0 pads its past with n[3], and the
    # dataset pads with n[0]. Section 6: never overwrite the original n0.
    first = 3
    teacher = Teacher(N_MARK[first:])
    rollout.rollout(N_MARK[first : first + 1], U_MARK[first:], teacher, history=history,
                    dt_au=DT_AU)
    as_dataset_intervals = [(k + first, built) for k, built in teacher.seen]
    with pytest.raises(AssertionError, match="densities of interval 3"):
        assert_same_windows(as_dataset_intervals, N_MARK, U_MARK, history)


# --- from rest ---------------------------------------------------------------------------------


def driven_synthetic() -> tuple[np.ndarray, np.ndarray]:
    trajectory = synthetic.make_trajectory("2e", n_points=16, n_intervals=K, pulse_intervals=8)
    n, u = trajectory["n"], trajectory["u"]
    assert np.any(u[0] != 0) and not np.array_equal(n[-1], n[0]), "the trajectory is driven"
    return n, u


@pytest.mark.parametrize("n, u", [(N_MARK, U_MARK), driven_synthetic()],
                         ids=["marker", "synthetic"])
def test_from_rest_both_baselines_stay_at_n0_and_are_one_comparator(n, u):
    at_rest = np.tile(n[0], (K + 1, 1))
    for history in (None, 8, 32):
        results = {}
        for name, (predictor, needed) in baselines.BASELINES.items():
            results[name] = rollout.rollout(n[:1], u, predictor, history=history or needed,
                                            dt_au=DT_AU)
            assert results[name].shape == (K + 1, n.shape[1])
            assert np.array_equal(results[name], at_rest), name
        assert np.array_equal(results["copy"], results["linear"])


def test_stay_at_rest_check_can_fail():
    n, u = driven_synthetic()
    at_rest = np.tile(n[0], (K + 1, 1))
    # A predictor that sees the drive leaves n0 on the very same call ...
    moved = rollout.rollout(n[:1], u, DriveAware(), history=2, dt_au=DT_AU)
    assert not np.array_equal(moved, at_rest)
    assert np.array_equal(moved[0], n[0]) and not np.array_equal(moved[1], n[0])
    # ... and so does linear once the seed holds a frame that has moved.
    seeded = rollout.rollout(n[:2], u, baselines.linear, history=2, dt_au=DT_AU)
    assert not np.array_equal(seeded[2:], at_rest[2:])


# --- solver-seeded restarts --------------------------------------------------------------------


def assert_seeded_copy(frames: np.ndarray) -> None:
    """Seed frames 0, 1, 2 of the marker are g, 1 + g, 4 + g. Copy stays at 4 + g."""
    np.testing.assert_array_equal(frames[:3], [[0, 1, 2], [1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(frames[3:], np.tile([4.0, 5.0, 6.0], (len(frames) - 3, 1)))


def assert_seeded_linear(frames: np.ndarray) -> None:
    """The last seed difference is 4 - 1 = 3, so frame 2 + m is 4 + 3 m + g."""
    np.testing.assert_array_equal(frames[:3], [[0, 1, 2], [1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(frames[3:6], [[7, 8, 9], [10, 11, 12], [13, 14, 15]])
    m = np.arange(1, len(frames) - 2)[:, None]
    np.testing.assert_array_equal(frames[3:], 4 + 3 * m + _G)


def test_seeded_rollout_keeps_its_seed_and_continues_from_it():
    seed = N_MARK[:3].copy()
    copied = rollout.rollout(seed, U_MARK, baselines.copy, history=1, dt_au=DT_AU)
    extrapolated = rollout.rollout(seed, U_MARK, baselines.linear, history=2, dt_au=DT_AU)
    assert copied.shape == extrapolated.shape == (K + 1, G)
    assert_seeded_copy(copied)
    assert_seeded_linear(extrapolated)
    # The seed handed in is left alone and the result is not a view of it.
    assert np.array_equal(seed, N_MARK[:3])
    assert not np.shares_memory(copied, seed)
    # A longer history changes nothing for either baseline.
    assert_seeded_linear(rollout.rollout(seed, U_MARK, baselines.linear, history=32, dt_au=DT_AU))


def test_seeded_checks_reject_a_rollout_that_forgot_its_seed():
    from_rest = rollout.rollout(N_MARK[:1], U_MARK, baselines.copy, history=1, dt_au=DT_AU)
    short_seed = rollout.rollout(N_MARK[:2], U_MARK, baselines.linear, history=2, dt_au=DT_AU)
    with pytest.raises(AssertionError):
        assert_seeded_copy(from_rest)
    with pytest.raises(AssertionError):
        assert_seeded_linear(short_seed)
    with pytest.raises(AssertionError):
        assert_seeded_linear(rollout.rollout(N_MARK[:3], U_MARK, baselines.copy, history=1,
                                             dt_au=DT_AU))


def test_a_predictor_cannot_change_the_seed_or_the_frames_already_made():
    def scribbler(window):
        answer = window.n_in[-1] + 1.0
        window.n_in[:] = -1.0
        window.u_in[:] = -1.0
        return answer

    seed, u = N_MARK[:3].copy(), U_MARK.copy()
    frames = rollout.rollout(seed, u, scribbler, history=8, dt_au=DT_AU)
    assert np.array_equal(seed, N_MARK[:3]) and np.array_equal(u, U_MARK)
    assert np.array_equal(frames[:3], N_MARK[:3])
    # Each frame is the one before plus one: no scribble reached a later window.
    assert np.array_equal(frames[3:], N_MARK[2] + np.arange(1, K - 1)[:, None])


def test_rollout_never_shows_a_frame_that_does_not_exist_yet():
    def finite_only(window):
        assert np.isfinite(window.n_in).all() and np.isfinite(window.u_in).all()
        return window.n_in[-1]

    frames = rollout.rollout(N_MARK[:2], U_MARK, finite_only, history=32, dt_au=DT_AU)
    assert np.isfinite(frames).all()


# --- drive alignment ---------------------------------------------------------------------------

# A toy system that obeys n[k + 1] = n[k] + u[k], driven on intervals 3 ... 6 only.
FIRST_ON, LAST_ON = 3, 6
U_TOY = np.zeros((K, G))
for _k in range(FIRST_ON, LAST_ON + 1):
    U_TOY[_k] = (_k + 1) * np.array([1.0, -1.0, 0.5])
N0_TOY = np.array([8.0, 16.0, 8.0])
N_TOY = np.vstack([N0_TOY, N0_TOY + np.cumsum(U_TOY, axis=0)])
for _array in (U_TOY, N0_TOY, N_TOY):
    _array.setflags(write=False)


def assert_drive_aligned(u_given: np.ndarray) -> None:
    """A cold rollout of the toy system handed `u_given` reproduces the toy trajectory."""
    predictor = DriveAware()
    frames = rollout.rollout(N0_TOY[None, :], u_given, predictor, history=8, dt_au=DT_AU)
    # The drive in the newest row at step k is the one applied from frame k to frame k + 1.
    assert len(predictor.newest_drive) == K
    for k, newest in enumerate(predictor.newest_drive):
        assert np.array_equal(newest, U_TOY[k]), f"drive of interval {k}"
    # Tied to the data: the first frame that differs from n0 follows the first nonzero drive.
    moved = np.nonzero(np.any(frames != N0_TOY, axis=1))[0]
    assert moved[0] == FIRST_ON + 1
    assert np.array_equal(frames, N_TOY)


def test_toy_trajectory_is_what_the_dynamics_say():
    assert np.array_equal(N_TOY[: FIRST_ON + 1], np.tile(N0_TOY, (FIRST_ON + 1, 1)))
    np.testing.assert_array_equal(N_TOY[4], [12.0, 12.0, 10.0])  # 8 + 4, 16 - 4, 8 + 2
    np.testing.assert_array_equal(N_TOY[5], [17.0, 7.0, 12.5])  # + 5, - 5, + 2.5
    assert np.array_equal(N_TOY[LAST_ON + 1 :], np.tile(N_TOY[LAST_ON + 1], (K - LAST_ON, 1)))


def test_drive_handed_to_the_predictor_at_step_k_is_row_k():
    assert_drive_aligned(U_TOY)
    # The same holds one step ahead on the exact frames.
    assert np.array_equal(
        rollout.exact_history(N_TOY, U_TOY, DriveAware(), history=8, dt_au=DT_AU), N_TOY)


def test_drive_alignment_check_rejects_a_shift_of_one_row():
    late = np.vstack([np.zeros((1, G)), U_TOY[:-1]])
    early = np.vstack([U_TOY[1:], np.zeros((1, G))])
    for shifted in (late, early):
        with pytest.raises(AssertionError):
            assert_drive_aligned(shifted)
        one_step = rollout.exact_history(N_TOY, shifted, DriveAware(), history=8, dt_au=DT_AU)
        assert not np.array_equal(one_step, N_TOY)


@pytest.mark.parametrize("last_seed", [0, 1, 5, 35])
def test_seeded_rollout_takes_up_the_schedule_at_its_own_interval(last_seed):
    predictor = DriveAware()
    rollout.rollout(N_MARK[: last_seed + 1], U_MARK, predictor, history=2, dt_au=DT_AU)
    assert len(predictor.newest_drive) == K - last_seed
    for step, newest in enumerate(predictor.newest_drive):
        k = last_seed + step
        np.testing.assert_array_equal(newest, [-1000.0 * (k + 1), -1000.0 * (k + 1) - 1,
                                               -1000.0 * (k + 1) - 2])


def test_rollout_does_not_read_a_drive_row_before_its_interval():
    full = rollout.rollout(N0_TOY[None, :], U_TOY, whole_window, history=8, dt_au=DT_AU)
    for k in range(K):
        u = U_TOY.copy()
        u[k + 1 :] += 5555.0
        changed = rollout.rollout(N0_TOY[None, :], u, whole_window, history=8, dt_au=DT_AU)
        assert np.array_equal(changed[: k + 2], full[: k + 2])
        if k + 2 <= K:
            assert not np.array_equal(changed[k + 2], full[k + 2])


# --- steps, lengths and manual stepping --------------------------------------------------------


@pytest.mark.parametrize("last_seed", [0, 4])
def test_steps_and_the_default_length(last_seed):
    seed = N_MARK[: last_seed + 1]
    full = rollout.rollout(seed, U_MARK, whole_window, history=8, dt_au=DT_AU)
    assert full.shape == (K + 1, G) and full.dtype == np.float64
    for steps in (0, 1, 3, K - last_seed):
        part = rollout.rollout(seed, U_MARK, whole_window, history=8, dt_au=DT_AU, steps=steps)
        assert part.shape == (last_seed + 1 + steps, G)
        assert np.array_equal(part, full[: last_seed + 1 + steps])
    assert np.array_equal(
        rollout.rollout(seed, U_MARK, whole_window, history=8, dt_au=DT_AU, steps=0), seed)
    assert np.array_equal(
        rollout.rollout(N_MARK, U_MARK, whole_window, history=8, dt_au=DT_AU), N_MARK)


def manual_steps(seed: np.ndarray, u: np.ndarray, predictor, history: int, steps: int,
                 drive_offset: int = 0) -> np.ndarray:
    """Append one prediction at a time, each from a window over all the frames so far."""
    frames = [row for row in seed]
    for _ in range(steps):
        k = len(frames) - 1
        window = windows.window(np.array(frames), u[drive_offset:], k, history, dt_au=DT_AU)
        frames.append(predictor(window))
    return np.array(frames)


@pytest.mark.parametrize("history", HISTORIES)
@pytest.mark.parametrize("last_seed", [0, 4])
def test_n_step_rollout_equals_n_single_steps(history, last_seed):
    seed, steps = N_MARK[: last_seed + 1], 20
    together = rollout.rollout(seed, U_MARK, whole_window, history=history, dt_au=DT_AU,
                               steps=steps)
    assert np.array_equal(together, manual_steps(seed, U_MARK, whole_window, history, steps))
    # One step at a time through the rollout itself, restarting from its own frames.
    frames = seed
    for _ in range(steps):
        frames = rollout.rollout(frames, U_MARK, whole_window, history=history, dt_au=DT_AU,
                                 steps=1)
    assert np.array_equal(together, frames)
    # The comparison can fail: manual steps on a drive one row early give other frames.
    assert not np.array_equal(
        together, manual_steps(seed, U_MARK, whole_window, history, steps, drive_offset=1))


# --- refusals ----------------------------------------------------------------------------------


def test_rollout_refuses_a_seed_longer_than_the_trajectory():
    too_long = np.vstack([N_MARK, N_MARK[-1:]])
    with pytest.raises(ValueError, match="longer than a trajectory"):
        rollout.rollout(too_long, U_MARK, baselines.copy, history=1, dt_au=DT_AU)
    with pytest.raises(ValueError, match="longer than a trajectory"):
        rollout.rollout(too_long, U_MARK, baselines.copy, history=1, dt_au=DT_AU, steps=0)


@pytest.mark.parametrize("last_seed", [0, 4, K])
def test_rollout_refuses_more_steps_than_drive_rows(last_seed):
    seed = N_MARK[: last_seed + 1]
    rollout.rollout(seed, U_MARK, baselines.copy, history=1, dt_au=DT_AU, steps=K - last_seed)
    with pytest.raises(ValueError, match="drive rows"):
        rollout.rollout(seed, U_MARK, baselines.copy, history=1, dt_au=DT_AU,
                        steps=K - last_seed + 1)


@pytest.mark.parametrize("steps, error", [(-1, ValueError), (2.0, TypeError), (True, TypeError),
                                          ("3", TypeError)])
def test_rollout_refuses_a_step_count_that_is_not_a_count(steps, error):
    with pytest.raises(error):
        rollout.rollout(N_MARK[:1], U_MARK, baselines.copy, history=1, dt_au=DT_AU, steps=steps)


@pytest.mark.parametrize("seed", [N_MARK[0], N_MARK[:0], N_MARK[:1, :2], N_MARK[None, :1]],
                         ids=["one-dimensional", "empty", "wrong grid", "three-dimensional"])
def test_rollout_refuses_a_malformed_seed(seed):
    with pytest.raises(ValueError):
        rollout.rollout(seed, U_MARK, baselines.copy, history=1, dt_au=DT_AU)


@pytest.mark.parametrize("answer", [lambda w: 1.0, lambda w: w.n_in[-1][:1],
                                    lambda w: w.n_in.copy(), lambda w: w.n_in[-1][None, :]],
                         ids=["scalar", "one point", "every row", "row vector"])
def test_a_prediction_of_the_wrong_shape_is_refused(answer):
    with pytest.raises(ValueError, match="must return shape"):
        rollout.rollout(N_MARK[:1], U_MARK, answer, history=1, dt_au=DT_AU)
    with pytest.raises(ValueError, match="must return shape"):
        rollout.exact_history(N_MARK, U_MARK, answer, history=1, dt_au=DT_AU)


def test_exact_history_refuses_arrays_that_are_not_one_trajectory():
    with pytest.raises(ValueError, match="frames"):
        rollout.exact_history(N_MARK[:-1], U_MARK, baselines.copy, history=1, dt_au=DT_AU)
    with pytest.raises(ValueError, match="frames"):
        rollout.exact_history(N_MARK, U_MARK[:-1], baselines.copy, history=1, dt_au=DT_AU)
    with pytest.raises(ValueError):
        rollout.exact_history(N_MARK[:, :2], U_MARK, baselines.copy, history=1, dt_au=DT_AU)


def test_history_and_time_step_are_checked_by_the_window_builder():
    for run in (lambda **kw: rollout.exact_history(N_MARK, U_MARK, baselines.copy, **kw),
                lambda **kw: rollout.rollout(N_MARK[:1], U_MARK, baselines.copy, **kw)):
        with pytest.raises(ValueError):
            run(history=0, dt_au=DT_AU)
        with pytest.raises(ValueError):
            run(history=1, dt_au=0.0)
    with pytest.raises(ValueError, match="history of 2"):
        rollout.exact_history(N_MARK, U_MARK, baselines.linear, history=1, dt_au=DT_AU)


def test_float32_inputs_give_a_float64_rollout():
    frames = rollout.rollout(N_MARK[:3].astype(np.float32), U_MARK.astype(np.float32),
                             baselines.linear, history=2, dt_au=DT_AU)
    assert frames.dtype == np.float64
    assert_seeded_linear(frames)
