"""Tests of the repeat counter on synthetic trajectories with planted repeats.

The toy system is a Gaussian density whose centre is kicked by a tilt, so that the density
depends on the drive history as a real one does: two drives that agree before row q give the
same frames through frame q, and the opposite tilt gives the mirror image. Nothing here
solves a Schrodinger equation. Expected counts are worked out by hand in the comments.

With K = 40 intervals, eight inputs and eight targets, a trajectory has the 33 starts
k = 0 ... 32, of which k = 0 ... 6 are padded.

Each check is also run on a deliberately broken input, which it has to catch.
"""

import json

import numpy as np
import pytest

import repeats
import windows
from distance import density_distance

DX_BOHR, DT_AU = 0.4, 0.05
G, K = 32, 40
E = K - 8 + 1  # 33 starts for eight targets
X = (np.arange(G) - (G - 1) / 2) * DX_BOHR
FORCE = 0.5  # hartree per bohr
N_ELECTRONS = {"1e": 1, "2e": 2}
V0_SYMMETRIC = -2.0 * np.exp(-(X**2) / 2)
V0_ASYMMETRIC = -2.0 * np.exp(-((X - 0.3) ** 2) / 2)
TILT, REVERSAL, Q = ((0, 4, +1),), ((0, 4, +1), (20, 22, -1)), 20


def toy(drive_id: str, pulses: tuple = (), *, sign: int = +1, sector: str = "1e",
        family_id: str = "X1", v0: np.ndarray = V0_SYMMETRIC, centre_bohr: float = 0.0,
        x: np.ndarray = X) -> dict:
    """A trajectory of the kicked Gaussian. `pulses` are (first row, stop row, sign) triples.

    Row j of the drive is `sign * pulse sign * FORCE * x` inside a pulse and zero outside.
    The velocity of the centre changes by minus the force times dt over a driven interval,
    as Ehrenfest's theorem says, and the centre moves by the mean velocity times dt.
    """
    on = np.zeros(K)
    for first, stop, pulse_sign in pulses:
        on[first:stop] = sign * pulse_sign
    u = on[:, None] * (FORCE * x)[None, :]
    velocity = np.concatenate([[0.0], np.cumsum(-FORCE * on * DT_AU)])
    centre = centre_bohr + np.concatenate(
        [[0.0], np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * DT_AU)])
    shape = np.exp(-((x[None, :] - centre[:, None]) ** 2) / 2)
    n = N_ELECTRONS[sector] * shape / (DX_BOHR * shape.sum(axis=1, keepdims=True))
    return {"n": n, "u": u, "x": x, "t": np.arange(K + 1) * DT_AU, "v0": v0,
            "sector": np.array(sector), "family_id": np.array(family_id),
            "drive_id": np.array(drive_id)}


def system(*drive_ids: str, **kwargs) -> dict[str, dict]:
    """The named drives of one toy system, keyed by trajectory ID."""
    recipes = {"Z": ((), +1), "T+": (TILT, +1), "T-": (TILT, -1), "B+": (REVERSAL, +1),
               "B-": (REVERSAL, -1)}
    family_id, sector = kwargs.get("family_id", "X1"), kwargs.get("sector", "1e")
    return {f"{family_id}.{sector}.syn.{drive_id}":
            toy(drive_id, recipes[drive_id][0], sign=recipes[drive_id][1], **kwargs)
            for drive_id in drive_ids}


def copy_of(trajectory: dict, drive_id: str = "C1") -> dict:
    """The same arrays under another drive ID, which sorts after the drives of the brief."""
    return {**{key: np.array(value) for key, value in trajectory.items()},
            "drive_id": np.array(drive_id)}


def bump(distance: float, n_electrons: int = 1) -> np.ndarray:
    """A change of density that keeps the particle number and has exactly this D to zero."""
    pattern = np.where(np.arange(G) % 2 == 0, 1.0, -1.0)
    return pattern * distance * 2 * n_electrons / (DX_BOHR * G)


def kinds(summary: dict, trajectory_id: str) -> tuple[int, int, int, int]:
    row = summary["by_trajectory"][trajectory_id]
    return row["unique"], row["within"], row["shared_past"], row["mirror"]


# The example itself: built by the window builder and nothing else.

def test_an_example_is_the_window_and_its_targets():
    columns = np.arange(3) / 1000
    n = 100.0 + np.arange(K + 1)[:, None] + columns
    u = 1000.0 + np.arange(K)[:, None] + columns
    built = repeats.examples(n, u, dt_au=DT_AU)
    assert built.starts.tolist() == list(range(E))
    assert built.frames.shape == (E, 16, 3) and built.drives.shape == (E, 8, 3)
    for row, k in enumerate(built.starts):
        # "Eight pairs (n[j], u[j]) for j = k-7...k. For j < 0 use (n0, 0)", then n[k+1...k+8].
        held = [max(j, 0) for j in range(k - 7, k + 1)] + list(range(k + 1, k + 9))
        assert built.frames[row, :, 0].tolist() == [100.0 + j for j in held]
        assert built.drives[row, :, 0].tolist() == [1000.0 + j if j >= 0 else 0.0
                                                    for j in range(k - 7, k + 1)]
        assert built.n_padded[row] == max(0, 7 - k)
    np.testing.assert_array_equal(built.frames[5, 3], n[1])  # the grid axis is kept as it is


def test_examples_go_through_the_window_builder(monkeypatch):
    n, u = toy("T+", TILT)["n"], toy("T+", TILT)["u"]
    reference = repeats.examples(n, u, dt_au=DT_AU)
    real_window, real_target = windows.window, windows.target

    def drive_one_row_late(n, u, k, history=8, *, dt_au):
        shifted = np.zeros_like(u)
        shifted[1:] = u[:-1]
        return real_window(n, shifted, k, history, dt_au=dt_au)

    # A broken builder on the training side must show up here, or the two could drift apart.
    monkeypatch.setattr(windows, "window", drive_one_row_late)
    broken = repeats.examples(n, u, dt_au=DT_AU)
    assert not np.array_equal(broken.drives, reference.drives)
    np.testing.assert_array_equal(broken.frames, reference.frames)

    monkeypatch.setattr(windows, "window", real_window)
    monkeypatch.setattr(windows, "target", lambda n, k, horizon=1: real_target(n, k, 1))
    broken = repeats.examples(n, u, dt_au=DT_AU)
    np.testing.assert_array_equal(broken.frames[:, :9], reference.frames[:, :9])
    assert not np.array_equal(broken.frames[:, 9:], reference.frames[:, 9:])


def test_counts_of_starts_for_640_intervals():
    # One pass has eight targets, k <= K - 8. The full pair has nine, k <= K - 9.
    n, u = np.ones((641, 2)), np.zeros((640, 2))
    assert len(repeats.examples(n, u, dt_au=DT_AU).starts) == 633
    nine = repeats.examples(n, u, dt_au=DT_AU, n_targets=9)
    assert len(nine.starts) == 632 and nine.frames.shape == (632, 17, 2)
    assert int((nine.n_padded > 0).sum()) == 7
    with pytest.raises(ValueError):
        repeats.examples(n[:-1], u, dt_au=DT_AU)  # one frame short of a trajectory


# Every planted repeat is found.

def test_every_planted_repeat_of_a_symmetric_system_is_found():
    summary = repeats.summarise(system("Z", "T+", "T-", "B+", "B-"))
    names = {drive_id: f"X1.1e.syn.{drive_id}" for drive_id in ("Z", "T+", "T-", "B+", "B-")}
    # (unique, within, shared_past, mirror)
    # Z: one example, repeated at the 32 later starts.
    assert kinds(summary, names["Z"]) == (1, 32, 0, 0)
    # T+: the density moves at every frame, so nothing repeats.
    assert kinds(summary, names["T+"]) == (33, 0, 0, 0)
    # T-: the mirror image of T+ at every start.
    assert kinds(summary, names["T-"]) == (0, 0, 0, 33)
    # B+: equal to T+ while the last target is at most frame q = 20: k + 8 <= 20, k = 0...12.
    assert kinds(summary, names["B+"]) == (20, 0, 13, 0)
    # B-: equal to T- for k = 0...12, and the mirror image of B+ at the other 20 starts.
    assert kinds(summary, names["B-"]) == (0, 0, 13, 20)

    total = summary["total"]
    assert (total["trajectories"], total["examples"], total["padded"]) == (5, 5 * E, 5 * 7)
    assert (total["unique"], total["within"], total["shared_past"], total["mirror"]) == (
        54, 32, 26, 53)
    assert (total["repeats"], total["direct_repeats"]) == (111, 58)
    # Padded starts k = 0...6 that are repeats: Z 6 (k = 0 leads), T- 7, B+ 7, B- 7.
    assert total["padded_repeats"] == 27
    assert total["off_centre_mirror"] == 0
    assert summary["n_systems"] == 1
    record = summary["systems"]["X1.1e G=32 K=40 dx=0.4 dt=0.05"]
    assert (record["reflection"], record["axis_bohr"]) == ("centre", 0.0)
    assert record["trajectory_ids"] == [names[d] for d in ("Z", "T+", "T-", "B+", "B-")]


def test_the_full_pair_needs_nine_targets_and_shares_one_start_fewer():
    summary = repeats.summarise(system("Z", "T+", "B+"), n_targets=9)
    # 32 starts. B+ equals T+ while k + 9 <= 20: k = 0...11.
    assert kinds(summary, "X1.1e.syn.Z") == (1, 31, 0, 0)
    assert kinds(summary, "X1.1e.syn.B+") == (20, 0, 12, 0)
    assert summary["definition"]["n_targets"] == 9 and summary["total"]["examples"] == 3 * 32


def test_a_stretch_at_rest_before_the_first_pulse_repeats():
    # Driven on rows 12...15 only. Frames 0...12 are the initial density, so the examples
    # with k + 8 <= 12 are one example: k = 0...4.
    late = toy("L", ((12, 16, +1),))
    alone = repeats.summarise({"X1.1e.syn.L": late})
    assert kinds(alone, "X1.1e.syn.L") == (29, 4, 0, 0)
    # Beside a zero drive, the first of them repeats the zero drive's example instead, and
    # the next four still repeat one of their own trajectory.
    both = repeats.summarise({"X1.1e.syn.L": late, **system("Z")})
    assert kinds(both, "X1.1e.syn.L") == (28, 4, 1, 0)
    assert both["total"]["unique"] == 1 + 28
    # Broken input: a pulse that starts at once leaves no stretch at rest.
    at_once = repeats.summarise({"X1.1e.syn.L": toy("L", TILT)})
    assert kinds(at_once, "X1.1e.syn.L") == (33, 0, 0, 0)


def test_a_copy_is_found_whatever_the_order_of_the_mapping():
    trajectories = system("Z", "T+", "B+")
    trajectories["X1.1e.syn.C1"] = copy_of(trajectories["X1.1e.syn.B+"])
    summary = repeats.summarise(trajectories)
    # Its first 13 examples lead back to T+ and the other 20 to B+.
    assert kinds(summary, "X1.1e.syn.C1") == (0, 0, 33, 0)
    assert repeats.summarise(dict(reversed(list(trajectories.items())))) == summary


# What breaks a match.

@pytest.mark.parametrize("late, broken", [
    # Rows 0...3 are on. One row late they are 1...4, so rows 0 and 4 differ, and every
    # window that covers either does: k = 0...7 and k = 4...11.
    (True, set(range(0, 12))),
    # One row early they are 0...2, so row 3 differs: k = 3...10.
    (False, set(range(3, 11))),
])
def test_a_one_row_shift_of_the_drive_breaks_the_match(late, broken):
    original = toy("T+", TILT)
    shifted = copy_of(original)
    assert kinds(repeats.summarise({"a.T+": original, "a.C1": shifted}), "a.C1") == (0, 0, 33, 0)

    shifted["u"] = np.zeros_like(original["u"])
    if late:
        shifted["u"][1:] = original["u"][:-1]
    else:
        shifted["u"][:-1] = original["u"][1:]
    labelled = repeats.classify({"a.T+": original, "a.C1": shifted})["trajectories"]["a.C1"]
    unique = set(labelled["starts"][labelled["kind"] == repeats.UNIQUE].tolist())
    shared = set(labelled["starts"][labelled["kind"] == repeats.SHARED_PAST].tolist())
    assert unique == broken and shared == set(range(E)) - broken


def test_a_target_frame_changed_by_more_than_the_tolerance_breaks_the_match():
    original = toy("T+", TILT)
    assert float(density_distance(bump(2e-6), 0.0, DX_BOHR, 1)) == pytest.approx(2e-6, rel=1e-12)

    # The last frame is only ever a target: the eighth of the last example, k = 32.
    changed = copy_of(original)
    changed["n"][K] += bump(2e-6)
    labelled = repeats.classify({"a.T+": original, "a.C1": changed})["trajectories"]["a.C1"]
    assert labelled["starts"][labelled["kind"] == repeats.UNIQUE].tolist() == [32]
    assert int((labelled["kind"] == repeats.SHARED_PAST).sum()) == 32

    # Frame 20 is a target of k = 12...19 and an input of k = 20...27.
    changed = copy_of(original)
    changed["n"][20] += bump(2e-6)
    labelled = repeats.classify({"a.T+": original, "a.C1": changed})["trajectories"]["a.C1"]
    assert labelled["starts"][labelled["kind"] == repeats.UNIQUE].tolist() == list(range(12, 28))

    # The same change at half the tolerance breaks nothing.
    changed = copy_of(original)
    changed["n"][K] += bump(0.5e-6)
    changed["n"][20] += bump(0.5e-6)
    assert kinds(repeats.summarise({"a.T+": original, "a.C1": changed}), "a.C1") == (0, 0, 33, 0)


def test_the_tolerance_is_on_the_distance_with_its_electron_count():
    # dx sum |change| = 3e-6 is D = 1.5e-6 for one electron and 0.75e-6 for two.
    for sector, expected in (("1e", (1, 0, 32, 0)), ("2e", (0, 0, 33, 0))):
        original = toy("T+", TILT, sector=sector)
        changed = copy_of(original)
        changed["n"][K] += bump(1.5e-6, n_electrons=1)
        assert kinds(repeats.summarise({"a.T+": original, "a.C1": changed}), "a.C1") == expected


def test_the_tolerance_can_be_set():
    # A zero drive whose odd frames sit D = 1e-9 from its even frames.
    noisy = toy("Z")
    noisy["n"][1::2] += bump(1e-9)
    assert kinds(repeats.summarise({"a.Z": noisy}), "a.Z") == (1, 32, 0, 0)
    tight = repeats.summarise({"a.Z": noisy}, tolerance=1e-12)
    assert tight["total"]["unique"] > 1 and tight["definition"]["tolerance"] == 1e-12
    with pytest.raises(ValueError):
        repeats.summarise({"a.Z": noisy}, tolerance=-1.0)


def test_small_steps_do_not_chain_into_one_example():
    # Each frame is D = 0.4 tolerances from the one before, with no drive. Examples k and k'
    # differ by 0.4 |k - k'| tolerances in their targets, so they match for |k - k'| <= 2.
    # Leaders are compared, not neighbours: k = 0 leads 1 and 2, then 3 leads 4 and 5, up to
    # k = 30, which leads 31 and 32. Eleven leaders. Chaining neighbours would leave one.
    drifting = toy("Z")
    drifting["n"] = drifting["n"][0] + np.arange(K + 1)[:, None] * bump(0.4e-6)
    labelled = repeats.classify({"a.Z": drifting})["trajectories"]["a.Z"]
    assert labelled["starts"][labelled["kind"] == repeats.UNIQUE].tolist() == list(range(0, 33, 3))
    assert int((labelled["kind"] == repeats.WITHIN).sum()) == 22


def test_negative_zero_in_a_drive_is_zero():
    zero = toy("Z")
    zero["u"] = np.zeros((K, G))
    signed = copy_of(zero)
    signed["u"] = -np.zeros((K, G))
    assert np.signbit(signed["u"]).all() and not np.signbit(zero["u"]).any()
    assert signed["u"].tobytes() != zero["u"].tobytes()
    # The first example repeats the zero drive's, and the others then repeat their own.
    assert kinds(repeats.summarise({"a.Z": zero, "a.C1": signed}), "a.C1") == (0, 32, 1, 0)
    # Broken input: the smallest drive that is not zero matches no example of the zero drive.
    # Its windows k = 0...7 hold 7, 6, ... 0 padded rows of true zero, so each is new, and
    # k = 8...32 repeat k = 7.
    signed["u"] = signed["u"] + 1e-300
    assert kinds(repeats.summarise({"a.Z": zero, "a.C1": signed}), "a.C1") == (8, 25, 0, 0)


# Mirror images.

def test_a_mirror_pair_is_found_only_on_a_symmetric_potential():
    symmetric = repeats.summarise(system("T+", "T-"))
    assert kinds(symmetric, "X1.1e.syn.T-") == (0, 0, 0, 33)
    # The same arrays on a potential that is not symmetric: the reflected trajectory would
    # belong to another system, so nothing is a mirror repeat.
    asymmetric = repeats.summarise(system("T+", "T-", v0=V0_ASYMMETRIC))
    assert kinds(asymmetric, "X1.1e.syn.T-") == (33, 0, 0, 0)
    assert asymmetric["systems"]["X1.1e G=32 K=40 dx=0.4 dt=0.05"]["reflection"] == "none"
    assert asymmetric["total"]["off_centre_mirror"] == 0


def test_a_mirror_image_needs_the_mirrored_drive():
    trajectories = system("T+", "T-")
    # A uniform offset leaves the density alone and is still another drive row.
    trajectories["X1.1e.syn.T-"]["u"] = trajectories["X1.1e.syn.T-"]["u"] + 0.25
    assert kinds(repeats.summarise(trajectories), "X1.1e.syn.T-") == (33, 0, 0, 0)
    # The same sign of tilt on the mirrored density is not the mirror image either.
    trajectories = system("T+", "T-")
    trajectories["X1.1e.syn.T-"]["u"] = trajectories["X1.1e.syn.T+"]["u"].copy()
    summary = repeats.summarise(trajectories)
    # Only windows with no driven row can still be mirror images: k - 7 > 3, k = 11...32.
    assert kinds(summary, "X1.1e.syn.T-") == (11, 0, 0, 22)


def test_a_mirror_image_of_a_direct_repeat_is_counted_once():
    summary = repeats.summarise(system("T+", "T-", "B-"))
    # B- repeats T- directly for k = 0...12, which takes precedence over the mirror image of
    # T+. Its other 20 examples have no B+ here to be the mirror image of.
    assert kinds(summary, "X1.1e.syn.B-") == (20, 0, 13, 0)
    counted = summary["total"]
    assert counted["unique"] + counted["repeats"] == counted["examples"] == 3 * E


def test_a_mirror_image_is_measured_from_a_unique_example():
    # Three undriven trajectories with densities that do not move. P holds p, a Gaussian off
    # centre. M holds the reflection of p plus a change of 0.8 tolerances, so it is a mirror
    # image of P. E holds p plus twice the reflected change: 1.6 tolerances from P, and its
    # reflection is 0.8 tolerances from M. M is itself a mirror image and leads no mirror
    # image, so E is unique. Every repeat then lies within one tolerance of a unique example.
    p = toy("P1", centre_bohr=1.0)["n"][0]
    change = bump(0.8e-6)
    np.testing.assert_array_equal(change[::-1], -change)
    densities = {"P1": p, "P2": p[::-1] + change, "P3": p + 2 * change[::-1]}
    trajectories = {}
    for drive_id, density in densities.items():
        trajectory = toy(drive_id)
        trajectory["n"] = np.tile(density, (K + 1, 1))
        trajectories[f"a.{drive_id}"] = trajectory
    summary = repeats.summarise(trajectories)
    assert kinds(summary, "a.P1") == (1, 32, 0, 0)
    assert kinds(summary, "a.P2") == (0, 32, 0, 1)
    assert kinds(summary, "a.P3") == (1, 32, 0, 0)
    # Broken input: without the extra change E is P again, a direct repeat.
    trajectories["a.P3"]["n"] = np.tile(p, (K + 1, 1))
    assert kinds(repeats.summarise(trajectories), "a.P3") == (0, 32, 1, 0)


def test_a_well_off_the_grid_centre_has_no_mirror_repeats():
    # Symmetric about x = 0.8 bohr, two grid spacings off centre, and narrow enough to have
    # died away at the four points whose mirror image falls outside the grid.
    off_centre = dict(v0=-2.0 * np.exp(-((X - 0.8) ** 2) / (2 * 0.8**2)), centre_bohr=0.8)
    summary = repeats.summarise(system("Z", "T+", "T-", "B+", "B-", **off_centre))
    record = summary["systems"]["X1.1e G=32 K=40 dx=0.4 dt=0.05"]
    assert record["reflection"] == "off_centre" and record["axis_bohr"] == pytest.approx(0.8)
    # Reflected about its own axis the tilt F x becomes -F x + 1.6 F: no drive row is equal.
    assert kinds(summary, "X1.1e.syn.T-") == (33, 0, 0, 0)
    assert kinds(summary, "X1.1e.syn.B-") == (20, 0, 13, 0)
    assert summary["total"]["mirror"] == 0
    # The densities are still mirror images about that axis, which is counted apart and
    # only among the unique examples: all of T-, and B- after the past it shares with T-.
    # The first 13 examples of B+ are mirror images of T- as well, and they are repeats of
    # T+ already.
    found = {drive_id: summary["by_trajectory"][f"X1.1e.syn.{drive_id}"]["off_centre_mirror"]
             for drive_id in ("Z", "T+", "T-", "B+", "B-")}
    assert found == {"Z": 0, "T+": 0, "T-": 33, "B+": 0, "B-": 20}
    assert summary["total"]["off_centre_mirror"] == 53
    # Broken input: the opposite tilt on a density that moved the same way is no mirror image.
    same_way = system("Z", "T+", "T-", **off_centre)
    same_way["X1.1e.syn.T-"]["n"] = same_way["X1.1e.syn.T+"]["n"].copy()
    assert repeats.summarise(same_way)["total"]["off_centre_mirror"] == 0


def test_reflection_is_not_evaluated_on_a_grid_that_is_not_symmetric_about_zero():
    shifted_grid = X + 0.1
    summary = repeats.summarise(system("T+", "T-", x=shifted_grid))
    record = next(iter(summary["systems"].values()))
    assert record["reflection"] == "not evaluated" and record["axis_bohr"] is None
    assert summary["total"]["mirror"] == 0 and summary["total"]["unique"] == 2 * E


# Scope and bookkeeping.

def test_only_one_system_is_compared_with_itself():
    # The same arrays under two families, and under two sectors, are never matched here.
    trajectories = {**system("T+"), **system("T+", family_id="X2"),
                    **system("T+", sector="2e")}
    summary = repeats.summarise(trajectories)
    assert summary["n_systems"] == 3 and summary["total"]["unique"] == 3 * E
    identical = dict(trajectories)
    identical["X2.1e.syn.T+"] = {**trajectories["X1.1e.syn.T+"], "family_id": np.array("X2")}
    assert repeats.summarise(identical)["total"]["unique"] == 3 * E
    # Two grids of one family are two systems as well.
    coarse = toy("T+", TILT, x=X[::2] * 1.0, v0=V0_SYMMETRIC[::2])
    coarse["n"], coarse["u"] = coarse["n"][:, :G // 2], coarse["u"][:, :G // 2]
    assert repeats.summarise({**system("T+"), "X1.1e.cg.T+": coarse})["n_systems"] == 2


def test_summary_is_json_and_its_groups_add_up():
    trajectories = {**system("Z", "T+", "T-", "B+", "B-"),
                    **system("Z", "T+", "T-", family_id="Y1", v0=V0_ASYMMETRIC),
                    **system("Z", "T+", sector="2e")}
    class_of = {"X1": "symmetric", "Y1": "asymmetric"}
    summary = repeats.summarise(trajectories, class_of=class_of)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["summary_version"] == "lqm-e001-repeats-v1"
    assert summary["definition"]["tolerance"] == 1e-6 and summary["definition"]["history"] == 8
    assert (summary["n_trajectories"], summary["n_systems"]) == (10, 3)

    total = summary["total"]
    for groups in (summary["by_sector"], summary["by_class"], summary["by_drive"],
                   summary["by_trajectory"]):
        for key in ("trajectories", "examples", "padded", "unique", "within", "shared_past",
                    "mirror", "repeats", "direct_repeats", "padded_repeats", "off_centre_mirror"):
            assert sum(group[key] for group in groups.values()) == total[key]
    cells = summary["by_class_sector_drive"]
    assert sum(cell["examples"] for cell in cells) == total["examples"]
    for group in [total, *cells, *summary["by_trajectory"].values()]:
        assert (group["unique"] + group["within"] + group["shared_past"] + group["mirror"]
                == group["examples"])
        assert group["repeats"] == group["examples"] - group["unique"]
        assert group["direct_repeats"] == group["within"] + group["shared_past"]

    assert list(summary["by_class"]) == ["asymmetric", "symmetric"]
    assert list(summary["by_drive"]) == ["Z", "T+", "T-", "B+", "B-"]  # the order of the brief
    assert summary["by_class"]["asymmetric"]["mirror"] == 0
    # X1 in both sectors: T- (33) and B- after its shared past (20) in 1e, nothing in 2e.
    assert summary["by_class"]["symmetric"]["mirror"] == 53
    cell = next(cell for cell in cells if (cell["class"], cell["sector"], cell["drive_id"])
                == ("symmetric", "1e", "B-"))
    assert (cell["trajectories"], cell["shared_past"], cell["mirror"]) == (1, 13, 20)

    assert set(repeats.summarise(trajectories)["by_class"]) == {"unclassified"}
    with pytest.raises(ValueError, match="without a class"):
        repeats.summarise(trajectories, class_of={"X1": "symmetric"})


def test_classify_returns_one_label_per_start():
    found = repeats.classify(system("Z", "T+"))
    labelled = found["trajectories"]["X1.1e.syn.Z"]
    assert labelled["starts"].tolist() == list(range(E))
    assert labelled["kind"].tolist() == [repeats.UNIQUE] + [repeats.WITHIN] * 32
    assert labelled["n_padded"].tolist() == [7, 6, 5, 4, 3, 2, 1] + [0] * 26
    assert repeats.KINDS[repeats.WITHIN] == "within" and len(repeats.KINDS) == 4


def test_malformed_input_is_refused():
    good = system("Z", "T+")
    for key, value in [("sector", np.array("3e")), ("n", good["X1.1e.syn.Z"]["n"][:-1]),
                       ("u", good["X1.1e.syn.Z"]["u"][:, :-1]),
                       ("v0", V0_SYMMETRIC[:-1]), ("t", np.zeros(K + 1))]:
        bad = {name: dict(trajectory) for name, trajectory in good.items()}
        bad["X1.1e.syn.Z"][key] = value
        with pytest.raises(ValueError):
            repeats.summarise(bad)
    bad = {name: dict(trajectory) for name, trajectory in good.items()}
    bad["X1.1e.syn.Z"]["n"] = bad["X1.1e.syn.Z"]["n"].copy()
    bad["X1.1e.syn.Z"]["n"][3, 3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        repeats.summarise(bad)
    # Two trajectories of one system must share its static potential.
    bad = {name: dict(trajectory) for name, trajectory in good.items()}
    bad["X1.1e.syn.T+"]["v0"] = V0_SYMMETRIC + 0.1
    with pytest.raises(ValueError, match="two different v0"):
        repeats.summarise(bad)
    with pytest.raises(ValueError):
        repeats.summarise(good, n_targets=0)
    # A trajectory shorter than its targets has no example, and that is not an error.
    assert repeats.summarise(good, n_targets=K + 1)["total"]["examples"] == 0
