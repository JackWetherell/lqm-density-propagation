"""Known-answer tests of ``score_independent`` (brief.md, section 5).

Three independent sources of expected values are used, none of which is the module under test:

* exact cases that need no arithmetic (a frozen prediction scores 1, a perfect one 0);
* closed forms in rational arithmetic (``fractions.Fraction``) for a constructed data set whose
  per-frame distances are ``a + b t`` and ``c + d t**2``;
* an explicit scorer written with Python loops, ``math.fsum`` and ``statistics.median``, which
  can also commit each planted fault on request.

The constructed arrays hold dyadic rationals only, so every difference and every sum over the crop
is exact in float64 and the only rounding is the factor dx / 2 and the means over frames.

Units: Hartree atomic units, dx = 0.2 bohr, dt = 0.05 a.u. D is dimensionless.
"""

from __future__ import annotations

import ast
import math
import statistics
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import score_independent as si  # noqa: E402

POINTS = 128
FRAMES = 641
LASTS = (20, 80, 160, 320, 640)
FLOOR = 1e-9

# (dx / 2) * sum |UNIT| = 0.1 * 128 * 5 / 64 = 1, so adding s * UNIT moves a density by D = |s|.
UNIT = np.full(POINTS, 5.0 / 64.0)
SIGNED_UNIT = UNIT * np.where(np.arange(POINTS) % 2 == 0, 1.0, -1.0)


def dyadic_density(seed: int) -> np.ndarray:
    """A positive array of multiples of 2**-12, shape (128,)."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, 2**10, size=POINTS).astype(np.float64) / 2**12


def build(cases: list[tuple[str, str, np.ndarray, np.ndarray]]):
    """Arrays with D(solver[t], initial) = |s[t]| and D(predicted[t], solver[t]) = |p[t]|.

    ``cases`` holds ``(family, drive, s, p)`` with ``s`` and ``p`` of shape (641,), dyadic.
    """
    n = len(cases)
    initial = np.stack([dyadic_density(100 + i) for i in range(n)])
    solver = np.empty((n, FRAMES, POINTS))
    predicted = np.empty((n, FRAMES, POINTS))
    for i, (_, _, s, p) in enumerate(cases):
        solver[i] = initial[i] + np.asarray(s, dtype=np.float64)[:, None] * UNIT
        predicted[i] = solver[i] + np.asarray(p, dtype=np.float64)[:, None] * SIGNED_UNIT
    return predicted, solver, initial, [c[0] for c in cases], [c[1] for c in cases]


def constant(value: float) -> np.ndarray:
    return np.full(FRAMES, float(value))


# ---------------------------------------------------------------------------------------------
# An explicit scorer that can commit the planted faults
# ---------------------------------------------------------------------------------------------


def frame_lists(predicted, solver, initial, dx=0.2, s_from_frame0=False):
    """Per-frame D by explicit loops and ``math.fsum``: two lists of lists, [case][frame]."""
    d_error, d_response = [], []
    for i in range(len(solver)):
        pred, ref = np.asarray(predicted[i]).tolist(), np.asarray(solver[i]).tolist()
        start = ref[0] if s_from_frame0 else np.asarray(initial[i]).tolist()
        d_error.append([dx / 2 * math.fsum(abs(x - y) for x, y in zip(pred[t], ref[t]))
                        for t in range(len(ref))])
        d_response.append([dx / 2 * math.fsum(abs(x - y) for x, y in zip(ref[t], start))
                           for t in range(len(ref))])
    return d_error, d_response


def loop_score(d_error, d_response, families, drives, floor, fault=None):
    """Score from per-frame distances. ``fault`` names one planted fault, or None."""
    medians = []
    for last in LASTS:
        frames = range(0 if fault == "frame0_included" else 1,
                       last if fault == "endpoint_dropped" else last + 1)
        ratios: dict[str, list[float]] = {}
        sums: dict[str, list[float]] = {}
        pooled = []
        for i, (family, drive) in enumerate(zip(families, drives)):
            if drive == "Z":
                continue
            e = math.fsum(d_error[i][t] for t in frames) / len(frames)
            s = math.fsum(d_response[i][t] for t in frames) / len(frames)
            if not s > 10 * floor:
                continue
            if fault == "mean_of_frame_ratios":
                r = math.fsum(d_error[i][t] / d_response[i][t] for t in frames) / len(frames)
            else:
                r = e / s
            ratios.setdefault(family, []).append(r)
            sums.setdefault(family, [0.0, 0.0])
            sums[family][0] += e
            sums[family][1] += s
            pooled.append(r)
        if fault == "ratio_of_sums_over_drives":
            means = [sums[f][0] / sums[f][1] for f in sorted(ratios)]
        elif fault == "median_within_family":
            means = [statistics.median(ratios[f]) for f in sorted(ratios)]
        else:
            means = [math.fsum(ratios[f]) / len(ratios[f]) for f in sorted(ratios)]
        if fault == "median_over_trajectories":
            medians.append(statistics.median(pooled))
        elif fault == "lower_median":
            medians.append(statistics.median_low(means))
        elif fault == "upper_median":
            medians.append(statistics.median_high(means))
        elif fault == "mean_over_families":
            medians.append(math.fsum(means) / len(means))
        else:
            medians.append(statistics.median(means))
    if fault == "median_of_horizons":
        return statistics.median(medians), medians
    return math.fsum(medians) / len(medians), medians


# ---------------------------------------------------------------------------------------------
# The constructed hand case: p[t] = a + b t and s[t] = c + d t**2, all dyadic
# ---------------------------------------------------------------------------------------------

F = Fraction
# (family, drive): (a, b, c, d). Four families, so the median is over an even count.
HAND = {
    ("FA", "T+"): (F(1, 8), F(1, 512), F(1, 2), F(1, 1024)),
    ("FA", "T-"): (F(1, 4), F(1, 1024), F(1), F(1, 512)),
    ("FA", "L"): (F(1, 16), F(0), F(1, 4), F(1, 2048)),
    ("FA", "W"): (F(1, 2), F(1, 256), F(1, 8), F(1, 4096)),
    ("FB", "T+"): (F(1), F(1, 128), F(2), F(1, 256)),
    ("FB", "B+"): (F(1, 8), F(0), F(1), F(0)),
    ("FB", "L"): (F(3, 8), F(1, 2048), F(1, 2), F(1, 1024)),
    ("FC", "T+"): (F(1, 16), F(1, 4096), F(1), F(1, 128)),
    ("FC", "L"): (F(1, 4), F(0), F(1, 2**30), F(0)),  # S = 2**-30 < 10 * floor: unresolved
    ("FD", "T+"): (F(1, 2), F(0), F(1, 2), F(1, 4096)),
    ("FD", "T-"): (F(1, 32), F(1, 1024), F(4), F(0)),
    ("FD", "W"): (F(1, 8), F(1, 512), F(1, 16), F(1, 1024)),
    ("FD", "B-"): (F(1, 64), F(0), F(1, 8), F(1, 8192)),
    ("FD", "B+"): (F(3, 4), F(1, 64), F(1, 4), F(1, 64)),
    ("FD", "L"): (F(1, 128), F(1, 8192), F(1, 32), F(1, 2048)),
}
HAND_UNDRIVEN = {("FA", "Z"): F(1, 32), ("FC", "Z"): F(1, 64)}  # p constant, s = 0
HAND_UNRESOLVED = ("FC", "L")


def hand_arrays():
    t = np.arange(FRAMES, dtype=np.float64)
    cases = [(family, drive, float(c) + float(d) * t**2, float(a) + float(b) * t)
             for (family, drive), (a, b, c, d) in HAND.items()]
    cases += [(family, drive, constant(0.0), constant(float(p)))
              for (family, drive), p in HAND_UNDRIVEN.items()]
    return build(cases)


def hand_e(key, last):  # mean of a + b t over t = 1..L
    a, b, _, _ = HAND[key]
    return a + b * F(last + 1, 2)


def hand_s(key, last):  # mean of c + d t**2 over t = 1..L
    _, _, c, d = HAND[key]
    return c + d * F((last + 1) * (2 * last + 1), 6)


def rational_median(values):
    ordered = sorted(values)
    half, odd = divmod(len(ordered), 2)
    return ordered[half] if odd else (ordered[half - 1] + ordered[half]) / 2


def hand_medians():
    medians = []
    for last in LASTS:
        means = []
        for family in ("FA", "FB", "FC", "FD"):
            ratios = [hand_e(key, last) / hand_s(key, last) for key in HAND
                      if key[0] == family and key != HAND_UNRESOLVED]
            means.append(sum(ratios) / len(ratios))
        medians.append(rational_median(means))
    return medians


@pytest.fixture(scope="module")
def hand():
    predicted, solver, initial, families, drives = hand_arrays()
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    lists = frame_lists(predicted, solver, initial)
    return {"arrays": (predicted, solver, initial, families, drives), "result": result,
            "lists": lists}


# ---------------------------------------------------------------------------------------------
# D, the crop, the frames of a horizon, the median, the tie rule
# ---------------------------------------------------------------------------------------------


def test_distance_hand_values_and_no_renormalisation():
    a = np.zeros(POINTS)
    b = np.zeros(POINTS)
    b[3], b[70] = 0.5, -0.25
    assert si.distance(a, b) == pytest.approx(0.1 * 0.75, rel=1e-15)  # (0.2 / 2) * 0.75
    assert si.distance(a, b, dx_bohr=0.4) == pytest.approx(0.2 * 0.75, rel=1e-15)
    assert si.distance(b, b) == 0.0
    rng = np.random.default_rng(1)
    x, y = rng.random((5, POINTS)), rng.random((5, POINTS))
    assert np.array_equal(si.distance(x, y), si.distance(y, x))
    # Two densities that differ only in norm are a distance apart: nothing is renormalised.
    n = np.full(POINTS, 1.0 / (POINTS * 0.2))  # integrates to 1
    assert si.distance(n, 0.9 * n) == pytest.approx(0.05, rel=1e-13)
    # A unit pattern moves a density by exactly its amplitude.
    assert si.distance(x[0] + 0.0, x[0] + 0.0) == 0.0
    assert si.distance(UNIT * 3.0, np.zeros(POINTS)) == pytest.approx(3.0, rel=1e-15)


def test_crop_is_columns_140_to_267():
    stored = np.arange(408.0)
    cropped = si.crop(np.stack([stored, stored + 1000.0]))
    assert cropped.shape == (2, 128)
    assert cropped[0, 0] == 140.0 and cropped[0, -1] == 267.0
    x = (np.arange(408) - 203.5) * 0.2
    assert si.crop(x)[0] == pytest.approx(-12.7) and si.crop(x)[0] == -si.crop(x)[-1]
    with pytest.raises(ValueError):
        si.crop(np.zeros(128))


def test_last_frames_are_those_of_the_brief():
    assert [si.last_frame(h) for h in si.HORIZONS_AU] == [20, 80, 160, 320, 640]
    assert si.last_frame(0.3, 0.1) == 3  # 0.3 / 0.1 is 2.9999999999999996 in floating point
    with pytest.raises(ValueError):
        si.last_frame(1.02, 0.05)
    with pytest.raises(ValueError):
        si.last_frame(0.0, 0.05)


def test_median_of_odd_and_even_counts():
    assert si.median([3.0, 1.0, 2.0]) == 2.0
    assert si.median([10.0, 1.0, 3.0, 2.0]) == 2.5  # mean of the two central values
    assert si.median([1.0, 1.0]) == 1.0
    assert si.median([7.0]) == 7.0
    assert math.isnan(si.median([]))
    assert math.isnan(si.median([1.0, math.nan, 2.0]))
    assert si.median([1.0, 2.0, math.inf]) == 2.0  # why a non-finite rollout must invalidate
    rng = np.random.default_rng(5)
    for count in (2, 5, 36):
        values = rng.random(count).tolist()
        assert si.median(values) == pytest.approx(statistics.median(values), rel=1e-15)


def test_ties_keep_the_earlier_checkpoint():
    assert si.best_checkpoint([0.3, 0.2, 0.2, 0.25]) == 1
    assert si.best_checkpoint([0.2, 0.2, 0.2]) == 0
    assert si.best_checkpoint([0.3, 0.2, 0.2 - 1e-16, 0.25]) == 2  # any strictly lower score wins
    assert si.best_checkpoint([math.inf, math.nan, 0.5, 0.4]) == 3
    assert si.best_checkpoint([math.nan, 0.5, 0.5]) == 1
    assert si.best_checkpoint([math.inf, math.nan]) is None
    assert si.best_checkpoint([]) is None


# ---------------------------------------------------------------------------------------------
# Exact cases
# ---------------------------------------------------------------------------------------------


def realistic(seed: int = 11):
    """Random positive densities for 3 families: six driven, one undriven, one tiny response."""
    rng = np.random.default_rng(seed)
    families, drives = [], []
    for family in ("V1S900", "V1D900", "V1A900"):
        for drive in ("Z", "T+", "T-", "B+", "B-", "L", "W"):
            families.append(family)
            drives.append(drive)
    n = len(families)
    initial = rng.random((n, POINTS)) * 0.5
    solver = initial[:, None, :] + 0.01 * rng.standard_normal((n, FRAMES, POINTS))
    for i in range(n):
        if drives[i] == "Z":
            solver[i] = initial[i] + 1e-14 * rng.standard_normal((FRAMES, POINTS))
    weak = families.index("V1A900") + 5  # drive L of the asymmetric family
    solver[weak] = initial[weak] + 1e-11 * rng.standard_normal((FRAMES, POINTS))
    return solver, initial, families, drives, weak


def test_frozen_prediction_gives_exactly_one():
    solver, initial, families, drives, weak = realistic()
    predicted = np.repeat(initial[:, None, :], FRAMES, axis=1)
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert result["valid"] and result["score"] == 1.0
    assert result["medians"] == [1.0] * 5
    n_resolved = 0
    for case in result["cases"]:
        for column in range(5):
            if case["resolved"][column]:
                assert case["R"][column] == 1.0  # exactly: E and S are the same floats
                assert case["E"][column] == case["S"][column]
                n_resolved += 1
            else:
                assert math.isnan(case["R"][column])
    assert n_resolved == 5 * 17  # 18 driven, one of them unresolved
    assert all(mean == [1.0] * 5 for mean in result["family_means"].values())
    assert not result["cases"][weak]["resolved"][0]


def test_perfect_prediction_gives_zero():
    solver, initial, families, drives, _ = realistic()
    result = si.selection(solver.copy(), solver, initial, families, drives, FLOOR)
    assert result["valid"] and result["score"] == 0.0
    assert result["medians"] == [0.0] * 5
    assert all(case["E"] == [0.0] * 5 for case in result["cases"])
    assert all(row["E"] == 0.0 for row in result["absolute"])


@pytest.mark.parametrize("offset", [1.0 / 128.0, -1.0 / 128.0, 3.0 / 64.0])
def test_constant_offset_gives_the_hand_computed_e(offset):
    # D = (dx / 2) * 128 * |c| = 12.8 |c| at every frame, so E(H) = 12.8 |c| at every horizon.
    cases = [("FA", "T+", constant(1.0), constant(0.0)), ("FA", "Z", constant(0.0), constant(0.0)),
             ("FB", "W", constant(0.25), constant(0.0))]
    predicted, solver, initial, families, drives = build(cases)
    predicted = solver + offset  # exact: every value is dyadic
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    expected_e = 12.8 * abs(offset)
    for case in result["cases"]:
        assert case["E"] == pytest.approx([expected_e] * 5, rel=1e-13)
    assert result["family_means"]["FA"] == pytest.approx([expected_e / 1.0] * 5, rel=1e-13)
    assert result["family_means"]["FB"] == pytest.approx([expected_e / 0.25] * 5, rel=1e-13)
    assert result["score"] == pytest.approx(expected_e * 2.5, rel=1e-13)  # median of R and 4 R
    undriven = [row for row in result["absolute"] if row["kind"] == "undriven"]
    assert len(undriven) == 5 and all(row["E"] == pytest.approx(expected_e, rel=1e-13)
                                      for row in undriven)


@pytest.mark.parametrize("frame", [0, 1, 20, 21, 80, 81, 160, 161, 320, 321, 639, 640])
def test_endpoint_is_included_and_frame_zero_is_not(frame):
    # One wrong frame of size D = 3 in an otherwise perfect prediction. With S = 1 at every frame,
    # R(H) = 3 / L when 1 <= frame <= L and 0 otherwise.
    predicted, solver, initial, families, drives = build(
        [("FA", "T+", constant(1.0), constant(0.0))])
    predicted[0, frame] += 3.0 * SIGNED_UNIT
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    expected = [3.0 / last if 1 <= frame <= last else 0.0 for last in LASTS]
    assert result["cases"][0]["R"] == pytest.approx(expected, rel=1e-13, abs=0.0)
    assert result["medians"] == pytest.approx(expected, rel=1e-13, abs=0.0)
    assert result["score"] == pytest.approx(sum(expected) / 5.0, rel=1e-13, abs=0.0)
    if frame == 0:
        assert result["score"] == 0.0
    if frame == 640:
        assert result["medians"][:4] == [0.0] * 4 and result["medians"][4] > 0.0


def test_s_is_measured_from_the_initial_density_not_from_frame_zero():
    # Solver frame 0 is displaced from the initial density by D = 0.5 and never moves again.
    predicted, solver, initial, families, drives = build(
        [("FA", "T+", constant(0.5), constant(0.25))])
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert result["cases"][0]["S"] == pytest.approx([0.5] * 5, rel=1e-13)
    assert result["score"] == pytest.approx(0.5, rel=1e-13)
    assert result["initial_mismatch_max"] == pytest.approx(0.5, rel=1e-13)


# ---------------------------------------------------------------------------------------------
# The resolved rule, undriven cases, non-finite values, missing families
# ---------------------------------------------------------------------------------------------


def test_unresolved_cases_are_excluded_from_r_and_counted():
    cases = [("FA", "T+", constant(1.0), constant(0.5)),
             ("FA", "L", constant(2.0**-30), constant(8.0)),  # R would be 8 * 2**30
             ("FA", "Z", constant(0.0), constant(0.125)),
             ("FB", "T+", constant(1.0), constant(0.25))]
    predicted, solver, initial, families, drives = build(cases)
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert result["counts"] == {"resolved": [2] * 5, "unresolved": [1] * 5, "undriven": [1] * 5}
    assert result["family_means"]["FA"] == pytest.approx([0.5] * 5, rel=1e-13)
    assert result["family_resolved"]["FA"] == [1] * 5
    assert result["score"] == pytest.approx(0.375, rel=1e-13)
    assert math.isnan(result["cases"][1]["R"][0])
    kinds = sorted((row["family"], row["drive"], row["kind"]) for row in result["absolute"]
                   if row["horizon_au"] == 32)
    assert kinds == [("FA", "L", "unresolved"), ("FA", "Z", "undriven")]
    unresolved = [row for row in result["absolute"] if row["kind"] == "unresolved"]
    assert all(row["E"] == pytest.approx(8.0, rel=1e-13) for row in unresolved)  # absolute units
    # With a floor low enough to resolve it, the same case takes over its family's mean.
    low = si.selection(predicted, solver, initial, families, drives, 1e-12)
    assert low["counts"]["unresolved"] == [0] * 5
    assert low["family_means"]["FA"][0] == pytest.approx((0.5 + 8.0 * 2.0**30) / 2.0, rel=1e-12)


def test_resolved_needs_s_strictly_above_ten_times_the_floor():
    predicted, solver, initial, families, drives = build(
        [("FA", "T+", constant(1.25), constant(0.5)), ("FB", "T+", constant(4.0), constant(1.0))])
    at = si.selection(predicted, solver, initial, families, drives, 0.125)
    assert at["cases"][0]["S"] == [1.25] * 5 and at["threshold"] == 1.25  # the tie is exact
    assert at["cases"][0]["resolved"] == [False] * 5
    assert at["no_resolved_drive"] == [["FA"]] * 5
    below = si.selection(predicted, solver, initial, families, drives, 0.1249)
    assert below["cases"][0]["resolved"] == [True] * 5
    assert below["no_resolved_drive"] == [[]] * 5


def test_undriven_is_decided_by_the_mask_when_one_is_passed():
    cases = [("FA", "T+", constant(1.0), constant(0.5)), ("FA", "Z", constant(1.0), constant(4.0)),
             ("FB", "W", constant(1.0), constant(0.25))]
    predicted, solver, initial, families, drives = build(cases)
    by_id = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert by_id["driven_source"] == "drive_id" and by_id["driven_label_disagreements"] == []
    assert by_id["counts"]["undriven"] == [1] * 5
    assert by_id["family_means"]["FA"] == pytest.approx([0.5] * 5, rel=1e-13)
    # Z never enters R, even with a large response and a large error.
    assert by_id["score"] == pytest.approx(0.375, rel=1e-13)
    same = si.selection(predicted, solver, initial, families, drives, FLOOR,
                        driven=[True, False, True])
    assert same["driven_source"] == "mask" and same["driven_label_disagreements"] == []
    assert same["score"] == by_id["score"]
    other = si.selection(predicted, solver, initial, families, drives, FLOOR,
                         driven=[True, True, False])
    assert [d["drive"] for d in other["driven_label_disagreements"]] == ["Z", "W"]
    assert other["family_means"]["FA"] == pytest.approx([2.25] * 5, rel=1e-13)
    assert other["no_resolved_drive"] == [["FB"]] * 5 and other["families_in_median"] == [1] * 5


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("where", [("driven", 0, 0), ("driven", 640, 127), ("driven", 300, 64),
                                   ("undriven", 0, 5), ("undriven", 640, 0)])
def test_a_non_finite_value_anywhere_invalidates(value, where):
    solver, initial, families, drives, _ = realistic(seed=3)
    predicted = solver.copy()
    kind, frame, point = where
    index = drives.index("Z") if kind == "undriven" else drives.index("B-")
    predicted[index, frame, point] = value
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert result["valid"] is False and result["score"] == math.inf
    assert result["nonfinite"] == [{"index": index, "family": families[index],
                                    "drive": drives[index], "first_frame": frame}]
    assert si.best_checkpoint([result["score"], 0.9]) == 1
    assert si.best_checkpoint([result["score"]]) is None


def test_an_infinite_family_cannot_hide_under_the_median():
    # Three families, one diverges to +inf. The median of (0.5, 0.5, inf) is 0.5 and finite.
    cases = [(f, "T+", constant(1.0), constant(0.5)) for f in ("FA", "FB", "FC")]
    predicted, solver, initial, families, drives = build(cases)
    predicted[2, 400:] = np.inf
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert result["medians"][0] == pytest.approx(0.5)  # frames 1..20 are still finite
    assert result["valid"] is False and result["score"] == math.inf


def test_a_damaged_reference_or_bad_input_raises():
    predicted, solver, initial, families, drives = build(
        [("FA", "T+", constant(1.0), constant(0.5)), ("FA", "Z", constant(0.0), constant(0.0))])
    broken = solver.copy()
    broken[0, 7, 7] = np.nan
    with pytest.raises(ValueError):
        si.selection(predicted, broken, initial, families, drives, FLOOR)
    for floor in (0.0, -1.0, 1e-13, math.nan, math.inf):
        with pytest.raises(ValueError):
            si.selection(predicted, solver, initial, families, drives, floor)
    with pytest.raises(ValueError):
        si.selection(predicted, solver, initial, ["FA", "FA"], ["T+", "T+"], FLOOR)
    with pytest.raises(ValueError):
        si.selection(predicted[:, :640], solver[:, :640], initial, families, drives, FLOOR)
    with pytest.raises(ValueError):
        si.selection(predicted[:, :, :127], solver[:, :, :127], initial[:, :127], families,
                     drives, FLOOR)
    with pytest.raises(ValueError):
        si.selection(predicted, solver, initial, families[:1], drives, FLOOR)
    with pytest.raises(ValueError):
        si.selection(predicted, solver, initial, families, drives, FLOOR, driven=[True])


def test_missing_families_and_cases_are_reported():
    t = np.arange(FRAMES)
    late = np.where(t > 20, 1.0, 0.0)  # no response through frame 20: unresolved at H = 1 only
    cases = [("FA", "T+", constant(1.0), constant(0.5)), ("FA", "Z", constant(0.0), constant(0.0)),
             ("FB", "T+", late, constant(2.0)), ("FC", "T+", constant(1.0), constant(1.0))]
    predicted, solver, initial, families, drives = build(cases)
    result = si.selection(predicted, solver, initial, families, drives, FLOOR,
                          expected_families=["FA", "FB", "FC", "FD"],
                          expected_drives=["Z", "T+"])
    assert result["missing_families"] == ["FD"] and result["unexpected_families"] == []
    assert result["missing_cases"] == [["FB", "Z"], ["FC", "Z"], ["FD", "Z"], ["FD", "T+"]]
    assert result["complete"] is False and result["valid"] is True
    assert result["no_resolved_drive"] == [["FB"], [], [], [], []]
    assert result["families_in_median"] == [2, 3, 3, 3, 3]
    assert math.isnan(result["family_means"]["FB"][0])
    assert result["medians"][0] == pytest.approx(0.75, rel=1e-13)  # mean of 0.5 and 1.0
    assert result["counts"]["unresolved"] == [1, 0, 0, 0, 0]
    assert [sum(result["counts"][k][c] for k in result["counts"]) for c in range(5)] == [4] * 5
    plain = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert plain["complete"] is True and plain["missing_families"] == []
    stray = si.selection(predicted, solver, initial, families, drives, FLOOR,
                         expected_families=["FA", "FB"])
    assert stray["unexpected_families"] == ["FC"]


def test_a_horizon_with_no_resolved_family_is_never_dropped():
    t = np.arange(FRAMES)
    late = np.where(t > 20, 1.0, 0.0)
    predicted, solver, initial, families, drives = build(
        [("FA", "T+", late, constant(0.5)), ("FB", "L", late, constant(0.25))])
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert math.isnan(result["medians"][0]) and all(math.isfinite(m) for m in result["medians"][1:])
    assert result["valid"] is False and result["score"] == math.inf
    assert result["families_in_median"][0] == 0


def test_even_count_median_through_the_whole_score():
    # Four families with one driven trajectory each and R = 1, 2, 3, 10 at every horizon.
    cases = [(name, "T+", constant(1.0), constant(r))
             for name, r in (("FA", 3.0), ("FB", 10.0), ("FC", 1.0), ("FD", 2.0))]
    predicted, solver, initial, families, drives = build(cases)
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert result["medians"] == pytest.approx([2.5] * 5, rel=1e-13)  # lower 2, upper 3, mean 3.5
    assert result["score"] == pytest.approx(2.5, rel=1e-13)
    three = si.selection(predicted[:3], solver[:3], initial[:3], families[:3], drives[:3], FLOOR)
    assert three["medians"] == pytest.approx([3.0] * 5, rel=1e-13)


def test_equal_scores_keep_the_earlier_checkpoint():
    solver, initial, families, drives, _ = realistic(seed=8)
    rng = np.random.default_rng(9)
    prediction = solver + 1e-3 * rng.standard_normal(solver.shape)
    worse = solver + 2e-3 * rng.standard_normal(solver.shape)
    scores = [si.selection(p, solver, initial, families, drives, FLOOR)["score"]
              for p in (worse, prediction, prediction.copy(), worse)]
    assert scores[1] == scores[2] and scores[0] > scores[1]
    assert si.best_checkpoint(scores) == 1


# ---------------------------------------------------------------------------------------------
# The hand case in rational arithmetic, the explicit loops and the planted faults
# ---------------------------------------------------------------------------------------------


def test_hand_case_matches_closed_forms(hand):
    result = hand["result"]
    assert result["valid"] and result["complete"]
    by_key = {(case["family"], case["drive"]): case for case in result["cases"]}
    for key in HAND:
        for column, last in enumerate(LASTS):
            assert by_key[key]["E"][column] == pytest.approx(float(hand_e(key, last)), rel=1e-13)
            assert by_key[key]["S"][column] == pytest.approx(float(hand_s(key, last)), rel=1e-13)
    for key, p in HAND_UNDRIVEN.items():
        assert by_key[key]["E"] == pytest.approx([float(p)] * 5, rel=1e-13)
        assert by_key[key]["S"] == [0.0] * 5 and not by_key[key]["driven"]
    medians = hand_medians()
    assert result["medians"] == pytest.approx([float(m) for m in medians], rel=1e-12)
    assert result["score"] == pytest.approx(float(sum(medians) / 5), rel=1e-12)
    assert result["counts"] == {"resolved": [14] * 5, "unresolved": [1] * 5, "undriven": [2] * 5}
    assert result["family_resolved"] == {"FA": [4] * 5, "FB": [3] * 5, "FC": [1] * 5,
                                         "FD": [6] * 5}
    assert result["families_in_median"] == [4] * 5 and result["no_resolved_drive"] == [[]] * 5


def test_hand_case_matches_explicit_loops(hand):
    _, _, _, families, drives = hand["arrays"]
    score, medians = loop_score(*hand["lists"], families, drives, FLOOR)
    assert hand["result"]["score"] == pytest.approx(score, rel=1e-13)
    assert hand["result"]["medians"] == pytest.approx(medians, rel=1e-13)


FAULTS = ["frame0_included", "endpoint_dropped", "mean_of_frame_ratios",
          "ratio_of_sums_over_drives", "median_over_trajectories", "median_within_family",
          "lower_median", "upper_median", "mean_over_families", "median_of_horizons"]


@pytest.mark.parametrize("fault", FAULTS)
def test_each_planted_fault_changes_the_answer(hand, fault):
    _, _, _, families, drives = hand["arrays"]
    right, right_medians = loop_score(*hand["lists"], families, drives, FLOOR)
    wrong, wrong_medians = loop_score(*hand["lists"], families, drives, FLOOR, fault=fault)
    assert abs(wrong - right) > 1e-3 * right  # far above the 1e-12 agreement of the module
    assert abs(hand["result"]["score"] - wrong) > 1e-3 * right
    assert hand["result"]["score"] == pytest.approx(right, rel=1e-13)
    if fault != "median_of_horizons":
        assert all(abs(w - r) > 1e-6 * r for w, r in zip(wrong_medians, right_medians))


def test_s_from_solver_frame_zero_changes_the_answer(hand):
    predicted, solver, initial, families, drives = hand["arrays"]
    right, _ = loop_score(*hand["lists"], families, drives, FLOOR)
    wrong, _ = loop_score(*frame_lists(predicted, solver, initial, s_from_frame0=True), families,
                          drives, FLOOR)
    assert abs(wrong - right) > 1e-3 * right


def test_the_planted_faults_are_distinct_from_each_other(hand):
    _, _, _, families, drives = hand["arrays"]
    scores = [loop_score(*hand["lists"], families, drives, FLOOR, fault=fault)[0]
              for fault in [None] + FAULTS]
    for i in range(len(scores)):
        for j in range(i):
            assert abs(scores[i] - scores[j]) > 1e-6 * scores[0]


def test_frame_faults_in_closed_form(hand):
    # Frame 0 included: E = a + b L / 2, S = c + d L (2 L + 1) / 6. Endpoint dropped: the same E
    # and S = c + d L (2 L - 1) / 6. Both differ from the module's value for every moving case.
    by_key = {(case["family"], case["drive"]): case for case in hand["result"]["cases"]}
    for key, (a, b, c, d) in HAND.items():
        if b == 0 and d == 0:
            continue
        for column, last in enumerate(LASTS):
            right = hand_e(key, last) / hand_s(key, last)
            with_zero = (a + b * F(last, 2)) / (c + d * F(last * (2 * last + 1), 6))
            no_end = (a + b * F(last, 2)) / (c + d * F(last * (2 * last - 1), 6))
            got = by_key[key]["E"][column] / by_key[key]["S"][column]
            assert got == pytest.approx(float(right), rel=1e-12)
            assert abs(got - float(with_zero)) > 1e-4 * float(right)
            assert abs(got - float(no_end)) > 1e-4 * float(right)


def test_random_arrays_match_explicit_loops():
    solver, initial, families, drives, _ = realistic(seed=21)
    rng = np.random.default_rng(22)
    noise = rng.standard_normal(solver.shape) * rng.random((len(families), 1, 1))
    predicted = solver + 3e-3 * noise
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    lists = frame_lists(predicted, solver, initial)
    score, medians = loop_score(*lists, families, drives, FLOOR)
    assert result["score"] == pytest.approx(score, rel=1e-13)
    assert result["medians"] == pytest.approx(medians, rel=1e-13)
    for i, case in enumerate(result["cases"]):
        for column, last in enumerate(LASTS):
            e = math.fsum(lists[0][i][1:last + 1]) / last
            s = math.fsum(lists[1][i][1:last + 1]) / last
            assert case["E"][column] == pytest.approx(e, rel=1e-13)
            assert case["S"][column] == pytest.approx(s, rel=1e-13, abs=1e-30)
    e_window, s_window = si.window_means(predicted, solver, initial, 401, 640)
    assert e_window[3] == pytest.approx(math.fsum(lists[0][3][401:641]) / 240, rel=1e-13)
    assert s_window[3] == pytest.approx(math.fsum(lists[1][3][401:641]) / 240, rel=1e-13)


def test_a_common_factor_in_d_cancels_in_r_and_shows_only_in_absolute_units():
    # A blind spot of any comparison of R alone: dx in place of dx / 2 leaves the score unchanged.
    predicted, solver, initial, families, drives = hand_arrays()
    right = si.selection(predicted, solver, initial, families, drives, FLOOR)
    doubled = si.selection(predicted, solver, initial, families, drives, FLOOR, dx_bohr=0.4)
    assert doubled["score"] == pytest.approx(right["score"], rel=1e-13)
    assert doubled["cases"][0]["E"] == pytest.approx([2 * e for e in right["cases"][0]["E"]])
    # Only the resolved rule can see it: here 2 * 2**-30 * ... stays below the threshold, but a
    # floor between the two values of S separates them.
    weak = [c for c in right["cases"] if (c["family"], c["drive"]) == HAND_UNRESOLVED][0]
    between = 1.5 * weak["S"][0] / 10.0
    assert between >= si.FLOOR_MINIMUM
    assert si.selection(predicted, solver, initial, families, drives,
                        between)["counts"]["unresolved"] == [1] * 5
    assert si.selection(predicted, solver, initial, families, drives, between,
                        dx_bohr=0.4)["counts"]["unresolved"] == [0] * 5


# ---------------------------------------------------------------------------------------------
# Hygiene
# ---------------------------------------------------------------------------------------------


def test_inputs_are_not_modified_and_float32_is_accepted():
    solver, initial, families, drives, _ = realistic(seed=4)
    rng = np.random.default_rng(6)
    predicted = solver + 1e-3 * rng.standard_normal(solver.shape)
    copies = [a.copy() for a in (predicted, solver, initial)]
    result = si.selection(predicted, solver, initial, families, drives, FLOOR)
    assert all(np.array_equal(a, b) for a, b in zip((predicted, solver, initial), copies))
    single = si.selection(predicted.astype(np.float32), solver, initial, families, drives, FLOOR)
    assert single["valid"]
    assert single["score"] == pytest.approx(result["score"], rel=1e-4)
    # The order of the trajectories does not matter.
    order = rng.permutation(len(families))
    shuffled = si.selection(predicted[order], solver[order], initial[order],
                            [families[i] for i in order], [drives[i] for i in order], FLOOR)
    assert shuffled["score"] == pytest.approx(result["score"], rel=1e-14)
    assert shuffled["medians"] == pytest.approx(result["medians"], rel=1e-14)


def test_the_module_imports_numpy_and_the_standard_library_only():
    tree = ast.parse(Path(si.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert imported == {"__future__", "math", "typing", "numpy"}
