"""Independent implementation of the E002 selection score (brief.md, section 5).

Written by the independent numerical reviewer from the definitions of the brief alone, after
``review/predictions.md`` was frozen and before any model code or model result existed. It imports
NumPy and the standard library only. It imports no E001 module, and the reviewer had not read
``metrics.py``, ``rollout.py``, ``baselines.py`` or ``v1_analysis.py`` when writing it.

Units: Hartree atomic units. Densities in bohr^-1 on the central crop of 128 points with spacing
``dx_bohr``, frames ``dt_au`` apart. D is dimensionless. Everything is computed in float64.

Definitions
-----------
* ``D(a, b) = (dx / 2) * sum_i |a_i - b_i|`` over the crop. Neither array is renormalised.
* A horizon H in a.u. ends at frame ``L = H / dt``. Averages run over frames 1 to L inclusive, so
  L frames enter and frame 0 never does. For the five horizons of the brief L is 20, 80, 160, 320
  and 640.
* ``E(H) = mean D(predicted, solver)``, ``S(H) = mean D(solver, initial)``, ``R(H) = E(H) / S(H)``.
* A driven trajectory is resolved at H when ``S(H) > 10 * floor`` (strict). R is used only then.
  Undriven and unresolved cases are reported as E(H) in absolute units and counted.
* Per horizon: the arithmetic mean of R over the resolved driven trajectories of each family, then
  the median of those means over the families that have at least one. The score is the arithmetic
  mean of the five medians.

Readings taken where the brief leaves a choice (``review/predictions.md``, section 1)
-----------------------------------------------------------------------------------
* Driven: the caller's explicit ``driven`` mask when one is passed, otherwise drive ID other than
  ``"Z"``. The mask wins because it can be built from the drive rows themselves (any non-zero
  ``u``), which does not depend on a label. The ID is the fallback because ``"Z"`` is the one
  undriven drive of Dataset v1. When a mask is passed, every disagreement with the IDs is listed in
  the result and nothing is corrected silently.
* Median of an even count: the mean of the two central values. OPEN QUESTION for the brief.
* A family with no resolved drive at a horizon is left out of that horizon's median and listed.
  A horizon with no family gives no median, and then there is no score: a horizon is never dropped
  from the mean of five.
* Any NaN or infinity anywhere in ``predicted`` (frame 0 and undriven trajectories included)
  invalidates the checkpoint: ``valid`` is False and ``score`` is ``+inf``. A median would
  otherwise hide a divergent family at the top of the sorted list.
* A tie between checkpoints is exact equality of two scores, and the earlier one is kept
  (`best_checkpoint`).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

HORIZONS_AU: tuple[int, ...] = (1, 4, 8, 16, 32)
# The brief's table of last frames, section 5. `last_frame` must reproduce it from H and dt.
BRIEF_LAST_FRAMES: dict[int, int] = {1: 20, 4: 80, 8: 160, 16: 320, 32: 640}

# Central crop of the 408 stored points, zero-based and inclusive (brief, section 2).
STORED_POINTS = 408
CROP_FIRST = 140
CROP_LAST = 267
CROP_POINTS = CROP_LAST - CROP_FIRST + 1

RESOLVED_FACTOR = 10.0
FLOOR_MINIMUM = 1e-12
UNDRIVEN_ID = "Z"
MEDIAN_RULE = "mean of the two central values for an even count"


def crop(n: np.ndarray) -> np.ndarray:
    """Return columns 140 to 267 inclusive of an array whose last axis has the 408 stored points."""
    n = np.asarray(n)
    if n.shape[-1] != STORED_POINTS:
        raise ValueError(f"Expected {STORED_POINTS} points on the last axis, got {n.shape[-1]}")
    return n[..., CROP_FIRST:CROP_LAST + 1]


def distance(a: np.ndarray, b: np.ndarray, dx_bohr: float = 0.2) -> np.ndarray:
    """Return ``(dx / 2) * sum |a - b|`` over the last axis. No renormalisation.

    ``a`` and ``b`` broadcast against each other. The result has their broadcast shape without the
    last axis. ``distance(a, b)`` and ``distance(b, a)`` are the same floats.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (float(dx_bohr) / 2.0) * np.abs(a - b).sum(axis=-1)


def last_frame(horizon_au: float, dt_au: float = 0.05) -> int:
    """Return the last frame L of a horizon, ``H / dt`` as an integer.

    Raises ValueError when ``H / dt`` is not within 1e-9 of a positive integer, so a rounding of
    the quotient can never move the endpoint by a frame.
    """
    quotient = float(horizon_au) / float(dt_au)
    frame = int(round(quotient))
    if frame < 1 or abs(quotient - frame) > 1e-9 * max(1.0, abs(quotient)):
        raise ValueError(f"Horizon {horizon_au} a.u. is not a whole number of steps of {dt_au}")
    return frame


def median(values: Iterable[float]) -> float:
    """Return the median: the central value, or the mean of the two central values.

    An empty input or any NaN gives NaN, so a missing or undefined value can never be skipped.
    """
    ordered = [float(value) for value in values]
    if not ordered or any(math.isnan(value) for value in ordered):
        return math.nan
    ordered.sort()
    half, odd = divmod(len(ordered), 2)
    if odd:
        return ordered[half]
    low, high = ordered[half - 1], ordered[half]
    if low == high:  # also covers two equal infinities
        return low
    return (low + high) / 2.0


def best_checkpoint(scores: Sequence[float]) -> int | None:
    """Return the index of the lowest finite score, the earliest one on an exact tie.

    A NaN or infinite score (an invalidated checkpoint) is never selected. Returns None when no
    score is finite.
    """
    best: int | None = None
    for index, score in enumerate(scores):
        score = float(score)
        if not math.isfinite(score):
            continue
        if best is None or score < float(scores[best]):  # strict: a tie keeps the earlier one
            best = index
    return best


def _frame_distances(a: np.ndarray, b: np.ndarray, dx_bohr: float) -> np.ndarray:
    """Per-frame D of one trajectory: ``a`` (F, P) against ``b`` (F, P) or (P,). Shape (F,)."""
    return distance(a, b, dx_bohr)


def _window_mean(per_frame: np.ndarray, first: int, last: int) -> float:
    """Mean of ``per_frame[first..last]`` inclusive."""
    return float(np.sum(per_frame[first:last + 1])) / (last - first + 1)


def window_means(predicted: np.ndarray, solver: np.ndarray, initial: np.ndarray,
                 first_frame: int, last_frame_: int,
                 dx_bohr: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Return E and S, each (T,), as means over frames ``first_frame..last_frame_`` inclusive.

    For windows other than the five horizons, such as L and W before and after 20 a.u.
    ``predicted`` and ``solver`` are (T, F, P) and ``initial`` is (T, P).
    """
    predicted = np.asarray(predicted)
    solver = np.asarray(solver)
    initial = np.asarray(initial)
    if not 0 <= first_frame <= last_frame_ < solver.shape[1]:
        raise ValueError(f"Frames {first_frame}..{last_frame_} are not inside {solver.shape[1]}")
    e_mean = np.empty(solver.shape[0])
    s_mean = np.empty(solver.shape[0])
    for index in range(solver.shape[0]):
        d_error = _frame_distances(predicted[index], solver[index], dx_bohr)
        d_response = _frame_distances(solver[index], initial[index], dx_bohr)
        e_mean[index] = _window_mean(d_error, first_frame, last_frame_)
        s_mean[index] = _window_mean(d_response, first_frame, last_frame_)
    return e_mean, s_mean


def _first_nonfinite_frame(trajectory: np.ndarray) -> int | None:
    bad = ~np.isfinite(trajectory).all(axis=-1)
    return int(np.argmax(bad)) if bad.any() else None


def selection(predicted: np.ndarray, solver: np.ndarray, initial: np.ndarray,
              families: Sequence[str], drives: Sequence[str], floor: float,
              dt_au: float = 0.05, dx_bohr: float = 0.2, *,
              driven: Sequence[bool] | None = None,
              expected_families: Iterable[str] | None = None,
              expected_drives: Iterable[str] | None = None,
              horizons_au: Sequence[float] = HORIZONS_AU) -> dict:
    """Return the selection score of one checkpoint and everything it was built from.

    Parameters
    ----------
    predicted, solver
        Densities in bohr^-1 on the crop, shape (T, F, P) with ``F = max(H) / dt + 1`` frames
        (641) and ``P = 128`` points. Frame 0 is the start and is never scored.
    initial
        The initial density n0 of each trajectory, shape (T, P).
    families, drives
        Family ID and drive ID of each trajectory, length T. A pair may appear once only.
    floor
        The frozen numerical floor, dimensionless (a D). At least 1e-12.
    dt_au, dx_bohr
        Frame spacing in a.u. and grid spacing in bohr.
    driven
        Optional mask, length T. When given it decides which trajectories are driven; otherwise a
        trajectory is driven when its drive ID is not ``"Z"``.
    expected_families, expected_drives
        Optional. Families, and drive IDs per family, that must be present. What is absent is
        listed under ``missing_families`` and ``missing_cases`` and makes ``complete`` False.
    horizons_au
        The horizons, by default the five of the brief.

    Returns
    -------
    dict
        Lists over horizons follow ``horizons_au``. Keys:

        ``valid``, ``invalid_reasons``
            False when any predicted value is non-finite or a horizon has no median.
        ``complete``
            False when an expected family or case is absent from the input.
        ``score``
            Mean of the horizon medians, ``+inf`` when not valid.
        ``medians``, ``families_in_median``
            One median per horizon and the number of family means it was taken over.
        ``family_means``, ``family_resolved``
            Per family: the mean R per horizon (NaN where no drive is resolved) and the number of
            resolved driven trajectories behind it.
        ``counts``
            ``resolved``, ``unresolved`` and ``undriven`` trajectories per horizon.
        ``no_resolved_drive``
            Per horizon, the families present with no resolved driven trajectory.
        ``absolute``
            One row per undriven or unresolved case and horizon, with E and S in absolute units.
        ``cases``
            One row per trajectory with E, S, R (NaN where R is not used) and the resolved flags.
        ``nonfinite``
            Trajectories of ``predicted`` holding a NaN or infinity, with the first such frame.
        ``missing_families``, ``unexpected_families``, ``missing_cases``
            Against the expected lists, empty when none was passed.
        ``driven_source``, ``driven_label_disagreements``
            ``"mask"`` or ``"drive_id"``, and the trajectories where the mask and the ID differ.
        ``initial_mismatch_max``
            Largest D between frame 0 of ``solver`` and ``initial``, a guard on alignment.
        ``floor``, ``threshold``, ``last_frames``, ``horizons_au``, ``median_rule``

    Raises
    ------
    ValueError
        For inconsistent shapes or lengths, a repeated (family, drive), a floor that is not a
        finite number of at least 1e-12, a horizon that is not a whole number of frames, or a
        non-finite value in ``solver`` or ``initial`` (a damaged reference is not a property of
        the checkpoint).
    """
    predicted = np.asarray(predicted)
    solver = np.asarray(solver)
    initial = np.asarray(initial)
    families = [str(name) for name in families]
    drives = [str(name) for name in drives]
    horizons = list(horizons_au)
    if not horizons:
        raise ValueError("At least one horizon is needed")
    lasts = [last_frame(horizon, dt_au) for horizon in horizons]
    for horizon, last in zip(horizons, lasts):
        if (math.isclose(dt_au, 0.05, rel_tol=1e-12, abs_tol=0.0) and horizon in BRIEF_LAST_FRAMES
                and BRIEF_LAST_FRAMES[horizon] != last):
            raise ValueError(f"Horizon {horizon} ends at frame {last}, not at the brief's frame")
    n_frames = max(lasts) + 1

    if solver.ndim != 3 or predicted.shape != solver.shape:
        raise ValueError(f"predicted {predicted.shape} and solver {solver.shape} must be equal "
                         "(T, F, P) arrays")
    n_cases, frames, points = solver.shape
    if frames != n_frames:
        raise ValueError(f"Expected {n_frames} frames for a last frame of {max(lasts)}, "
                         f"got {frames}")
    if points != CROP_POINTS:
        raise ValueError(f"Expected the crop of {CROP_POINTS} points, got {points}")
    if initial.shape != (n_cases, points):
        raise ValueError(f"initial {initial.shape} must be ({n_cases}, {points})")
    if len(families) != n_cases or len(drives) != n_cases:
        raise ValueError("families and drives must have one entry per trajectory")
    floor = float(floor)
    if not math.isfinite(floor) or floor < FLOOR_MINIMUM:
        raise ValueError(f"The floor must be a finite number of at least {FLOOR_MINIMUM}")
    threshold = RESOLVED_FACTOR * floor
    pairs = list(zip(families, drives))
    if len(set(pairs)) != n_cases:
        repeated = sorted({pair for pair in pairs if pairs.count(pair) > 1})
        raise ValueError(f"Repeated (family, drive): {repeated}")

    by_id = [drive != UNDRIVEN_ID for drive in drives]
    if driven is None:
        is_driven = by_id
        driven_source = "drive_id"
        disagreements: list[dict] = []
    else:
        if len(driven) != n_cases:
            raise ValueError("driven must have one entry per trajectory")
        is_driven = [bool(flag) for flag in driven]
        driven_source = "mask"
        disagreements = [
            {"index": index, "family": families[index], "drive": drives[index],
             "mask": is_driven[index]}
            for index in range(n_cases) if is_driven[index] != by_id[index]
        ]

    # Per trajectory: E, S, R and the resolved flag at each horizon.
    e_all = np.full((n_cases, len(horizons)), np.nan)
    s_all = np.full((n_cases, len(horizons)), np.nan)
    nonfinite: list[dict] = []
    initial_mismatch = 0.0
    for index in range(n_cases):
        reference = np.asarray(solver[index], dtype=np.float64)
        start = np.asarray(initial[index], dtype=np.float64)
        if not (np.isfinite(reference).all() and np.isfinite(start).all()):
            raise ValueError(f"Non-finite solver or initial density for {pairs[index]}")
        candidate = np.asarray(predicted[index], dtype=np.float64)
        first_bad = _first_nonfinite_frame(candidate)
        if first_bad is not None:
            nonfinite.append({"index": index, "family": families[index], "drive": drives[index],
                              "first_frame": first_bad})
        with np.errstate(invalid="ignore", over="ignore"):
            d_error = _frame_distances(candidate, reference, dx_bohr)
        d_response = _frame_distances(reference, start, dx_bohr)
        initial_mismatch = max(initial_mismatch, float(d_response[0]))
        for column, last in enumerate(lasts):
            with np.errstate(invalid="ignore", over="ignore"):
                e_all[index, column] = _window_mean(d_error, 1, last)
            s_all[index, column] = _window_mean(d_response, 1, last)

    resolved = np.zeros((n_cases, len(horizons)), dtype=bool)
    for index in range(n_cases):
        if is_driven[index]:
            resolved[index] = s_all[index] > threshold  # strict
    r_all = np.full((n_cases, len(horizons)), np.nan)
    with np.errstate(invalid="ignore", over="ignore"):
        r_all[resolved] = e_all[resolved] / s_all[resolved]

    family_ids = sorted(set(families))
    members = {name: [i for i in range(n_cases) if families[i] == name] for name in family_ids}
    family_means: dict[str, list[float]] = {name: [] for name in family_ids}
    family_resolved: dict[str, list[int]] = {name: [] for name in family_ids}
    medians: list[float] = []
    families_in_median: list[int] = []
    no_resolved_drive: list[list[str]] = []
    counts = {"resolved": [], "unresolved": [], "undriven": []}
    absolute: list[dict] = []
    for column, horizon in enumerate(horizons):
        means_here: list[float] = []
        without: list[str] = []
        for name in family_ids:
            ratios = [float(r_all[i, column]) for i in members[name] if resolved[i, column]]
            family_resolved[name].append(len(ratios))
            if ratios:
                mean = math.fsum(ratios) / len(ratios)  # ratios are never negative infinity
                family_means[name].append(mean)
                means_here.append(mean)
            else:
                family_means[name].append(math.nan)
                without.append(name)
        medians.append(median(means_here))
        families_in_median.append(len(means_here))
        no_resolved_drive.append(without)
        n_resolved = int(resolved[:, column].sum())
        n_driven = sum(is_driven)
        counts["resolved"].append(n_resolved)
        counts["unresolved"].append(n_driven - n_resolved)
        counts["undriven"].append(n_cases - n_driven)
        for index in range(n_cases):
            if not resolved[index, column]:
                absolute.append({
                    "family": families[index], "drive": drives[index], "horizon_au": horizon,
                    "kind": "unresolved" if is_driven[index] else "undriven",
                    "E": float(e_all[index, column]), "S": float(s_all[index, column]),
                })

    invalid_reasons: list[str] = []
    if nonfinite:
        invalid_reasons.append(f"{len(nonfinite)} predicted trajectories hold a non-finite value")
    for horizon, count in zip(horizons, families_in_median):
        if count == 0:
            invalid_reasons.append(f"no family has a resolved drive at horizon {horizon}")
    score = math.fsum(medians) / len(medians)  # NaN or +inf when a median is
    if not math.isfinite(score) and not invalid_reasons:
        invalid_reasons.append("a horizon median is not finite")
    valid = not invalid_reasons
    if not valid:
        score = math.inf

    present = set(family_ids)
    expected = None if expected_families is None else [str(name) for name in expected_families]
    missing_families = [] if expected is None else sorted(set(expected) - present)
    unexpected_families = [] if expected is None else sorted(present - set(expected))
    missing_cases: list[list[str]] = []
    if expected_drives is not None:
        wanted = [str(name) for name in expected_drives]
        have = set(pairs)
        for name in sorted(present | set(expected or [])):
            missing_cases += [[name, drive] for drive in wanted if (name, drive) not in have]

    cases = [
        {"index": index, "family": families[index], "drive": drives[index],
         "driven": is_driven[index],
         "E": [float(value) for value in e_all[index]],
         "S": [float(value) for value in s_all[index]],
         "R": [float(value) for value in r_all[index]],
         "resolved": [bool(flag) for flag in resolved[index]]}
        for index in range(n_cases)
    ]
    return {
        "valid": valid,
        "invalid_reasons": invalid_reasons,
        "complete": not (missing_families or missing_cases),
        "score": score,
        "horizons_au": horizons,
        "last_frames": lasts,
        "medians": medians,
        "families_in_median": families_in_median,
        "family_means": family_means,
        "family_resolved": family_resolved,
        "counts": counts,
        "no_resolved_drive": no_resolved_drive,
        "absolute": absolute,
        "cases": cases,
        "nonfinite": nonfinite,
        "missing_families": missing_families,
        "unexpected_families": unexpected_families,
        "missing_cases": missing_cases,
        "driven_source": driven_source,
        "driven_label_disagreements": disagreements,
        "initial_mismatch_max": initial_mismatch,
        "floor": floor,
        "threshold": threshold,
        "median_rule": MEDIAN_RULE,
    }
