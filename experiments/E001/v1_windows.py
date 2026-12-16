"""Check the window pipeline against the one-electron part of Dataset v1, for E001c.

The first transformer reads the central 128 points of each stored frame, eight frames of
history, and forecasts the next eight frames, advancing by one (pages 7, 8 and 12 of
Project-Proposal.pdf v2.0). This module asks whether the window builder that already exists,
`windows.py`, can serve that scheme on the stored archives as it is. It builds nothing new:
every window here comes from `windows.window`, every target from `windows.target`, every
count from `windows.valid_intervals` and `windows.census`, and the scaling statistics from
`windows.fit_scaling`. Where the scheme needs something those functions do not give, the
check says so and the caller's own slicing is named as such.

What is here
------------
`central`           the central points of a stored array, and `outside_share`, the share of
                    the electrons the crop leaves out at each sample.
`check_*`           one compatibility check each, on the arrays of one trajectory (or on the
                    bookkeeping of all of them). Each returns a `Verdict`.
`trajectory_counts` the windows of one trajectory and how many repeat others, from the
`dataset_counts`    family table and the pulse parameters alone. No density is read.
`split_summary`     families per class and split, and the spread of every parameter of the
                    table per split.
`scaling`           scaling statistics of the cropped fields, on training families only.
`report`            all of the above on run directories, as one JSON-serialisable dict.

One example of the scheme
-------------------------
For a start k of a trajectory with K intervals, history L and horizon H:

    inputs   (n[j], u[j]) for j = k - L + 1 ... k, with (n[0], 0) for j < 0   `windows.window`
    targets  n[k + h] for h = 1 ... H                                       `windows.target`
    drive of forecast step h: rows up to k + h - 1, of which k + 1 ... k + h - 1 lie beyond
    the window                                                              no pipeline function

The starts are k = 0 ... K - H with the stationary start and k = L - 1 ... K - H without it.
A pair of two passes, the second starting one frame later, needs the frames up to k + H + 1,
so its starts end at K - H - 1. Drive row j acts on [t[j], t[j + 1]): it changes no frame up
to j and it does change frame j + 1.

The sealed test split
---------------------
The test families are sealed from exploratory analysis. For a family of a sealed split this
module reads the bytes of the archive to hash them, the shapes and dtypes from the array
headers, and the fields `x`, `t` and `u`, which the family table and the grid determine.
It never reads the density or anything computed from it: `Stored` raises `Sealed` instead.
Checks that need densities run on the other splits and say how many trajectories they left
out. Scaling statistics come from training families only.

Hartree atomic units: positions in bohr, times in a.u., potentials and drives in hartree,
densities in bohr^-1. G is the number of stored grid points, K the number of intervals.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import operator
import time
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

import families
import manifest
import repeats
import schema
import v1_sampling
import windows
from distance import density_distance

log = logging.getLogger("e001.v1_windows")

REPORT_VERSION = "lqm-e001c-v1-windows-1"
# The scheme of pages 7 and 8 of the proposal: eight frames in, eight forecast, advance by one.
HISTORY = 8
HORIZON = 8
STRIDE = 1
N_CENTRAL = 128
DRIVES = repeats.DRIVE_ORDER  # Z, T+, T-, B+, B-, L, W
BRANCH_OF = {"B+": "T+", "B-": "T-"}  # a B drive and the T drive whose past it shares

SEALED_SPLITS = ("test",)
# What may be read from an archive of a sealed split: its IDs, its grids and its drive.
SEALED_READABLE = schema.ID_FIELDS + ("x", "t", "u")
# The fields a crop is defined for. `x`, `v0`, `u` and `n` lose grid points, `t` is unchanged.
# The moments, norms and energies of an archive belong to the whole grid and have no crop.
CROP_FIELDS = ("x", "v0", "u", "n")
CROPPED_KEYS = schema.ID_FIELDS + ("t",) + CROP_FIELDS

PASS, FAIL, NOT_RUN = "PASS", "FAIL", "NOT RUN"
INCOMPLETE = "INCOMPLETE"  # the verdict of a report with a check that did not run and none failed

# Section 3 of brief.md, "Every output".
PARTICLE_NUMBER_TOL = 1e-8
MIN_DENSITY_PER_BOHR = -1e-12
# Section 4 of brief.md: a B drive and its T drive have equal densities through frame q.
SAME_DENSITY_TOL = 1e-6
# Two densities count as parted once D exceeds this. A new eigensolve of one ground state
# moves a density by about 1e-13, and one interval of a differing tilt by about 1e-5.
PARTED_TOL = 1e-8
# The fourth difference of the first moment may depart from the pattern the drive array
# predicts by this fraction of the largest row. See `check_drive_alignment`.
PATTERN_TOL = 0.25
# A drive row counts as a tilt when its second difference in x is below this times its size.
TILT_RTOL = 1e-9

# Window counts the documents state for K = 640 and eight frames of history. Section 6 of
# brief.md: 640 one-step windows with a stationary start, 633 without, the first seven padded.
# Page 12 of the proposal: 633 full eight-step windows or 632 pairs with a stationary start.
STATED_COUNTS = {"n_intervals": 640, "history": 8, "one_step": 640, "one_step_exact": 633,
                 "padded": 7, "horizon": 8, "eight_step": 633, "pairs": 632}

# Columns of the family table that `split_summary` describes, with their units.
PARAMETER_UNITS = {"A1": "hartree", "c1": "bohr", "w1": "bohr", "A2": "hartree", "c2": "bohr",
                   "w2": "bohr", "F": "hartree/bohr", "m": "intervals", "q": "intervals"}

_FAILURES_KEPT = 5


class Sealed(RuntimeError):
    """A density, or something computed from it, was asked of an archive of a sealed split."""


class Verdict(NamedTuple):
    """The outcome of one check.

    ok
        True for a pass, False for a fail, None when the check does not apply to this input.
    reason
        One sentence that says what was found.
    detail
        Plain JSON data behind the sentence.
    """

    ok: bool | None
    reason: str
    detail: dict


Builder = Callable[..., windows.Window]


# ---- the crop

def central_slice(x_bohr: np.ndarray, n_points: int = N_CENTRAL) -> slice:
    """Return the slice of the `n_points` central points of the grid `x_bohr`.

    Refused, with ValueError: a grid that is not uniform and increasing, a grid that is not
    symmetric about zero to `families.GRID_SYMMETRY_ATOL_BOHR`, and a count that cannot be
    centred because it leaves an odd number of points over. Reflection is the reversal of
    the grid axis, so a crop that is off centre would no longer map onto itself under it.

    For the 408 stored points and 128 this is `slice(140, 268)`, x from -12.7 to 12.7 bohr.
    """
    x = np.asarray(x_bohr, dtype=np.float64)
    n_points = _index(n_points, "n_points")
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError(f"Need a finite grid of shape (G,) with G >= 2, got shape {x.shape}")
    dx_bohr = float((x[-1] - x[0]) / (x.size - 1))
    if dx_bohr <= 0 or np.abs(np.diff(x) - dx_bohr).max() > schema.GRID_ATOL:
        raise ValueError("The grid is not uniform and increasing")
    if np.abs(x + x[::-1]).max() > families.GRID_SYMMETRY_ATOL_BOHR:
        raise ValueError(f"The grid from {x[0]} to {x[-1]} bohr is not symmetric about zero")
    if not 1 <= n_points <= x.size:
        raise ValueError(f"Cannot take {n_points} points from a grid of {x.size}")
    if (x.size - n_points) % 2:
        raise ValueError(f"{n_points} points do not centre on a grid of {x.size}: an odd number "
                         f"of points is left over")
    start = (x.size - n_points) // 2
    return slice(start, start + n_points)


def central(values: np.ndarray, x_bohr: np.ndarray, n_points: int = N_CENTRAL) -> np.ndarray:
    """Return a copy of the `n_points` central points of `values` along its last axis.

    `values` is any stored array whose last axis is the grid: `x`, `v0`, `u` or `n`. The
    values, the dtype and so the units are those stored. Nothing is rescaled, and a density
    is not renormalised to the electron count: `outside_share` says what the crop leaves out.
    See `central_slice` for what is refused.
    """
    values = np.asarray(values)
    crop = central_slice(x_bohr, n_points)
    if values.ndim < 1 or values.shape[-1] != np.size(x_bohr):
        raise ValueError(f"The last axis of an array of shape {values.shape} is not the grid "
                         f"of {np.size(x_bohr)} points")
    return values[..., crop].copy()


def outside_share(n: np.ndarray, x_bohr: np.ndarray, n_points: int = N_CENTRAL, *,
                  n_electrons: int) -> np.ndarray:
    """Return the share of the electrons outside the central points, for each sample.

    `n` is a stored density in bohr^-1 of shape (..., G). The share is
    dx * (sum of n over the points the crop leaves out) / N, with N the nominal electron
    count of the sector. It is summed over the outside points directly, not taken as one
    minus the inside, so a share of 1e-7 is not lost to rounding.

    This is a statistic of a density. Never call it on a sealed split.
    """
    n = np.asarray(n, dtype=np.float64)
    x = np.asarray(x_bohr, dtype=np.float64)
    crop = central_slice(x, n_points)
    if n.ndim < 1 or n.shape[-1] != x.size:
        raise ValueError(f"The last axis of n, shape {n.shape}, is not the grid of {x.size}")
    if n_electrons < 1:
        raise ValueError(f"Need at least one electron, got {n_electrons}")
    dx_bohr = float((x[-1] - x[0]) / (x.size - 1))
    outside = n[..., : crop.start].sum(axis=-1) + n[..., crop.stop:].sum(axis=-1)
    return dx_bohr * outside / n_electrons


# ---- stored archives

class Stored(Mapping):
    """One stored archive as a mapping, read field by field and only when asked.

    Parameters
    ----------
    path
        The archive. Only its name is ever reported.
    sealed
        True for a family of a sealed split. Then only `SEALED_READABLE` can be read, and
        any other field raises `Sealed`.
    n_points
        None gives the fields as stored. A count gives the view through the central crop:
        the keys are `CROPPED_KEYS`, and `x`, `v0`, `u` and `n` hold the central points.
    data
        The bytes of the archive, if the caller has already read them to hash them.

    IDs come back as `str`, arrays as stored. `windows.fit_scaling` and `repeats.summarise`
    take these mappings directly, so neither holds more than it is working on.
    """

    def __init__(self, path: Path, *, sealed: bool, n_points: int | None = None,
                 data: bytes | None = None) -> None:
        self.path = Path(path)
        self.sealed = bool(sealed)
        self.n_points = n_points
        self._data = data
        self._names: tuple[str, ...] | None = None

    def _source(self) -> io.BytesIO | Path:
        return self.path if self._data is None else io.BytesIO(self._data)

    def _stored_names(self) -> tuple[str, ...]:
        if self._names is None:
            with zipfile.ZipFile(self._source()) as archive:
                self._names = tuple(name[: -len(".npy")] for name in archive.namelist()
                                    if name.endswith(".npy"))
        return self._names

    def __iter__(self) -> Iterator[str]:
        names = self._stored_names()
        return iter(names if self.n_points is None
                    else [name for name in CROPPED_KEYS if name in names])

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __getitem__(self, key: str) -> str | np.ndarray:
        if key not in self._stored_names() or (self.n_points is not None
                                               and key not in CROPPED_KEYS):
            raise KeyError(key)
        if self.sealed and key not in SEALED_READABLE:
            raise Sealed(f"{self.path.name} belongs to a sealed split: {key!r} is not read")
        with np.load(self._source(), allow_pickle=False) as archive:
            value = archive[key]
            x = archive["x"] if self.n_points is not None and key in CROP_FIELDS else None
        if key in schema.ID_FIELDS:
            return str(value.item())
        return value if x is None else central(value, x, self.n_points)

    def header(self, key: str) -> tuple[str, tuple[int, ...]]:
        """Return the dtype string and the stored shape of an array without reading it."""
        with zipfile.ZipFile(self._source()) as archive, archive.open(f"{key}.npy") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"{self.path.name}: {key} is stored in format {version}")
        return dtype.str, tuple(int(size) for size in shape)


# ---- compatibility checks on one trajectory

def check_crop(cropped: np.ndarray, stored: np.ndarray, x_bohr: np.ndarray,
               n_points: int = N_CENTRAL) -> Verdict:
    """Check that `cropped` is the central `n_points` columns of `stored`, bit for bit.

    A crop that is shifted, has another width or was rescaled fails. Run it on `x` as well
    as on the fields: a zero drive looks the same wherever it was cut.
    """
    try:
        crop = central_slice(x_bohr, n_points)
    except ValueError as error:
        return Verdict(False, str(error), {})
    cropped, stored = np.asarray(cropped), np.asarray(stored)
    detail = {"n_stored": int(np.size(x_bohr)), "first": crop.start, "last": crop.stop - 1,
              "n_points": int(n_points)}
    if stored.ndim < 1 or stored.shape[-1] != np.size(x_bohr):
        return Verdict(False, f"the stored array of shape {stored.shape} is not on the grid",
                       detail)
    if cropped.shape != stored.shape[:-1] + (n_points,):
        return Verdict(False, f"the crop has shape {cropped.shape}, expected "
                              f"{stored.shape[:-1] + (n_points,)}", detail)
    if not np.array_equal(cropped, stored[..., crop]):
        return Verdict(False, f"the crop is not columns {crop.start} to {crop.stop - 1} of the "
                              f"stored array", detail)
    x = np.asarray(x_bohr, dtype=np.float64)
    detail.update(x_first_bohr=float(x[crop.start]), x_last_bohr=float(x[crop.stop - 1]))
    return Verdict(True, f"columns {crop.start} to {crop.stop - 1} of {x.size}, x from "
                         f"{x[crop.start]:.1f} to {x[crop.stop - 1]:.1f} bohr, bit for bit",
                   detail)


def check_assembly(n: np.ndarray, u: np.ndarray, *, dt_au: float, history: int = HISTORY,
                   horizon: int = HORIZON, build: Builder = windows.window,
                   target: Callable[..., np.ndarray] = windows.target) -> Verdict:
    """Check that every valid start gives `history` inputs and `horizon` targets.

    `n` has shape (K + 1, G) and `u` shape (K, G), cropped or not. For every start of
    `windows.valid_intervals(K, history, horizon)` the window must have inputs of shape
    (history, G) and the targets, stacked, shape (horizon, G). Their rows must be the rows
    the scheme names, written out again here from the arrays: (n[j], u[j]) for
    j = k - history + 1 ... k with (n[0], 0) before frame 0, relative times (j - k) dt, and
    targets n[k + 1] ... n[k + horizon].
    """
    n, u = np.asarray(n), np.asarray(u)
    n_points, n_intervals = n.shape[1], u.shape[0]
    starts = windows.valid_intervals(n_intervals, history, horizon)
    detail = {"n_starts": len(starts), "first_start": starts[0] if starts else None,
              "last_start": starts[-1] if starts else None,
              "input_shape": [history, n_points], "target_shape": [horizon, n_points]}
    if not starts:
        return Verdict(False, f"{n_intervals} intervals leave no start with {horizon} targets",
                       detail)
    problems: list[str] = []
    for k in starts:
        found = build(n, u, k, history, dt_au=dt_au)
        targets = np.stack([target(n, k, h) for h in range(1, horizon + 1)])
        j = np.arange(k - history + 1, k + 1)
        rows = np.maximum(j, 0)
        expected_u = np.where((j >= 0)[:, None], u[rows], 0.0)
        if found.n_in.shape != (history, n_points) or found.u_in.shape != (history, n_points):
            problems.append(f"start {k}: inputs of shape {found.n_in.shape} and "
                            f"{found.u_in.shape}, expected {(history, n_points)}")
        elif targets.shape != (horizon, n_points):
            problems.append(f"start {k}: targets of shape {targets.shape}")
        elif not np.array_equal(found.n_in, n[rows]):
            problems.append(f"start {k}: the input densities are not frames {j[0]} to {k}")
        elif not np.array_equal(found.u_in, expected_u):
            problems.append(f"start {k}: the input drives are not rows {j[0]} to {k}")
        elif not np.array_equal(targets, n[k + 1: k + horizon + 1]):
            problems.append(f"start {k}: the targets are not frames {k + 1} to {k + horizon}")
        elif (np.abs(np.asarray(found.relative_time_au) - (j - k) * dt_au).max() > 1e-12
              or found.n_padded != max(0, history - 1 - k)):
            problems.append(f"start {k}: wrong relative times or padded count")
        if len(problems) == _FAILURES_KEPT:
            break
    if problems:
        return Verdict(False, problems[0], {**detail, "problems": problems})
    return Verdict(True, f"{len(starts)} starts, k = {starts[0]} to {starts[-1]}, each with "
                         f"inputs {(history, n_points)} and targets {(horizon, n_points)} "
                         f"equal to the stored rows", detail)


def check_no_future(n: np.ndarray, u: np.ndarray, *, dt_au: float, history: int = HISTORY,
                    horizon: int = HORIZON, build: Builder = windows.window) -> Verdict:
    """Check that no input of any valid start depends on a frame or a drive row after k.

    For each start k the window is built twice: from the arrays as stored, and from copies in
    which every density after frame k (the eight targets among them) and every drive row
    after row k has been replaced. The two windows must be equal in every field.
    """
    n, u = np.asarray(n, dtype=np.float64), np.asarray(u, dtype=np.float64)
    starts = windows.valid_intervals(u.shape[0], history, horizon)
    if not starts:
        return Verdict(False, "no valid start", {"n_starts": 0})
    # Replaced everywhere at first. Frames and rows are restored as k passes them, so that
    # at start k exactly the future is still replaced.
    n_changed, u_changed = np.full_like(n, -777.0), np.full_like(u, -888.0)
    restored = 0
    dependent = []
    for k in starts:
        n_changed[restored: k + 1] = n[restored: k + 1]
        u_changed[restored: k + 1] = u[restored: k + 1]
        restored = k + 1
        before = build(n, u, k, history, dt_au=dt_au)
        after = build(n_changed, u_changed, k, history, dt_au=dt_au)
        if not (np.array_equal(before.n_in, after.n_in) and np.array_equal(before.u_in, after.u_in)
                and np.array_equal(before.relative_time_au, after.relative_time_au)
                and before.n_padded == after.n_padded):
            dependent.append(int(k))
    detail = {"n_starts": len(starts), "n_dependent": len(dependent),
              "first_dependent": dependent[:_FAILURES_KEPT]}
    if dependent:
        return Verdict(False, f"the inputs of {len(dependent)} of {len(starts)} starts change "
                              f"when later frames and drive rows do, first at k = "
                              f"{dependent[0]}", detail)
    return Verdict(True, f"the inputs of all {len(starts)} starts are unchanged when every "
                         f"density after frame k and every drive row after row k is replaced",
                   detail)


def check_stationary_start(n: np.ndarray, u: np.ndarray, *, dt_au: float,
                           history: int = HISTORY, horizon: int = HORIZON,
                           build: Builder = windows.window) -> Verdict:
    """Check the stationary start: its padding and the window counts it gives.

    Counts, from `windows.valid_intervals` and `windows.census`, for the K of this
    trajectory: K - horizon + 1 starts with the stationary start, K - horizon - history + 2
    without, K - horizon pairs, K one-step windows of which K - history + 1 need no padding,
    and min(history - 1, starts) padded starts. The numbers the brief and the proposal state
    for K = 640 (`STATED_COUNTS`) are asked of the same functions whatever K is here.

    Padding: the start k < history - 1 has history - 1 - k leading rows, each the
    trajectory's own n[0] with zero drive, followed by frames 0 ... k with their drive rows.
    """
    n, u = np.asarray(n), np.asarray(u)
    n_intervals = u.shape[0]
    counts = _scheme_counts(n_intervals, history, horizon)
    expected = {
        "stationary_start": max(n_intervals - horizon + 1, 0),
        "exact_history": max(n_intervals - horizon - history + 2, 0),
        "pairs_stationary_start": max(n_intervals - horizon, 0),
        "pairs_exact_history": max(n_intervals - horizon - history + 1, 0),
        "one_step": n_intervals,
        "one_step_exact": max(n_intervals - history + 1, 0),
    }
    expected["padded"] = min(history - 1, expected["stationary_start"])
    detail = {"n_intervals": n_intervals, "counts": counts}
    wrong = sorted(key for key in expected if counts[key] != expected[key])
    if wrong:
        return Verdict(False, f"window counts {wrong} are {[counts[key] for key in wrong]}, "
                              f"expected {[expected[key] for key in wrong]}", detail)
    stated = STATED_COUNTS
    at_640 = _scheme_counts(stated["n_intervals"], stated["history"], stated["horizon"])
    found = {"one_step": at_640["one_step"], "one_step_exact": at_640["one_step_exact"],
             "padded": at_640["padded"], "eight_step": at_640["stationary_start"],
             "pairs": at_640["pairs_stationary_start"]}
    detail["stated_for_640_intervals"] = found
    wrong = sorted(key for key in found if found[key] != stated[key])
    if wrong:
        return Verdict(False, f"for 640 intervals the counts {wrong} are "
                              f"{[found[key] for key in wrong]}, the documents state "
                              f"{[stated[key] for key in wrong]}", detail)
    census = windows.census(u, history, horizon)
    if (census["windows"], census["padded"]) != (counts["stationary_start"], counts["padded"]):
        return Verdict(False, f"the census counts {census['windows']} windows and "
                              f"{census['padded']} padded", detail)

    for k in windows.valid_intervals(n_intervals, history, horizon)[:history]:
        found_window = build(n, u, k, history, dt_au=dt_au)
        n_padded = max(0, history - 1 - k)
        problem = None
        if found_window.n_padded != n_padded:
            problem = f"says {found_window.n_padded} padded rows, expected {n_padded}"
        elif not np.array_equal(found_window.n_in[:n_padded],
                                np.broadcast_to(n[0], (n_padded, n.shape[1]))):
            problem = "has a padded density that is not the trajectory's own n[0]"
        elif np.any(found_window.u_in[:n_padded] != 0):
            problem = "has a padded row with a drive"
        elif not (np.array_equal(found_window.n_in[n_padded:], n[: k + 1])
                  and np.array_equal(found_window.u_in[n_padded:], u[: k + 1])):
            problem = f"does not continue with frames and drive rows 0 to {k}"
        if problem:
            return Verdict(False, f"start {k} {problem}", detail)
    return Verdict(True, f"{counts['stationary_start']} starts with the stationary start and "
                         f"{counts['exact_history']} without, {counts['pairs_stationary_start']} "
                         f"pairs, {counts['padded']} padded starts holding n[0] with zero "
                         f"drive; for 640 intervals 640 and 633 one-step windows, 633 "
                         f"eight-step windows and 632 pairs, as stated", detail)


def check_forecast_drive(u: np.ndarray, *, dt_au: float, history: int = HISTORY,
                         horizon: int = HORIZON, build: Builder = windows.window) -> Verdict:
    """Say where the drive rows of a forecast of `horizon` steps come from.

    Forecast step h may use the drive through row k + h - 1 (page 8 of the proposal). Rows
    up to k are the window's own. This check establishes, for every valid start,

    - which rows the window holds, by building it from a marker drive of the shape of `u`
      whose row j holds j + 1 everywhere, so that every row of the window names its interval
      and zero stays the mark of padding. A window that held a row after k would break the
      rule that the shared history sees the drive only through u[k], and fails;
    - that rows k + 1 ... k + horizon - 1 exist in the stored drive. The last start,
      K - horizon, needs row K - 1, the last one stored.

    `detail` records that the caller has to slice those rows itself, and what a plain slice
    does one start too far: it returns fewer rows and raises nothing.
    """
    u = np.asarray(u)
    n_intervals, n_points = u.shape
    starts = windows.valid_intervals(n_intervals, history, horizon)
    if not starts:
        return Verdict(False, "no valid start", {"n_starts": 0})
    marker_u = np.broadcast_to((np.arange(n_intervals) + 1.0)[:, None], u.shape)
    marker_n = np.zeros((n_intervals + 1, n_points))
    wrong, newest_beyond = [], 0
    for k in starts:
        rows = build(marker_n, marker_u, k, history, dt_au=dt_au).u_in[:, 0] - 1
        expected = np.arange(k - history + 1, k + 1)
        expected[expected < 0] = -1  # padding
        newest_beyond = max(newest_beyond, int(rows.max()) - k)
        if not np.array_equal(rows, expected):
            wrong.append(int(k))
    last_needed = starts[-1] + horizon - 1
    one_too_far = starts[-1] + 1
    detail = {
        "n_starts": len(starts),
        "window_rows_relative_to_k": [-(history - 1), 0],
        "window_holds_a_row_after_k": newest_beyond > 0,
        "rows_the_caller_slices_relative_to_k": [1, horizon - 1],
        "last_row_needed": int(last_needed), "last_row_stored": int(n_intervals - 1),
        "pairs_with_all_rows": len(windows.valid_intervals(n_intervals, history, horizon + 1)),
        "plain_slice_one_start_too_far": {
            "start": int(one_too_far), "rows_wanted": horizon - 1,
            "rows_returned": int(u[one_too_far + 1: one_too_far + horizon].shape[0])},
    }
    if wrong:
        return Verdict(False, f"the window of start {wrong[0]} does not hold drive rows "
                              f"k - {history - 1} to k and nothing else", detail)
    if last_needed > n_intervals - 1:
        return Verdict(False, f"the last start needs drive row {last_needed}, and the last "
                              f"stored is {n_intervals - 1}", detail)
    return Verdict(True, f"the window holds drive rows k - {history - 1} to k and none later; "
                         f"rows k + 1 to k + {horizon - 1} are stored for all {len(starts)} "
                         f"starts (the last start needs row {last_needed}, the last stored), "
                         f"and the caller has to slice them from u itself", detail)


def check_drive_alignment(n: np.ndarray, u: np.ndarray, x_bohr: np.ndarray) -> Verdict:
    """Read the switches of a tilt from the density and compare them with the drive array.

    By Ehrenfest's theorem the first moment X(t) = dx sum x n obeys X'' = -N F while a tilt
    F x is on, plus the force of the static potential, which varies smoothly. If the tilt of
    interval j is F[j], the second difference of X at frame j is
    -N dt^2 (F[j] + F[j - 1]) / 2 plus a smooth part. Each further difference leaves the
    steps of F as they are and shrinks the smooth part by about dt times a frequency of the
    well, so the fourth difference

        g[j] = X[j + 1] - 4 X[j] + 6 X[j - 1] - 4 X[j - 2] + X[j - 3]   (X[j < 0] = X[0])

    is -N dt^2 p[j] plus a part of order dt^4, with the pattern

        p[j] = (F[j] - F[j - 1] - F[j - 2] + F[j - 3]) / 2          (F[j < 0] = 0)

    read from the slopes of the stored drive rows. A switch between rows s - 1 and s shows
    in g[s] and, with the other sign, in g[s + 2], and nowhere else.

    The check fits one amplitude a to g = a p by least squares and passes when a is negative,
    which is acceleration against the tilt, and no row of g departs from a p by more than
    `PATTERN_TOL` of the largest |a p|. A drive array one row early or late fails: either its
    pattern no longer overlaps the density's, so that a is zero or positive, or the first
    switch row is left unexplained, which alone is at least a quarter of the largest row.
    The amplitude is fitted and not set to -N dt^2, because on a coarse grid the force on
    the lattice is not exactly that of the continuum.

    `n`, `u` and `x_bohr` are the whole stored grid, so that the moment is that of all the
    electrons. The check applies to a drive whose rows are tilts. Any other drive, a zero
    one included, returns a verdict with `ok` None: it need exert no net force (the scaled
    potential W exerts none on the ground state), so the density cannot place its switches.

    `detail` holds `rows_from_drive` (where p is not zero), `rows_from_density` (where |g|
    exceeds `PATTERN_TOL` of its largest value, found without the drive array), `mismatch`
    (the largest departure over the largest |a p|) and `contrast`, its inverse.
    """
    n, u = np.asarray(n, dtype=np.float64), np.asarray(u, dtype=np.float64)
    x = np.asarray(x_bohr, dtype=np.float64)
    size = float(np.abs(u).max()) if u.size else 0.0
    if size == 0.0:
        return Verdict(None, "zero drive: there is no switch to locate", {"applicable": False})
    if x.size < 3 or np.abs(np.diff(u, n=2, axis=1)).max() > TILT_RTOL * size:
        return Verdict(None, "the drive is not a tilt, so it need exert no net force",
                       {"applicable": False})
    dx_bohr = float((x[-1] - x[0]) / (x.size - 1))
    slope = np.concatenate([[0.0, 0.0, 0.0], (u[:, -1] - u[:, 0]) / (x[-1] - x[0])])
    pattern = 0.5 * (slope[3:] - slope[2:-1] - slope[1:-2] + slope[:-3])
    moment = dx_bohr * (n @ x)
    past = np.concatenate([[moment[0]] * 3, moment])
    fourth = past[4:] - 4 * past[3:-1] + 6 * past[2:-2] - 4 * past[1:-3] + past[:-4]
    amplitude = float(fourth @ pattern / (pattern @ pattern))
    largest = float(np.abs(fourth).max())
    detail = {
        "applicable": True,
        "rows_from_drive": np.nonzero(np.abs(pattern) > 1e-12 * np.abs(pattern).max())[0].tolist(),
        "rows_from_density": (np.nonzero(np.abs(fourth) > PATTERN_TOL * largest)[0].tolist()
                              if largest > 0 else []),
        "amplitude_bohr2_per_hartree": amplitude,
    }
    disagree = (f"the density shows switches in rows {detail['rows_from_density']}, the drive "
                f"array predicts rows {detail['rows_from_drive']}")
    if not amplitude < 0:
        return Verdict(False, f"{disagree}, and the first moment does not accelerate against "
                              f"the tilt", detail)
    mismatch = float(np.abs(fourth - amplitude * pattern).max()
                     / (abs(amplitude) * np.abs(pattern).max()))
    detail.update(mismatch=mismatch, contrast=1 / mismatch if mismatch > 0 else None)
    if mismatch > PATTERN_TOL:
        return Verdict(False, disagree, detail)
    return Verdict(True, f"the fourth difference of the first moment has its switches in rows "
                         f"{detail['rows_from_drive']}, as the drive array predicts, to "
                         f"{mismatch:.1e} of the largest", detail)


def check_drive_table(u: np.ndarray, drive_id: str, pulse_intervals: int,
                      second_pulse_start: int) -> Verdict:
    """Check that the rows of a stored drive that are on are those the family table names."""
    u = np.asarray(u)
    stored = np.any(u != 0, axis=1)
    table = drive_on(drive_id, pulse_intervals, second_pulse_start, u.shape[0])
    differ = np.nonzero(stored != table)[0]
    detail = {"rows_on": _spans(stored), "rows_of_the_table": _spans(table)}
    if differ.size:
        return Verdict(False, f"the stored drive is on in rows {detail['rows_on']}, the table "
                              f"gives {detail['rows_of_the_table']}", detail)
    return Verdict(True, f"on in rows {detail['rows_on']}, as the table gives", detail)


def check_branch(n_t: np.ndarray, u_t: np.ndarray, n_b: np.ndarray, u_b: np.ndarray,
                 dx_bohr: float, n_electrons: int) -> Verdict:
    """Check from two trajectories that drive row q changes frame q + 1 and nothing before.

    A B drive and its T drive are the same until row q, the first row in which they differ.
    If row q acts on [t[q], t[q + 1]), the two densities agree through frame q, to the
    brief's D <= 1e-6, and have parted at frame q + 1, which is the first frame with
    D > `PARTED_TOL`. A drive stored one row late would part them at frame q, and one stored
    one row early at frame q + 2.
    """
    u_t, u_b = np.asarray(u_t), np.asarray(u_b)
    rows = np.nonzero(np.any(u_t != u_b, axis=1))[0]
    if rows.size == 0:
        return Verdict(False, "the two drives are the same in every row", {})
    q = int(rows[0])
    distance = density_distance(n_t, n_b, dx_bohr, n_electrons)
    parted = np.nonzero(distance > PARTED_TOL)[0]
    first_parted = int(parted[0]) if parted.size else None
    detail = {"first_row_that_differs": q, "first_frame_parted": first_parted,
              "largest_distance_through_q": float(distance[: q + 1].max()),
              "distance_at_q_plus_1": float(distance[q + 1])}
    if distance[: q + 1].max() > SAME_DENSITY_TOL or first_parted != q + 1:
        return Verdict(False, f"the drives part at row {q} and the densities at frame "
                              f"{first_parted}, expected frame {q + 1}", detail)
    return Verdict(True, f"the drives part at row {q}, the densities agree through frame {q} "
                         f"and have parted at frame {q + 1}", detail)


def check_boundaries(n: np.ndarray, u: np.ndarray, *, dt_au: float, history: int = HISTORY,
                     horizon: int = HORIZON, build: Builder = windows.window,
                     target: Callable[..., np.ndarray] = windows.target) -> Verdict:
    """Check that a window cannot reach past the ends of its own trajectory.

    The last target of the last valid start is the last stored frame. One start further, one
    step further, the interval K and a negative index must each raise: a builder that wrapped
    round, or read on into whatever array came next, would return something instead.
    """
    n, u = np.asarray(n), np.asarray(u)
    n_intervals = u.shape[0]
    starts = windows.valid_intervals(n_intervals, history, horizon)
    if not starts:
        return Verdict(False, "no valid start", {})
    last = starts[-1]
    detail = {"last_start": int(last), "last_target_frame": int(last + horizon),
              "last_frame_stored": int(n.shape[0] - 1)}
    if last + horizon != n.shape[0] - 1 or not np.array_equal(target(n, last, horizon), n[-1]):
        return Verdict(False, f"the last target of start {last} is not the last stored frame",
                       detail)
    requests = {
        f"a target {horizon + 1} steps after start {last}": lambda: target(n, last, horizon + 1),
        f"a target {horizon} steps after start {last + 1}": lambda: target(n, last + 1, horizon),
        "a target after frame -1": lambda: target(n, -1, 1),
        f"the window of interval {n_intervals}": lambda: build(n, u, n_intervals, history,
                                                              dt_au=dt_au),
        "the window of interval -1": lambda: build(n, u, -1, history, dt_au=dt_au),
    }
    answered = []
    for name, request in requests.items():
        try:
            request()
        except (ValueError, IndexError):
            continue
        answered.append(name)
    if answered:
        return Verdict(False, f"asking for {answered[0]} returned an array instead of raising",
                       {**detail, "answered": answered})
    return Verdict(True, f"the last target of the last start, k = {last}, is the last stored "
                         f"frame, and every request beyond either end raises", detail)


def check_dtype_units(stored: Mapping[str, np.ndarray], cropped: Mapping[str, np.ndarray], *,
                      dt_au: float, history: int = HISTORY, horizon: int = HORIZON,
                      build: Builder = windows.window) -> Verdict:
    """Check that windows of the cropped arrays are float64 and hold the stored values.

    `stored` and `cropped` each hold `n` and `u`. Both must be float64 exactly, since
    `windows.window` would promote a float32 archive without a word. The crop has to hold the
    same numbers as the stored columns it came from, and so do the windows and targets built
    from it: nothing between the archive and the model input rescales a field, so a density
    is still in bohr^-1 and a drive in hartree.
    """
    arrays = {f"stored {key}": np.asarray(stored[key]) for key in ("n", "u")}
    arrays.update({f"cropped {key}": np.asarray(cropped[key]) for key in ("n", "u")})
    detail = {"dtypes": {name: array.dtype.str for name, array in arrays.items()},
              "units": {key: schema.ARRAY_FIELDS[key].units for key in ("n", "u")}}
    wrong = sorted(name for name, array in arrays.items() if array.dtype != np.float64)
    if wrong:
        return Verdict(False, f"{wrong[0]} has dtype {arrays[wrong[0]].dtype}, not float64",
                       detail)
    n, u = arrays["cropped n"], arrays["cropped u"]
    n_points = n.shape[1]
    first = (arrays["stored n"].shape[1] - n_points) // 2
    columns = slice(first, first + n_points)
    starts = windows.valid_intervals(u.shape[0], history, horizon)
    for k in sorted({starts[0], starts[len(starts) // 2], starts[-1]}) if starts else ():
        found = build(n, u, k, history, dt_au=dt_au)
        last_target = windows.target(n, k, horizon)
        fields = {"n_in": found.n_in, "u_in": found.u_in, "target": last_target,
                  "relative_time_au": np.asarray(found.relative_time_au)}
        wrong = sorted(name for name, array in fields.items() if array.dtype != np.float64)
        if wrong:
            return Verdict(False, f"start {k}: {wrong[0]} has dtype {fields[wrong[0]].dtype}",
                           detail)
        if not (np.array_equal(found.n_in[-1], arrays["stored n"][k, columns])
                and np.array_equal(found.u_in[-1], arrays["stored u"][k, columns])
                and np.array_equal(last_target, arrays["stored n"][k + horizon, columns])):
            return Verdict(False, f"start {k}: the window does not hold the stored values of "
                                  f"columns {columns.start} to {columns.stop - 1}", detail)
    return Verdict(True, "stored arrays, crop, inputs and targets are float64, and the "
                         "windows hold the stored values: densities in bohr^-1, drives in "
                         "hartree", detail)


def check_input_quality(n: np.ndarray, x_bohr: np.ndarray, n_electrons: int) -> Verdict:
    """Check a stored density against section 3 of the brief: finite, N to 1e-8, n >= -1e-12.

    The particle number is that of the whole stored grid. A statistic of a density: not for
    a sealed split.
    """
    n, x = np.asarray(n, dtype=np.float64), np.asarray(x_bohr, dtype=np.float64)
    if not np.isfinite(n).all():
        return Verdict(False, "the density holds a value that is not finite", {})
    dx_bohr = float((x[-1] - x[0]) / (x.size - 1))
    number_error = float(np.abs(dx_bohr * n.sum(axis=1) - n_electrons).max())
    lowest = float(n.min())
    detail = {"largest_particle_number_error": number_error,
              "lowest_density_per_bohr": lowest}
    if number_error > PARTICLE_NUMBER_TOL or lowest < MIN_DENSITY_PER_BOHR:
        return Verdict(False, f"particle number off by {number_error:.3g} or lowest density "
                              f"{lowest:.3g} bohr^-1", detail)
    return Verdict(True, "finite, particle number within 1e-8, density at least -1e-12 bohr^-1",
                   detail)


# ---- bookkeeping across trajectories

def check_isolation(index: Sequence[Mapping], split_of: Mapping[str, str],
                    group_of: Mapping[str, str], *, horizon: int = HORIZON) -> Verdict:
    """Check that every window belongs to one trajectory, one family and that family's split.

    Parameters
    ----------
    index
        One record per trajectory whose windows are used: `trajectory_id`, `family_id` (as
        the archive states it), `split` (the split its windows carry), `group` (the key of
        its static potential in the run's manifest), `first_start`, `last_start` and
        `n_intervals`.
    split_of
        Family ID -> split, from the family table, for every family of the table.
    group_of
        Family ID -> `families.group_key` of its wells, from the table.

    Found, each as a problem: a trajectory listed twice, a trajectory whose ID names another
    family than its archive, a family outside the table, a split that is not one of
    `families.SPLITS`, a family whose trajectories carry more than one split or another split
    than the table's, a static potential (up to reflection) whose families fall in more than
    one split, a group key that differs from the table's, and a range of starts whose last
    target would lie after the trajectory's last frame.
    """
    problems = []
    seen: set[str] = set()
    carried: dict[str, set[str]] = {}
    for record in index:
        trajectory_id, family_id = str(record["trajectory_id"]), str(record["family_id"])
        if trajectory_id in seen:
            problems.append(f"trajectory {trajectory_id} is listed twice")
        seen.add(trajectory_id)
        if schema.parse_trajectory_id(trajectory_id)[0] != family_id:
            problems.append(f"trajectory {trajectory_id} is filed under family {family_id}")
        if family_id not in split_of:
            problems.append(f"family {family_id} is not in the table")
        elif group_of.get(family_id) != record["group"]:
            problems.append(f"family {family_id} has the group key {record['group']!r} in the "
                            f"run and {group_of.get(family_id)!r} in the table")
        if record["split"] not in families.SPLITS:
            problems.append(f"trajectory {trajectory_id} carries the split {record['split']!r}")
        carried.setdefault(family_id, set()).add(str(record["split"]))
        if not 0 <= record["first_start"] <= record["last_start"] <= (record["n_intervals"]
                                                                      - horizon):
            problems.append(f"trajectory {trajectory_id}: starts {record['first_start']} to "
                            f"{record['last_start']} do not keep {horizon} targets inside "
                            f"{record['n_intervals']} intervals")
    for family_id, splits in sorted(carried.items()):
        if len(splits) > 1:
            problems.append(f"family {family_id} carries the splits {sorted(splits)}")
        elif family_id in split_of and splits != {split_of[family_id]}:
            problems.append(f"family {family_id} carries the split {sorted(splits)[0]!r}, the "
                            f"table says {split_of[family_id]!r}")
    # Over the whole table, and with the splits the windows actually carry laid over it.
    of_group: dict[str, set[str]] = {}
    for family_id, split in split_of.items():
        of_group.setdefault(group_of[family_id], set()).update(carried.get(family_id, {split}))
    for group, splits in sorted(of_group.items()):
        if len(splits) > 1:
            problems.append(f"the potential {group} is in the splits {sorted(splits)}")
    detail = {"n_trajectories": len(index), "n_families": len(carried),
              "n_problems": len(problems), "problems": problems[:_FAILURES_KEPT]}
    if problems:
        return Verdict(False, problems[0], detail)
    return Verdict(True, f"{len(index)} trajectories of {len(carried)} families: each family "
                         f"in one split, the table's; no potential in two splits; every "
                         f"start keeps its {horizon} targets inside its own trajectory",
                   detail)


# ---- counts from the table alone

def drive_on(drive_id: str, pulse_intervals: int, second_pulse_start: int,
             n_intervals: int) -> np.ndarray:
    """Return which of the K drive rows are on, shape (K,), from the pulse parameters.

    Section 4 of the brief: Z is never on. T+, T-, L and W are on for 0 <= k < m. B+ and B-
    are on for 0 <= k < m and for q <= k < q + m. A pulse that does not fit raises.
    """
    if drive_id not in DRIVES:
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {DRIVES}")
    on = np.zeros(_index(n_intervals, "n_intervals"), dtype=bool)
    m, q = _index(pulse_intervals, "pulse_intervals"), _index(second_pulse_start,
                                                             "second_pulse_start")
    spans = [] if drive_id == "Z" else [(0, m)] + ([(q, q + m)] if drive_id in BRANCH_OF else [])
    for start, stop in spans:
        if not 0 <= start < stop <= on.size:
            raise ValueError(f"Drive {drive_id}: rows {start} to {stop - 1} do not fit in "
                             f"{on.size} intervals")
        on[start:stop] = True
    return on


def trajectory_counts(drive_id: str, pulse_intervals: int, second_pulse_start: int,
                      n_intervals: int, *, centred_symmetric: bool, history: int = HISTORY,
                      horizon: int = HORIZON) -> dict:
    """Count the examples of one trajectory, and the repeats among them, without its arrays.

    An example is a start k with its `history` inputs and `horizon` targets. The counts are
    given for both ways of starting, under `stationary_start` (k from 0) and `exact_history`
    (k from history - 1), each a dict of

    windows, padded, driven, zero_drive, post_pulse
        As `windows.census` counts them, from the on rows of `drive_on`.
    within
        Repeats of an earlier example of the same trajectory. An undriven trajectory stays
        at its initial density, so all its examples are one example: all but the first.
    shared_past
        Examples of a B drive that are examples of its T drive as well: k + horizon <= q.
    mirror
        Examples that are the mirror image of an example of the opposite tilt. Only for a
        static potential that is symmetric about the grid centre (`centred_symmetric`), and
        only those that are not already a shared past: all of T-, and the rest of B-.
    unique
        The others. `unique + within + shared_past + mirror == windows`.
    direct_repeats
        `within + shared_past`: the examples whose model input and targets are another's.
    padded_repeats
        Padded examples that are not unique.
    identical_to_initial
        Examples in which every frame is the initial density and every drive row zero: all
        examples of Z, none of a driven trajectory, since every pulse starts at interval 0.
    pairs, pairs_shared_past
        Starts of a pair of two passes, which needs one more frame, and those of them a B
        drive shares with its T drive: k + horizon + 1 <= q.

    The kinds and their order of precedence are those of `repeats.py`, which counts the same
    things from the stored arrays. The drives lead in the order of `DRIVES`.
    """
    on = drive_on(drive_id, pulse_intervals, second_pulse_start, n_intervals)[:, None]
    q = second_pulse_start if drive_id in BRANCH_OF else None
    counts = {}
    for name, stationary in (("stationary_start", True), ("exact_history", False)):
        census = windows.census(on, history, horizon, stationary_start=stationary,
                                shared_prefix_until=q)
        starts = np.asarray(windows.valid_intervals(n_intervals, history, horizon,
                                                    stationary_start=stationary), dtype=np.int64)
        shared = starts + horizon <= q if q is not None else np.zeros(starts.size, dtype=bool)
        within = np.zeros(starts.size, dtype=bool)
        if drive_id == "Z":
            within[1:] = True
        mirror = np.zeros(starts.size, dtype=bool)
        if centred_symmetric and drive_id in ("T-", "B-"):
            mirror = ~shared
        padded = starts < history - 1
        repeat = within | shared | mirror
        pairs = windows.census(on, history, horizon + 1, stationary_start=stationary,
                               shared_prefix_until=q)
        counts[name] = {
            "windows": census["windows"], "padded": census["padded"],
            "driven": census["driven"], "zero_drive": census["zero_drive"],
            "post_pulse": census["post_pulse"],
            "unique": int((~repeat).sum()), "within": int(within.sum()),
            "shared_past": int(shared.sum()), "mirror": int(mirror.sum()),
            "direct_repeats": int((within | shared).sum()),
            "padded_repeats": int((padded & repeat).sum()),
            "identical_to_initial": int(starts.size) if drive_id == "Z" else 0,
            "pairs": pairs["windows"], "pairs_shared_past": pairs.get("shared_prefix", 0),
        }
        if census.get("shared_prefix", 0) != counts[name]["shared_past"]:
            raise AssertionError("the census and the kinds disagree on the shared past")
    return counts


def dataset_counts(rows: Sequence[v1_sampling.Row], split_of: Mapping[str, str],
                   n_intervals: int, *, history: int = HISTORY, horizon: int = HORIZON) -> dict:
    """Total `trajectory_counts` over the seven drives of every family of `rows`.

    Returns `scheme`, `per_trajectory` (the counts every trajectory of K intervals has,
    whatever its drive), and the totals under `total`, `by_split`, `by_drive`, `by_class` and
    `by_split_and_drive` (keys `<split>/<drive>`). Every total holds `families`,
    `trajectories`, and `stationary_start` and `exact_history` as in `trajectory_counts`.
    Only the table is read, so this covers every split, the sealed one included.
    """
    groups: dict[tuple[str, str], dict] = {}

    def add(kind: str, key: str, counts: dict, family_id: str) -> None:
        group = groups.setdefault((kind, key), {"families": set(), "trajectories": 0,
                                               "stationary_start": {}, "exact_history": {}})
        group["families"].add(family_id)
        group["trajectories"] += 1
        for start in ("stationary_start", "exact_history"):
            for name, value in counts[start].items():
                group[start][name] = group[start].get(name, 0) + value

    for row in rows:
        split = split_of[row.family_id]
        symmetric = is_centred_symmetric(row.wells)
        for drive_id in DRIVES:
            counts = trajectory_counts(drive_id, row.pulse_intervals, row.second_pulse_start,
                                       n_intervals, centred_symmetric=symmetric,
                                       history=history, horizon=horizon)
            for kind, key in (("total", ""), ("by_split", split), ("by_drive", drive_id),
                              ("by_class", row.cls), ("by_split_and_drive", f"{split}/{drive_id}")):
                add(kind, key, counts, row.family_id)

    def plain(group: dict) -> dict:
        return {**group, "families": len(group["families"])}

    result: dict = {
        "scheme": {"history": history, "horizon": horizon, "stride": STRIDE,
                   "n_intervals": int(n_intervals)},
        "per_trajectory": _scheme_counts(n_intervals, history, horizon),
        "total": plain(groups[("total", "")]) if rows else None,
    }
    split_order = {split: position for position, split in enumerate(families.SPLITS)}
    drive_order = {drive: position for position, drive in enumerate(DRIVES)}
    orders = {
        "by_split": lambda key: split_order.get(key, len(split_order)),
        "by_drive": drive_order.get,
        "by_class": families.CLASS_ORDER.index,
        "by_split_and_drive": lambda key: (split_order.get(key.split("/")[0], len(split_order)),
                                           drive_order[key.split("/")[1]]),
    }
    for kind, order in orders.items():
        keys = sorted((key for found, key in groups if found == kind), key=order)
        result[kind] = {key: plain(groups[(kind, key)]) for key in keys}
    return result


def is_centred_symmetric(wells: Sequence[tuple[float, float, float]]) -> bool:
    """Say whether v0 = -sum A g(x, c, w) is unchanged by x -> -x, from its wells."""
    direct = sorted((round(depth, 9), round(centre, 9) + 0.0, round(width, 9))
                    for depth, centre, width in wells)
    mirror = sorted((depth, round(-centre, 9) + 0.0, width) for depth, centre, width in direct)
    return direct == mirror


# ---- the table, split by split

def split_summary(rows: Sequence[v1_sampling.Row], split_of: Mapping[str, str]) -> dict:
    """Describe the family table split by split. Table data only, so every split is covered.

    Returns

    families
        `by_class` (class -> split -> number of families) and `by_split`.
    parameters
        `units`, and the spread of each column of the table (`A1, c1, w1, A2, c2, w2, F, m,
        q`: depths in hartree, centres and widths in bohr, tilt in hartree/bohr, pulse length
        and second pulse start in intervals) under `by_class` (class -> column -> split) and
        `all_classes` (column -> split). A spread is `count, min, q1, median, q3, max`, with
        the quartiles by linear interpolation between order statistics (NumPy's default).
        A single well has no second well, so its class has no `A2, c2, w2`. Centres keep the
        sign of the table: the first well of a double well is on the left.
    outside_training_range
        Every class, column and held-out split whose smallest or largest value lies outside
        the range of the training families of that class, with the values. Empty when
        validation and test lie inside the training ranges, column by column. That is a
        statement about each column alone and not about combinations of columns.
    """
    by_class: dict[str, dict[str, int]] = {}
    values: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        split = split_of[row.family_id]
        by_class.setdefault(row.cls, dict.fromkeys(families.SPLITS, 0))
        by_class[row.cls][split] = by_class[row.cls].get(split, 0) + 1
        columns = {"F": row.tilt_ha_per_bohr, "m": row.pulse_intervals,
                   "q": row.second_pulse_start}
        for number, (depth, centre, width) in enumerate(row.wells, start=1):
            columns.update({f"A{number}": depth, f"c{number}": centre, f"w{number}": width})
        for column, value in columns.items():
            for cls in (row.cls, "all"):
                values.setdefault((cls, column, split), []).append(float(value))

    def spread(cls: str, column: str) -> dict:
        return {split: _spread(values[(cls, column, split)]) for split in families.SPLITS
                if (cls, column, split) in values}

    classes = [cls for cls in families.CLASS_ORDER if cls in by_class]
    classes += sorted(set(by_class) - set(classes))
    per_class = {cls: {column: spread(cls, column) for column in PARAMETER_UNITS
                       if any((cls, column, split) in values for split in families.SPLITS)}
                 for cls in classes}
    outside = []
    for cls, columns in per_class.items():
        for column, by_split in columns.items():
            train = by_split.get(windows.TRAIN)
            for split, found in by_split.items():
                if split == windows.TRAIN:
                    continue
                if train is None or found["min"] < train["min"] or found["max"] > train["max"]:
                    outside.append({
                        "class": cls, "parameter": column, "split": split,
                        "min": found["min"], "max": found["max"],
                        "train_min": None if train is None else train["min"],
                        "train_max": None if train is None else train["max"]})
    return {
        "families": {
            "by_class": {cls: by_class[cls] for cls in classes},
            "by_split": {split: sum(by_class[cls].get(split, 0) for cls in classes)
                         for split in families.SPLITS},
            "total": len(rows),
        },
        "parameters": {
            "units": dict(PARAMETER_UNITS),
            "quartiles": "linear interpolation between order statistics",
            "by_class": per_class,
            "all_classes": {column: spread("all", column) for column in PARAMETER_UNITS
                            if any(("all", column, split) in values
                                   for split in families.SPLITS)},
        },
        "outside_training_range": outside,
    }


# ---- scaling

def scaling(archives: Sequence[Mapping], split_of: Mapping[str, str],
            fields: Sequence[str] = ("n", "u", "v0")) -> dict:
    """Fit scaling statistics on the training families, by field, with `windows.fit_scaling`.

    `archives` are mappings such as `Stored` views through the central crop, so the
    statistics are those of the points the model reads. Everything `windows.fit_scaling`
    says holds: every stored element of every training trajectory has equal weight, `v0`
    counts once per system, and the arrays of a trajectory outside the training split are
    not read at all. Stored elements are not windows. A frame is weighted once, although it
    enters up to `HISTORY` windows, and the zeros of an undriven trajectory and the shared
    past of a B drive are in the pool like everything else.
    """
    return windows.fit_scaling(list(archives), split_of, fields)


# ---- the entry point

class _Source(NamedTuple):
    """One archive of a run directory with its manifest row."""

    run_id: str
    path: Path
    row: dict


class _Tally:
    """The verdicts of one check over many trajectories."""

    def __init__(self) -> None:
        self.passed: list[tuple[str, Verdict]] = []
        self.failed: list[tuple[str, Verdict]] = []
        self.not_applicable = 0

    def add(self, trajectory_id: str, verdict: Verdict) -> None:
        if verdict.ok is None:
            self.not_applicable += 1
        else:
            (self.passed if verdict.ok else self.failed).append((trajectory_id, verdict))

    def result(self, **extra: object) -> dict:
        n_checked = len(self.passed) + len(self.failed)
        record = {"n_checked": n_checked, "n_failed": len(self.failed),
                  "n_not_applicable": self.not_applicable, **extra}
        if self.failed:
            trajectory_id, verdict = self.failed[0]
            return {"status": FAIL, "reason": f"{trajectory_id}: {verdict.reason}", **record,
                    "failures": [{"trajectory_id": trajectory_id, "reason": verdict.reason}
                                 for trajectory_id, verdict in self.failed[:_FAILURES_KEPT]]}
        if not self.passed:
            return {"status": NOT_RUN, "reason": "no trajectory it applies to", **record}
        trajectory_id, verdict = self.passed[0]
        return {"status": PASS, "reason": f"all {n_checked} checked; {trajectory_id}: "
                                          f"{verdict.reason}", **record,
                "example": {"trajectory_id": trajectory_id, **verdict.detail}}


def report(run_dirs: Sequence[Path] | Path, table_path: Path, *, sector: str = "1e",
           n_points: int = N_CENTRAL, history: int = HISTORY, horizon: int = HORIZON) -> dict:
    """Run every check and count on the archives of one sector, and return one summary.

    Parameters
    ----------
    run_dirs
        One or more run directories, each with `manifest.json` and `trajectories/`. Only
        the rows of `sector` are used, and only their archives are opened, so a run that
        holds the other sector as well, or has lost it, gives the same result.
    table_path
        The family table with its `split` column, as `v1_sampling.read_table` reads it.
    sector
        `1e` or `2e`.
    n_points, history, horizon
        The crop and the scheme. The defaults are the scheme of the proposal.

    Raises ValueError for a run with no trajectory of the sector, a trajectory that two run
    directories both hold, a family the table does not know and trajectories on different
    time grids. Anything else that is wrong becomes a FAIL with its reason.

    Returns
    -------
    dict
        Plain JSON data, no absolute path and, apart from `wall_time_s` and `timings_s`,
        nothing that differs between two calls on the same files.

        `sources` and `table` name what was read, by run ID and SHA-256. `sealed` says what
        was and was not read of the sealed split. `checks` maps each check to `status`
        (PASS, FAIL or NOT RUN), `reason` and its numbers. `verdict` is FAIL if any check
        failed, INCOMPLETE if none failed and one did not run, and PASS otherwise. `counts`
        holds `from_table` for every family of the table (`dataset_counts`), `stored` for
        the families found in the run directories, and `by_content`, the repeats
        `repeats.summarise` finds in the cropped arrays of the splits that are not sealed.
        `split_summary`, `scaling` and `outside_share` are described at the functions of
        those names.
    """
    started = time.perf_counter()
    timings: dict[str, float] = {}
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    if sector not in schema.N_ELECTRONS:
        raise ValueError(f"Unknown sector {sector!r}. Expected one of {sorted(schema.N_ELECTRONS)}")
    n_electrons = schema.N_ELECTRONS[sector]

    table_bytes = Path(table_path).read_bytes()
    table_sha256 = hashlib.sha256(table_bytes).hexdigest()
    rows, split_of = v1_sampling.read_table(Path(table_path))
    row_of = {row.family_id: row for row in rows}
    group_of = {row.family_id: families.group_key(row.wells) for row in rows}
    class_of = {row.family_id: row.cls for row in rows}

    sources, run_records = _sources(run_dirs, sector, row_of)
    tallies = {name: _Tally() for name in (
        "integrity", "crop", "assembly", "no_future", "stationary_start", "forecast_drive",
        "drive_table", "drive_alignment", "branch", "boundaries", "dtype_units",
        "input_quality", "census_matches_table")}
    index: list[dict] = []
    stored_counts: list[tuple[str, str, dict]] = []  # split, drive, counts
    shares: list[dict] = []
    views: list[Stored] = []
    n_sealed = 0
    grids: set[tuple] = set()
    crops: set[tuple] = set()
    branch_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    branch_family = None

    for source in sources:
        row = source.row
        trajectory_id, family_id, drive_id = row["trajectory_id"], row["family_id"], row["drive_id"]
        split = split_of[family_id]
        sealed = split in SEALED_SPLITS
        n_sealed += sealed
        if family_id != branch_family:
            branch_cache, branch_family = {}, family_id

        try:
            data = source.path.read_bytes()
        except OSError:
            tallies["integrity"].add(trajectory_id, Verdict(False, "the archive is missing", {}))
            continue
        stored = Stored(source.path, sealed=sealed, data=data)
        verdict = _integrity(stored, data, row, sector)
        tallies["integrity"].add(trajectory_id, verdict)
        if not verdict.ok:
            continue

        x, t, u = stored["x"], stored["t"], stored["u"]
        n_intervals = u.shape[0]
        dt_au = float((t[-1] - t[0]) / (t.size - 1))
        dx_bohr = float((x[-1] - x[0]) / (x.size - 1))
        grids.add((x.size, n_intervals, round(dx_bohr, 12), round(dt_au, 12)))
        try:
            x_c, u_c = central(x, x, n_points), central(u, x, n_points)
        except ValueError as error:
            tallies["crop"].add(trajectory_id, Verdict(False, str(error), {}))
            continue
        views.append(Stored(source.path, sealed=sealed, n_points=n_points))
        crops.add((int(x.size - n_points) // 2, float(x_c[0]), float(x_c[-1])))
        family = row_of[family_id]
        symmetric = is_centred_symmetric(family.wells)

        # What needs no density: the crop of the grid and the drive, the drive rows, the counts.
        crop_verdicts = [check_crop(x_c, x, x, n_points), check_crop(u_c, u, x, n_points)]
        tallies["forecast_drive"].add(trajectory_id, check_forecast_drive(
            u_c, dt_au=dt_au, history=history, horizon=horizon))
        tallies["drive_table"].add(trajectory_id, check_drive_table(
            u, drive_id, family.pulse_intervals, family.second_pulse_start))
        tallies["census_matches_table"].add(trajectory_id, _census_against_table(
            u_c, u, drive_id, family, symmetric, history, horizon))
        starts = windows.valid_intervals(n_intervals, history, horizon)
        index.append({"trajectory_id": trajectory_id, "family_id": stored["family_id"],
                      "split": split, "group": row["group"],
                      "first_start": starts[0] if starts else 0,
                      "last_start": starts[-1] if starts else -1, "n_intervals": n_intervals})
        stored_counts.append((split, drive_id, _stored_counts(u_c, drive_id, family, history,
                                                              horizon)))
        if sealed:
            tallies["crop"].add(trajectory_id, _first_failure(crop_verdicts))
            continue

        # From here on the density is read. Never reached for a sealed split.
        n = stored["n"]
        n_c = central(n, x, n_points)
        crop_verdicts.append(check_crop(n_c, n, x, n_points))
        tallies["crop"].add(trajectory_id, _first_failure(crop_verdicts))
        tallies["assembly"].add(trajectory_id, check_assembly(
            n_c, u_c, dt_au=dt_au, history=history, horizon=horizon))
        tallies["no_future"].add(trajectory_id, check_no_future(
            n_c, u_c, dt_au=dt_au, history=history, horizon=horizon))
        tallies["stationary_start"].add(trajectory_id, check_stationary_start(
            n_c, u_c, dt_au=dt_au, history=history, horizon=horizon))
        tallies["boundaries"].add(trajectory_id, check_boundaries(
            n_c, u_c, dt_au=dt_au, history=history, horizon=horizon))
        tallies["dtype_units"].add(trajectory_id, check_dtype_units(
            {"n": n, "u": u}, {"n": n_c, "u": u_c}, dt_au=dt_au, history=history,
            horizon=horizon))
        tallies["input_quality"].add(trajectory_id, check_input_quality(n, x, n_electrons))
        tallies["drive_alignment"].add(trajectory_id, check_drive_alignment(n, u, x))
        if drive_id in BRANCH_OF.values():
            branch_cache[drive_id] = (n, u)
        elif drive_id in BRANCH_OF and BRANCH_OF[drive_id] in branch_cache:
            n_t, u_t = branch_cache[BRANCH_OF[drive_id]]
            tallies["branch"].add(trajectory_id, check_branch(n_t, u_t, n, u, dx_bohr,
                                                              n_electrons))
        share = outside_share(n, x, n_points, n_electrons=n_electrons)
        shares.append({"trajectory_id": trajectory_id, "split": split, "drive_id": drive_id,
                       "largest": float(share.max()), "sample_of_largest": int(share.argmax()),
                       "initial": float(share[0]), "final": float(share[-1])})
    timings["checks"] = time.perf_counter() - started

    if len(grids) > 1:
        raise ValueError(f"The trajectories are on {len(grids)} different grids or time grids: "
                         f"{sorted(grids)}")
    n_stored, n_intervals, dx_bohr, dt_au = next(iter(grids)) if grids else (0, 0, 0.0, 0.0)

    checks = {name: tally.result() for name, tally in tallies.items()}
    isolation = check_isolation(index, split_of, group_of, horizon=horizon)
    checks["isolation"] = {
        "status": NOT_RUN if not index else PASS if isolation.ok else FAIL,
        "reason": isolation.reason if index else "no trajectory to place", **isolation.detail}
    checks["table_matches_run"] = _table_against_runs(table_sha256, run_records)
    # The drive rows of a forecast have to be there and to be aligned. The three alignment
    # checks keep their own entries, and a failure of any of them fails this one as well.
    alignment = {name: {key: checks[name][key] for key in ("status", "reason", "n_checked",
                                                           "n_failed", "n_not_applicable")}
                 for name in ("drive_table", "drive_alignment", "branch")}
    checks["forecast_drive"]["alignment"] = alignment
    misaligned = [name for name, record in alignment.items() if record["status"] == FAIL]
    if misaligned and checks["forecast_drive"]["status"] == PASS:
        checks["forecast_drive"].update(
            status=FAIL, reason=f"{misaligned[0]}: {alignment[misaligned[0]]['reason']}")
    contrasts = [verdict.detail["contrast"] for _, verdict in tallies["drive_alignment"].passed
                 if verdict.detail.get("contrast") is not None]
    checks["drive_alignment"]["smallest_contrast"] = min(contrasts) if contrasts else None
    parted = [verdict.detail for _, verdict in tallies["branch"].passed]
    checks["branch"]["largest_distance_through_q"] = max(
        (detail["largest_distance_through_q"] for detail in parted), default=None)
    checks["branch"]["smallest_distance_at_q_plus_1"] = min(
        (detail["distance_at_q_plus_1"] for detail in parted), default=None)
    quality = [verdict.detail for _, verdict in tallies["input_quality"].passed
               + tallies["input_quality"].failed if verdict.detail]
    checks["input_quality"]["largest_particle_number_error"] = max(
        (detail["largest_particle_number_error"] for detail in quality), default=None)
    checks["input_quality"]["lowest_density_per_bohr"] = min(
        (detail["lowest_density_per_bohr"] for detail in quality), default=None)

    mark = time.perf_counter()
    fitted = scaling(views, split_of)
    timings["scaling"] = time.perf_counter() - mark

    mark = time.perf_counter()
    open_views = {view["trajectory_id"]: view for view in views if not view.sealed}
    by_content, checks["repeats_match_table"] = _repeats_against_table(
        open_views, row_of, split_of, class_of, n_intervals, history, horizon)
    timings["repeats"] = time.perf_counter() - mark

    found_families = sorted({record["family_id"] for record in index})
    crop_first, x_first_bohr, x_last_bohr = next(iter(crops)) if crops else (None, None, None)
    summary = {
        "report_version": REPORT_VERSION,
        "sector": sector,
        "scheme": {
            "history": history, "horizon": horizon, "stride": STRIDE,
            "n_central_points": n_points, "n_stored_points": int(n_stored),
            "crop_first": crop_first,
            "crop_last": None if crop_first is None else crop_first + n_points - 1,
            "crop_x_first_bohr": x_first_bohr, "crop_x_last_bohr": x_last_bohr,
            "dx_bohr": dx_bohr, "dt_au": dt_au, "n_intervals": int(n_intervals),
            "units": "Hartree atomic units: bohr, a.u. of time, hartree, bohr^-1",
        },
        "sources": run_records,
        "table": {"file": Path(table_path).name, "sha256": table_sha256,
                  "n_families": len(rows)},
        "sealed": {
            "splits": list(SEALED_SPLITS), "n_trajectories": int(n_sealed),
            "read": "file bytes for the SHA-256, array headers, and " + ", ".join(SEALED_READABLE),
            "not_read": "the density and every field computed from it",
            "checks_without_them": ["crop (of the density)", "assembly", "no_future",
                                    "stationary_start", "boundaries", "dtype_units",
                                    "input_quality", "drive_alignment", "branch",
                                    "repeats_match_table"],
        },
        "n_trajectories": len(index),
        "n_families": len(found_families),
        "families_by_split": {split: sum(1 for family_id in found_families
                                         if split_of[family_id] == split)
                              for split in families.SPLITS},
        "verdict": _overall(checks),
        "checks": checks,
        "counts": {
            "from_table": dataset_counts(rows, split_of, n_intervals, history=history,
                                         horizon=horizon) if n_intervals else None,
            "stored": _total_stored(stored_counts, n_intervals, history, horizon),
            "by_content": by_content,
        },
        "split_summary": split_summary(rows, split_of),
        "scaling": {"n_points": n_points, "fitted_on": windows.TRAIN,
                    "pool": "every stored element of the cropped fields of every training "
                            "trajectory, v0 once per system",
                    **fitted},
        "outside_share": _share_summary(shares, n_points),
    }
    timings["total"] = time.perf_counter() - started
    summary["timings_s"] = {name: round(value, 3) for name, value in timings.items()}
    summary["wall_time_s"] = round(timings["total"], 3)
    log.info("v1 windows report: %d trajectories of %d families, verdict %s, %.1f s",
             len(index), len(found_families), summary["verdict"], timings["total"])
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the window pipeline on stored archives "
                                                 "of Dataset v1 and count its windows.")
    parser.add_argument("--run-dir", required=True, type=Path, action="append",
                        help="A run directory. Give the option once per run.")
    parser.add_argument("--table", type=Path, default=Path(__file__).with_name("v1_families.csv"),
                        help="The family table with its split column.")
    parser.add_argument("--sector", default="1e", choices=sorted(schema.N_ELECTRONS))
    parser.add_argument("--out", type=Path, help="Write the summary here. Never overwrites.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary = report(args.run_dir, args.table, sector=args.sector)
    text = json.dumps(summary, indent=1, allow_nan=False)
    if args.out is None:
        print(text)
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(text + "\n")
    for name, check in summary["checks"].items():
        log.info("%-22s %-8s %s", name, check["status"], check["reason"])
    return 0 if summary["verdict"] == PASS else 1


# ---- helpers

def _index(value: object, name: str) -> int:
    """Return `value` as an int, refusing floats and booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None


def _scheme_counts(n_intervals: int, history: int, horizon: int) -> dict[str, int]:
    """Return the window counts of one trajectory of K intervals, from `windows.valid_intervals`."""
    def count(steps: int, stationary: bool) -> int:
        return len(windows.valid_intervals(n_intervals, history, steps,
                                           stationary_start=stationary))

    with_start = windows.valid_intervals(n_intervals, history, horizon)
    return {
        "stationary_start": len(with_start), "exact_history": count(horizon, False),
        "padded": sum(1 for k in with_start if k < history - 1),
        "pairs_stationary_start": count(horizon + 1, True),
        "pairs_exact_history": count(horizon + 1, False),
        "one_step": count(1, True), "one_step_exact": count(1, False),
    }


def _spans(on: np.ndarray) -> list[list[int]]:
    """Return the runs of True in a boolean array as [first, last] pairs."""
    edges = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
    return [[int(first), int(last) - 1]
            for first, last in zip(np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0])]


def _spread(values: Sequence[float]) -> dict:
    data = np.asarray(values, dtype=np.float64)
    q1, median, q3 = (round(float(value), 10) for value in np.quantile(data, [0.25, 0.5, 0.75]))
    return {"count": int(data.size), "min": float(data.min()), "q1": q1, "median": median,
            "q3": q3, "max": float(data.max())}


def _overall(checks: Mapping[str, Mapping]) -> str:
    """Return FAIL if any check failed, INCOMPLETE if any did not run, and PASS otherwise."""
    statuses = {check["status"] for check in checks.values()}
    return FAIL if FAIL in statuses else INCOMPLETE if NOT_RUN in statuses else PASS


def _first_failure(verdicts: Sequence[Verdict]) -> Verdict:
    return next((verdict for verdict in verdicts if not verdict.ok), verdicts[-1])


def _sources(run_dirs: Sequence[Path], sector: str,
             row_of: Mapping[str, v1_sampling.Row]) -> tuple[list[_Source], list[dict]]:
    """List the archives of `sector` in the run directories, by family and then by drive."""
    sources: dict[str, _Source] = {}
    records = []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        manifest_bytes = (run_dir / "manifest.json").read_bytes()
        document = manifest.load(run_dir / "manifest.json")
        header = document["header"]
        chosen = [row for row in document["trajectories"] if row["sector"] == sector]
        if not chosen:
            raise ValueError(f"Run {header['run_id']} holds no trajectory of sector {sector}")
        for row in chosen:
            if row["family_id"] not in row_of:
                raise ValueError(f"Run {header['run_id']}: family {row['family_id']} is not in "
                                 f"the table")
            if row["trajectory_id"] in sources:
                raise ValueError(f"Trajectory {row['trajectory_id']} is in the runs "
                                 f"{sources[row['trajectory_id']].run_id} and {header['run_id']}")
            sources[row["trajectory_id"]] = _Source(header["run_id"],
                                                    run_dir / "trajectories" / row["file"], row)
        records.append({
            "run_id": header["run_id"], "source_revision": header["source_revision"],
            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "families_sha256": header.get("families_sha256"),
            "sectors_in_manifest": sorted({row["sector"] for row in document["trajectories"]}),
            "n_trajectories": len(chosen),
            "n_families": len({row["family_id"] for row in chosen}),
        })
    position = {family_id: number for number, family_id in enumerate(row_of)}

    def order(source: _Source) -> tuple:
        drive_id = source.row["drive_id"]
        rank = DRIVES.index(drive_id) if drive_id in DRIVES else len(DRIVES)
        return position[source.row["family_id"]], source.row["system_id"], rank, drive_id

    return sorted(sources.values(), key=order), records


def _integrity(stored: Stored, data: bytes, row: Mapping, sector: str) -> Verdict:
    """Compare an archive with its manifest row: bytes, IDs, and shapes from the headers."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != row["sha256"] or len(data) != row["n_bytes"]:
        return Verdict(False, f"SHA-256 {digest[:12]}... and {len(data)} bytes, the manifest "
                              f"says {row['sha256'][:12]}... and {row['n_bytes']}", {})
    try:
        ids = {key: stored[key] for key in ("trajectory_id", "family_id", "system_id",
                                            "drive_id", "sector")}
        headers = {key: stored.header(key) for key in ("x", "t", "u", "n")}
    except (KeyError, ValueError, OSError, zipfile.BadZipFile) as error:
        return Verdict(False, f"cannot be read as an archive: {error}", {})
    wrong = sorted(key for key, value in ids.items() if value != row[key])
    if wrong or ids["sector"] != sector:
        return Verdict(False, f"the archive's {wrong or ['sector']} differ from the manifest row",
                       {})
    n_points, n_intervals = headers["x"][1][0], headers["u"][1][0]
    expected = {"x": (n_points,), "t": (n_intervals + 1,), "u": (n_intervals, n_points),
                "n": (n_intervals + 1, n_points)}
    wrong = sorted(key for key, (dtype, shape) in headers.items()
                   if np.dtype(dtype) != np.float64 or shape != expected[key])
    if wrong:
        return Verdict(False, f"{wrong[0]} is stored as {headers[wrong[0]]}, expected float64 "
                              f"of shape {expected[wrong[0]]}", {})
    return Verdict(True, f"bytes match the manifest's SHA-256, IDs match its row, n and u are "
                         f"float64 of shapes {expected['n']} and {expected['u']}",
                   {"n_points": n_points, "n_intervals": n_intervals})


def _stored_counts(u_c: np.ndarray, drive_id: str, family: v1_sampling.Row, history: int,
                   horizon: int) -> dict:
    """Return the census of a stored, cropped drive for both ways of starting, with pairs."""
    q = family.second_pulse_start if drive_id in BRANCH_OF else None
    counts = {}
    for name, stationary in (("stationary_start", True), ("exact_history", False)):
        census = windows.census(u_c, history, horizon, stationary_start=stationary,
                                shared_prefix_until=q)
        pairs = windows.census(u_c, history, horizon + 1, stationary_start=stationary,
                               shared_prefix_until=q)
        counts[name] = {"windows": census["windows"], "padded": census["padded"],
                        "driven": census["driven"], "zero_drive": census["zero_drive"],
                        "post_pulse": census["post_pulse"],
                        "shared_past": census.get("shared_prefix", 0),
                        "pairs": pairs["windows"],
                        "pairs_shared_past": pairs.get("shared_prefix", 0)}
    return counts


def _census_against_table(u_c: np.ndarray, u: np.ndarray, drive_id: str, family: v1_sampling.Row,
                          symmetric: bool, history: int, horizon: int) -> Verdict:
    """Compare the census of a stored drive, cropped and whole, with the table's prediction."""
    try:
        predicted = trajectory_counts(drive_id, family.pulse_intervals, family.second_pulse_start,
                                      u.shape[0], centred_symmetric=symmetric, history=history,
                                      horizon=horizon)
    except ValueError as error:
        return Verdict(False, str(error), {})
    if not np.array_equal(np.any(u_c != 0, axis=1), np.any(u != 0, axis=1)):
        return Verdict(False, "a drive row is on in the stored grid and off in the crop", {})
    found = _stored_counts(u_c, drive_id, family, history, horizon)
    for start, counts in found.items():
        wrong = sorted(key for key, value in counts.items() if predicted[start][key] != value)
        if wrong:
            return Verdict(False, f"{start}: the stored drive gives {wrong[0]} = "
                                  f"{counts[wrong[0]]}, the table {predicted[start][wrong[0]]}",
                           {})
    return Verdict(True, f"{found['stationary_start']['windows']} windows with the stationary "
                         f"start and {found['exact_history']['windows']} without, driven, "
                         f"zero-drive, post-pulse and shared-past counts as the table predicts",
                   found)


def _total_stored(stored_counts: Sequence[tuple[str, str, dict]], n_intervals: int,
                  history: int, horizon: int) -> dict | None:
    """Total the censuses of the stored drives by split, by drive and overall."""
    if not stored_counts:
        return None
    totals: dict[tuple[str, str], dict] = {}
    for split, drive_id, counts in stored_counts:
        for kind, key in (("total", ""), ("by_split", split), ("by_drive", drive_id)):
            group = totals.setdefault((kind, key), {"trajectories": 0, "stationary_start": {},
                                                    "exact_history": {}})
            group["trajectories"] += 1
            for start, values in counts.items():
                for name, value in values.items():
                    group[start][name] = group[start].get(name, 0) + value
    return {
        "per_trajectory": _scheme_counts(n_intervals, history, horizon),
        "total": totals[("total", "")],
        "by_split": {split: totals[("by_split", split)] for split in families.SPLITS
                     if ("by_split", split) in totals},
        "by_drive": {drive_id: totals[("by_drive", drive_id)] for drive_id in DRIVES
                     if ("by_drive", drive_id) in totals},
    }


def _table_against_runs(table_sha256: str, run_records: Sequence[Mapping]) -> dict:
    """Check that every run was generated from the table whose splits are used here."""
    named = {record["run_id"]: record["families_sha256"] for record in run_records}
    missing = sorted(run_id for run_id, digest in named.items() if digest is None)
    other = sorted(run_id for run_id, digest in named.items()
                   if digest is not None and digest != table_sha256)
    record = {"table_sha256": table_sha256, "n_runs": len(named)}
    if other:
        return {"status": FAIL, **record,
                "reason": f"run {other[0]} names the family table {named[other[0]][:12]}..., "
                          f"and the table read here is {table_sha256[:12]}..."}
    if missing:
        return {"status": NOT_RUN, **record,
                "reason": f"the manifest of run {missing[0]} names no family table"}
    return {"status": PASS, **record,
            "reason": f"all {len(named)} runs name the family table {table_sha256[:12]}..., "
                      f"the one read here"}


def _repeats_against_table(views: Mapping[str, Stored], row_of: Mapping[str, v1_sampling.Row],
                           split_of: Mapping[str, str], class_of: Mapping[str, str],
                           n_intervals: int, history: int,
                           horizon: int) -> tuple[dict | None, dict]:
    """Count the repeats in the cropped arrays and compare them with the table's prediction."""
    if not views:
        return None, {"status": NOT_RUN, "reason": "no trajectory outside the sealed splits",
                      "n_checked": 0}
    found = repeats.summarise(views, class_of=class_of, history=history, n_targets=horizon)
    keys = ("examples", "padded", "unique", "within", "shared_past", "mirror", "direct_repeats",
            "padded_repeats")
    by_split: dict[str, dict] = {}
    differences = []
    for trajectory_id, counts in found["by_trajectory"].items():
        family = row_of[counts["family_id"]]
        predicted = trajectory_counts(
            counts["drive_id"], family.pulse_intervals, family.second_pulse_start, n_intervals,
            centred_symmetric=is_centred_symmetric(family.wells), history=history,
            horizon=horizon)["stationary_start"]
        predicted = {**predicted, "examples": predicted["windows"]}
        wrong = sorted(key for key in keys if counts[key] != predicted[key])
        if wrong:
            differences.append({"trajectory_id": trajectory_id, "count": wrong[0],
                                "by_content": counts[wrong[0]], "from_table": predicted[wrong[0]]})
        group = by_split.setdefault(split_of[counts["family_id"]],
                                    dict.fromkeys(("trajectories",) + keys
                                                  + ("off_centre_mirror",), 0))
        for key in group:
            group[key] += counts[key]
    by_content = {
        "definition": {key: found["definition"][key] for key in ("history", "n_targets",
                                                                 "tolerance", "distance", "scope")},
        "splits_counted": sorted(by_split, key=families.SPLITS.index),
        "total": found["total"],
        "by_split": {split: by_split[split] for split in families.SPLITS if split in by_split},
        "by_drive": found["by_drive"], "by_class": found["by_class"],
        "reflection": _tally_values(system["reflection"] for system in found["systems"].values()),
    }
    record = {"n_checked": len(found["by_trajectory"]), "n_failed": len(differences)}
    if differences:
        first = differences[0]
        return by_content, {
            "status": FAIL, **record, "failures": differences[:_FAILURES_KEPT],
            "reason": f"{first['trajectory_id']}: {first['by_content']} {first['count']} by "
                      f"content, {first['from_table']} from the table"}
    total = found["total"]
    return by_content, {
        "status": PASS, **record,
        "reason": f"the unique, within, shared-past, mirror and padded counts of all "
                  f"{record['n_checked']} trajectories, found from the cropped arrays at "
                  f"D <= {found['definition']['tolerance']:g}, are those the table predicts: "
                  f"{total['unique']} unique of {total['examples']} examples"}


def _tally_values(values: Iterator[str]) -> dict[str, int]:
    counted: dict[str, int] = {}
    for value in values:
        counted[value] = counted.get(value, 0) + 1
    return dict(sorted(counted.items()))


def _share_summary(shares: Sequence[Mapping], n_points: int) -> dict:
    """Summarise the electron share outside the crop. Sealed splits never get this far."""
    record: dict = {
        "definition": f"dx * (sum of n over the stored points outside the central {n_points}) "
                      f"/ N, at each sample of a trajectory",
        "splits": sorted({share["split"] for share in shares}, key=families.SPLITS.index),
        "n_trajectories": len(shares),
    }
    if not shares:
        return record
    worst = max(shares, key=lambda share: share["largest"])
    record["largest"] = dict(worst)
    record["largest_initial"] = max(share["initial"] for share in shares)
    for kind, key in (("by_split", "split"), ("by_drive", "drive_id")):
        order = families.SPLITS if key == "split" else DRIVES
        record[kind] = {
            value: {"n_trajectories": sum(1 for share in shares if share[key] == value),
                    "largest": max(share["largest"] for share in shares if share[key] == value),
                    "largest_final": max(share["final"] for share in shares
                                         if share[key] == value)}
            for value in order if any(share[key] == value for share in shares)}
    record["by_trajectory"] = {share["trajectory_id"]: {
        "largest": share["largest"], "sample_of_largest": share["sample_of_largest"],
        "final": share["final"]} for share in shares}
    return record


if __name__ == "__main__":
    raise SystemExit(main())
