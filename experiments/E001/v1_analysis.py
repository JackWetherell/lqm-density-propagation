"""Analysis of Dataset v1 for the lab report: what the stored trajectories hold, by sector.

Four parts, each a function that reads trajectory archives and returns `(summary, arrays)`:
plain JSON data, and NumPy arrays for figures. `analyse` runs all four and times each. Nothing
is written to disk, nothing is drawn and no verdict is formed here.

1. `baseline_forecasts`. The eight-in, eight-out forecast of the two drive-blind baselines on
   the central points, scored against the stored density at each forecast step, and their
   free rollout from the stationary start.
2. `response_magnitudes`. How far each density moves from its start, on the whole grid and on
   the central points, and when. It also measures the numerical floor the other parts use.
3. `timescales`. The dominant oscillation period of the first and second moment after the
   last drive switch, beside the period the excitation gap implies.
4. `effective_diversity`. How many modes the induced densities span, how far a family lies
   from the span of the training families, and how much of B follows from T by superposition.

The sealed split
----------------
The test split is never analysed. Asking for it (in `splits`, in `families`, or by naming an
archive of a test family) raises `ValueError`. A run directory may hold test archives: they
are passed over by file name and never opened. Every archive that is opened is checked again
against the family it states, before any of its arrays is read.

Conventions
-----------
- Hartree atomic units: densities in bohr^-1, positions in bohr, drives in hartree, times in
  a.u. D = dx sum |a - b| / (2 N) is `distance.density_distance`, with N the electron count
  of the sector. G is the number of grid points and K the number of intervals.
- `n[k]` is the density at frame k and `u[k]` the drive on the interval from frame k to frame
  k + 1, as in schema.py and windows.py.
- The central points are the `central_points` grid points in the middle of the stored grid
  (128 of 408: indices 140 to 267, x from -12.7 to 12.7 bohr). On them D keeps the factor
  2 N of the whole system, so a central D is a share of all the electrons.
- "Driven" is read from the drive array (any nonzero element), never from the drive label.
- The floor is the largest D(n[t], n[0]) of the undriven trajectories analysed, on the whole
  grid, and never below `metrics.FLOOR_MIN`. A size is resolved when it exceeds
  `metrics.RESOLVED_FACTOR` floors. Ratios are quoted for resolved sizes only.
- Windows are built by `windows.window` and targets by `windows.target`. Nothing here indexes
  a density into a window by itself.
- Nothing is renormalised, clipped or smoothed before it is measured.
- Percentiles are NumPy's default (linear interpolation between order statistics).

Tables are grouped the same way in every part: split -> `driven` (every driven trajectory),
`by_drive` (every trajectory, the undriven included), `by_class` (driven trajectories) and
`by_class_and_drive`. Families, not windows or trajectories, are the independent samples.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

import baselines
import diversity
import metrics
import rollout
import schema
import v1_sampling
import windows
from distance import density_distance

log = logging.getLogger("e001.v1_analysis")

SEALED_SPLIT = "test"
KNOWN_SPLITS = ("train", "validation", SEALED_SPLIT)
DEFAULT_SPLITS = ("train", "validation")
TRAIN = windows.TRAIN
# The points the first transformer reads, in the middle of the stored grid.
CENTRAL_POINTS = 128
# The proposed scheme: eight frames in, eight frames predicted.
HISTORY, HORIZON = diversity.HISTORY, diversity.HORIZON
# Kinds of window, by the drive rows of the intervals a window and its targets span.
WINDOW_KINDS = ("free", "constant_drive", "switch")
# A moment's floor is never taken below this, in the moment's own units (bohr or bohr^2).
MOMENT_FLOOR_MIN = 1e-12
# Period estimator: trial frequencies per 1 / record, the shortest period in samples that is
# searched, and the fewest samples a record may have.
PERIOD_OVERSAMPLE = 16
MIN_SAMPLES_PER_PERIOD = 8
MIN_RECORD_SAMPLES = 16
REFINE_RTOL = 1e-6
THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


# --- which trajectories --------------------------------------------------------------------------


class Case(NamedTuple):
    """One stored trajectory that may be analysed: its labels and its archive, no arrays."""

    trajectory_id: str
    family: str
    cls: str
    split: str
    drive: str
    path: Path


class Trajectory(NamedTuple):
    """The fields of one archive that the analysis reads."""

    case: Case
    system_id: str
    x_bohr: np.ndarray
    dx_bohr: float
    t_au: np.ndarray
    dt_au: float
    u: np.ndarray
    n: np.ndarray | None
    X_bohr: np.ndarray
    X2_bohr2: np.ndarray
    driven: bool


def select(sources, table_path: Path, *, sector: str = "1e",
           splits: Sequence[str] = DEFAULT_SPLITS,
           families: Sequence[str] | None = None) -> list[Case]:
    """Return the trajectories to analyse, in the order of the table and then by drive.

    Parameters
    ----------
    sources
        A run directory, an archive path, or a sequence of either. A run directory stands for
        every archive under its `trajectories/`. Shards of one dataset may be given together.
    table_path
        The family table (`v1_families.csv`), which gives every family its class and split.
    sector
        Only archives of this sector are taken. Others are passed over.
    splits
        The splits to analyse. `test` is refused.
    families
        If given, only these families. A family that is unknown, or in the test split, raises.

    An archive is placed by its file name alone and is not opened here. One of a test family
    is passed over when it comes from a run directory and raises when it was named directly.
    """
    return _select(sources, table_path, sector, splits, families)[0]


def _select(sources, table_path: Path, sector: str, splits: Sequence[str],
            families: Sequence[str] | None) -> tuple[list[Case], dict, dict[str, str]]:
    """Return the cases, a JSON record of the selection and the split of every family."""
    if sector not in schema.N_ELECTRONS:
        raise ValueError(f"Unknown sector {sector!r}. Expected one of {sorted(schema.N_ELECTRONS)}")
    if isinstance(splits, str):
        raise TypeError(f"splits must be a sequence of split names, got the string {splits!r}")
    splits = tuple(splits)
    unknown = [split for split in splits if split not in KNOWN_SPLITS]
    if unknown or not splits:
        raise ValueError(f"Unknown or missing splits {unknown}. Expected some of {KNOWN_SPLITS}")
    if SEALED_SPLIT in splits:
        raise ValueError(f"The {SEALED_SPLIT} split is sealed and is not analysed")
    rows, split_of = v1_sampling.read_table(Path(table_path))
    class_of = {row.family_id: row.cls for row in rows}
    position = {row.family_id: index for index, row in enumerate(rows)}
    if families is not None:
        families = [str(family) for family in families]
        missing = [family for family in families if family not in split_of]
        if missing:
            raise ValueError(f"Families {missing} are not in {table_path}")
        sealed = [family for family in families if split_of[family] == SEALED_SPLIT]
        if sealed:
            raise ValueError(f"Families {sealed} are in the {SEALED_SPLIT} split, which is sealed")

    cases: dict[tuple[str, str], Case] = {}
    n_sealed = 0
    for path, named in _archive_paths(sources):
        trajectory_id = schema.trajectory_id_from_archive_name(path.name)
        family, its_sector, _, drive = schema.parse_trajectory_id(trajectory_id)
        if its_sector != sector:
            continue
        if family not in split_of:
            raise ValueError(f"{path.name}: family {family} is not in {table_path}")
        split = split_of[family]
        if split == SEALED_SPLIT:
            if named:
                raise ValueError(f"{path.name} belongs to the {SEALED_SPLIT} split, which is "
                                 f"sealed")
            n_sealed += 1
            continue
        if split not in splits or (families is not None and family not in families):
            continue
        if (family, drive) in cases:
            raise ValueError(f"{path.name} and {cases[(family, drive)].path.name} are the same "
                             f"family, sector and drive. Give one of them")
        cases[(family, drive)] = Case(trajectory_id, family, class_of[family], split, drive, path)
    if not cases:
        raise ValueError(f"No {sector} trajectory of splits {splits} was found")
    ordered = sorted(cases.values(), key=lambda case: (position[case.family], case.drive))
    selection = {
        "sector": sector, "splits": list(splits),
        "families_requested": None if families is None else sorted(families),
        "n_trajectories": len(ordered),
        "n_families": {split: len({c.family for c in ordered if c.split == split})
                       for split in splits},
        "n_sealed_archives_passed_over": n_sealed,
    }
    return ordered, selection, split_of


def _archive_paths(sources) -> list[tuple[Path, bool]]:
    """Return (archive path, whether it was named directly) for every source."""
    if isinstance(sources, (str, Path)):
        sources = [sources]
    found: list[tuple[Path, bool]] = []
    for source in sources:
        path = Path(source)
        if path.is_dir():
            folder = path / "trajectories"
            if not folder.is_dir():
                raise ValueError(f"{path} is not a run directory: it has no trajectories/")
            found.extend((archive, False) for archive in sorted(folder.glob("*.npz")))
        elif path.suffix == ".npz" and path.is_file():
            found.append((path, True))
        else:
            raise ValueError(f"{path} is neither a run directory nor a trajectory archive")
    return found


def _load(case: Case, split_of: Mapping[str, str], *, density: bool = True) -> Trajectory:
    """Read one archive. With `density=False` the density, the largest field, is left unread."""
    with np.load(case.path, allow_pickle=False) as archive:
        stated = {key: str(archive[key][()])
                  for key in ("trajectory_id", "family_id", "system_id", "sector", "drive_id")}
        # Second seal: what the archive says about itself, before any array is read. A test
        # trajectory stored under a training family's file name stops here.
        if split_of.get(stated["family_id"]) == SEALED_SPLIT:
            raise ValueError(f"{case.path.name} states a family of the {SEALED_SPLIT} split, "
                             f"which is sealed")
        family, sector, _, drive = schema.parse_trajectory_id(stated["trajectory_id"])
        if (stated["trajectory_id"] != case.trajectory_id or stated["family_id"] != family
                or stated["sector"] != sector or stated["drive_id"] != drive
                or not stated["trajectory_id"].startswith(stated["system_id"] + ".")):
            raise ValueError(f"{case.path.name} states IDs that do not match its name: {stated}")
        fields = {key: np.asarray(archive[key], dtype=np.float64)
                  for key in ("x", "t", "u", "X", "X2") + (("n",) if density else ())}
    x, t, u = fields["x"], fields["t"], fields["u"]
    if x.ndim != 1 or t.ndim != 1 or u.shape != (t.size - 1, x.size) or t.size < 2:
        raise ValueError(f"{case.path.name}: inconsistent shapes x {x.shape}, t {t.shape}, "
                         f"u {u.shape}")
    for key in ("X", "X2") + (("n",) if density else ()):
        expected = (t.size, x.size) if key == "n" else (t.size,)
        if fields[key].shape != expected:
            raise ValueError(f"{case.path.name}: {key} has shape {fields[key].shape}, expected "
                             f"{expected}")
    if not all(np.isfinite(values).all() for values in fields.values()):
        raise ValueError(f"{case.path.name} holds values that are not finite")
    return Trajectory(case, stated["system_id"], x, _uniform_step(x, "x", case), t,
                      _uniform_step(t, "t", case), u, fields.get("n"), fields["X"], fields["X2"],
                      bool(np.any(u != 0)))


def _uniform_step(values: np.ndarray, name: str, case: Case) -> float:
    """Return the spacing of a uniform increasing axis, as the mean spacing."""
    step = float(values[-1] - values[0]) / (values.size - 1) if values.size > 1 else 0.0
    if not (step > 0 and np.abs(np.diff(values) - step).max() <= schema.GRID_ATOL):
        raise ValueError(f"{case.path.name}: {name} is not uniform and increasing")
    return step


def _same_axes(first: Trajectory | None, trajectory: Trajectory) -> Trajectory:
    """Require every trajectory of an analysis to be on the grid and times of the first."""
    if first is None:
        return trajectory
    for name, a, b in (("x", first.x_bohr, trajectory.x_bohr), ("t", first.t_au, trajectory.t_au)):
        if a.shape != b.shape or np.abs(a - b).max() > schema.GRID_ATOL:
            raise ValueError(f"{trajectory.case.path.name} and {first.case.path.name} differ "
                             f"in {name}")
    return first


def central_slice(x_bohr: np.ndarray, central_points: int = CENTRAL_POINTS) -> slice:
    """Return the slice of the `central_points` points in the middle of a grid.

    The grid must leave the same number of points on either side and the points taken must be
    symmetric about x = 0, as the 128 of 408 are: indices 140 to 267, from -12.7 to 12.7 bohr.
    """
    x_bohr = np.asarray(x_bohr, dtype=np.float64)
    central_points = _count(central_points, "central_points")
    spare = x_bohr.size - central_points
    if x_bohr.ndim != 1 or central_points < 2 or spare < 0 or spare % 2:
        raise ValueError(f"Cannot take the central {central_points} points of a grid of shape "
                         f"{x_bohr.shape}")
    centre = slice(spare // 2, spare // 2 + central_points)
    if abs(float(x_bohr[centre][0] + x_bohr[centre][-1])) > schema.GRID_ATOL:
        raise ValueError("The central points are not symmetric about x = 0")
    return centre


def last_switch(u: np.ndarray) -> int | None:
    """Return the frame at which the drive last changes, or None for a drive that is zero.

    Frame s is a switch when row s of `u` differs from row s - 1, the row before frame 0
    being zero. From the last switch on, the Hamiltonian no longer changes.
    """
    u = np.asarray(u)
    changed = np.nonzero(np.any(u[1:] != u[:-1], axis=1))[0]
    if changed.size:
        return int(changed[-1]) + 1
    return 0 if np.any(u[0] != 0) else None


# --- tables --------------------------------------------------------------------------------------


def _groups(cases: Sequence[Case], driven: Sequence[bool]) -> dict:
    """Return split -> group -> indices into `cases`, the grouping of the module docstring."""
    groups: dict[str, dict] = {}
    for index, (case, is_driven) in enumerate(zip(cases, driven, strict=True)):
        group = groups.setdefault(case.split, {"driven": [], "by_drive": {}, "by_class": {},
                                               "by_class_and_drive": {}})
        group["by_drive"].setdefault(case.drive, []).append(index)
        by_class = group["by_class_and_drive"].setdefault(case.cls, {})
        by_class.setdefault(case.drive, []).append(index)
        if is_driven:
            group["driven"].append(index)
            group["by_class"].setdefault(case.cls, []).append(index)
    return groups


def _tabulate(groups: Mapping, measure: Callable[[list[int]], dict]) -> dict:
    """Apply `measure` to every index list of a nested grouping, keeping its shape."""
    return {key: measure(value) if isinstance(value, list) else _tabulate(value, measure)
            for key, value in groups.items()}


def _counts(cases: Sequence[Case], indices: Sequence[int]) -> dict:
    return {"n_trajectories": len(indices),
            "n_families": len({cases[index].family for index in indices})}


def _distribution(values) -> dict:
    """Return n, mean, median, 90th and 99th percentile, min and max of the values not None."""
    if isinstance(values, np.ndarray) and values.dtype != object:
        kept = values.ravel()
    else:
        kept = np.asarray([value for value in values if value is not None], dtype=np.float64)
    if kept.size == 0:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p99": None, "min": None,
                "max": None}
    median, p90, p99 = np.percentile(kept, (50, 90, 99))
    return {"n": int(kept.size), "mean": float(kept.mean()), "median": float(median),
            "p90": float(p90), "p99": float(p99), "min": float(kept.min()),
            "max": float(kept.max())}


def _by_column(matrix: np.ndarray, keep: np.ndarray | None = None) -> dict:
    """Return the statistics of `_distribution` for each column, as one list per statistic.

    `matrix` has shape (rows, columns). With `keep`, a boolean array of the same shape, only
    the kept elements of a column enter its statistics.
    """
    columns = [_distribution(matrix[:, j] if keep is None else matrix[keep[:, j], j])
               for j in range(matrix.shape[1])]
    return {key: [column[key] for column in columns] for key in columns[0]}


# --- 2. response magnitudes ----------------------------------------------------------------------


def response_magnitudes(sources, table_path: Path, *, sector: str = "1e",
                        splits: Sequence[str] = DEFAULT_SPLITS,
                        families: Sequence[str] | None = None,
                        central_points: int = CENTRAL_POINTS) -> tuple[dict, dict]:
    """Measure how far each density moves from its start, and the floor of the set.

    For each trajectory, with D_full[t] = D(n[t], n[0]) on the whole grid and D_central[t] the
    same sum over the central points only (same 2 N):

    max_d_full, t_max_full_au, max_d_central, t_max_central_au
        The largest value over all frames and the time of the first frame that reaches it.
    max_at_last_sample
        Whether the largest D_full is at the last frame, so the record may not hold the peak.
    mean_d_full
        The mean of D_full over frames 1 ... K: S of metrics.py at the full horizon.
    resolved
        Driven, and mean_d_full above `metrics.RESOLVED_FACTOR` floors.

    Returns
    -------
    summary
        `floor` (`D`, `X_bohr`, `X2_bohr2`: the largest excursion from frame 0 of D_full and
        of the stored moments over the undriven trajectories, each bounded below, with
        `n_undriven`), `trajectories`, `order` and `tables` (the distribution over
        trajectories of the four measures, grouped as in the module docstring).
    arrays
        `t_au` (K + 1,), `d_full` and `d_central` (trajectories, K + 1), rows in `order`.
    """
    cases, selection, split_of = _select(sources, table_path, sector, splits, families)
    n_electrons = schema.N_ELECTRONS[sector]
    first, rows, d_full, d_central = None, [], [], []
    drift = {"D": [], "X_bohr": [], "X2_bohr2": []}
    for case in cases:
        trajectory = _load(case, split_of)
        first = _same_axes(first, trajectory)
        centre = central_slice(trajectory.x_bohr, central_points)
        n = trajectory.n
        full = density_distance(n, n[0], trajectory.dx_bohr, n_electrons)
        central = density_distance(n[:, centre], n[0, centre], trajectory.dx_bohr, n_electrons)
        if not trajectory.driven:
            drift["D"].append(float(full.max()))
            drift["X_bohr"].append(float(np.abs(trajectory.X_bohr - trajectory.X_bohr[0]).max()))
            drift["X2_bohr2"].append(float(np.abs(trajectory.X2_bohr2
                                                  - trajectory.X2_bohr2[0]).max()))
        peak_full, peak_central = int(full.argmax()), int(central.argmax())
        rows.append({
            "family": case.family, "class": case.cls, "split": case.split, "drive": case.drive,
            "driven": trajectory.driven,
            "max_d_full": float(full[peak_full]),
            "t_max_full_au": float(trajectory.t_au[peak_full]),
            "max_d_central": float(central[peak_central]),
            "t_max_central_au": float(trajectory.t_au[peak_central]),
            "max_at_last_sample": peak_full == full.size - 1,
            "mean_d_full": float(full[1:].mean()),
            "final_d_full": float(full[-1]),
        })
        d_full.append(full)
        d_central.append(central)

    floor = {"D": max([metrics.FLOOR_MIN] + drift["D"]),
             "X_bohr": max([MOMENT_FLOOR_MIN] + drift["X_bohr"]),
             "X2_bohr2": max([MOMENT_FLOOR_MIN] + drift["X2_bohr2"]),
             "n_undriven": len(drift["D"])}
    for row in rows:
        row["resolved"] = bool(row["driven"]
                               and row["mean_d_full"] > metrics.RESOLVED_FACTOR * floor["D"])
    measures = ("max_d_full", "max_d_central", "t_max_full_au", "t_max_central_au")

    def table(indices: list[int]) -> dict:
        return {**_counts(cases, indices),
                **{key: _distribution([rows[i][key] for i in indices]) for key in measures}}

    summary = {
        "definitions": {
            "D_full": "D(n[t], n[0]) = dx sum |n[t] - n[0]| / (2 N) over every stored point",
            "D_central": f"the same sum over the central {central_points} points, same 2 N",
            "max, t_max": "largest value over all frames, and the time of the first frame at it",
            "floor": "largest excursion from frame 0 over the undriven trajectories analysed "
                     f"(D on the whole grid, |X - X[0]|, |X2 - X2[0]|), never below "
                     f"{metrics.FLOOR_MIN} for D and {MOMENT_FLOOR_MIN} for a moment",
            "resolved": f"driven and mean_d_full > {metrics.RESOLVED_FACTOR} * floor D",
            "tables": "distribution over trajectories. driven and by_class hold driven "
                      "trajectories only, by_drive and by_class_and_drive every trajectory",
        },
        "selection": selection, "central_points": int(central_points), "floor": floor,
        "order": [case.trajectory_id for case in cases],
        "trajectories": {case.trajectory_id: row for case, row in zip(cases, rows, strict=True)},
        "tables": _tabulate(_groups(cases, [row["driven"] for row in rows]), table),
    }
    arrays = {"t_au": first.t_au.copy(), "d_full": np.array(d_full),
              "d_central": np.array(d_central)}
    return summary, arrays


def _floor(floor: Mapping | None, sources, table_path: Path, sector: str,
           splits: Sequence[str], families: Sequence[str] | None, central_points: int) -> dict:
    """Return the floor given, or measure it with `response_magnitudes` on the same selection."""
    if floor is None:
        floor = response_magnitudes(sources, table_path, sector=sector, splits=splits,
                                    families=families, central_points=central_points)[0]["floor"]
    floor = dict(floor)
    for key, least in (("D", metrics.FLOOR_MIN), ("X_bohr", MOMENT_FLOOR_MIN),
                       ("X2_bohr2", MOMENT_FLOOR_MIN)):
        if not (math.isfinite(floor[key]) and floor[key] >= least):
            raise ValueError(f"The floor {key} must be finite and at least {least}, got "
                             f"{floor[key]}")
    return floor


# --- 1. baselines --------------------------------------------------------------------------------


def block_forecasts(n: np.ndarray, u: np.ndarray, *, dt_au: float, history: int = HISTORY,
                    horizon: int = HORIZON) -> dict:
    """Return the `horizon`-frame forecasts of both baselines from every exact window.

    A window start k is used when its `history` input frames k - history + 1 ... k are all
    stored frames (no stationary padding) and its targets k + 1 ... k + horizon all exist:
    `windows.valid_intervals(K, history, horizon, stationary_start=False)`, at stride one.

        copy     forecast[h] = n[k]                         for h = 1 ... horizon
        linear   forecast[h] = 2 forecast[h-1] - forecast[h-2], from forecast[0] = n[k] and
                 forecast[-1] = n[k-1]: the last two input frames extended, n[k] + h (n[k] - n[k-1])

    The first forecast frame is the one-step baseline of baselines.py on the window that
    `windows.window` builds, and the later ones repeat its arithmetic on the frames forecast so
    far. This is, bit for bit, `rollout.rollout` seeded with the exact frames 0 ... k and run
    for `horizon` steps. Neither baseline reads the drive.

    Parameters
    ----------
    n, u
        Densities (K + 1, G) in bohr^-1 and drives (K, G) in hartree of one trajectory.
    dt_au
        Time step in a.u.

    Returns
    -------
    dict
        `start` (W,): the window starts k. `truth` (W, horizon, G): `windows.target(n, k, h)`.
        `newest` (W, G): the newest input frame n[k] of each window. `copy` and `linear`
        (W, horizon, G): the forecasts. Row h - 1 of a forecast belongs to frame k + h.
    """
    n, u = np.asarray(n, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if n.ndim != 2 or u.ndim != 2 or n.shape != (u.shape[0] + 1, u.shape[1]):
        raise ValueError(f"Need n of shape (K + 1, G) and u of shape (K, G), got {n.shape} and "
                         f"{u.shape}")
    needed = max(shortest for _, shortest in baselines.BASELINES.values())
    if history < needed:
        raise ValueError(f"The baselines need a history of {needed} frames, got {history}")
    starts = windows.valid_intervals(u.shape[0], history, horizon, stationary_start=False)
    if len(starts) == 0:
        raise ValueError(f"A trajectory of {u.shape[0]} intervals has no window of {history} "
                         f"exact frames with {horizon} targets")
    shape = (len(starts), horizon, n.shape[1])
    result = {"start": np.array(starts, dtype=np.int64), "truth": np.empty(shape),
              "newest": np.empty((len(starts), n.shape[1])),
              **{name: np.empty(shape) for name in baselines.BASELINES}}
    for row, k in enumerate(starts):
        window = windows.window(n, u, k, history, dt_au=dt_au)
        if window.n_padded:
            raise RuntimeError(f"Window {k} is padded, so it is not made of exact frames")
        result["newest"][row] = window.n_in[-1]
        for h in range(1, horizon + 1):
            result["truth"][row, h - 1] = windows.target(n, k, h)
        for name, (predictor, _) in baselines.BASELINES.items():
            last, before = predictor(window), window.n_in[-1]
            result[name][row, 0] = last
            for h in range(1, horizon):
                last, before = _CONTINUE[name](last, before), last
                result[name][row, h] = last
    return result


# How each baseline goes on from its own two newest frames. This is the arithmetic of
# baselines.copy and baselines.linear on the window the rollout would build next.
_CONTINUE: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "copy": lambda last, before: last,
    "linear": lambda last, before: 2.0 * last - before,
}


def window_kinds(u: np.ndarray, starts: np.ndarray, history: int = HISTORY,
                 horizon: int = HORIZON) -> np.ndarray:
    """Return the kind of each window as an index into `WINDOW_KINDS`, shape (W,).

    Window k and its targets span the intervals k - history + 1 ... k + horizon - 1: those
    between its oldest input frame and its last target frame. Read from the whole drive array:

    free            every one of those drive rows is zero
    constant_drive  the rows are all equal and not zero
    switch          two of the rows differ: a drive switch lies inside the span
    """
    u, starts = np.asarray(u), np.asarray(starts, dtype=np.int64)
    oldest, newest = starts - history + 1, starts + horizon - 1
    if oldest.min() < 0 or newest.max() >= u.shape[0]:
        raise ValueError("A window spans intervals outside the drive array")
    changes = np.concatenate([[0], np.cumsum(np.any(u[1:] != u[:-1], axis=1))])
    switch = changes[newest] > changes[oldest]
    on = np.any(u != 0, axis=1)[starts]
    return np.where(switch, WINDOW_KINDS.index("switch"),
                    np.where(on, WINDOW_KINDS.index("constant_drive"),
                             WINDOW_KINDS.index("free"))).astype(np.int8)


def baseline_forecasts(sources, table_path: Path, *, sector: str = "1e",
                       splits: Sequence[str] = DEFAULT_SPLITS,
                       families: Sequence[str] | None = None,
                       central_points: int = CENTRAL_POINTS, history: int = HISTORY,
                       horizon: int = HORIZON,
                       horizons_au: Sequence[float] = metrics.HORIZONS_AU,
                       floor: Mapping | None = None) -> tuple[dict, dict]:
    """Score the copy and linear-extrapolation baselines on the central points.

    Block forecast. For every window of `block_forecasts` (exact inputs only, stride one,
    every window kept whether or not a drive switch lies inside it) and every forecast step
    h = 1 ... horizon:

        D_baseline[k, h] = D(forecast[h], n[k + h])
        D_change[k, h]   = D(n[k + h], n[k])       the size of the true change
        relative[k, h]   = D_baseline[k, h] / D_change[k, h]   where D_change is resolved

    The copy forecast is n[k], so its D is D_change and its relative error is one wherever it
    is quoted: the copy table is also the table of the true change. `ratio_of_means` is
    mean D_baseline / mean D_change over all windows of a group, quoted when the mean change
    is resolved. It is the R of metrics.py for the block forecast and does not have the heavy
    tail the per-window ratio has where the true change passes near zero.

    Free rollout. `rollout.rollout` from the stationary start (one seed frame) to the end,
    scored by `metrics.score` at `horizons_au`. Both baselines stay at n[0] bit for bit, so
    they are one comparator there, E equals S and R is one.

    Returns
    -------
    summary
        `windows` (which windows are scored, and their counts by kind), `forecast` (tables
        grouped as in the module docstring, plus `by_window_kind` over the driven
        trajectories: per baseline the statistics of D and of the relative error at each h),
        `rollout` (per baseline the statistics over trajectories of E and of the final D at
        each horizon), `trajectories` and `order`.
    arrays
        `start` (W,), `d_copy` and `d_linear` (trajectories, W, horizon), `window_kind`
        (trajectories, W) as indices into `WINDOW_KINDS`, `rollout_horizon_au` and
        `rollout_e` (trajectories, horizons), rows in `order`.
    """
    cases, selection, split_of = _select(sources, table_path, sector, splits, families)
    floor = _floor(floor, sources, table_path, sector, splits, families, central_points)
    resolved_above = metrics.RESOLVED_FACTOR * floor["D"]
    n_electrons = schema.N_ELECTRONS[sector]
    names = list(baselines.BASELINES)
    first, driven, per_trajectory = None, [], []
    error = {name: [] for name in names}
    kinds, rollout_e, rollout_rows = [], [], []
    stays_at_start = identical = True
    for case in cases:
        trajectory = _load(case, split_of)
        first = _same_axes(first, trajectory)
        centre = central_slice(trajectory.x_bohr, central_points)
        n = np.ascontiguousarray(trajectory.n[:, centre])
        u = np.ascontiguousarray(trajectory.u[:, centre])
        x, dx, dt = trajectory.x_bohr[centre], trajectory.dx_bohr, trajectory.dt_au
        driven.append(trajectory.driven)

        block = block_forecasts(n, u, dt_au=dt, history=history, horizon=horizon)
        change = density_distance(block["truth"], block["newest"][:, None, :], dx, n_electrons)
        for name in names:
            error[name].append(density_distance(block[name], block["truth"], dx, n_electrons))
        if not np.array_equal(error["copy"][-1], change):
            raise RuntimeError(f"{case.trajectory_id}: the copy forecast is not the newest input "
                               f"frame of its window, so forecasts and targets are misaligned")
        kind = window_kinds(trajectory.u, block["start"], history, horizon)
        kinds.append(kind)

        scores, predictions = {}, {}
        for name, (predictor, _) in baselines.BASELINES.items():
            predictions[name] = rollout.rollout(n[:1], u, predictor, history=history, dt_au=dt)
            stays_at_start &= bool(np.array_equal(
                predictions[name], np.broadcast_to(n[0], predictions[name].shape)))
            scores[name] = metrics.score(predictions[name], n, x, n_electrons, dt, floor["D"],
                                         horizons_au)
        identical &= all(np.array_equal(predictions[name], predictions[names[0]])
                         for name in names)
        rollout_rows.append(scores)
        rollout_e.append([[row["E"] for row in scores[name]] for name in names])
        per_trajectory.append({
            "family": case.family, "class": case.cls, "split": case.split, "drive": case.drive,
            "driven": trajectory.driven,
            "windows": {name: int((kind == code).sum()) for code, name in enumerate(WINDOW_KINDS)},
            "forecast": {name: {"mean_d": [float(v) for v in error[name][-1].mean(axis=0)],
                                "max_d": [float(v) for v in error[name][-1].max(axis=0)]}
                         for name in names},
            "rollout": {name: [{key: row[key] for key in ("horizon_au", "frames", "S", "E", "R",
                                                          "resolved", "max_d", "final_d")}
                               for row in scores[name]] for name in names},
        })

    error = {name: np.array(values) for name, values in error.items()}
    kinds, rollout_e = np.array(kinds), np.array(rollout_e)
    change = error["copy"]  # equal bit for bit, checked trajectory by trajectory above
    n_windows = change.shape[1]

    def forecast_table(indices: list[int], kind: int | None = None) -> dict:
        keep = slice(None) if kind is None else kinds[indices] == kind
        true_change = change[indices][keep].reshape(-1, horizon)
        table = {**_counts(cases, indices), "n_windows": int(true_change.shape[0])}
        if true_change.shape[0] == 0:
            return table
        resolved = true_change > resolved_above
        mean_change = true_change.mean(axis=0)
        for name in names:
            values = error[name][indices][keep].reshape(-1, horizon)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = values / true_change
            table[name] = {
                "D": _by_column(values),
                "relative": _by_column(ratio, resolved),
                "ratio_of_means": [float(e / s) if s > resolved_above else None
                                   for e, s in zip(values.mean(axis=0), mean_change, strict=True)],
            }
        return table

    def rollout_table(indices: list[int]) -> dict:
        table = _counts(cases, indices)
        if not indices:
            return table
        for position, name in enumerate(names):
            table[name] = {
                "E": _by_column(rollout_e[indices][:, position, :]),
                "final_d": _by_column(np.array([[row["final_d"] for row in rollout_rows[i][name]]
                                                for i in indices])),
                "n_resolved": [sum(rollout_rows[i][name][j]["resolved"] for i in indices)
                               for j in range(len(horizons_au))],
            }
        return table

    groups = _groups(cases, driven)
    forecast = _tabulate(groups, forecast_table)
    for split, group in groups.items():
        forecast[split]["by_window_kind"] = {
            name: forecast_table(group["driven"], code) for code, name in enumerate(WINDOW_KINDS)}
    starts = windows.valid_intervals(first.u.shape[0], history, horizon, stationary_start=False)
    census = windows.census(first.u, history, horizon, stationary_start=False)
    if (census["windows"], census["padded"]) != (n_windows, 0) or len(starts) != n_windows:
        raise RuntimeError("The windows scored are not the exact windows of windows.census")
    summary = {
        "definitions": {
            "windows": f"every start k with {history} exact input frames k-{history - 1} ... k "
                       f"and {horizon} target frames k+1 ... k+{horizon}, at stride one, without "
                       f"stationary padding. Windows that overlap a drive switch are included",
            "grid": f"the central {central_points} points. D keeps 2 N of the whole system",
            "copy": "forecast[h] = n[k]",
            "linear": "forecast[h] = n[k] + h (n[k] - n[k-1]), as the recursion of the rollout",
            "D": "D(forecast[h], n[k+h]) per window and forecast step h",
            "relative": "D / D(n[k+h], n[k]) per window, over the windows whose true change "
                        f"exceeds {metrics.RESOLVED_FACTOR} floors. One for copy by construction",
            "ratio_of_means": "mean D / mean D(n[k+h], n[k]) over all windows of the group",
            "window kinds": "by the drive rows of the intervals k-history+1 ... k+horizon-1: "
                            "free (all zero), constant_drive (all equal, not zero), switch",
            "rollout": "rollout.rollout from one seed frame n[0] to the last frame, scored by "
                       "metrics.score: E = mean_t D(prediction[t], n[t]) over frames 1 ... h",
            "tables": "statistics over pooled windows (forecast) or trajectories (rollout). "
                      "Windows of one trajectory overlap, so families are the sample count",
        },
        "selection": selection, "central_points": int(central_points), "floor": floor,
        "windows": {
            "history": int(history), "horizon": int(horizon), "stride": 1, "padded": 0,
            "first_start": int(starts[0]), "last_start": int(starts[-1]),
            "per_trajectory": int(n_windows), "total": int(n_windows * len(cases)),
            "kinds": list(WINDOW_KINDS),
            "by_kind": {name: int((kinds == code).sum()) for code, name in enumerate(WINDOW_KINDS)},
            "by_kind_driven": {name: int((kinds[np.array(driven)] == code).sum())
                               for code, name in enumerate(WINDOW_KINDS)},
        },
        "forecast": forecast,
        "rollout": {"horizons_au": [float(h) for h in horizons_au],
                    "every_prediction_stays_at_n0": bool(stays_at_start),
                    "copy_and_linear_identical": bool(identical),
                    "tables": _tabulate(groups, rollout_table)},
        "order": [case.trajectory_id for case in cases],
        "trajectories": {case.trajectory_id: row
                         for case, row in zip(cases, per_trajectory, strict=True)},
    }
    arrays = {"start": np.array(starts, dtype=np.int64), "window_kind": kinds,
              "rollout_horizon_au": np.array(horizons_au, dtype=np.float64),
              "rollout_e": rollout_e[:, 0, :],
              **{f"d_{name}": error[name] for name in names}}
    return summary, arrays


# --- 3. timescales -------------------------------------------------------------------------------


def dominant_period(t_au: np.ndarray, y: np.ndarray, *, amplitude_floor: float = 0.0,
                    oversample: int = PERIOD_OVERSAMPLE,
                    min_samples_per_period: int = MIN_SAMPLES_PER_PERIOD) -> dict:
    """Estimate the dominant oscillation period of a uniformly sampled signal.

    Estimator: a least-squares periodogram with a floating mean. For each trial frequency f
    the model a + b cos(2 pi f t) + c sin(2 pi f t) is fitted to y, and the share of the
    variance of y it explains is the power at f. Frequencies run from 1 / T to
    1 / (`min_samples_per_period` dt) in steps of 1 / (`oversample` T), with T the length of
    the record, plus one step beyond either end. The period is one over the frequency of the
    largest power, refined by a golden-section search between the two trial frequencies beside
    it. For a single sinusoid without noise the power is one at its frequency and nowhere else.

    Resolution. A record of length T separates two frequencies only if they differ by about
    1 / T (`frequency_resolution_per_au`), which at period P is a period difference of about
    P^2 / T (`period_resolution_au`). On 32 a.u. that is 0.031 a.u.^-1, or 0.8 a.u. at a
    period of 5 a.u. and 12.5 a.u. at a period of 20 a.u. A single clean line is located much
    better than that. The estimate degrades as P approaches T.

    Less than one period. No period is returned unless a full period fits the record. When
    the power is largest at or below 1 / T (a slow oscillation, a drift, or a trend that
    outweighs any faster oscillation) the status is `longer_than_record`, `period_au` is None
    and T is the lower bound, `period_lower_bound_au`.

    Returns
    -------
    dict
        status
            `ok`, `longer_than_record`, `shorter_than_band` (largest power at the shortest
            period searched), `below_floor` (the range of y does not exceed
            `metrics.RESOLVED_FACTOR * amplitude_floor`, or y is constant) or
            `record_too_short` (fewer than `MIN_RECORD_SAMPLES` samples).
        period_au, periods_in_record, period_resolution_au
            Set when the status is `ok`.
        explained_share
            Power at the frequency chosen: the share of the variance one sinusoid explains.
        record_au, n_samples, range, frequency_resolution_per_au, period_lower_bound_au
    """
    t_au, y = np.asarray(t_au, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if t_au.ndim != 1 or y.shape != t_au.shape or t_au.size < 1:
        raise ValueError(f"Need a signal and its times as vectors of one length, got {y.shape} "
                         f"and {t_au.shape}")
    if not (np.isfinite(t_au).all() and np.isfinite(y).all()):
        raise ValueError("The signal or its times hold values that are not finite")
    record = float(t_au[-1] - t_au[0])
    spread = float(y.max() - y.min())
    result = {"status": None, "period_au": None, "periods_in_record": None,
              "period_resolution_au": None, "explained_share": None, "record_au": record,
              "n_samples": int(t_au.size), "range": spread,
              "frequency_resolution_per_au": 1.0 / record if record > 0 else None,
              "period_lower_bound_au": None}
    if t_au.size < MIN_RECORD_SAMPLES:
        return {**result, "status": "record_too_short"}
    dt = record / (t_au.size - 1)
    if not (dt > 0 and np.abs(np.diff(t_au) - dt).max() <= schema.GRID_ATOL):
        raise ValueError("The times are not uniform and increasing")
    if not spread > metrics.RESOLVED_FACTOR * amplitude_floor:
        return {**result, "status": "below_floor"}

    step = 1.0 / (oversample * record)
    highest = int(math.floor(1.0 / (min_samples_per_period * dt) / step))
    if highest <= oversample:
        return {**result, "status": "record_too_short"}
    frequencies = np.arange(oversample - 1, highest + 2) * step
    power = _sinusoid_share(t_au, y, frequencies)
    peak = int(power.argmax())
    result["explained_share"] = float(power[peak])
    if peak == frequencies.size - 1:
        return {**result, "status": "shorter_than_band"}
    if peak == 0:
        return {**result, "status": "longer_than_record", "period_lower_bound_au": record}
    frequency, share = _refine(t_au, y, float(frequencies[peak - 1]), float(frequencies[peak + 1]))
    result["explained_share"] = max(share, result["explained_share"])
    if frequency < 1.0 / record:
        return {**result, "status": "longer_than_record", "period_lower_bound_au": record}
    period = 1.0 / frequency
    return {**result, "status": "ok", "period_au": period, "periods_in_record": record / period,
            "period_resolution_au": period * period / record}


def _sinusoid_share(t_au: np.ndarray, y: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Return the share of the variance of y that a + b cos + c sin explains at each frequency."""
    t = t_au - t_au.mean()
    centred = y - y.mean()
    phase = 2.0 * np.pi * frequencies[:, None] * t[None, :]
    cosine, sine = np.cos(phase), np.sin(phase)
    normal = np.empty((frequencies.size, 3, 3))
    moment = np.empty((frequencies.size, 3))
    normal[:, 0, 0] = t.size
    normal[:, 0, 1] = normal[:, 1, 0] = cosine.sum(axis=1)
    normal[:, 0, 2] = normal[:, 2, 0] = sine.sum(axis=1)
    normal[:, 1, 1] = np.einsum("ij,ij->i", cosine, cosine)
    normal[:, 2, 2] = np.einsum("ij,ij->i", sine, sine)
    normal[:, 1, 2] = normal[:, 2, 1] = np.einsum("ij,ij->i", cosine, sine)
    moment[:, 0] = centred.sum()
    moment[:, 1] = cosine @ centred
    moment[:, 2] = sine @ centred
    coefficients = np.linalg.solve(normal, moment[..., None])[..., 0]
    # For a centred signal the explained sum of squares is coefficients . moment.
    return np.clip((coefficients * moment).sum(axis=1) / np.square(centred).sum(), 0.0, 1.0)


def _refine(t_au: np.ndarray, y: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """Return the frequency of the largest power between `low` and `high`, and that power.

    A golden-section search, which assumes one maximum in the bracket: true of the two trial
    steps around the largest trial power. It stops when the bracket is `REFINE_RTOL` of its
    first width.
    """
    def power(frequency: float) -> float:
        return float(_sinusoid_share(t_au, y, np.array([frequency]))[0])

    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    width = high - low
    a, b = high - ratio * width, low + ratio * width
    power_a, power_b = power(a), power(b)
    while high - low > REFINE_RTOL * width:
        if power_a < power_b:
            low, a, power_a = a, b, power_b
            b = low + ratio * (high - low)
            power_b = power(b)
        else:
            high, b, power_b = b, a, power_a
            a = high - ratio * (high - low)
            power_a = power(a)
    return (a, power_a) if power_a >= power_b else (b, power_b)


def timescales(sources, table_path: Path, *, sector: str = "1e",
               splits: Sequence[str] = DEFAULT_SPLITS, families: Sequence[str] | None = None,
               gaps: Mapping[str, float] | None = None, floor: Mapping | None = None,
               central_points: int = CENTRAL_POINTS) -> tuple[dict, dict]:
    """Estimate the oscillation periods of the stored moments, and the periods the gaps imply.

    For each driven trajectory the record is the frames from the last drive switch
    (`last_switch`) to the end, during which the Hamiltonian does not change. `dominant_period`
    is applied to the stored first moment X and second moment X2 on that record, with the
    moment's floor as `amplitude_floor`.

    Parameters
    ----------
    gaps
        System ID -> excitation gap in hartree, from the run record, or None. The period a gap
        implies is 2 pi / gap in a.u. A system that is missing has no implied period.
    floor
        The `floor` of `response_magnitudes` for the same selection. Measured if None, and
        `central_points` is only passed on to that measurement.

    Returns
    -------
    summary
        `trajectories` (ID -> `last_switch_frame`, `record_start_au` and the two estimates
        under `X` and `X2`, or None of each for an undriven trajectory), `families` (ID ->
        `gap_ha`, `gap_period_au`, `gap_periods_in_run` and the estimated periods by drive),
        `tables` (grouped as in the module docstring: per moment the count of each status and
        the distribution of the periods that were found) and `order`.
    arrays
        `period_X_au`, `period_X2_au` (trajectories,), NaN where no period was found, and
        `gap_period_au` (trajectories,), NaN where no gap was given. Rows in `order`.
    """
    cases, selection, split_of = _select(sources, table_path, sector, splits, families)
    floor = _floor(floor, sources, table_path, sector, splits, families, central_points)
    if gaps is not None:
        gaps = {str(system): float(gap) for system, gap in gaps.items()}
        bad = {system: gap for system, gap in gaps.items() if not (math.isfinite(gap) and gap > 0)}
        if bad:
            raise ValueError(f"Excitation gaps must be positive and finite, got {bad}")
    moments = {"X": "X_bohr", "X2": "X2_bohr2"}
    first, driven, rows, family_rows = None, [], [], {}
    for case in cases:
        trajectory = _load(case, split_of, density=False)
        first = _same_axes(first, trajectory)
        driven.append(trajectory.driven)
        gap = None if gaps is None else gaps.get(trajectory.system_id)
        family = family_rows.setdefault(case.family, {
            "class": case.cls, "split": case.split, "system_id": trajectory.system_id,
            "gap_ha": gap, "gap_period_au": None if gap is None else 2.0 * math.pi / gap,
            "gap_periods_in_run": None if gap is None else
            float(trajectory.t_au[-1] - trajectory.t_au[0]) * gap / (2.0 * math.pi),
            "periods_au": {name: {} for name in moments}})
        if family["system_id"] != trajectory.system_id:
            raise ValueError(f"Family {case.family} has two systems in sector {sector}")
        row = {"family": case.family, "class": case.cls, "split": case.split, "drive": case.drive,
               "driven": trajectory.driven, "last_switch_frame": None, "record_start_au": None,
               **{name: None for name in moments}}
        switch = last_switch(trajectory.u)
        if switch is not None:
            row["last_switch_frame"] = switch
            row["record_start_au"] = float(trajectory.t_au[switch])
            for name, field in moments.items():
                row[name] = dominant_period(trajectory.t_au[switch:],
                                            getattr(trajectory, field)[switch:],
                                            amplitude_floor=floor[field])
                family["periods_au"][name][case.drive] = row[name]["period_au"]
        rows.append(row)

    def table(indices: list[int]) -> dict:
        result = _counts(cases, indices)
        for name in moments:
            estimates = [rows[i][name] for i in indices if rows[i][name] is not None]
            statuses = sorted({estimate["status"] for estimate in estimates})
            result[name] = {
                "status": {status: sum(e["status"] == status for e in estimates)
                           for status in statuses},
                "period_au": _distribution([e["period_au"] for e in estimates]),
                "periods_in_record": _distribution([e["periods_in_record"] for e in estimates]),
            }
        return result

    def periods(name: str) -> np.ndarray:
        return np.array([np.nan if row[name] is None or row[name]["period_au"] is None
                         else row[name]["period_au"] for row in rows])

    summary = {
        "definitions": {
            "record": "the frames from the last drive switch to the end of the trajectory",
            "estimator": "least-squares periodogram with a floating mean: the frequency at "
                         "which a + b cos + c sin explains most of the variance, searched from "
                         f"1/T to 1/({MIN_SAMPLES_PER_PERIOD} dt) in steps of "
                         f"1/({PERIOD_OVERSAMPLE} T) and refined by a golden-section search",
            "resolution": "frequencies closer than 1/T are not separated: about P^2/T in the "
                          "period P, for a record of length T",
            "longer_than_record": "the largest power is at or below 1/T, so less than one "
                                  "period of the dominant variation fits. No period is returned",
            "below_floor": f"the range of the moment is within {metrics.RESOLVED_FACTOR} floors",
            "gap_period_au": "2 pi / gap, for a gap in hartree",
        },
        "selection": selection, "floor": floor,
        "gaps_given": gaps is not None,
        "families_without_gap": sorted(family for family, row in family_rows.items()
                                       if row["gap_ha"] is None),
        "order": [case.trajectory_id for case in cases],
        "trajectories": {case.trajectory_id: row for case, row in zip(cases, rows, strict=True)},
        "families": family_rows,
        "tables": _tabulate(_groups(cases, driven), table),
    }
    arrays = {"period_X_au": periods("X"), "period_X2_au": periods("X2"),
              "gap_period_au": np.array([np.nan if family_rows[c.family]["gap_period_au"] is None
                                         else family_rows[c.family]["gap_period_au"]
                                         for c in cases])}
    return summary, arrays


# --- 4. effective diversity ----------------------------------------------------------------------


def effective_diversity(sources, table_path: Path, *, sector: str = "1e",
                        splits: Sequence[str] = DEFAULT_SPLITS,
                        families: Sequence[str] | None = None,
                        central_points: int = CENTRAL_POINTS,
                        ranks: Sequence[int] = diversity.RANKS,
                        floor: Mapping | None = None) -> tuple[dict, dict]:
    """Measure the linear diversity of the induced densities on the central points.

    With dn[t] = n[t] - n[0] on the central points, frames as rows, for every resolved driven
    trajectory (the others enter nothing here):

    Modes. A count of modes is the smallest number of singular modes that hold 99 % or
    99.99 % of the squared weight, which is a 10 % or 1 % error in the L2 norm, with the
    participation ratio beside it (`diversity.mode_counts`). Per trajectory it is taken on dn.
    A family, and a whole split, pool their trajectories with unit weight each: the sum of
    C = dn^T dn / |dn|_F^2 (`diversity.example_covariance`) has the squared singular values of
    the stacked unit responses as its eigenvalues (`diversity.covariance_mode_counts`).

    Distance from the training span. For each family, the share of the squared weight of its
    pooled response that lies outside the r leading modes of the pooled training responses
    (`diversity.outside_share`). A validation family is measured against all training
    families. A training family is measured against all the others, so that it cannot explain
    itself: that is the in-sample comparison a validation share has to be read against. The
    ranks r are `ranks` and the two mode counts of the whole training set.

    Superposition. For each reversed-pulse drive of `diversity.REVERSALS` (B+ from T+, B- from
    T-), `diversity.superposition_residual`: the drive of B is the drive of T minus its
    delayed copy, so in linear response dn_B[j] = dn_T[j] - dn_T[j - q]. `residual_ratio` is
    the summed |difference| over the summed |dn_B| after the second pulse, and
    `unexplained_separation` divides the same residual by the summed |dn_B - dn_T| instead:
    the share of what distinguishes B from T that superposition does not give.

    Cost. One SVD of (K + 1, G) and one G x G product per trajectory, three G x G
    eigendecompositions per family, with G the central points. Every frame is used: no
    subsampling in time. Seven trajectories are held at a time.

    These are measures of linear span. Two families can share every shape and differ in
    frequency, and a shifted copy of a shape counts as new.

    Returns
    -------
    summary
        `trajectories` (ID -> resolved, `modes`), `families` (ID -> `modes`, `novelty` with
        its `basis`, `superposition`), `sets` (split -> mode counts of everything pooled),
        `tables` (per-trajectory mode counts grouped as in the module docstring),
        `family_tables` (split -> class -> distribution over families) and `order`.
    arrays
        `train_weights` (G,): eigenvalue shares of the pooled training covariance, largest
        first. `train_growth_modes_99`, `train_growth_modes_9999`,
        `train_growth_participation` (training families,): the counts of the pooled set as
        training families are added in the order of the table.
    """
    cases, selection, split_of = _select(sources, table_path, sector, splits, families)
    floor = _floor(floor, sources, table_path, sector, splits, families, central_points)
    n_electrons = schema.N_ELECTRONS[sector]
    first, rows, driven = None, {}, []
    covariance: dict[str, np.ndarray] = {}
    family_rows: dict[str, dict] = {}
    for family, members in itertools.groupby(cases, key=lambda case: case.family):
        members = list(members)
        usable: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for case in members:
            trajectory = _load(case, split_of)
            first = _same_axes(first, trajectory)
            centre = central_slice(trajectory.x_bohr, central_points)
            size = float(density_distance(trajectory.n[1:], trajectory.n[0], trajectory.dx_bohr,
                                          n_electrons).mean())
            resolved = trajectory.driven and size > metrics.RESOLVED_FACTOR * floor["D"]
            driven.append(trajectory.driven)
            row = {"family": family, "class": case.cls, "split": case.split, "drive": case.drive,
                   "driven": trajectory.driven, "resolved": bool(resolved), "modes": None}
            if resolved:
                dn = diversity.induced_response(trajectory.n[:, centre])
                row["modes"] = diversity.mode_counts(dn)
                covariance[family] = (covariance.get(family, 0.0)
                                      + diversity.example_covariance(dn))
                usable[case.drive] = (dn, trajectory.u[:, centre])
            rows[case.trajectory_id] = row
        entry = {"class": members[0].cls, "split": members[0].split,
                 "resolved_driven": len(usable), "modes": None, "novelty": None,
                 "superposition": {}}
        if family in covariance:
            entry["modes"] = diversity.covariance_mode_counts(covariance[family])
        for reversal, tilt in diversity.REVERSALS.items():
            entry["superposition"][reversal] = None
            if reversal in usable and tilt in usable:
                result = diversity.superposition_residual(usable[tilt][0], usable[reversal][0],
                                                          usable[tilt][1], usable[reversal][1])
                result["unexplained_separation"] = (result["residual_ratio"]
                                                    / result["separation_ratio"])
                entry["superposition"][reversal] = result
        family_rows[family] = entry

    n_points = central_points
    train = [family for family in covariance if family_rows[family]["split"] == TRAIN]
    sets, arrays = {}, {}
    for split in selection["splits"]:
        pooled = [covariance[f] for f in covariance if family_rows[f]["split"] == split]
        sets[split] = {"n_families": len(pooled),
                       **(diversity.covariance_mode_counts(sum(pooled)) if pooled else
                          {"modes_99": None, "modes_9999": None, "participation_ratio": None})}
    used_ranks: list[int] = []
    if train:
        total = sum(covariance[family] for family in train)
        counts = sets[TRAIN]
        used_ranks = sorted({int(r) for r in ranks if 1 <= r <= n_points}
                            | {counts["modes_99"], counts["modes_9999"]})
        for family in covariance:
            held_out = family in train
            if held_out and len(train) < 2:
                continue
            basis = total - covariance[family] if held_out else total
            shares = diversity.outside_share(_root(covariance[family]), _root(basis), used_ranks)
            family_rows[family]["novelty"] = {
                "basis": "the other training families" if held_out else "all training families",
                "n_basis_families": len(train) - int(held_out),
                **{name: {str(r): value for r, value in table.items()}
                   for name, table in shares.items()}}
        eigenvalues = np.clip(np.linalg.eigvalsh(total)[::-1], 0.0, None)
        arrays["train_weights"] = eigenvalues / eigenvalues.sum()
        growth, running = [], 0.0
        for family in train:
            running = running + covariance[family]
            growth.append(diversity.covariance_mode_counts(running))
        for key, name in (("modes_99", "train_growth_modes_99"),
                          ("modes_9999", "train_growth_modes_9999"),
                          ("participation_ratio", "train_growth_participation")):
            arrays[name] = np.array([entry[key] for entry in growth])

    def trajectory_table(indices: list[int]) -> dict:
        own = [rows[cases[i].trajectory_id] for i in indices]
        return {**_counts(cases, indices), "n_resolved": sum(row["resolved"] for row in own),
                **{key: _distribution([row["modes"][key] for row in own if row["modes"]])
                   for key in ("modes_99", "modes_9999", "participation_ratio")}}

    family_tables: dict[str, dict] = {}
    for split in selection["splits"]:
        classes = sorted({row["class"] for row in family_rows.values() if row["split"] == split})
        family_tables[split] = {cls: _family_table(
            [row for row in family_rows.values() if row["split"] == split and row["class"] == cls],
            used_ranks) for cls in classes}

    summary = {
        "definitions": {
            "dn": f"n[t] - n[0] on the central {central_points} points, frames as rows, of a "
                  "resolved driven trajectory",
            "tolerance": "modes_99 and modes_9999: the fewest modes holding 99 % and 99.99 % of "
                         "the squared weight, a 10 % and 1 % error in the L2 norm",
            "participation_ratio": "(sum w)^2 / sum w^2 over the squared singular values",
            "pooling": "each trajectory with unit Frobenius norm: sums of dn^T dn / |dn|_F^2",
            "novelty outside": "share of the squared weight of a family's pooled response "
                               "outside the r leading modes of the pooled training responses. "
                               "A training family is measured against the other training families",
            "novelty basis_unexplained": "the same share for the responses the modes were "
                                         "fitted to",
            "superposition residual_ratio": "sum |dn_B[j] - (dn_T[j] - dn_T[j-q])| / sum |dn_B[j]| "
                                            "over frames j > q, q read from the drive arrays",
            "superposition unexplained_separation": "the same residual / sum |dn_B[j] - dn_T[j]|",
            "cost": "one SVD of (K+1, G) and one G x G product per trajectory, three G x G "
                    "eigendecompositions per family. Every frame is used",
            "limits": "linear span only. A count is a share of weight, not a rank: one or two "
                      "modes of difference between two pooled sets is not evidence",
        },
        "selection": selection, "central_points": int(central_points), "floor": floor,
        "ranks": used_ranks,
        "n_resolved": sum(row["resolved"] for row in rows.values()),
        "unresolved_driven": sorted(key for key, row in rows.items()
                                    if row["driven"] and not row["resolved"]),
        "order": [case.trajectory_id for case in cases],
        "trajectories": rows, "families": family_rows, "sets": sets,
        "train_families_in_growth_order": train,
        "tables": _tabulate(_groups(cases, driven), trajectory_table),
        "family_tables": family_tables,
    }
    return summary, arrays


def _root(covariance: np.ndarray) -> np.ndarray:
    """Return rows R with R^T R equal to a symmetric positive semi-definite matrix.

    The rows are sqrt(eigenvalue) times each eigenvector, largest first. They have the right
    singular vectors and the squared singular values of any samples whose `X^T X` is the
    matrix, so `diversity.outside_share` takes them in place of the samples.
    """
    values, vectors = np.linalg.eigh(covariance)
    return (np.sqrt(np.clip(values, 0.0, None))[:, None] * vectors.T)[::-1]


def _family_table(family_rows: Sequence[Mapping], ranks: Sequence[int]) -> dict:
    """Return the distribution over the families of one class and split of each family measure."""
    table = {"n_families": len(family_rows)}
    for key in ("modes_99", "modes_9999", "participation_ratio"):
        table[key] = _distribution([row["modes"][key] for row in family_rows if row["modes"]])
    table["novelty_outside"] = {
        str(r): _distribution([row["novelty"]["outside"][str(r)] for row in family_rows
                               if row["novelty"]]) for r in ranks}
    for reversal in diversity.REVERSALS:
        results = [row["superposition"][reversal] for row in family_rows
                   if row["superposition"][reversal]]
        table[f"superposition {reversal}"] = {
            key: _distribution([result[key] for result in results])
            for key in ("residual_ratio", "separation_ratio", "unexplained_separation")}
    return table


# --- 5. everything -------------------------------------------------------------------------------


def analyse(run_dirs, table_path: Path, *, sector: str = "1e",
            splits: Sequence[str] = DEFAULT_SPLITS, gaps: Mapping[str, float] | None = None,
            families: Sequence[str] | None = None, central_points: int = CENTRAL_POINTS,
            horizons_au: Sequence[float] = metrics.HORIZONS_AU) -> tuple[dict, dict]:
    """Run the four parts on one selection and report the wall time of each.

    Parameters
    ----------
    run_dirs
        Run directories or archive paths, as `select` takes them.
    table_path
        The family table with the splits.
    sector, splits, families
        The selection. The test split is refused.
    gaps
        System ID -> excitation gap in hartree, for `timescales`, or None.
    central_points
        The number of points in the middle of the grid that the forecasts and the diversity
        measures use.
    horizons_au
        Horizons of the free rollout, each a whole number of intervals inside the run.

    Returns
    -------
    summary
        `response`, `baselines`, `timescales` and `diversity`: the summaries of the four
        parts. `wall_time_s`: seconds per part, each including its own reading of the
        archives, and the total. `threads`: the thread settings of the environment.
    arrays
        The arrays of each part under the same four names.
    """
    common = {"sector": sector, "splits": splits, "families": families}
    summary: dict = {}
    arrays: dict = {}
    wall: dict[str, float] = {}

    def run(name: str, part: Callable[[], tuple[dict, dict]]) -> None:
        started = time.perf_counter()
        summary[name], arrays[name] = part()
        wall[name] = time.perf_counter() - started
        log.info("%s: %.1f s", name, wall[name])

    # The response comes first: it measures the floor the other three parts use.
    run("response", lambda: response_magnitudes(run_dirs, table_path, central_points=central_points,
                                                **common))
    floor = summary["response"]["floor"]
    run("baselines", lambda: baseline_forecasts(run_dirs, table_path, central_points=central_points,
                                                horizons_au=horizons_au, floor=floor, **common))
    run("timescales", lambda: timescales(run_dirs, table_path, gaps=gaps, floor=floor, **common))
    run("diversity", lambda: effective_diversity(run_dirs, table_path, floor=floor,
                                                 central_points=central_points, **common))
    wall["total"] = sum(wall.values())
    summary = {"selection": summary["response"]["selection"], **summary, "wall_time_s": wall,
               "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES}}
    return summary, arrays


def _count(value: object, name: str) -> int:
    """Return `value` as an int, refusing floats and booleans that would count by accident."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return int(value)
