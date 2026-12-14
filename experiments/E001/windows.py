"""The one window builder of E001, from the window contract in section 6 of brief.md.

Training and the rollout both call `window`, so the two cannot drift apart. A window is the
raw history a forecaster sees when it predicts the density one interval ahead:

    For interval k, fetch `history` pairs (n[j], u[j]) for j = k - history + 1 ... k.
    For j < 0 use (n[0], 0). The target is n[k + 1]. Relative time is (j - k) dt.

Conventions
-----------
- `n[j]` is the density at frame j, the start of interval j. `u[j]` is the drive applied
  from frame j to frame j + 1. Row j of a window pairs the two. iDEA's own perturbation array
  is offset by one row from `u`; nothing here knows about it.
- The newest pair is (n[k], u[k]). The drive of the interval about to begin is an input,
  because the whole schedule is known. No density after frame k is, and no drive after
  interval k.
- A trajectory starts from rest in its ground state, so the history before frame 0 is n[0]
  with zero drive. That padding is true only for such a start. `n[0]` is always the
  trajectory's own initial density, never the first frame of a slice of it.
- Fields are returned raw and unscaled, so every input design can be built from one window.

Hartree atomic units: densities in bohr^-1, drives in hartree, times in a.u. G is the number
of grid points and K the number of intervals.
"""

from __future__ import annotations

import logging
import math
import operator
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

import schema

log = logging.getLogger("e001.windows")

TRAIN = "train"
# Fields `fit_scaling` knows how to pool. `v0` belongs to a system, `n` and `u` to a trajectory.
SCALED_FIELDS = ("n", "u", "v0")
PER_SYSTEM_FIELDS = ("v0",)


class Window(NamedTuple):
    """The inputs for interval k, oldest row first.

    n_in
        Densities n[j] in bohr^-1, shape (history, G). Rows with j < 0 hold n[0].
    u_in
        Drives u[j] in hartree, shape (history, G). Rows with j < 0 hold zero.
    relative_time_au
        (j - k) dt in a.u., shape (history,). Runs from -(history - 1) dt up to zero.
    n_padded
        Number of leading rows with j < 0, which is max(0, history - 1 - k).
    """

    n_in: np.ndarray
    u_in: np.ndarray
    relative_time_au: np.ndarray
    n_padded: int


def window(n: np.ndarray, u: np.ndarray, k: int, history: int = 8, *, dt_au: float) -> Window:
    """Return the window for interval k of one trajectory.

    Parameters
    ----------
    n
        Densities in bohr^-1, shape (frames, G) with at least frames 0 to k. It may be a full
        trajectory or a rollout in progress that ends at frame k. The result is the same,
        because nothing after frame k is read. `n[0]` must be the true initial density.
    u
        Drive per interval in hartree, shape (intervals, G) with at least rows 0 to k.
    k
        Interval index, 0 <= k < intervals. The newest input frame is n[k].
    history
        Number of (density, drive) pairs in the window.
    dt_au
        Time step in a.u.

    The arrays returned are new float64 arrays. Changing them does not change `n` or `u`.
    """
    k, history = _index(k, "k"), _index(history, "history")
    if history < 1:
        raise ValueError(f"history must be at least 1, got {history}")
    if not (math.isfinite(dt_au) and dt_au > 0):
        raise ValueError(f"dt_au must be positive and finite, got {dt_au}")
    n, u = np.asarray(n, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if n.ndim != 2 or u.ndim != 2 or n.shape[1] != u.shape[1]:
        raise ValueError(f"Need n of shape (frames, G) and u of shape (intervals, G), got "
                         f"{n.shape} and {u.shape}")
    if not 0 <= k < u.shape[0]:
        raise ValueError(f"Interval {k} has no drive row: u has {u.shape[0]} intervals")
    if k >= n.shape[0]:
        raise ValueError(f"Interval {k} needs frame {k}: n has {n.shape[0]} frames")

    # Cut the past off first. Whatever the indexing below does, it cannot reach frame k + 1.
    n_past, u_past = n[: k + 1], u[: k + 1]
    j = np.arange(k - history + 1, k + 1)
    exists = j >= 0
    n_in = n_past[np.where(exists, j, 0)]  # an index array copies, and j < 0 reads n[0]
    u_in = np.zeros((history, u.shape[1]))
    u_in[exists] = u_past[j[exists]]
    return Window(n_in, u_in, (j - k) * float(dt_au), int(history - exists.sum()))


def target(n: np.ndarray, k: int, horizon: int = 1) -> np.ndarray:
    """Return a copy of n[k + horizon], the density `horizon` steps after the newest input.

    Shape (G,), in bohr^-1. With the default horizon this is the contract's target n[k + 1].
    A rollout of H steps from window k is scored against `target(n, k, h)` for h = 1 ... H,
    and the last of them must exist, which is the rule k <= K - H. Asking for a frame beyond
    the trajectory raises instead of wrapping round or reading another trajectory.
    """
    k, horizon = _index(k, "k"), _index(horizon, "horizon")
    n = np.asarray(n, dtype=np.float64)
    if n.ndim != 2:
        raise ValueError(f"Need n of shape (frames, G), got {n.shape}")
    if k < 0 or horizon < 1 or k + horizon >= n.shape[0]:
        raise ValueError(f"No target {horizon} steps after frame {k}: n has {n.shape[0]} frames")
    return n[k + horizon].copy()


def valid_intervals(n_intervals: int, history: int = 8, horizon: int = 1, *,
                    stationary_start: bool = True) -> range:
    """Return the interval indices k of a K-interval trajectory that have inputs and a target.

    The last target frame k + horizon must exist, so k <= K - horizon. With a stationary
    start every k from 0 has inputs, the first history - 1 of them padded. Without it the
    first window made of exact frames only is k = history - 1.

    For K = 640 and one step this gives 640 windows with a stationary start and, for eight
    frames, 633 without it.
    """
    n_intervals, history = _index(n_intervals, "n_intervals"), _index(history, "history")
    horizon = _index(horizon, "horizon")
    if n_intervals < 1 or history < 1 or horizon < 1:
        raise ValueError("n_intervals, history and horizon must each be at least 1")
    first = 0 if stationary_start else history - 1
    return range(first, max(first, n_intervals - horizon + 1))


def census(u: np.ndarray, history: int = 8, horizon: int = 1, *, stationary_start: bool = True,
           shared_prefix_until: int | None = None) -> dict:
    """Count the windows of one drive array by kind, at stride 1.

    `u` has shape (K, G) in hartree. Row j is "on" when any of its elements is nonzero. The
    windows counted are those of `valid_intervals(K, history, horizon, stationary_start)`,
    and window k covers the rows max(0, k - history + 1) ... k.

    windows
        All of them.
    padded
        Windows with at least one row before frame 0: k < history - 1.
    driven
        Windows that cover at least one row that is on. The row of the interval about to
        begin, u[k], is part of the window.
    zero_drive
        Windows that cover no row that is on. `driven + zero_drive == windows`. For a
        zero drive every window is here.
    post_pulse
        The zero-drive windows whose oldest row lies after the last row that is on. Zero for
        a zero drive, which has no pulse to come after. Zero-drive windows that are not
        post-pulse lie before a pulse or between two.
    shared_prefix
        Only when `shared_prefix_until` is given as the brief's q, the first interval at
        which a B drive departs from its T drive. The two trajectories have the same drive
        rows before q and the same densities up to frame q, so window k and its targets up
        to k + horizon are the same example in both when k + horizon <= q. This is the count
        of such windows. Their inputs alone coincide for k <= q - 1.

    Padding and drive are independent labels: a padded window can be driven.
    """
    u = np.asarray(u)
    if u.ndim != 2:
        raise ValueError(f"Need u of shape (K, G), got {u.shape}")
    n_intervals = u.shape[0]
    ks = np.asarray(valid_intervals(n_intervals, history, horizon,
                                    stationary_start=stationary_start), dtype=np.int64)
    on = np.any(u != 0, axis=1)
    n_on_before = np.concatenate([[0], np.cumsum(on)])  # n_on_before[j] = rows on among 0 ... j-1
    oldest = np.maximum(ks - history + 1, 0)
    driven = n_on_before[ks + 1] > n_on_before[oldest]
    last_on = int(np.nonzero(on)[0][-1]) if on.any() else None
    counts = {
        "n_intervals": int(n_intervals), "history": int(history), "horizon": int(horizon),
        "stationary_start": bool(stationary_start),
        "windows": int(ks.size),
        "padded": int((ks < history - 1).sum()),
        "driven": int(driven.sum()),
        "zero_drive": int((~driven).sum()),
        "post_pulse": 0 if last_on is None else int((oldest > last_on).sum()),
    }
    if shared_prefix_until is not None:
        q = _index(shared_prefix_until, "shared_prefix_until")
        if not 0 <= q <= n_intervals:
            raise ValueError(f"shared_prefix_until must lie in 0 ... {n_intervals}, got {q}")
        counts["shared_prefix"] = int((ks + horizon <= q).sum())
    return counts


def fit_scaling(trajectories: Sequence[Mapping], split_of: Mapping[str, str],
                fields: Sequence[str] = ("n", "u", "v0")) -> dict:
    """Fit scaling statistics on training systems only, separately by field and sector.

    Parameters
    ----------
    trajectories
        Mappings with the schema's keys, for example open archives. Only `family_id`,
        `sector`, `system_id` and `trajectory_id` are read from a trajectory that is not in
        the training split. Its arrays are never touched.
    split_of
        Family ID -> split. A family that is missing raises, since a trajectory of unknown
        split can be neither used nor safely ignored.
    fields
        Any of `SCALED_FIELDS`.

    Statistics, for each sector and field, over every stored element with equal weight:
    `count`, `mean`, `std` (population), `rms`, `min` and `max`, with the field's `units`.

    - `rms` gives a scale that leaves zero at zero. That matters here: zero drive is the
      padded past and most of every trajectory, and a zero density change is the copy
      baseline, so both should stay exactly representable after scaling.
    - `mean` and `std` allow standardising instead. Which transform to use is the model
      side's choice; both come from the same training elements.
    - `min` and `max` bound what training saw, so an input outside that range at evaluation
      can be recognised as outside it.

    `n` and `u` are pooled over all frames and intervals of every training trajectory,
    including zero drives and the prefixes that a B and a T drive share, before any sampling
    weights. `v0` is pooled once per system, since the drives of one system share it.

    The result does not depend on the order of `trajectories`: sums are accumulated exactly
    with `math.fsum` over per-array partial sums.

    Returns
    -------
    dict
        `{"split": "train", "sectors": {sector: {"families": [...], "n_systems": int,
        "n_trajectories": int, "fields": {field: {...}}}}}`, as plain JSON data. A sector
        with no training trajectory is absent.
    """
    unknown = [field for field in fields if field not in SCALED_FIELDS]
    if unknown:
        raise ValueError(f"Cannot scale {unknown}. Known fields: {SCALED_FIELDS}")
    seen: set[str] = set()
    pools: dict[str, dict] = {}
    for trajectory in trajectories:
        family_id, sector = str(trajectory["family_id"]), str(trajectory["sector"])
        system_id, trajectory_id = str(trajectory["system_id"]), str(trajectory["trajectory_id"])
        if family_id not in split_of:
            raise ValueError(f"Family {family_id} of trajectory {trajectory_id} has no split")
        if trajectory_id in seen:
            raise ValueError(f"Trajectory {trajectory_id} was given twice")
        seen.add(trajectory_id)
        if split_of[family_id] != TRAIN:
            continue  # held-out arrays are not read at all

        pool = pools.setdefault(sector, {"families": set(), "systems": {}, "n_trajectories": 0,
                                         "moments": {field: _Moments() for field in fields}})
        pool["families"].add(family_id)
        pool["n_trajectories"] += 1
        static = pool["systems"].setdefault(system_id, {})
        for field in fields:
            values = np.asarray(trajectory[field], dtype=np.float64)
            if field not in PER_SYSTEM_FIELDS:
                pool["moments"][field].add(values)
            elif field not in static:
                static[field] = values.copy()
                pool["moments"][field].add(values)
            elif not np.array_equal(static[field], values):
                raise ValueError(f"System {system_id} carries two different {field} arrays")

    sectors = {}
    for sector, pool in sorted(pools.items()):
        sectors[sector] = {
            "families": sorted(pool["families"]),
            "n_systems": len(pool["systems"]),
            "n_trajectories": pool["n_trajectories"],
            "fields": {field: {**pool["moments"][field].summary(),
                               "units": schema.ARRAY_FIELDS[field].units} for field in fields},
        }
    log.info("Fitted scaling on %s", {sector: record["n_trajectories"]
                                      for sector, record in sectors.items()})
    return {"split": TRAIN, "sectors": sectors}


class _Moments:
    """Running count, sum, sum of squares and range of the elements of many arrays."""

    def __init__(self) -> None:
        self.count = 0
        self.sums: list[float] = []
        self.sums_of_squares: list[float] = []
        self.minimum = math.inf
        self.maximum = -math.inf

    def add(self, values: np.ndarray) -> None:
        if values.size == 0:
            return
        if not np.isfinite(values).all():
            raise ValueError("Cannot fit scaling statistics on non-finite values")
        self.count += values.size
        self.sums.append(float(values.sum()))
        self.sums_of_squares.append(float(np.square(values).sum()))
        self.minimum = min(self.minimum, float(values.min()))
        self.maximum = max(self.maximum, float(values.max()))

    def summary(self) -> dict:
        mean = math.fsum(self.sums) / self.count
        mean_square = math.fsum(self.sums_of_squares) / self.count
        return {"count": self.count, "mean": mean,
                "std": math.sqrt(max(mean_square - mean**2, 0.0)),
                "rms": math.sqrt(mean_square), "min": self.minimum, "max": self.maximum}


def _index(value: object, name: str) -> int:
    """Return `value` as an int, refusing floats and booleans that would index by accident."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
