"""Count the repeated training examples of the proposed eight-frame scheme, for E001.

The scheme of pages 7 to 9 of vizualisation/LQM-Architecture.pdf trains on every start k of
every trajectory at stride one. One example is

    the `history` input pairs (n[j], u[j]) for j = k - history + 1 ... k, with (n[0], 0)
    before frame 0, and the `n_targets` targets n[k + 1] ... n[k + n_targets].

Eight targets are one forward pass. Nine are the full pair of page 9, whose second pass
starts one frame later. Every example here is built by `windows.window` and `windows.target`,
the builders the training side uses, so this definition cannot drift from that one.

Many of these examples say the same thing twice. An undriven trajectory repeats one example
throughout. A B drive and its T drive are the same trajectory until the second pulse. On a
static potential that is symmetric about the grid centre, the trajectory of the opposite tilt
is the mirror image. This module counts them from the stored arrays, without being told
which drive is which.

When two examples are the same
------------------------------
Example a repeats example b when

- each of the `history + n_targets` density frames of a lies within `tolerance` of the same
  frame of b, in the distance D(a, b) = dx sum |a - b| / (2 N) of distance.py, and
- the `history` drive rows of a equal those of b element for element (-0.0 equals 0.0).

Only examples of one static system are compared: one family and sector on one grid and time
grid. A second copy of a system under another family ID is the business of
`families.leak_report`, which compares initial densities across families.

The tolerance, 1e-6, is the level at which brief.md calls two densities the same: a zero
drive against its initial density, a B drive against its T drive through frame q, a tilt
against the reversed opposite tilt, a duplicate in the leak checks and the agreement with the
independent route are all held to D <= 1e-6. Every relation the checker has certified is
therefore counted here by construction. A drive that differs in one interval moves the next
frame by about dt^2 F TV(n) / (4 N), with F the tilt and TV(n) the total variation of the
density, which is near 1e-5 for the weakest pilot tilt. The tolerance has to stay below that,
or the example that first sees the second pulse would be counted as shared.

Order, leaders and kinds
------------------------
Agreement within a tolerance is not transitive, so the count needs an order. Systems are
taken in sorted order. Within a system the trajectories follow `DRIVE_ORDER`, then any other
drive by ID, and the starts ascend. An example is compared only with the leaders before it,
the examples that repeated nothing, and takes the first that matches. A chain of small steps
therefore cannot merge examples that differ from their leader by more than the tolerance.

    unique       repeats nothing before it
    within       repeats an earlier example of its own trajectory
    shared_past  repeats an example of another trajectory of its system and none of its own
    mirror       repeats nothing directly, and its reflection repeats an earlier example
                 that is itself neither a repeat nor a mirror image

Every example has exactly one kind. `within` and `shared_past` are identical model inputs.
`mirror` is the same physics seen in a mirror: a different input, and a repeat only for a
model that is trained with reflections or is told that the two are one. The order decides
which of two equal examples is called the repeat, for instance B of T and T- of T+.

Reflection
----------
The reflection is the reversal of the grid axis, applied to densities and drive rows alike.
It is x -> -x on a grid that is symmetric about zero, and it maps the box onto itself. It is
evaluated only for such a grid and only when the static potential is symmetric under it to
`V0_SYMMETRY_ATOL_HA`, because only then is the reflected trajectory a trajectory of the same
system.

A potential that is symmetric about another point c, such as a single well placed off
centre, has no mirror repeats. Its reflection about c is a reversal together with a shift of
2c / dx points. That moves the walls, changes the tilt F x by the uniform offset 2 F c, so
that no drive row is equal, and does not map patches of eight points onto patches. The pair
is still nearly one piece of physics until the walls are felt, so it is counted apart, as
`off_centre_mirror`: the unique examples whose density frames all lie within the tolerance of
the reflected frames, zero beyond the grid, of an earlier trajectory's example at the same
start. Drives are not compared there, and the number enters no other count.

Padded starts, the examples with at least one row before frame 0, are counted as `padded`.
They are not repeats in themselves. `padded_repeats` says how many of them are.

Cost
----
One call of `windows.window` and `n_targets` calls of `windows.target` per example, so the
time is linear in the number of trajectories. Each system is handled alone and holds
(examples in the system) x (history + n_targets) x G float64 values at a time. Arrays `n` and
`u` are read from a mapping only while its system is being counted.

Hartree atomic units: densities in bohr^-1, drives and potentials in hartree, positions in
bohr, times in a.u. G is the number of grid points and K the number of intervals.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np

import families
import schema
import windows
from distance import density_distance

log = logging.getLogger("e001.repeats")

SUMMARY_VERSION = "lqm-e001-repeats-v1"
HISTORY = 8
N_TARGETS = 8  # one forward pass. The full pair of two passes needs 9.
# Largest D, on every frame, for two examples to count as one. See the module docstring.
TOLERANCE = 1e-6
# Largest |v0[i] - v0[mirror of i]| in hartree for a static potential to count as symmetric.
V0_SYMMETRY_ATOL_HA = 1e-9
# The drives of brief.md in the order of its table. Earlier drives lead, so a B drive is
# called the repeat of its T drive and the negative tilt the mirror image of the positive.
DRIVE_ORDER = ("Z", "T+", "T-", "B+", "B-", "L", "W")

KINDS = ("unique", "within", "shared_past", "mirror")
UNIQUE, WITHIN, SHARED_PAST, MIRROR = range(4)
UNCLASSIFIED = "unclassified"

_COUNT_KEYS = ("trajectories", "examples", "padded", "unique", "within", "shared_past", "mirror",
               "repeats", "direct_repeats", "padded_repeats", "off_centre_mirror")
# Exact comparisons are made on this many candidate leaders at a time.
_CHUNK = 64


class Examples(NamedTuple):
    """Every training example of one trajectory, in ascending order of its start.

    starts
        The interval k of each example, shape (E,).
    frames
        Densities in bohr^-1, shape (E, history + n_targets, G): the `history` input frames,
        oldest first, then the targets n[k + 1] ... n[k + n_targets].
    drives
        Drive rows of the inputs in hartree, shape (E, history, G), oldest first.
    n_padded
        Number of input rows before frame 0, shape (E,).
    """

    starts: np.ndarray
    frames: np.ndarray
    drives: np.ndarray
    n_padded: np.ndarray


def examples(n: np.ndarray, u: np.ndarray, *, dt_au: float, history: int = HISTORY,
             n_targets: int = N_TARGETS) -> Examples:
    """Build every example of one trajectory from `windows.window` and `windows.target`.

    Parameters
    ----------
    n
        Densities in bohr^-1, shape (K + 1, G).
    u
        Drive per interval in hartree, shape (K, G).
    dt_au
        Time step in a.u.
    history, n_targets
        Input pairs and target frames per example.

    The starts are `windows.valid_intervals(K, history, n_targets)` with the stationary
    start: k = 0 ... K - n_targets. A trajectory shorter than `n_targets` has no example.
    """
    n, u = np.asarray(n, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if n.ndim != 2 or u.ndim != 2 or n.shape != (u.shape[0] + 1, u.shape[1]):
        raise ValueError(f"Need n of shape (K + 1, G) and u of shape (K, G), got {n.shape} and "
                         f"{u.shape}")
    starts = windows.valid_intervals(u.shape[0], history, n_targets)
    frames = np.empty((len(starts), history + n_targets, n.shape[1]))
    drives = np.empty((len(starts), history, n.shape[1]))
    n_padded = np.empty(len(starts), dtype=np.int64)
    for row, k in enumerate(starts):
        window = windows.window(n, u, k, history, dt_au=dt_au)
        frames[row, :history] = window.n_in
        drives[row] = window.u_in
        n_padded[row] = window.n_padded
        for horizon in range(1, n_targets + 1):
            frames[row, history + horizon - 1] = windows.target(n, k, horizon)
    return Examples(np.asarray(starts, dtype=np.int64), frames, drives, n_padded)


def classify(trajectories: Mapping[str, Mapping], *, history: int = HISTORY,
             n_targets: int = N_TARGETS, tolerance: float = TOLERANCE) -> dict:
    """Give every example of every trajectory its kind. See the module docstring.

    Parameters
    ----------
    trajectories
        Trajectory ID -> mapping with the schema's keys `n`, `u`, `x`, `t`, `v0`, `sector`,
        `family_id` and `drive_id`, for example an open archive. Other keys are not read.
    history, n_targets
        Input pairs and target frames per example.
    tolerance
        Largest D on every frame for two examples to count as one.

    Returns
    -------
    dict
        `trajectories`: trajectory ID -> `system` (label), `family_id`, `sector`, `drive_id`,
        and four arrays over the examples in ascending order of start: `starts`, `n_padded`,
        `kind` (int8 indices into `KINDS`) and `off_centre_mirror` (bool).
        `systems`: label -> `family_id`, `sector`, `n_points`, `n_intervals`, `dx_bohr`,
        `dt_au`, `trajectory_ids` in the order they were taken, `reflection` ("centre",
        "off_centre", "none" or "not evaluated") and `axis_bohr`, the position of the
        mirror axis, or None.

    A sampler can weight by `kind`. The result is the same for any order of the mapping.
    """
    history, n_targets = int(history), int(n_targets)
    if history < 1 or n_targets < 1:
        raise ValueError("history and n_targets must each be at least 1")
    if not 0 <= tolerance < np.inf:
        raise ValueError(f"tolerance must be finite and not negative, got {tolerance}")

    by_system: dict[tuple, list[_Member]] = {}
    for trajectory_id in sorted(trajectories):
        member = _member(trajectory_id, trajectories[trajectory_id])
        by_system.setdefault(member.system, []).append(member)

    result: dict = {"trajectories": {}, "systems": {}}
    for system in sorted(by_system):
        members = sorted(by_system[system], key=_order)
        label = _label(members[0])
        if label in result["systems"]:
            raise ValueError(f"Two systems share the label {label!r}")
        reference = members[0]
        for member in members[1:]:
            if not np.array_equal(member.v0, reference.v0):
                raise ValueError(f"System {label} carries two different v0 arrays, in "
                                 f"{reference.trajectory_id} and {member.trajectory_id}")
        reflection, axis_sum = _reflection(reference.x, reference.v0)
        labels = _classify_system(members, trajectories, reflection, axis_sum, history, n_targets,
                                  tolerance)
        axis_bohr = None if axis_sum is None else float(
            reference.x[0] + 0.5 * axis_sum * reference.dx_bohr) + 0.0
        result["systems"][label] = {
            "family_id": reference.family_id, "sector": reference.sector,
            "n_points": int(reference.x.size), "n_intervals": reference.n_intervals,
            "dx_bohr": reference.dx_bohr, "dt_au": reference.dt_au,
            "trajectory_ids": [member.trajectory_id for member in members],
            "reflection": reflection, "axis_bohr": axis_bohr,
        }
        for member, found in zip(members, labels):
            result["trajectories"][member.trajectory_id] = {
                "system": label, "family_id": member.family_id, "sector": member.sector,
                "drive_id": member.drive_id, **found}
    return result


def summarise(trajectories: Mapping[str, Mapping], *,
              class_of: Mapping[str, str] | None = None, history: int = HISTORY,
              n_targets: int = N_TARGETS, tolerance: float = TOLERANCE) -> dict:
    """Count the repeated examples of a set of trajectories. The entry point for a report.

    Parameters
    ----------
    trajectories
        Trajectory ID -> mapping with the schema's keys `n`, `u`, `x`, `t`, `v0`, `sector`,
        `family_id` and `drive_id`.
    class_of
        Family ID -> class of its static potential, such as "single". The archives do not
        hold the class. Without this argument every family is counted under "unclassified".
        When it is given it must cover every family.
    history, n_targets, tolerance
        As in `classify`. Use `n_targets=9` for the full pair of two forward passes.

    Returns
    -------
    dict
        Plain JSON data. `total`, and the entries of `by_sector`, `by_class`, `by_drive`,
        `by_class_sector_drive` (a list, with `class`, `sector` and `drive_id` beside the
        counts) and `by_trajectory`, each hold

        trajectories, examples
            How many were counted.
        padded
            Examples with at least one input row before frame 0. Not repeats in themselves.
        unique, within, shared_past, mirror
            Examples of each kind. They add up to `examples`.
        repeats
            `within + shared_past + mirror`.
        direct_repeats
            `within + shared_past`, the examples whose model input is that of another.
        padded_repeats
            Padded examples that are not unique.
        off_centre_mirror
            Unique examples that are mirror images about an axis off the grid centre, in
            density only. Not a repeat and part of no other count.

        `unique` is the number of examples that would remain if every repeat were dropped,
        and it depends on the order only at the margin of the tolerance. Which group a repeat
        is counted under does depend on the order: see the module docstring. `definition`
        states the rule and its parameters, and `systems` is that of `classify`.
    """
    found = classify(trajectories, history=history, n_targets=n_targets, tolerance=tolerance)
    if class_of is not None:
        missing = sorted({record["family_id"] for record in found["trajectories"].values()}
                         - set(class_of))
        if missing:
            raise ValueError(f"Families without a class: {missing}")

    total = _zero()
    by_sector: dict[str, dict] = {}
    by_class: dict[str, dict] = {}
    by_drive: dict[str, dict] = {}
    by_cell: dict[tuple[str, str, str], dict] = {}
    by_trajectory: dict[str, dict] = {}
    for trajectory_id, record in found["trajectories"].items():
        kind, padded = record["kind"], record["n_padded"] > 0
        counts = _zero()
        counts.update({"trajectories": 1, "examples": int(kind.size), "padded": int(padded.sum()),
                       "padded_repeats": int((padded & (kind != UNIQUE)).sum()),
                       "off_centre_mirror": int(record["off_centre_mirror"].sum())})
        counts.update({name: int((kind == code).sum()) for code, name in enumerate(KINDS)})
        counts["direct_repeats"] = counts["within"] + counts["shared_past"]
        counts["repeats"] = counts["direct_repeats"] + counts["mirror"]

        family_class = UNCLASSIFIED if class_of is None else str(class_of[record["family_id"]])
        sector, drive_id = record["sector"], record["drive_id"]
        by_trajectory[trajectory_id] = {
            "system": record["system"], "family_id": record["family_id"], "class": family_class,
            "sector": sector, "drive_id": drive_id, **counts}
        for group in (total, by_sector.setdefault(sector, _zero()),
                      by_class.setdefault(family_class, _zero()),
                      by_drive.setdefault(drive_id, _zero()),
                      by_cell.setdefault((family_class, sector, drive_id), _zero())):
            for key in _COUNT_KEYS:
                group[key] += counts[key]

    drive_rank = {drive_id: _drive_rank(drive_id) for drive_id in by_drive}
    summary = {
        "summary_version": SUMMARY_VERSION,
        "definition": {
            "history": history, "n_targets": n_targets, "tolerance": float(tolerance),
            "distance": "D(a, b) = dx * sum |a - b| / (2 N), on every one of the "
                        "history + n_targets density frames",
            "drive": "the history drive rows equal element for element, -0.0 equal to 0.0",
            "scope": "examples of one static system: one family and sector on one grid and "
                     "time grid",
            "order": "systems sorted; within a system the drives of drive_order, then any "
                     "other by ID; starts ascending; an example is compared with the earlier "
                     "leaders only",
            "drive_order": list(DRIVE_ORDER),
            "kinds": {
                "unique": "repeats nothing before it",
                "within": "repeats an earlier example of its own trajectory",
                "shared_past": "repeats an example of another trajectory of its system and "
                               "none of its own",
                "mirror": "repeats nothing directly, and its reflection about the grid "
                          "centre repeats an earlier example, on a static potential that is "
                          "symmetric about the grid centre",
            },
            "off_centre_mirror": "unique examples whose density frames equal the reflected "
                                 "frames of an earlier trajectory's example at the same "
                                 "start, about an axis off the grid centre. Drives are not "
                                 "compared. Not a repeat",
            "v0_symmetry_atol_ha": V0_SYMMETRY_ATOL_HA,
        },
        "n_trajectories": total["trajectories"],
        "n_systems": len(found["systems"]),
        "total": total,
        "by_sector": {sector: by_sector[sector] for sector in sorted(by_sector)},
        "by_class": {name: by_class[name] for name in sorted(by_class)},
        "by_drive": {drive_id: by_drive[drive_id]
                     for drive_id in sorted(by_drive, key=drive_rank.get)},
        "by_class_sector_drive": [
            {"class": name, "sector": sector, "drive_id": drive_id,
             **by_cell[(name, sector, drive_id)]}
            for name, sector, drive_id in sorted(
                by_cell, key=lambda cell: (cell[0], cell[1], drive_rank[cell[2]]))],
        "by_trajectory": {trajectory_id: by_trajectory[trajectory_id]
                          for trajectory_id in sorted(by_trajectory)},
        "systems": found["systems"],
    }
    log.info("Repeats in %d trajectories of %d systems: %d examples, %d unique, %d within, "
             "%d shared past, %d mirror", total["trajectories"], len(found["systems"]),
             total["examples"], total["unique"], total["within"], total["shared_past"],
             total["mirror"])
    return summary


class _Member(NamedTuple):
    """One trajectory with what places it in a system. `n` and `u` are read later."""

    trajectory_id: str
    family_id: str
    sector: str
    drive_id: str
    x: np.ndarray
    v0: np.ndarray
    n_intervals: int
    dx_bohr: float
    dt_au: float
    system: tuple


def _member(trajectory_id: str, trajectory: Mapping) -> _Member:
    family_id, sector = str(trajectory["family_id"]), str(trajectory["sector"])
    drive_id = str(trajectory["drive_id"])
    if sector not in schema.N_ELECTRONS:
        raise ValueError(f"{trajectory_id}: unknown sector {sector!r}")
    x = np.asarray(trajectory["x"], dtype=np.float64)
    t = np.asarray(trajectory["t"], dtype=np.float64)
    v0 = np.asarray(trajectory["v0"], dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or t.ndim != 1 or t.size < 2 or v0.shape != x.shape:
        raise ValueError(f"{trajectory_id}: need x and v0 of shape (G,) with G >= 2 and t of "
                         f"shape (K + 1,) with K >= 1")
    if not (np.isfinite(x).all() and np.isfinite(t).all() and np.isfinite(v0).all()):
        raise ValueError(f"{trajectory_id}: x, t and v0 must be finite")
    dx_bohr = float((x[-1] - x[0]) / (x.size - 1))
    dt_au = float((t[-1] - t[0]) / (t.size - 1))
    if dx_bohr <= 0 or dt_au <= 0:
        raise ValueError(f"{trajectory_id}: x and t must increase")
    system = (family_id, sector, int(x.size), int(t.size - 1), round(float(x[0]), 9),
              round(float(x[-1]), 9), round(dt_au, 12))
    return _Member(trajectory_id, family_id, sector, drive_id, x, v0, int(t.size - 1), dx_bohr,
                   dt_au, system)


def _label(member: _Member) -> str:
    return (f"{member.family_id}.{member.sector} G={member.x.size} K={member.n_intervals} "
            f"dx={member.dx_bohr:.6g} dt={member.dt_au:.6g}")


def _drive_rank(drive_id: str) -> tuple[int, str]:
    rank = DRIVE_ORDER.index(drive_id) if drive_id in DRIVE_ORDER else len(DRIVE_ORDER)
    return rank, drive_id


def _order(member: _Member) -> tuple:
    return _drive_rank(member.drive_id) + (member.trajectory_id,)


def _zero() -> dict[str, int]:
    return dict.fromkeys(_COUNT_KEYS, 0)


def _reflect(values: np.ndarray, axis_sum: int) -> np.ndarray:
    """Return `values` reflected along its last axis: out[i] = values[axis_sum - i], else 0.

    `axis_sum = G - 1` is the plain reversal. Any other value reflects about an axis that is
    (axis_sum - G + 1) / 2 points off the grid centre, and what falls outside the grid is
    zero.
    """
    n_points = values.shape[-1]
    source = axis_sum - np.arange(n_points)
    inside = (source >= 0) & (source < n_points)
    reflected = np.zeros_like(values)
    reflected[..., inside] = values[..., source[inside]]
    return reflected


def _reflection(x: np.ndarray, v0: np.ndarray) -> tuple[str, int | None]:
    """Say under which reflection of the grid the static potential is symmetric.

    Returns ("centre", G - 1), ("off_centre", axis_sum), ("none", None), or
    ("not evaluated", None) for a grid that is not symmetric about zero. An axis off the
    centre is recognised only when v0 vanishes, to the tolerance, wherever its mirror image
    falls outside the grid. Of several such axes the one nearest the centre is taken.
    """
    if np.abs(x + x[::-1]).max() > families.GRID_SYMMETRY_ATOL_BOHR:
        return "not evaluated", None
    centre = x.size - 1
    if np.abs(v0 - v0[::-1]).max() <= V0_SYMMETRY_ATOL_HA:
        return "centre", centre
    for offset in range(1, centre):
        for axis_sum in (centre - offset, centre + offset):
            if np.abs(v0 - _reflect(v0, axis_sum)).max() <= V0_SYMMETRY_ATOL_HA:
                return "off_centre", axis_sum
    return "none", None


class _Leaders:
    """The leaders of one system that share one set of drive rows, in the order they arrived.

    `signature` holds two weighted sums of each leader's newest input frame. They cannot
    differ by more than 2 N D between two frames a distance D apart, so comparing them first
    discards nearly every leader without touching its frames.
    """

    def __init__(self, capacity: int) -> None:
        self.index = np.empty(capacity, dtype=np.int64)
        self.signature = np.empty((capacity, 2))
        self.physical = np.empty(capacity, dtype=bool)
        self.size = 0

    def add(self, example: int, signature: np.ndarray, physical: bool) -> None:
        self.index[self.size] = example
        self.signature[self.size] = signature
        self.physical[self.size] = physical
        self.size += 1


def _classify_system(members: list[_Member], trajectories: Mapping[str, Mapping],
                     reflection: str, axis_sum: int | None, history: int, n_targets: int,
                     tolerance: float) -> list[dict]:
    """Label the examples of one system. Returns one dict of arrays per member, in order."""
    reference = members[0]
    n_electrons = schema.N_ELECTRONS[reference.sector]
    dx_bohr, n_points = reference.dx_bohr, reference.x.size
    n_each = len(windows.valid_intervals(reference.n_intervals, history, n_targets))
    n_examples = n_each * len(members)

    frames = np.empty((n_examples, history + n_targets, n_points))
    starts = np.empty(n_examples, dtype=np.int64)
    n_padded = np.empty(n_examples, dtype=np.int64)
    key = np.empty(n_examples, dtype=np.int64)
    mirror_key = np.full(n_examples, -1, dtype=np.int64)
    key_ids: dict[bytes, int] = {}
    mirror_bytes: list[bytes] = []
    for position, member in enumerate(members):
        n = np.asarray(trajectories[member.trajectory_id]["n"], dtype=np.float64)
        u = np.asarray(trajectories[member.trajectory_id]["u"], dtype=np.float64)
        if n.shape != (member.n_intervals + 1, n_points) or u.shape != (member.n_intervals,
                                                                        n_points):
            raise ValueError(f"{member.trajectory_id}: n and u must have shapes (K + 1, G) and "
                             f"(K, G) for the K and G of t and x, got {n.shape} and {u.shape}")
        if not (np.isfinite(n).all() and np.isfinite(u).all()):
            raise ValueError(f"{member.trajectory_id}: n and u must be finite")
        built = examples(n, u, dt_au=member.dt_au, history=history, n_targets=n_targets)
        rows = slice(position * n_each, (position + 1) * n_each)
        frames[rows], starts[rows], n_padded[rows] = built.frames, built.starts, built.n_padded
        # Adding zero turns -0.0 into 0.0, so that equal drive rows have equal bytes.
        drives = built.drives + 0.0
        for row in range(n_each):
            key[rows.start + row] = key_ids.setdefault(drives[row].tobytes(), len(key_ids))
        if reflection == "centre":
            mirror_bytes.extend(np.ascontiguousarray(drives[row, :, ::-1]).tobytes()
                                for row in range(n_each))
    if reflection == "centre":
        # A reflected example can only repeat an example whose drive rows already exist.
        mirror_key[:] = [key_ids.get(data, -1) for data in mirror_bytes]
        del mirror_bytes

    # Two weights of modulus at most one: |sum w (a - b)| dx <= dx sum |a - b| = 2 N D(a, b).
    position_unit = np.linspace(-1.0, 1.0, n_points)
    weights = np.stack([position_unit, 1.0 - 2.0 * position_unit**2], axis=1)
    newest = frames[:, history - 1, :]
    signature = dx_bohr * (newest @ weights)
    mirror_signature = dx_bohr * (newest[:, ::-1] @ weights)
    bound = 2 * n_electrons * tolerance + 1e-12  # the margin covers rounding in the sums

    def first_match(leaders: _Leaders | None, wanted: np.ndarray, example_frames: np.ndarray,
                    physical_only: bool) -> int | None:
        if leaders is None or leaders.size == 0:
            return None
        size = leaders.size
        close = (np.abs(leaders.signature[:size] - wanted) <= bound).all(axis=1)
        if physical_only:
            close &= leaders.physical[:size]
        candidates = leaders.index[:size][close]
        for begin in range(0, candidates.size, _CHUNK):
            chunk = candidates[begin: begin + _CHUNK]
            distances = density_distance(frames[chunk], example_frames, dx_bohr, n_electrons)
            hits = np.nonzero(distances.max(axis=1) <= tolerance)[0]
            if hits.size:
                return int(chunk[hits[0]])
        return None

    capacity = np.bincount(key, minlength=len(key_ids))
    leaders_of: dict[int, _Leaders] = {}
    kind = np.empty(n_examples, dtype=np.int8)
    # For a leader: the member that most recently joined it, itself included.
    latest_member = np.full(n_examples, -1, dtype=np.int64)
    for example in range(n_examples):
        position = example // n_each
        own = leaders_of.get(int(key[example]))
        leader = first_match(own, signature[example], frames[example], False)
        if leader is not None:
            kind[example] = WITHIN if latest_member[leader] == position else SHARED_PAST
            latest_member[leader] = position
            continue
        mirrored = mirror_key[example] >= 0 and first_match(
            leaders_of.get(int(mirror_key[example])), mirror_signature[example],
            frames[example][:, ::-1], True) is not None
        kind[example] = MIRROR if mirrored else UNIQUE
        if own is None:
            own = leaders_of[int(key[example])] = _Leaders(int(capacity[key[example]]))
        own.add(example, signature[example], not mirrored)
        latest_member[example] = position

    off_centre = np.zeros(n_examples, dtype=bool)
    if reflection == "off_centre":
        for position in range(1, len(members)):
            rows = slice(position * n_each, (position + 1) * n_each)
            for earlier in range(position):
                other = _reflect(frames[earlier * n_each: (earlier + 1) * n_each], axis_sum)
                distances = density_distance(frames[rows], other, dx_bohr, n_electrons)
                off_centre[rows] |= distances.max(axis=1) <= tolerance
        off_centre &= kind == UNIQUE

    return [{"starts": starts[rows].copy(), "n_padded": n_padded[rows].copy(),
             "kind": kind[rows].copy(), "off_centre_mirror": off_centre[rows].copy()}
            for rows in (slice(position * n_each, (position + 1) * n_each)
                         for position in range(len(members)))]
