"""Grouping, split assignment and leak checks for E001, from section 6 of brief.md.

The claims of the project are about unfamiliar systems, so a split is only worth what
separates its parts. Three layers keep them apart here.

1. `group_key` identifies an analytic static potential up to an additive constant and
   reflection. Every family with the same key goes to the same split.
2. `assign_splits` assigns whole groups, never trajectories or windows.
3. `leak_report` compares what was actually stored. IDs and file hashes catch bookkeeping
   faults. They cannot catch a system that was generated twice, because solver output never
   repeats bit for bit and a second copy has a new hash. The initial density does catch it:
   for a nondegenerate ground state at fixed interaction and particle number it identifies
   the static potential up to a constant (Hohenberg and Kohn), so two systems whose initial
   densities agree directly or after reflection are one system.

Hartree atomic units: depths in hartree, positions and widths in bohr, densities in bohr^-1.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

import schema
from distance import density_distance

log = logging.getLogger("e001.families")

CLASS_ORDER = ("single", "symmetric", "asymmetric")
SPLITS = ("train", "validation", "test")
PILOT = "pilot"

# Well parameters are compared after rounding to this many decimals, so that -1.6 and a
# -1.6000000000000001 produced by arithmetic share a key. Potentials that differ by less than
# this in every parameter and still round apart are left to the density comparison.
KEY_DECIMALS = 9
# Largest |x[i] + x[G-1-i]| in bohr for a grid to count as symmetric about zero.
GRID_SYMMETRY_ATOL_BOHR = 1e-9


def group_key(wells: Sequence[tuple[float, float, float]]) -> str:
    """Return a key for v0(x) = -sum_r A_r exp(-(x - c_r)^2 / (2 w_r^2)), up to reflection.

    `wells` are (depth A in hartree, centre c in bohr, width w in bohr) triples. Two lists get
    the same key when they describe the same function of x or functions that are mirror
    images under x -> -x: the order of the wells does not matter, wells with the same centre
    and width are merged by adding their depths, and a well of zero depth is dropped. An
    additive constant cannot be written as a well, so it never enters the key.

    The key is readable: `g1:` followed by `depth@centre~width` for each well, joined by `|`,
    for whichever of the potential and its mirror image sorts first.
    """
    depths: dict[tuple[float, float], list[float]] = {}
    for depth, centre, width in wells:
        depth, centre, width = float(depth), float(centre), float(width)
        if not all(math.isfinite(value) for value in (depth, centre, width)) or width <= 0:
            raise ValueError(f"Not a well (depth, centre, width > 0): {(depth, centre, width)}")
        depths.setdefault((_rounded(centre), _rounded(width)), []).append(depth)
    # fsum makes the merged depth independent of the order in which the wells were listed.
    merged = [(centre, width, _rounded(math.fsum(parts)))
              for (centre, width), parts in depths.items()]
    direct = sorted(well for well in merged if well[2] != 0.0)
    mirror = sorted((_rounded(-centre), width, depth) for centre, width, depth in direct)
    if not direct:
        return "g1:flat"
    return "g1:" + "|".join(f"{depth!r}@{centre!r}~{width!r}"
                            for centre, width, depth in min(direct, mirror))


def assign_splits(family_ids_by_class: Mapping[str, Sequence[str]], *,
                  group_of: Mapping[str, str] | None = None,
                  counts: tuple[int, int, int] = (56, 12, 12),
                  seed: int = 20261214) -> dict[str, str]:
    """Assign every family to train, validation or test, keeping groups together.

    The procedure, which another implementation can reproduce exactly:

    1. Create one generator, `np.random.Generator(np.random.PCG64(seed))`.
    2. Take the classes in the order single, symmetric, asymmetric. For each class sort its
       family IDs as Python sorts strings (by code point, so "S10" comes before "S2") and
       call `generator.permutation(n)` once, with n the number of families in the class as
       an integer. Nothing else is ever drawn, so the generator is consumed by exactly three
       calls in that order.
    3. Position p of the permuted order holds the family `sorted_ids[permutation[p]]`.
       Without groups, the first `counts[0]` positions are train, the next `counts[1]`
       validation and the last `counts[2]` test.
    4. With groups, the families of the class that share a group key form a unit. Units
       whose group was placed by an earlier class go to that split first. The remaining
       units are taken in the order in which their first member appears in the permuted
       order, and each goes whole to the first of train, validation, test that still has
       room for all of it. With no shared keys this is step 3.

    Parameters
    ----------
    family_ids_by_class
        The family IDs of each of the three classes. Each class must hold `sum(counts)` IDs.
    group_of
        Family ID -> `group_key`. None means no two families share a group. When given it
        must cover every family, because a family without a key cannot be shown to be alone.
    counts
        Families per class in train, validation and test.
    seed
        Seed of the one generator.

    Raises ValueError when a class has the wrong number of families, an ID is malformed or
    repeated, a family has no group key, or the counts cannot be met without dividing a
    group. The last is a question for the brief's replacement rule and is never settled here.

    NumPy does not promise that `Generator.permutation` returns the same stream in every
    release. The saved assignment is the record. This function reproduces it only under the
    NumPy version the manifest names.
    """
    _check_classes(family_ids_by_class)
    if len(counts) != len(SPLITS) or any(int(count) != count or count < 0 for count in counts):
        raise ValueError(f"counts must be three non-negative integers, got {counts}")
    families = [family for name in CLASS_ORDER for family in family_ids_by_class[name]]
    if group_of is None:
        group_of = {family: family for family in families}
    unkeyed = sorted(family for family in families if family not in group_of)
    if unkeyed:
        raise ValueError(f"Families without a group key: {unkeyed}")

    generator = np.random.Generator(np.random.PCG64(seed))
    split_of_group: dict[str, str] = {}
    assignment: dict[str, str] = {}
    for name in CLASS_ORDER:
        ids = sorted(family_ids_by_class[name])
        if len(ids) != sum(counts):
            raise ValueError(f"Class {name!r} has {len(ids)} families, expected {sum(counts)}")
        order = [ids[index] for index in generator.permutation(len(ids))]
        units: dict[str, list[str]] = {}
        for family in order:
            units.setdefault(group_of[family], []).append(family)

        room = dict(zip(SPLITS, counts))
        inherited = [group for group in units if group in split_of_group]
        for group in inherited + [group for group in units if group not in split_of_group]:
            members = units[group]
            if group in split_of_group:
                split = split_of_group[group]
            else:
                split = next((split for split in SPLITS if room[split] >= len(members)), None)
            if split is None or room[split] < len(members):
                raise ValueError(f"Class {name!r}: no split has room for the group of {members}. "
                                 f"The counts {counts} cannot be met with groups kept together")
            split_of_group[group] = split
            room[split] -= len(members)
            for family in members:
                assignment[family] = split
    return assignment


def dry_pilot_partition(family_ids_by_class: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """Return the pilot's dry partition: rows 1 and 2 of each class train, 3 validation, 4 test.

    Rows are taken in the order given, which is the order of the pilot table. This exercises
    the split code and nothing more. Every pilot family is a development case and none is an
    unseen benchmark.
    """
    _check_classes(family_ids_by_class)
    rows = ("train", "train", "validation", "test")
    partition = {}
    for name in CLASS_ORDER:
        ids = list(family_ids_by_class[name])
        if len(ids) != len(rows):
            raise ValueError(f"Class {name!r} has {len(ids)} pilot families, expected {len(rows)}")
        partition.update(zip(ids, rows))
    return partition


def mirror_distance(a: np.ndarray, b: np.ndarray, dx_bohr: float, n_electrons: int) -> float:
    """Return the smaller of D(a, b) and D(a, reversed b), with D from `distance.py`.

    `a` and `b` are densities in bohr^-1 on the same grid, shape (G,). Reversing the array is
    the reflection x -> -x only on a grid that is symmetric about zero, which the caller
    must ensure.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"Need two densities on one grid, got shapes {a.shape} and {b.shape}")
    distances, _ = _mirror_distances(a, b, dx_bohr, n_electrons)
    return float(distances)


def leak_report(entries: Sequence[Mapping], *, duplicate_tol: float = 1e-6,
                review_tol: float = 1e-3) -> dict:
    """Report every way the stored systems of different splits could be the same system.

    Parameters
    ----------
    entries
        One mapping per stored trajectory or system, with `family_id`, `system_id`,
        `sector`, `split` (one of `SPLITS`, or None for a pilot family outside every split),
        `file_sha256`, `group`, `x` (grid in bohr, shape (G,)) and `n0` (initial density in
        bohr^-1, shape (G,)). `pilot: True` marks a pilot family.
    duplicate_tol, review_tol
        A pair with D <= duplicate_tol is a duplicate. A pair with
        duplicate_tol < D <= review_tol goes to manual review.

    What is compared
    ----------------
    Identifiers. A family ID, system ID, group key or file hash seen under more than one
    split is listed in `overlap` with the splits and the systems that carry it. For a family
    or a group this is the statement that its members fall in more than one split. The same
    is done between pilot and non-pilot entries, under the name "pilot".

    Content. Within each sector, the initial densities of every pair of systems from two
    different splits are compared with `mirror_distance`, and likewise every system of a
    split against every pilot system that is not itself in the comparison as a split member.
    Each system enters once per distinct initial density, however many entries carry it.
    This is the check that finds a regenerated duplicate under a new ID and a new hash.

    Initial densities on different grids are not compared. Two grids are the same when they
    have the same number of points and the same end points to 1e-9 bohr. `not_compared`
    counts the pairs this leaves out, so that a system which exists only on another grid is
    visible as an uncompared pair and not as a silent pass.

    Returns
    -------
    dict
        `ok` is True when there is no overlap, no duplicate and no grid that is asymmetric
        about zero. `review_required` is True when `review` is not empty. `comparisons` has
        one record per sector, pair of partitions and grid, with the number of pairs, the
        minimum distance and the pair that attains it. `duplicates` and `review` list pairs
        with their distance and whether the smaller distance was the mirrored one.
    """
    if not 0 <= duplicate_tol <= review_tol:
        raise ValueError("Need 0 <= duplicate_tol <= review_tol")
    systems = [_System(entry) for entry in entries]

    overlap = []
    for kind in ("family_id", "system_id", "group", "file_sha256"):
        carriers: dict[str, list[_System]] = {}
        for system in systems:
            carriers.setdefault(getattr(system, kind), []).append(system)
        for value, members in sorted(carriers.items()):
            partitions = sorted({member.split for member in members if member.split is not None})
            if {member.pilot for member in members} == {True, False}:
                partitions.append(PILOT)
            if len(partitions) > 1:
                overlap.append({"kind": kind, "value": value, "partitions": partitions,
                                "system_ids": sorted({member.system_id for member in members})})

    asymmetric_grids = sorted({
        system.system_id for system in systems
        if np.abs(system.x + system.x[::-1]).max() > GRID_SYMMETRY_ATOL_BOHR})

    comparisons, duplicates, review = [], [], []
    n_not_compared = 0
    for sector in sorted({system.sector for system in systems}):
        in_sector = [system for system in systems if system.sector == sector]
        pairs = [(a, b, [s for s in in_sector if s.split == a],
                  [s for s in in_sector if s.split == b]) for a, b in combinations(SPLITS, 2)]
        pairs += [(PILOT, split, [s for s in in_sector if s.pilot],
                   [s for s in in_sector if s.split == split and not s.pilot]) for split in SPLITS]
        for label_a, label_b, side_a, side_b in pairs:
            side_a, side_b = _distinct(side_a), _distinct(side_b)
            grids = sorted({system.grid for system in side_a} & {system.grid for system in side_b})
            n_compared = 0
            for grid in grids:
                on_a = [system for system in side_a if system.grid == grid]
                on_b = [system for system in side_b if system.grid == grid]
                n_compared += len(on_a) * len(on_b)
                record, close = _compare(on_a, on_b, label_a, label_b, sector, review_tol)
                comparisons.append(record)
                duplicates += [pair for pair in close if pair["distance"] <= duplicate_tol]
                review += [pair for pair in close if pair["distance"] > duplicate_tol]
            n_not_compared += len(side_a) * len(side_b) - n_compared

    report = {
        "ok": not overlap and not duplicates and not asymmetric_grids,
        "review_required": bool(review),
        "duplicate_tol": duplicate_tol, "review_tol": review_tol,
        "n_entries": len(systems),
        "overlap": overlap,
        "comparisons": comparisons,
        "duplicates": duplicates,
        "review": review,
        "not_compared": {
            "n_pairs": n_not_compared,
            "reason": "Initial densities on different grids are not compared.",
        },
        "asymmetric_grids": asymmetric_grids,
    }
    log.info("Leak report: %d entries, %d overlaps, %d duplicates, %d for review, %d pairs not "
             "compared", len(systems), len(overlap), len(duplicates), len(review), n_not_compared)
    return report


class _System:
    """One entry of `leak_report`, with its grid key and a digest of its initial density."""

    def __init__(self, entry: Mapping) -> None:
        self.family_id = str(entry["family_id"])
        self.system_id = str(entry["system_id"])
        self.sector = str(entry["sector"])
        self.group = str(entry["group"])
        self.file_sha256 = str(entry["file_sha256"])
        self.pilot = bool(entry.get("pilot", False))
        self.split = entry["split"]
        if self.sector not in schema.N_ELECTRONS:
            raise ValueError(f"{self.system_id}: unknown sector {self.sector!r}")
        if self.split not in SPLITS and not (self.split is None and self.pilot):
            raise ValueError(f"{self.system_id}: split is {self.split!r}, expected one of "
                             f"{SPLITS}, or None for a pilot family")
        self.x = np.asarray(entry["x"], dtype=np.float64)
        self.n0 = np.asarray(entry["n0"], dtype=np.float64)
        if self.x.ndim != 1 or self.x.size < 2 or self.n0.shape != self.x.shape:
            raise ValueError(f"{self.system_id}: x and n0 must share one shape (G,) with G >= 2")
        if not (np.isfinite(self.x).all() and np.isfinite(self.n0).all()):
            raise ValueError(f"{self.system_id}: x and n0 must be finite")
        self.dx_bohr = float((self.x[-1] - self.x[0]) / (self.x.size - 1))
        self.grid = (self.x.size, round(float(self.x[0]), 9), round(float(self.x[-1]), 9))
        self.content = hashlib.sha256(self.n0.tobytes()).hexdigest()


def _distinct(systems: list[_System]) -> list[_System]:
    """Keep one entry per system and distinct initial density, in a fixed order.

    The seven drives of a system share one ground state, so their entries carry the same
    n0 and need one comparison. If the entries of one system ID carry different n0 arrays,
    each is kept, so that none can hide behind the first.
    """
    kept: dict[tuple, _System] = {}
    for system in systems:
        kept.setdefault((system.system_id, system.grid, system.content), system)
    return [kept[key] for key in sorted(kept)]


def _compare(on_a: list[_System], on_b: list[_System], label_a: str, label_b: str, sector: str,
             review_tol: float) -> tuple[dict, list[dict]]:
    """Compare all pairs across two partitions on one grid. Return the record and close pairs."""
    n_electrons = schema.N_ELECTRONS[sector]
    stack_a = np.stack([system.n0 for system in on_a])
    stack_b = np.stack([system.n0 for system in on_b])
    distances, mirrored = _mirror_distances(stack_a[:, None, :], stack_b[None, :, :],
                                            on_a[0].dx_bohr, n_electrons)

    def pair(i: int, j: int) -> dict:
        return {"sector": sector, "distance": float(distances[i, j]),
                "mirrored": bool(mirrored[i, j]),
                "a": {"partition": label_a, "family_id": on_a[i].family_id,
                      "system_id": on_a[i].system_id},
                "b": {"partition": label_b, "family_id": on_b[j].family_id,
                      "system_id": on_b[j].system_id}}

    i_min, j_min = np.unravel_index(np.argmin(distances), distances.shape)
    n_points, x_first_bohr, x_last_bohr = on_a[0].grid
    record = {"sector": sector, "partitions": [label_a, label_b], "n_points": n_points,
              "x_first_bohr": x_first_bohr, "x_last_bohr": x_last_bohr,
              "n_pairs": int(distances.size), "min_distance": float(distances[i_min, j_min]),
              "closest": pair(int(i_min), int(j_min))}
    close = [pair(int(i), int(j)) for i, j in zip(*np.nonzero(distances <= review_tol))]
    return record, close


def _mirror_distances(a: np.ndarray, b: np.ndarray, dx_bohr: float,
                      n_electrons: int) -> tuple[np.ndarray, np.ndarray]:
    """Return min(D(a, b), D(a, reversed b)) along the last axis and where the mirror won."""
    direct = density_distance(a, b, dx_bohr, n_electrons)
    reflected = density_distance(a, b[..., ::-1], dx_bohr, n_electrons)
    return np.minimum(direct, reflected), reflected < direct


def _check_classes(family_ids_by_class: Mapping[str, Sequence[str]]) -> None:
    if sorted(family_ids_by_class) != sorted(CLASS_ORDER):
        raise ValueError(f"Expected exactly the classes {CLASS_ORDER}, got "
                         f"{sorted(family_ids_by_class)}")
    families = [family for name in CLASS_ORDER for family in family_ids_by_class[name]]
    malformed = [family for family in families
                 if not isinstance(family, str) or schema.FAMILY_RE.fullmatch(family) is None]
    if malformed:
        raise ValueError(f"Invalid family IDs: {malformed}")
    repeated = sorted({family for family in families if families.count(family) > 1})
    if repeated:
        raise ValueError(f"Family IDs occur more than once: {repeated}")


def _rounded(value: float) -> float:
    """Round to KEY_DECIMALS. Adding 0.0 turns a negative zero into a positive one."""
    return round(value, KEY_DECIMALS) + 0.0
