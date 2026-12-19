"""The balanced sampler of E002b, from section 4 of brief.md. NumPy only.

An epoch is a balanced sample, drawn with replacement, of the paired starts of the training
trajectories. For every training family:

    each of the six driven trajectories, 128 pairs
        4   at rest                k = 0
        12  with a padded history  k = 1 ... 6
        16  approaching a switch   k >= 7 with a switch s such that k < s <= k + 8
        96  general                k = 7 ... 631
    the undriven trajectory Z, 16 pairs
        1   k = 0
        15  k = 1 ... 631

which is 784 pairs a family and 131,712 an epoch for 168 families. A switch is a row s >= 1
of the stored drive with u[s] != u[s - 1]. The rows k + 1 ... k + 8 are the later drive rows
of the pair that starts at k, so "approaching" means that the switch lies among them. A
general start may also approach a switch.

Weights. A reversal, B+ or B-, has the drive rows of its tilt, T+ or T-, before row q and the
same densities through frame q. The pair that starts at k reads drive rows up to k + 8 and
frames up to k + 9, so for k + 9 <= q the reversal's pair is its tilt's pair over again. Such
a pair of a reversal has weight 0.5, every other pair has weight 1, and the tilt's own pair
keeps weight 1. The loss divides the weighted sum by the sum of the weights.

The switches come from the drive arrays of the training stack and are held to the family
table: none for Z, row m for T+, T-, L and W, rows m, q and q + m for B+ and B-. Each reversal
is held to its tilt: the same drive rows before q, the same densities through frame q, and
parted at frame q + 1.

One generator makes every draw of an epoch:
`numpy.random.Generator(PCG64(SeedSequence([seed, epoch_number])))`. The trajectories are
taken in the order of the stack. A driven trajectory draws its padded starts, then its
switch starts, then its general starts, and an undriven one its fifteen. One permutation of
all pairs follows. NumPy does not promise the same stream in every release, so `describe`
gives a digest of the sampled indices to store with a run.
"""

from __future__ import annotations

import hashlib
import logging
import operator
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

import data

import v1_windows  # on sys.path once `data` is imported

log = logging.getLogger("e002.sampler")

SAMPLER_VERSION = "lqm-e002b-sampler-1"

GROUPS = ("rest", "padded", "switch", "general", "undriven")
REST, PADDED, SWITCH, GENERAL, UNDRIVEN = range(len(GROUPS))
# Pairs of a driven trajectory in the groups rest, padded, switch and general.
PER_DRIVEN = (4, 12, 16, 96)
PER_UNDRIVEN = 16
UNDRIVEN_DRIVE = "Z"
TILT_OF = {"B+": "T+", "B-": "T-"}  # a reversal and the tilt whose past it shares
HALF_WEIGHT = 0.5
PER_FAMILY = (len(data.DRIVES) - 1) * sum(PER_DRIVEN) + PER_UNDRIVEN  # 784


class SamplerError(ValueError):
    """The training stack is not what the sampling schedule assumes."""


class Epoch(NamedTuple):
    """The pairs of one epoch, in the order they are to be used.

    trajectory_index  (N,) int64, a position in the training stack
    k                 (N,) int64, the start of the pair
    weight            (N,) float64, 0.5 or 1
    group             (N,) int8, a position in `GROUPS`
    """

    trajectory_index: np.ndarray
    k: np.ndarray
    weight: np.ndarray
    group: np.ndarray


def switch_rows(u: np.ndarray) -> tuple[int, ...]:
    """Return the rows s >= 1 of a drive of shape (K, G) with u[s] != u[s - 1], ascending."""
    u = np.asarray(u)
    if u.ndim != 2 or u.shape[0] < 1:
        raise ValueError(f"Need u of shape (K, G), got {u.shape}")
    return tuple(int(s) for s in np.nonzero(np.any(u[1:] != u[:-1], axis=1))[0] + 1)


def table_switches(drive_id: str, m: int, q: int) -> tuple[int, ...]:
    """Return the switches the family table gives a drive, with m and q in intervals."""
    if drive_id not in data.DRIVES:
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {data.DRIVES}")
    if drive_id == UNDRIVEN_DRIVE:
        return ()
    return (int(m), int(q), int(q) + int(m)) if drive_id in TILT_OF else (int(m),)


def switch_starts(switches: Sequence[int], n_intervals: int = data.N_INTERVALS) -> np.ndarray:
    """Return the starts that approach a switch, ascending, each once.

    k is returned when 7 <= k <= K - 9 and some switch s has k < s <= k + 8. A switch at
    row s is approached from the starts s - 8 ... s - 1 that are at least 7, so a switch at
    row 8 has the single start 7 and a switch at row 15 or later has eight.
    """
    last = data.pair_starts(n_intervals)[-1]
    starts: set[int] = set()
    for s in switches:
        s = _index(s, "switch")
        starts.update(range(max(data.HISTORY - 1, s - data.HORIZON), min(s - 1, last) + 1))
    return np.array(sorted(starts), dtype=np.int64)


def pair_weight(drive_id: str, k: int | np.ndarray, q: int) -> float | np.ndarray:
    """Return 0.5 for the pair of a reversal that ends by frame q, k + 9 <= q, and 1 otherwise."""
    k = np.asarray(k)
    weight = np.where((drive_id in TILT_OF) & (k + data.PAIR_TARGETS <= q), HALF_WEIGHT, 1.0)
    return float(weight) if weight.ndim == 0 else weight


class Sampler:
    """The sampling schedule of one training stack.

    Making a `Sampler` reads the drives and the responses of the stack once, to derive the
    switches and to hold them and the reversals to the table. It keeps the drive, class,
    family, q and eligible starts of each trajectory and none of the stack's arrays, so the
    caller is free to cast or move the stack afterwards.

    Refused, with `SamplerError`: a stack of another split than training, a family without
    exactly the seven drives, a drive whose switches are not the table's, a driven
    trajectory with no start that approaches a switch, and a reversal that is not its tilt
    through frame q or has not parted from it at frame q + 1.
    """

    def __init__(self, train_stack: Mapping) -> None:
        if train_stack["split"] != data.TRAIN:
            raise SamplerError(f"The sampler takes the training split only, not "
                               f"{train_stack['split']!r}")
        u, y = train_stack["u"], train_stack["y"]
        ids = list(train_stack["trajectory_ids"])
        self.n_trajectories = len(ids)
        self.n_intervals = int(u.shape[1])
        self.family_ids = tuple(train_stack["family_ids"])
        self.family_index = np.asarray(train_stack["family_index"], dtype=np.int64).copy()
        self.drives = tuple(train_stack["drives"])
        self.classes = tuple(train_stack["classes"])
        self.q = np.asarray(train_stack["q"], dtype=np.int64).copy()
        self.m = np.asarray(train_stack["m"], dtype=np.int64).copy()
        self.trajectory_ids_sha256 = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        if not (len(u) == len(y) == len(self.drives) == len(self.classes) == len(self.q)
                == len(self.family_index) == self.n_trajectories > 0):
            raise SamplerError("The lists of the stack are not of one length")
        self._last_start = data.pair_starts(self.n_intervals)[-1]
        if self._last_start < data.HISTORY - 1:
            raise SamplerError(f"{self.n_intervals} intervals leave no general start")

        members: dict[int, dict[str, int]] = {}
        for index, drive_id in enumerate(self.drives):
            family = members.setdefault(int(self.family_index[index]), {})
            if drive_id in family:
                raise SamplerError(f"{ids[index]}: the family has the drive {drive_id} twice")
            family[drive_id] = index
        for family, drives in members.items():
            if sorted(drives) != sorted(data.DRIVES):
                raise SamplerError(f"Family {self.family_ids[family]} has the drives "
                                   f"{sorted(drives)}, expected the seven {sorted(data.DRIVES)}")
        if len(members) != len(self.family_ids):
            raise SamplerError("A family of the stack has no trajectory")

        self.switches: list[tuple[int, ...]] = []
        self._starts: list[np.ndarray] = []
        for index, drive_id in enumerate(self.drives):
            stored = switch_rows(u[index])
            expected = table_switches(drive_id, self.m[index], self.q[index])
            if stored != expected or bool(np.any(u[index, 0] != 0)) != (drive_id != UNDRIVEN_DRIVE):
                raise SamplerError(f"{ids[index]}: the stored drive switches at rows "
                                   f"{list(stored)}, the table gives {list(expected)} with a "
                                   f"pulse from row 0")
            starts = switch_starts(stored, self.n_intervals)
            if drive_id != UNDRIVEN_DRIVE and starts.size == 0:
                raise SamplerError(f"{ids[index]}: no start approaches a switch")
            self.switches.append(stored)
            self._starts.append(starts)

        self.reversals = 0
        dx_bohr = float(train_stack["dx_bohr"])
        for family, drives in sorted(members.items()):
            for reversal, tilt in TILT_OF.items():
                b, t = drives[reversal], drives[tilt]
                verdict = v1_windows.check_branch(y[t], u[t], y[b], u[b], dx_bohr, data.N_ELECTRONS)
                if not verdict.ok or verdict.detail["first_row_that_differs"] != self.q[b]:
                    raise SamplerError(f"{ids[b]} does not share the past of {ids[t]} up to "
                                       f"q = {int(self.q[b])}: {verdict.reason}")
                self.reversals += 1
        log.info("Sampler on %d trajectories of %d families, %d pairs an epoch",
                 self.n_trajectories, len(self.family_ids), self.pairs_per_epoch)

    @property
    def pairs_per_epoch(self) -> int:
        return PER_FAMILY * len(self.family_ids)

    def starts_approaching_a_switch(self, trajectory_index: int) -> np.ndarray:
        """Return a copy of the eligible starts of the "switch" group for one trajectory."""
        return self._starts[_index(trajectory_index, "trajectory_index")].copy()

    def epoch(self, epoch_number: int, seed: int) -> Epoch:
        """Return the pairs of one epoch, the same for the same `(seed, epoch_number)`."""
        epoch_number, seed = _index(epoch_number, "epoch_number"), _index(seed, "seed")
        if epoch_number < 0 or seed < 0:
            raise ValueError(f"Need a seed and an epoch number of at least zero, got {seed} "
                             f"and {epoch_number}")
        generator = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
            [seed, epoch_number])))
        stop = self._last_start + 1
        n_rest, n_padded, n_switch, n_general = PER_DRIVEN
        driven_groups = np.repeat(np.array([REST, PADDED, SWITCH, GENERAL], dtype=np.int8),
                                  PER_DRIVEN)
        trajectories, ks, groups = [], [], []
        for index, drive_id in enumerate(self.drives):
            if drive_id == UNDRIVEN_DRIVE:
                k = np.concatenate([[0], generator.integers(1, stop, PER_UNDRIVEN - 1)])
                group = np.full(PER_UNDRIVEN, UNDRIVEN, dtype=np.int8)
            else:
                starts = self._starts[index]
                k = np.concatenate([
                    np.zeros(n_rest, dtype=np.int64),
                    generator.integers(1, data.HISTORY - 1, n_padded),
                    starts[generator.integers(0, starts.size, n_switch)],
                    generator.integers(data.HISTORY - 1, stop, n_general)])
                group = driven_groups
            trajectories.append(np.full(k.size, index, dtype=np.int64))
            ks.append(k.astype(np.int64))
            groups.append(group)
        order = generator.permutation(self.pairs_per_epoch)
        trajectory_index = np.concatenate(trajectories)[order]
        k = np.concatenate(ks)[order]
        return Epoch(trajectory_index, k, self.weights(trajectory_index, k),
                     np.concatenate(groups)[order])

    def weights(self, trajectory_index: np.ndarray, k: np.ndarray) -> np.ndarray:
        """Return the weight of each pair: 0.5 for a reversal with k + 9 <= q, 1 otherwise."""
        trajectory_index, k = np.asarray(trajectory_index), np.asarray(k)
        reversal = np.array([drive_id in TILT_OF for drive_id in self.drives])
        half = reversal[trajectory_index] & (k + data.PAIR_TARGETS <= self.q[trajectory_index])
        return np.where(half, HALF_WEIGHT, 1.0)

    def describe(self, epoch_arrays: Sequence[np.ndarray]) -> dict:
        """Return the actual counts of an epoch and a digest of it, as plain JSON data.

        pairs, families, pairs_per_family
            The size of the epoch and the smallest and largest count over the families.
        by_group, by_drive, by_class
            Pairs in each group, of each drive and of each class of well.
        distinct_starts, repeat_rate
            The number of different (trajectory, k) among the pairs, and one minus its share
            of the pairs: the share of pairs that repeat an earlier pair of the epoch.
        eligible_starts, share_of_eligible_starts_drawn
            All paired starts of the stack, 632 a trajectory, and the share the epoch touched.
        distinct_by_group
            The same count and rate inside each group.
        half_weight_pairs, half_weight_share, weight_sum
            Pairs of weight 0.5, their share of the pairs, and the sum of all weights.
        digest_sha256
            SHA-256 over the version, the digest of the stack's ordered trajectory IDs, and
            the four arrays as little-endian int64, int64, int8 and float64 bytes.

        Raises ValueError for arrays of different lengths and for an index, a start, a group
        or a weight that the schedule cannot produce.
        """
        if len(epoch_arrays) != 4:
            raise ValueError("Need the four arrays trajectory_index, k, weight and group")
        trajectory_index, k, weight, group = (np.asarray(values) for values in epoch_arrays)
        if not (trajectory_index.ndim == 1 and trajectory_index.shape == k.shape == weight.shape
                == group.shape and trajectory_index.size > 0):
            raise ValueError("The four arrays of an epoch must be one-dimensional and of one length")
        if trajectory_index.dtype.kind not in "iu" or k.dtype.kind not in "iu" \
                or group.dtype.kind not in "iu":
            raise ValueError("trajectory_index, k and group must be integer arrays")
        if trajectory_index.min() < 0 or trajectory_index.max() >= self.n_trajectories:
            raise ValueError("A trajectory index is outside the stack")
        if k.min() < 0 or k.max() > self._last_start:
            raise ValueError(f"A start is outside 0 to {self._last_start}")
        if group.min() < 0 or group.max() >= len(GROUPS):
            raise ValueError("A group is not one of the five")
        if not np.array_equal(weight, self.weights(trajectory_index, k)):
            raise ValueError("A weight is not the one its drive, start and q give")

        n_pairs = int(k.size)
        starts = len(data.pair_starts(self.n_intervals))
        code = trajectory_index.astype(np.int64) * starts + k

        def distinct(mask: np.ndarray) -> dict:
            pairs = int(mask.sum())
            different = int(np.unique(code[mask]).size)
            return {"pairs": pairs, "distinct": different,
                    "repeat_rate": 1 - different / pairs if pairs else 0.0}

        drives = np.array(self.drives)[trajectory_index]
        classes = np.array(self.classes)[trajectory_index]
        per_family = np.bincount(self.family_index[trajectory_index],
                                 minlength=len(self.family_ids))
        whole = distinct(np.ones(n_pairs, dtype=bool))
        digest = hashlib.sha256()
        digest.update(f"{SAMPLER_VERSION}\n{self.trajectory_ids_sha256}\n".encode("ascii"))
        for values, dtype in ((trajectory_index, "<i8"), (k, "<i8"), (group, "<i1"),
                              (weight, "<f8")):
            digest.update(np.ascontiguousarray(values.astype(dtype)).tobytes())
        return {
            "sampler_version": SAMPLER_VERSION,
            "pairs": n_pairs,
            "batches_of_128": n_pairs / 128,
            "families": len(self.family_ids),
            "trajectories": self.n_trajectories,
            "pairs_per_family": {"min": int(per_family.min()), "max": int(per_family.max())},
            "by_group": {name: int((group == position).sum())
                         for position, name in enumerate(GROUPS)},
            "by_drive": {drive_id: int((drives == drive_id).sum()) for drive_id in data.DRIVES},
            "by_class": {cls: int((classes == cls).sum()) for cls in sorted(set(self.classes))},
            "eligible_starts": self.n_trajectories * starts,
            "distinct_starts": whole["distinct"],
            "repeat_rate": whole["repeat_rate"],
            "share_of_eligible_starts_drawn": whole["distinct"] / (self.n_trajectories * starts),
            "distinct_by_group": {name: distinct(group == position)
                                  for position, name in enumerate(GROUPS)},
            "half_weight_pairs": int((weight == HALF_WEIGHT).sum()),
            "half_weight_share": float((weight == HALF_WEIGHT).mean()),
            "weight_sum": float(weight.sum()),
            "k_min": int(k.min()),
            "k_max": int(k.max()),
            "trajectory_ids_sha256": self.trajectory_ids_sha256,
            "digest_sha256": digest.hexdigest(),
        }

    def switch_report(self) -> dict:
        """Return how many starts approach a switch, trajectory by trajectory, as JSON data.

        The "switch" group draws `PER_DRIVEN[2]`, sixteen, starts with replacement from the
        eligible starts of each driven trajectory. T+, T-, L and W switch once, at row m, and
        have at most eight eligible starts: one for m = 8, five for m = 12, eight from
        m = 16. A reversal has two more switches and sixteen more starts.

        distribution  the number of driven trajectories by their number of eligible starts
        by_drive      the same for each drive
        by_m          the number of training families by pulse length m, in intervals
        """
        n_switch = PER_DRIVEN[2]
        driven = [index for index, drive_id in enumerate(self.drives)
                  if drive_id != UNDRIVEN_DRIVE]
        sizes = {index: int(self._starts[index].size) for index in driven}

        def tally(indices: Sequence[int]) -> dict[str, int]:
            counts: dict[int, int] = {}
            for index in indices:
                counts[sizes[index]] = counts.get(sizes[index], 0) + 1
            return {str(size): counts[size] for size in sorted(counts)}

        by_m: dict[int, set[int]] = {}
        for index in driven:
            by_m.setdefault(int(self.m[index]), set()).add(int(self.family_index[index]))
        return {
            "draws_per_trajectory": n_switch,
            "driven_trajectories": len(driven),
            "with_fewer_eligible_starts_than_draws": sum(size < n_switch for size in sizes.values()),
            "with_one_eligible_start": sum(size == 1 for size in sizes.values()),
            "fewest_eligible_starts": min(sizes.values()),
            "distribution": tally(driven),
            "by_drive": {drive_id: tally([index for index in driven
                                          if self.drives[index] == drive_id])
                         for drive_id in data.DRIVES if drive_id != UNDRIVEN_DRIVE},
            "by_m": {str(m): len(by_m[m]) for m in sorted(by_m)},
        }


def _index(value: object, name: str) -> int:
    """Return `value` as an int, refusing floats and booleans that would index by accident."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
