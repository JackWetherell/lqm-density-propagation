"""The data layer of E002b: the verified source, the sealed loader, stacks, scales and windows.

E002b trains a transformer on the one-electron sector of Dataset v1, run `v1-1e-001`
(brief.md, Revision 1). Everything that reads that run goes through this module. NumPy only.

What is here
------------
`verify_source`   brief check 01: the family table, the committed index and the run's manifest
                  carry the pinned hashes and agree with each other, and the split is 168
                  training, 36 validation and 36 test families of seven drives each.
`Source`          the sealed loader. `Source.allowed` is ("train", "validation"). Asking for
                  the test split, a test family or a test trajectory raises `Sealed` before
                  any file is opened.
`Source.load`     one trajectory on the central 128 points.
`Source.stack`    all trajectories of a split as arrays, in sorted order of trajectory ID.
`fit_scales`      the three RMS scales of section 4 of the brief, from the training stack only.
`pair_index`      the index logic of a training pair that starts at k, and `call_index` for a
                  single call. `pair` is the simple reference assembler built on slices, and
                  `pair_batch` is a gather built on the index logic. They agree bit for bit.

Conventions
-----------
- Hartree atomic units: positions in bohr, times in a.u., potentials and drives in hartree,
  densities in bohr^-1. All arrays are float64 as stored. Nothing is renormalised.
- The crop is the central 128 of the 408 stored points, columns 140 to 267 with the first
  column numbered zero, x from -12.7 to 12.7 bohr. A link of `j_link` joins point i and
  point i + 1, so the 127 links inside the crop are columns 140 to 266.
- `n0` is the stored initial density n[0] of the trajectory on the crop, and `y[j] = n[j] - n0`
  is the induced density. `y[0]` is exactly zero.
- `u[j]` is the drive applied from frame j to frame j + 1. It pairs with frame j.
- A pair that starts at k (section 3 of the brief) has

      history   (y[j], u[j]) for j = k - 7 ... k, zero in both fields where j < 0
      tau       (j - k) * 0.05 a.u. for the same j
      u_future  u[k + 1] ... u[k + 8]
      y_target  y[k + 1] ... y[k + 9]

  Call A reads the history, may see `u_future[0:7]` and is scored on `y_target[0:8]`. Call B
  reads the last seven history rows and A's first forecast paired with `u_future[0]`, may see
  `u_future[1:8]` and is scored on `y_target[1:9]`. Forecast h of a call may see the first
  h - 1 of that call's seven later rows (`horizon_drive_mask`).
- One call admits k = 0 ... K - 8, which is 0 ... 632. A pair admits k = 0 ... K - 9, which is
  0 ... 631. Anything else raises. Nothing wraps round and nothing is cut short.

The seal
--------
The 36 test families are sealed for the whole of E002 development. This module reads the
split of a family from the pinned table and from the committed index, which must agree. For
a test family it compares the index with the run's manifest, two documents, and it compares
the names in the run's `trajectories` directory with the index. It never opens a test
archive, not to hash it and not to read a header.

The modules of E001 are flat and are imported by their bare names, so this module appends
`experiments/E001` to `sys.path`. No module of E002 may take the name of a module of E001.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import operator
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

_E001 = Path(__file__).resolve().parent.parent / "E001"
if str(_E001) not in sys.path:
    sys.path.append(str(_E001))

import schema  # noqa: E402
import v1_sampling  # noqa: E402
import v1_windows  # noqa: E402

log = logging.getLogger("e002.data")

RECORD_VERSION = "lqm-e002b-source-1"

TRAIN, VALIDATION, TEST = "train", "validation", "test"
SPLITS = (TRAIN, VALIDATION, TEST)
ALLOWED = (TRAIN, VALIDATION)
DRIVES = ("Z", "T+", "T-", "B+", "B-", "L", "W")

# The stored grid and the crop of section 2 of the brief.
N_POINTS = 408
N_CENTRAL = 128
CROP = slice(140, 268)
LINK_CROP = slice(140, 267)
N_INTERVALS = 640
N_FRAMES = N_INTERVALS + 1
DX_BOHR = 0.2
DT_AU = 0.05
N_ELECTRONS = 1

# Section 3 of the brief: eight frames in, eight forecasts a call, two calls a pair.
HISTORY = 8
HORIZON = 8
PAIR_TARGETS = HORIZON + 1

# Which slots of a pair each call uses. See the module docstring.
CALL_A_FUTURE = slice(0, HORIZON - 1)
CALL_A_TARGET = slice(0, HORIZON)
CALL_B_NEWEST_DRIVE = 0
CALL_B_FUTURE = slice(1, HORIZON)
CALL_B_TARGET = slice(1, HORIZON + 1)

Sealed = v1_windows.Sealed

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_READ = ("x", "v0", "t", "u", "n", "j_link")
STACK_KEYS = ("split", "run_id", "trajectory_ids", "family_ids", "family_index", "classes",
              "drives", "m", "q", "x", "t", "dx_bohr", "dt_au", "y", "u", "v0", "n0")
TRAJECTORY_KEYS = ("trajectory_id", "family_id", "system_id", "drive_id", "class", "split",
                   "m", "q", "x", "v0", "n0", "y", "u", "j_link", "t")


class SourceError(ValueError):
    """The table, the index, the manifest or an archive is not what the pins say."""


class Pins(NamedTuple):
    """What a source must be. `OFFICIAL` holds the values of the task that built this module.

    `source_revision` is a prefix of the full revision the documents record. `families` is
    the number of families of each split. Tests on synthetic runs build their own pins.
    """

    run_id: str
    source_revision: str
    table_sha256: str
    index_sha256: str
    manifest_sha256: str
    families: tuple[tuple[str, int], ...] = ((TRAIN, 168), (VALIDATION, 36), (TEST, 36))
    sector: str = "1e"
    variant: str = "g408"


OFFICIAL = Pins(
    run_id="v1-1e-001",
    source_revision="de9818b",
    table_sha256="2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d",
    index_sha256="3b2bb55bf6df16cacccca651de80d554a49f91107da14af34c3b2b0e68d76912",
    manifest_sha256="6e10ace8434c21759964e844ee48ca7b6e6f85da4b49110a4f32f1eaf5bf4973",
)


class _Documents(NamedTuple):
    run_dir: Path
    pins: Pins
    rows: dict[str, v1_sampling.Row]
    split_of: dict[str, str]
    entries: dict[str, dict]
    source_revision: str


# ---- the source

def verify_source(run_dir: Path, index_path: Path, table_path: Path, *,
                  hash_archives: bool = True, pins: Pins = OFFICIAL) -> dict:
    """Verify the source of E002b against its pins and return a JSON-serialisable record.

    Checked, each with a `SourceError` that says what differs:

    1. The family table has the pinned SHA-256. Its families per split are the pinned counts.
    2. The index has the pinned SHA-256 and names that table. It lists one run, the pinned
       one, with the pinned manifest hash and revision. It has seven entries for every
       family of the table, one for each drive, all of the pinned sector, each with the file
       name its trajectory ID gives and with the split the table gives its family. The
       families of the three splits, read from the entries, are pairwise disjoint.
    3. The run's manifest has the pinned SHA-256, names the same table and revision, and
       lists the same file names with the same archive hashes and sizes as the index.
    4. The names in the run's `trajectories` directory are the names of the index. This lists
       a directory and opens no file.
    5. With `hash_archives`, every training and validation archive has the size and SHA-256
       of the index. A test archive is never opened, so its hash is the manifest's word.

    The official call keeps `hash_archives` on. `Source` runs steps 1 to 4 when it is made
    and checks each archive's hash as it loads it.
    """
    documents = _read_documents(Path(run_dir), Path(index_path), Path(table_path), pins)
    hashed = dict.fromkeys(SPLITS, 0)
    n_bytes = 0
    if hash_archives:
        for trajectory_id in sorted(documents.entries):
            entry = documents.entries[trajectory_id]
            if entry["split"] not in ALLOWED:
                continue  # sealed: neither opened nor hashed
            n_bytes += len(_archive_bytes(documents, entry, check_sha256=True))
            hashed[entry["split"]] += 1
    by_split = {split: sorted(family_id for family_id, value in documents.split_of.items()
                              if value == split) for split in SPLITS}
    record = {
        "record_version": RECORD_VERSION,
        "ok": True,
        "run_id": pins.run_id,
        "source_revision": documents.source_revision,
        "sector": pins.sector,
        "table_sha256": pins.table_sha256,
        "index_sha256": pins.index_sha256,
        "manifest_sha256": pins.manifest_sha256,
        "families": {split: len(by_split[split]) for split in SPLITS},
        "trajectories": {split: sum(entry["split"] == split
                                    for entry in documents.entries.values()) for split in SPLITS},
        "drives_per_family": list(DRIVES),
        "splits_disjoint": True,
        "allowed": list(ALLOWED),
        "sealed": [split for split in SPLITS if split not in ALLOWED],
        "hash_archives": bool(hash_archives),
        "archives_hashed": hashed,
        "bytes_hashed": n_bytes,
        "test_archives_opened": 0,
    }
    log.info("Source %s verified: %s families, %s archives hashed", pins.run_id,
             record["families"], hashed)
    return record


class Source:
    """The one reader of the run. Every array E002 reads comes through `load` or `stack`.

    Parameters
    ----------
    run_dir
        The run directory, which holds `manifest.json` and `trajectories/`.
    index_path, table_path
        The committed index and the family table.
    pins
        What the three documents must be. The default is the official source.

    Making a `Source` verifies the documents as `verify_source` does without hashing any
    archive. The split of a trajectory is the table's, which the index must repeat. A test
    split, family or trajectory raises `Sealed` before a path is built.
    """

    allowed = ALLOWED

    def __init__(self, run_dir: Path, index_path: Path, table_path: Path, *,
                 pins: Pins = OFFICIAL) -> None:
        self._documents = _read_documents(Path(run_dir), Path(index_path), Path(table_path), pins)

    @property
    def run_id(self) -> str:
        return self._documents.pins.run_id

    def split_of(self, family_id: str) -> str:
        """Return the split of any family of the table, test families included. Opens nothing."""
        try:
            return self._documents.split_of[family_id]
        except (KeyError, TypeError):
            raise SourceError(f"{family_id!r} is not a family of the table") from None

    def family_ids(self, split: str) -> tuple[str, ...]:
        """Return the family IDs of an allowed split, sorted."""
        self._require_split(split)
        return tuple(sorted(family_id for family_id, value in self._documents.split_of.items()
                            if value == split))

    def trajectory_ids(self, split: str) -> tuple[str, ...]:
        """Return the trajectory IDs of an allowed split, sorted as strings.

        Every ID has the same width, so the order is by family and then by drive in the order
        B+, B-, L, T+, T-, W, Z. This is the order of `stack`.
        """
        self._require_split(split)
        return tuple(sorted(trajectory_id for trajectory_id, entry
                            in self._documents.entries.items() if entry["split"] == split))

    def family(self, family_id: str) -> dict:
        """Return class, split, m, q and the trajectory IDs of a family that is not sealed."""
        split = self.split_of(family_id)
        if split not in ALLOWED:
            raise Sealed(f"Family {family_id} belongs to the sealed split {split!r}")
        row = self._documents.rows[family_id]
        return {"family_id": family_id, "class": row.cls, "split": split,
                "m": row.pulse_intervals, "q": row.second_pulse_start,
                "trajectory_ids": tuple(sorted(
                    trajectory_id for trajectory_id, entry in self._documents.entries.items()
                    if entry["family_id"] == family_id))}

    def load(self, trajectory_id: str, *, check_sha256: bool = True) -> dict:
        """Return one trajectory on the central 128 points.

        Keys, in the order of `TRAJECTORY_KEYS`: the IDs `trajectory_id`, `family_id`,
        `system_id` and `drive_id`, the family's `class`, its `split` and its `m` and `q` in
        intervals from the table, and the arrays

        x       (128,) bohr           v0  (128,) hartree
        n0      (128,) bohr^-1, the stored initial density n[0]
        y       (641, 128) bohr^-1, the induced density n - n0
        u       (640, 128) hartree
        j_link  (641, 127) a.u.^-1, the links inside the crop. A probe label, never an input
        t       (641,) a.u.

        All float64, new arrays. The archive is read once: those bytes are hashed against the
        index, unless `check_sha256` is off, and loaded. Refused with `SourceError`: IDs that
        are not the index's, a dtype that is not float64, a shape or a grid that is not the
        stored one, a value that is not finite, a particle number on the whole grid off by
        more than 1e-8 and a density below -1e-12 bohr^-1 (section 3 of the E001 brief).
        """
        entry = self._allowed_entry(trajectory_id)
        row = self._documents.rows[entry["family_id"]]
        data = _archive_bytes(self._documents, entry, check_sha256=check_sha256)
        name = entry["file"]
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                ids = {key: str(archive[key].item()) for key in schema.ID_FIELDS}
                arrays = {key: archive[key] for key in _READ}
        except SourceError:
            raise
        except Exception as error:  # a file that is not an archive of the schema
            raise SourceError(f"{name} cannot be read as a trajectory archive: {error}") from None

        pins = self._documents.pins
        expected_ids = {"schema_version": schema.SCHEMA_VERSION, "run_id": pins.run_id,
                        "family_id": entry["family_id"], "trajectory_id": trajectory_id,
                        "system_id": schema.make_system_id(entry["family_id"], pins.sector,
                                                           pins.variant),
                        "drive_id": entry["drive_id"], "sector": pins.sector}
        if ids != expected_ids:
            differ = sorted(key for key in expected_ids if ids[key] != expected_ids[key])
            raise SourceError(f"{name}: the archive's {differ} are not the index's")
        shapes = schema.expected_shapes(pins.sector, N_POINTS, N_INTERVALS)
        for key, values in arrays.items():
            if values.dtype != np.float64:
                raise SourceError(f"{name}: {key} is stored as {values.dtype}, not float64")
            if values.shape != shapes[key]:
                raise SourceError(f"{name}: {key} has shape {values.shape}, expected {shapes[key]}")
            if not np.isfinite(values).all():
                raise SourceError(f"{name}: {key} holds a value that is not finite")
        x, t, n = arrays["x"], arrays["t"], arrays["n"]
        nominal_x = (np.arange(N_POINTS) - (N_POINTS - 1) / 2) * DX_BOHR
        if np.abs(x - nominal_x).max() > schema.GRID_ATOL:
            raise SourceError(f"{name}: x is not the grid of {N_POINTS} points at {DX_BOHR} bohr")
        if np.abs(t - np.arange(N_FRAMES) * DT_AU).max() > schema.GRID_ATOL:
            raise SourceError(f"{name}: t is not {N_FRAMES} samples at {DT_AU} a.u.")
        if v1_windows.central_slice(x, N_CENTRAL) != CROP:
            raise SourceError(f"{name}: the central {N_CENTRAL} points are not columns "
                              f"{CROP.start} to {CROP.stop - 1}")
        quality = v1_windows.check_input_quality(n, x, N_ELECTRONS)
        if not quality.ok:
            raise SourceError(f"{name}: {quality.reason}")

        n0 = n[0, CROP].copy()
        return {
            "trajectory_id": trajectory_id, "family_id": entry["family_id"],
            "system_id": expected_ids["system_id"], "drive_id": entry["drive_id"],
            "class": row.cls, "split": entry["split"],
            "m": int(row.pulse_intervals), "q": int(row.second_pulse_start),
            "x": x[CROP].copy(), "v0": arrays["v0"][CROP].copy(), "n0": n0,
            "y": n[:, CROP] - n0, "u": arrays["u"][:, CROP].copy(),
            "j_link": arrays["j_link"][:, LINK_CROP].copy(), "t": t.copy(),
        }

    def stack(self, split: str) -> dict:
        """Return every trajectory of an allowed split as arrays, in sorted order of ID.

        Keys, in the order of `STACK_KEYS`, for T trajectories of F families:

        split, run_id   str
        trajectory_ids  list of T IDs, sorted as strings: by family, then B+, B-, L, T+, T-, W, Z
        family_ids      list of the F family IDs, sorted
        family_index    (T,) int64, the position of each trajectory's family in `family_ids`
        classes         list of T classes: single, symmetric or asymmetric
        drives          list of T drive IDs
        m, q            (T,) int64, the family's pulse length and second pulse start, intervals
        x, t            (128,) bohr and (641,) a.u., the same for every trajectory
        dx_bohr, dt_au  0.2 and 0.05
        y               (T, 641, 128) bohr^-1     u   (T, 640, 128) hartree
        v0              (T, 128) hartree           n0  (T, 128) bohr^-1

        Everything is float64 as stored and the caller casts. In float64 `y` and `u` take
        0.772 GB and 0.771 GB for the 1,176 training trajectories and 0.165 GB each for the
        252 of validation: 1.545 GB and 0.331 GB with `v0` and `n0`, and half that in
        float32. `stack_bytes` gives the numbers. Loading holds one archive beside the arrays.

        The static potential must be the same, bit for bit, in every trajectory of a family.
        """
        ids = self.trajectory_ids(split)
        if not ids:
            raise SourceError(f"The split {split!r} has no trajectory")
        family_ids = list(self.family_ids(split))
        position = {family_id: index for index, family_id in enumerate(family_ids)}
        n_trajectories = len(ids)
        y = np.empty((n_trajectories, N_FRAMES, N_CENTRAL))
        u = np.empty((n_trajectories, N_INTERVALS, N_CENTRAL))
        v0 = np.empty((n_trajectories, N_CENTRAL))
        n0 = np.empty((n_trajectories, N_CENTRAL))
        family_index = np.empty(n_trajectories, dtype=np.int64)
        m = np.empty(n_trajectories, dtype=np.int64)
        q = np.empty(n_trajectories, dtype=np.int64)
        classes, drives = [], []
        x = t = None
        first_of: dict[int, int] = {}
        for index, trajectory_id in enumerate(ids):
            one = self.load(trajectory_id)
            if x is None:
                x, t = one["x"], one["t"]
            elif not (np.array_equal(x, one["x"]) and np.array_equal(t, one["t"])):
                raise SourceError(f"{trajectory_id} is stored on another grid than {ids[0]}")
            y[index], u[index], v0[index], n0[index] = one["y"], one["u"], one["v0"], one["n0"]
            family_index[index] = position[one["family_id"]]
            m[index], q[index] = one["m"], one["q"]
            classes.append(one["class"])
            drives.append(one["drive_id"])
            first = first_of.setdefault(int(family_index[index]), index)
            if not np.array_equal(v0[first], v0[index]):
                raise SourceError(f"{trajectory_id} and {ids[first]} are of one family and "
                                  f"carry different static potentials")
        log.info("Stacked %d trajectories of %d %s families", n_trajectories, len(family_ids),
                 split)
        return {"split": split, "run_id": self.run_id, "trajectory_ids": list(ids),
                "family_ids": family_ids, "family_index": family_index, "classes": classes,
                "drives": drives, "m": m, "q": q, "x": x, "t": t, "dx_bohr": DX_BOHR,
                "dt_au": DT_AU, "y": y, "u": u, "v0": v0, "n0": n0}

    def _require_split(self, split: str) -> None:
        if split not in SPLITS:
            raise SourceError(f"Unknown split {split!r}. The splits are {SPLITS}")
        if split not in ALLOWED:
            raise Sealed(f"The split {split!r} is sealed. Allowed: {ALLOWED}")

    def _allowed_entry(self, trajectory_id: str) -> dict:
        """Return the index entry of a trajectory, or raise. Nothing is opened here."""
        entry = (self._documents.entries.get(trajectory_id)
                 if isinstance(trajectory_id, str) else None)
        if entry is None:
            raise SourceError(f"{trajectory_id!r} is not a trajectory ID of the index")
        if entry["split"] not in ALLOWED:
            raise Sealed(f"{trajectory_id} belongs to the sealed split {entry['split']!r}")
        return entry


def stack_bytes(n_trajectories: int) -> dict[str, int]:
    """Return the bytes of `y`, `u`, `v0` and `n0` of a stack of T trajectories, by dtype."""
    n_trajectories = _index(n_trajectories, "n_trajectories")
    values = n_trajectories * (N_FRAMES * N_CENTRAL + N_INTERVALS * N_CENTRAL + 2 * N_CENTRAL)
    return {"float64": 8 * values, "float32": 4 * values}


# ---- scales

def fit_scales(train_stack: Mapping) -> dict[str, float]:
    """Return the three scales of section 4 of the brief, fitted on the training stack.

    y_rms   bohr^-1. The root mean square of `y` over every frame and point of every
            training trajectory: all 641 frames, the zero frame at rest and the undriven
            trajectories included.
    u_rms   hartree. The same over every interval and point of `u`, zero rows included.
    v0_rms  hartree. The root mean square of `v0` over the points of one potential a family.

    Nothing is centred: a field is divided by its scale and zero stays zero. The values are
    those of the original rows, before any sampling and without sampling weights.

    `v0` is counted once a family, as the brief says "over training families". The seven
    trajectories of a family share one potential, and here every family has seven, so
    counting once a trajectory would give the same number. Once a family stays right if a
    family ever had another number of trajectories.

    Only a stack whose split is "train" is accepted. The sums are taken a trajectory at a
    time and combined with `math.fsum`, so the result does not depend on their order.
    """
    if train_stack["split"] != TRAIN:
        raise ValueError(f"Scales are fitted on the training split only, not on "
                         f"{train_stack['split']!r}")
    y, u, v0 = (np.asarray(train_stack[key]) for key in ("y", "u", "v0"))
    family_index = np.asarray(train_stack["family_index"])
    if y.ndim != 3 or u.ndim != 3 or v0.ndim != 2 or not len(y) == len(u) == len(v0) > 0:
        raise ValueError(f"Not a stack: y {y.shape}, u {u.shape}, v0 {v0.shape}")
    potentials: dict[int, np.ndarray] = {}
    for index in range(len(v0)):
        first = potentials.setdefault(int(family_index[index]), v0[index])
        if not np.array_equal(first, v0[index]):
            raise ValueError(f"Family {train_stack['family_ids'][int(family_index[index])]} "
                             f"carries two different static potentials")
    scales = {"y_rms": _rms(list(y)), "u_rms": _rms(list(u)),
              "v0_rms": _rms([potentials[key] for key in sorted(potentials)])}
    for name, value in scales.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} is {value}: a scale must be positive and finite")
    return scales


def _rms(parts: Sequence[np.ndarray]) -> float:
    count, sums = 0, []
    for part in parts:
        part = np.asarray(part, dtype=np.float64)
        if not np.isfinite(part).all():
            raise ValueError("Cannot fit a scale on values that are not finite")
        count += part.size
        sums.append(float(np.square(part).sum()))
    return math.sqrt(math.fsum(sums) / count)


# ---- windows

class CallIndex(NamedTuple):
    """Where one call that starts at k reads. A leading batch shape B follows that of k.

    hist    (B, 8) rows k - 7 ... k of `y` and of `u`, with 0 in place of a row before frame 0
    exists  (B, 8) False where the row is before frame 0: both fields are zero there
    future  (B, 7) rows k + 1 ... k + 7 of `u`
    target  (B, 8) frames k + 1 ... k + 8 of `y`
    padded  (B,)   the number of rows before frame 0, max(0, 7 - k)
    """

    hist: np.ndarray
    exists: np.ndarray
    future: np.ndarray
    target: np.ndarray
    padded: np.ndarray


class PairIndex(NamedTuple):
    """Where a pair that starts at k reads. As `CallIndex`, with one more row at the end:

    future  (B, 8) rows k + 1 ... k + 8 of `u`
    target  (B, 9) frames k + 1 ... k + 9 of `y`
    """

    hist: np.ndarray
    exists: np.ndarray
    future: np.ndarray
    target: np.ndarray
    padded: np.ndarray


def call_starts(n_intervals: int = N_INTERVALS) -> range:
    """Return the starts of one call: k = 0 ... K - 8, which is 0 ... 632 for K = 640."""
    return range(0, _starts_stop(n_intervals, HORIZON))


def pair_starts(n_intervals: int = N_INTERVALS) -> range:
    """Return the starts of a training pair: k = 0 ... K - 9, which is 0 ... 631 for K = 640."""
    return range(0, _starts_stop(n_intervals, PAIR_TARGETS))


def call_index(k: int | np.ndarray, n_intervals: int = N_INTERVALS) -> CallIndex:
    """Return the index logic of one call. `k` is an integer or an integer array."""
    return CallIndex(*_window_index(k, n_intervals, HORIZON))


def pair_index(k: int | np.ndarray, n_intervals: int = N_INTERVALS) -> PairIndex:
    """Return the index logic of a training pair. `k` is an integer or an integer array.

    Every index returned lies inside the trajectory: 0 <= hist <= k, future <= K - 1 and
    target <= K. A start outside `pair_starts` raises ValueError and a start that is not an
    integer raises TypeError.
    """
    return PairIndex(*_window_index(k, n_intervals, PAIR_TARGETS))


def horizon_drive_mask() -> np.ndarray:
    """Return which of a call's seven later drive rows each forecast may see, shape (8, 7).

    Row h - 1 belongs to forecast h, which may see the rows up to k + h - 1: the first h - 1
    of the seven. Forecast 1 sees none of them and forecast 8 sees all seven.
    """
    return np.arange(HORIZON - 1)[None, :] < np.arange(HORIZON)[:, None]


def pair(stack: Mapping, i: int, k: int) -> dict:
    """Return the pair that starts at frame k of trajectory i of a stack. The reference.

    y_hist    (8, 128) rows k - 7 ... k of `y`, zero where the row is before frame 0
    u_hist    (8, 128) rows k - 7 ... k of `u`, zero where the row is before frame 0
    tau       (8,) float64, (j - k) * dt_au for j = k - 7 ... k
    u_future  (8, 128) rows k + 1 ... k + 8 of `u`
    y_target  (9, 128) rows k + 1 ... k + 9 of `y`
    padded    int, the number of history rows before frame 0

    The arrays are new and have the dtype of the stack. The past is cut off before the
    history is indexed, so no frame after k and no drive row after k can enter it. A `k`
    outside 0 ... K - 9 raises, as does an `i` outside the stack: a negative index would
    otherwise wrap round, and a slice past the end would come back short.
    """
    i, k = _index(i, "i"), _index(k, "k")
    y, u = stack["y"], stack["u"]
    if not 0 <= i < y.shape[0]:
        raise ValueError(f"Trajectory {i} is outside the stack of {y.shape[0]}")
    n_intervals = u.shape[1]
    if y.shape[1] != n_intervals + 1:
        raise ValueError(f"y has {y.shape[1]} frames for {n_intervals} intervals")
    if k not in pair_starts(n_intervals):
        raise ValueError(f"A pair cannot start at k = {k}: the starts are 0 to "
                         f"{n_intervals - PAIR_TARGETS}")
    y_past, u_past = y[i, : k + 1], u[i, : k + 1]
    first = max(0, k - HISTORY + 1)
    padded = first - (k - HISTORY + 1)
    y_hist = np.zeros((HISTORY, y.shape[2]), dtype=y.dtype)
    u_hist = np.zeros((HISTORY, u.shape[2]), dtype=u.dtype)
    y_hist[padded:] = y_past[first:]
    u_hist[padded:] = u_past[first:]
    tau = _tau(float(stack["dt_au"]))
    u_future = u[i, k + 1: k + 1 + HORIZON].copy()
    y_target = y[i, k + 1: k + 1 + PAIR_TARGETS].copy()
    if u_future.shape[0] != HORIZON or y_target.shape[0] != PAIR_TARGETS:
        raise ValueError(f"The pair at k = {k} runs past the end of the trajectory")
    return {"y_hist": y_hist, "u_hist": u_hist, "tau": tau, "u_future": u_future,
            "y_target": y_target, "padded": int(padded)}


def pair_batch(stack: Mapping, i: np.ndarray, k: np.ndarray) -> dict:
    """Return the pairs (i[b], k[b]) of a stack as one gather on `pair_index`.

    The keys are those of `pair` with a leading batch axis, and `padded` is an int64 array.
    The result equals `pair` on each (i[b], k[b]) bit for bit. This is the pattern a batched
    gather in another array library follows: index with `hist`, `future` and `target`, and
    put zero where `exists` is False.
    """
    y, u = stack["y"], stack["u"]
    i, k = np.asarray(i), np.asarray(k)
    if i.ndim != 1 or i.shape != k.shape or i.dtype.kind not in "iu":
        raise ValueError(f"Need integer arrays i and k of one shape (B,), got {i.shape} and "
                         f"{k.shape}")
    if i.size and not (0 <= i.min() and i.max() < y.shape[0]):
        raise ValueError(f"A trajectory index is outside the stack of {y.shape[0]}")
    index = pair_index(k, u.shape[1])
    rows = i[:, None]
    exists = index.exists[:, :, None]
    return {"y_hist": np.where(exists, y[rows, index.hist], y.dtype.type(0)),
            "u_hist": np.where(exists, u[rows, index.hist], u.dtype.type(0)),
            "tau": np.tile(_tau(float(stack["dt_au"])), (i.size, 1)),
            "u_future": u[rows, index.future],
            "y_target": y[rows, index.target],
            "padded": index.padded}


def _tau(dt_au: float) -> np.ndarray:
    """Return (j - k) * dt for j = k - 7 ... k. It is the same for every start k."""
    return np.arange(-HISTORY + 1, 1) * dt_au


def _starts_stop(n_intervals: int, n_targets: int) -> int:
    n_intervals = _index(n_intervals, "n_intervals")
    if n_intervals < n_targets:
        raise ValueError(f"{n_intervals} intervals are too few for {n_targets} targets")
    return n_intervals - n_targets + 1


def _window_index(k: int | np.ndarray, n_intervals: int, n_targets: int) -> tuple:
    stop = _starts_stop(n_intervals, n_targets)
    k = np.asarray(k)
    if k.dtype.kind not in "iu":
        raise TypeError(f"k must be an integer or an integer array, got dtype {k.dtype}")
    k = k.astype(np.int64)
    if k.size and not (0 <= k.min() and k.max() < stop):
        raise ValueError(f"A start outside 0 to {stop - 1}: k from {k.min()} to {k.max()}")
    j = k[..., None] + np.arange(-HISTORY + 1, 1)
    exists = j >= 0
    return (np.where(exists, j, 0), exists,
            k[..., None] + np.arange(1, n_targets),
            k[..., None] + np.arange(1, n_targets + 1),
            (~exists).sum(axis=-1))


# ---- reading the documents

def _read_documents(run_dir: Path, index_path: Path, table_path: Path, pins: Pins) -> _Documents:
    # 1. The table.
    table_sha256 = hashlib.sha256(table_path.read_bytes()).hexdigest()
    _require(table_sha256 == pins.table_sha256,
             f"The family table {table_path.name} has SHA-256 {table_sha256}, pinned "
             f"{pins.table_sha256}")
    rows, split_of = v1_sampling.read_table(table_path)
    row_of = {row.family_id: row for row in rows}
    unknown = sorted(set(split_of.values()) - set(SPLITS))
    _require(not unknown, f"The table holds the splits {unknown}, expected {SPLITS}")
    counted = {split: sum(value == split for value in split_of.values()) for split in SPLITS}
    _require(counted == dict(pins.families),
             f"The table has {counted} families, pinned {dict(pins.families)}")

    # 2. The index.
    index_bytes = index_path.read_bytes()
    index_sha256 = hashlib.sha256(index_bytes).hexdigest()
    _require(index_sha256 == pins.index_sha256,
             f"The index {index_path.name} has SHA-256 {index_sha256}, pinned "
             f"{pins.index_sha256}")
    index = json.loads(index_bytes)
    _require(index.get("families_sha256") == pins.table_sha256,
             f"The index names the family table {index.get('families_sha256')}, pinned "
             f"{pins.table_sha256}")
    runs = index.get("runs") or []
    _require(len(runs) == 1 and runs[0].get("run_id") == pins.run_id,
             f"The index lists the runs {[run.get('run_id') for run in runs]}, expected only "
             f"{pins.run_id}")
    _require(runs[0].get("manifest_sha256") == pins.manifest_sha256,
             f"The index gives the run the manifest {runs[0].get('manifest_sha256')}, pinned "
             f"{pins.manifest_sha256}")
    source_revision = str(runs[0].get("source_revision"))
    _require(source_revision.startswith(pins.source_revision),
             f"The index gives the run the revision {source_revision}, pinned "
             f"{pins.source_revision}")

    entries: dict[str, dict] = {}
    for entry in index.get("trajectories") or []:
        trajectory_id = entry.get("trajectory_id")
        _require(isinstance(trajectory_id, str) and trajectory_id not in entries,
                 f"The index lists {trajectory_id!r} twice or without an ID")
        try:
            family_id, sector, variant, drive_id = schema.parse_trajectory_id(trajectory_id)
            name = schema.archive_name(trajectory_id)
        except ValueError as error:
            raise SourceError(f"The index holds a malformed entry: {error}") from None
        _require(sector == pins.sector == entry.get("sector") and variant == pins.variant,
                 f"{trajectory_id} is not of sector {pins.sector} and variant {pins.variant}")
        _require(family_id == entry.get("family_id") and drive_id == entry.get("drive_id"),
                 f"{trajectory_id}: the entry's family or drive is not that of its ID")
        _require(entry.get("file") == name,
                 f"{trajectory_id}: the entry's file is {entry.get('file')!r}, expected {name!r}")
        _require(entry.get("run_id") == pins.run_id,
                 f"{trajectory_id}: stored in run {entry.get('run_id')!r}, expected {pins.run_id}")
        _require(family_id in split_of, f"{trajectory_id}: family {family_id} is not in the table")
        _require(entry.get("split") == split_of[family_id],
                 f"{trajectory_id}: the index puts it in {entry.get('split')!r}, the table puts "
                 f"family {family_id} in {split_of[family_id]!r}")
        _require(isinstance(entry.get("sha256"), str)
                 and _SHA256_RE.fullmatch(entry["sha256"]) is not None,
                 f"{trajectory_id}: the entry carries no SHA-256")
        _require(isinstance(entry.get("n_bytes"), int) and not isinstance(entry["n_bytes"], bool)
                 and entry["n_bytes"] > 0, f"{trajectory_id}: the entry carries no size")
        entries[trajectory_id] = {"trajectory_id": trajectory_id, "family_id": family_id,
                                  "drive_id": drive_id, "split": entry["split"], "file": name,
                                  "sha256": entry["sha256"], "n_bytes": entry["n_bytes"]}

    drives_of: dict[str, list[str]] = {}
    families_in: dict[str, set[str]] = {split: set() for split in SPLITS}
    for entry in entries.values():
        drives_of.setdefault(entry["family_id"], []).append(entry["drive_id"])
        families_in[entry["split"]].add(entry["family_id"])
    for family_id in sorted(split_of):
        _require(sorted(drives_of.get(family_id, [])) == sorted(DRIVES),
                 f"Family {family_id} has the drives {sorted(drives_of.get(family_id, []))} in "
                 f"the index, expected the seven {sorted(DRIVES)}")
    _require(len(entries) == len(DRIVES) * len(split_of),
             f"The index has {len(entries)} entries, expected {len(DRIVES) * len(split_of)}")
    for position, first in enumerate(SPLITS):
        for second in SPLITS[position + 1:]:
            shared = sorted(families_in[first] & families_in[second])
            _require(not shared, f"Families {shared[:5]} are in both {first} and {second}")
    counted = {split: len(families_in[split]) for split in SPLITS}
    _require(counted == dict(pins.families),
             f"The index has {counted} families, pinned {dict(pins.families)}")
    listed_families = index.get("families") or {}
    _require(set(listed_families) == set(split_of),
             "The families of the index are not those of the table")
    for family_id, family in listed_families.items():
        _require(family.get("split") == split_of[family_id]
                 and family.get("class") == row_of[family_id].cls,
                 f"Family {family_id}: the index's split or class is not the table's")

    # 3. The run's manifest, compared as a document.
    manifest_bytes = (run_dir / "manifest.json").read_bytes()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    _require(manifest_sha256 == pins.manifest_sha256,
             f"The manifest of {run_dir.name} has SHA-256 {manifest_sha256}, pinned "
             f"{pins.manifest_sha256}")
    manifest = json.loads(manifest_bytes)
    header = manifest.get("header") or {}
    _require(header.get("run_id") == pins.run_id
             and header.get("families_sha256") == pins.table_sha256
             and str(header.get("source_revision")) == source_revision,
             "The manifest's run ID, family table or revision is not the index's")
    listed: dict[str, tuple] = {}
    for row in manifest.get("trajectories") or []:
        _require(row.get("file") not in listed, f"The manifest lists {row.get('file')!r} twice")
        listed[row.get("file")] = (row.get("trajectory_id"), row.get("sha256"), row.get("n_bytes"))
    indexed = {entry["file"]: (entry["trajectory_id"], entry["sha256"], entry["n_bytes"])
               for entry in entries.values()}
    if listed != indexed:
        differ = sorted(name for name in set(listed) | set(indexed)
                        if listed.get(name) != indexed.get(name))
        raise SourceError(f"The manifest and the index differ on {len(differ)} files, the "
                          f"first of them {differ[:3]}")

    # 4. The names in the directory. A listing: no file is opened.
    names = set(os.listdir(run_dir / "trajectories"))
    if names != set(indexed):
        differ = sorted(names ^ set(indexed))
        raise SourceError(f"The trajectories directory and the index differ on {len(differ)} "
                          f"names, the first of them {differ[:3]}")
    return _Documents(run_dir, pins, row_of, dict(split_of), entries, source_revision)


def _archive_bytes(documents: _Documents, entry: Mapping, *, check_sha256: bool) -> bytes:
    """Read an archive of an allowed split once and hold its bytes to the index."""
    if entry["split"] not in ALLOWED:  # a second guard behind the callers' own
        raise Sealed(f"{entry['trajectory_id']} belongs to the sealed split {entry['split']!r}")
    data = (documents.run_dir / "trajectories" / entry["file"]).read_bytes()
    if check_sha256:
        if len(data) != entry["n_bytes"]:
            raise SourceError(f"{entry['file']} has {len(data)} bytes, the index says "
                              f"{entry['n_bytes']}")
        digest = hashlib.sha256(data).hexdigest()
        if digest != entry["sha256"]:
            raise SourceError(f"{entry['file']} has SHA-256 {digest}, the index says "
                              f"{entry['sha256']}")
    return data


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise SourceError(message)


def _index(value: object, name: str) -> int:
    """Return `value` as an int, refusing floats and booleans that would index by accident."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
