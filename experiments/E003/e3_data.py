"""The data layer of E003: the verified source of Dataset v2, the sealed reader, the input rows,
the targets, the scales and the phases of a drive.

Everything that reads Dataset v2 goes through this module. NumPy only.

What is here
------------
`verify_source`  the index's digest and both table hashes, the names in the run directory,
                 the SHA-256 of every training and validation archive, and the size of every
                 test archive, which is never opened.
`Source`         the sealed reader. `load` returns one trajectory, `stack` a split. The test
                 split, a test family's trajectory and anything sealed raise `Sealed` before a
                 path is built.
`tokens`         the 383-value input rows of section 3 of the brief, in physical units.
`positions`      the rotary positions 0, 0, 1, ..., K - 1.
`targets`        the next states Y and the rates (state[k + 1] - state[k]) / h, in float64.
`fit_scales`     the two rate scales and three input scales, from the training stack only,
                 as a frozen `Scales` record that saves to and loads from `scales.json`.
`switch_mask`, `phase`
                 which intervals change the drive, and the phase of every interval.

Conventions
-----------
- Hartree atomic units: x in bohr, t and h in a.u., potentials in hartree, n in bohr^-1, the
  link current j in a.u.^-1 (particles per unit time), rates per a.u. All arrays are float64.
  Nothing is renormalised, clipped or centred.
- The 128 sites are x[i] = (i - 63.5) * 0.2 bohr. Link i joins site i and site i + 1, so
  `j` has 127 columns, and positive current flows towards larger x.
- `u[k]` is the drive on interval k, from t[k] to t[k + 1]. It pairs with frame k.
- An input row is [n, j, v] with the slices DENSITY = 0:128, CURRENT = 128:255 and
  POTENTIAL = 255:383. Row 0 is the preparation [n[0], j[0], v0]. Row k + 1 is the interval
  row [n[k], j[k], v0 + u[k]] for k = 0, ..., K - 1. The state at frame K is never an input.
- Interval k's target is state[k + 1] = [n[k + 1], j[k + 1]], predicted at row k + 1. The
  preparation row has no target.

The seal
--------
The test families are sealed. This module learns a family's split from the index, which
`v2_index.check` holds to the frozen family table. For a test archive it compares the size
on disk with the index (`os.stat`) and the name in a directory listing, and it never opens the
file: not to hash it and not to read a header. Its hash is the one the index recorded when it
was built.

The modules of E001 are flat and imported by their bare names, so this module appends
`experiments/E001` to `sys.path`. No module of E003 may take the name of a module of E001 or
E002.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import math
import numbers
import os
import stat
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np

_HERE = Path(__file__).resolve().parent
_E001 = _HERE.parent / "E001"
for _path in (_HERE, _E001):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

import schema  # noqa: E402
import v1_windows  # noqa: E402
import v2_index  # noqa: E402

log = logging.getLogger("e003.data")

TRAIN, VALIDATION, TEST = v2_index.SPLITS
SPLITS = v2_index.SPLITS
ALLOWED = (TRAIN, VALIDATION)
DRIVES = v2_index.DRIVES

# Section 2 of the brief: the grid, and the row layout of section 3.
N_SITES = 128
N_LINKS = N_SITES - 1
STATE_WIDTH = N_SITES + N_LINKS
ROW_WIDTH = STATE_WIDTH + N_SITES
DENSITY = slice(0, N_SITES)
CURRENT = slice(N_SITES, STATE_WIDTH)
POTENTIAL = slice(STATE_WIDTH, ROW_WIDTH)
STATE = slice(0, STATE_WIDTH)
DX_BOHR = 0.2
X_BOHR = (np.arange(N_SITES) - (N_SITES - 1) / 2) * DX_BOHR
N_ELECTRONS = 1

QUIET, ONSET, SWITCH, FREE = "quiet", "onset", "switch", "free"
PHASES = (QUIET, ONSET, SWITCH, FREE)

SCALES_VERSION = "lqm-e003-scales-1"

# A density, or anything computed from it, asked of a sealed split. The class E002 uses too.
Sealed = v1_windows.Sealed

_READ = ("x", "t", "v0", "u", "n", "j_link")
STACK_KEYS = ("split", "run_id", "index_digest", "h", "trajectory_ids", "family", "class",
              "drive", "s", "A", "J", "x", "t", "n", "j", "v0", "u")
TRAJECTORY_KEYS = ("trajectory_id", "family", "class", "split", "drive", "s", "A", "J", "x", "t",
                   "n", "j", "v0", "u")


class SourceError(ValueError):
    """The index, a table, the run directory or an archive is not what Dataset v2 requires."""


class Targets(NamedTuple):
    """The supervision of `targets`: next states and rates, both (..., K, 255) float64."""

    Y: np.ndarray
    rates: np.ndarray


class _Documents(NamedTuple):
    run_dir: Path
    header: dict
    entries: dict[str, dict]


# ---- the source

def expected_switches(drive: str, A: int, J: int) -> tuple[int, ...]:
    """Return the intervals at which drive `drive` changes, by the drive table of the brief.

    Z never switches. C and L switch on at interval 0, because the drive before the first
    interval is zero. P and D switch at A and at J.
    """
    switches = {"Z": (), "C": (0,), "P": (A, J), "L": (0,), "D": (A, J)}
    if drive not in switches:
        raise ValueError(f"Unknown drive {drive!r}. Drives: {DRIVES}")
    return switches[drive]


def verify_source(index_path: Path, run_dir: Path, *, family_table: Path = v2_index.FAMILY_TABLE,
                  drive_table: Path = v2_index.DRIVE_TABLE,
                  family_table_sha256: str = v2_index.FAMILY_TABLE_SHA256) -> dict:
    """Verify a run of Dataset v2 against its index and return a JSON-serialisable record.

    Checked, each with a `SourceError` that says what differs:

    1. The index's digest is that of its content, and every field the two tables determine
       equals what the tables give (`v2_index.check`). The family table carries the pinned
       SHA-256 and the drive table the SHA-256 the index recorded.
    2. The run directory's name is the index's run ID.
    3. The names in `trajectories/` are exactly the index's. This lists a directory.
    4. Every archive is a regular file of the size the index gives. This is `os.stat`.
    5. Every training and validation archive has the SHA-256 the index gives.

    A test archive is never opened: steps 3 and 4 are all it gets. A change to a test archive
    that keeps its size is therefore not seen here. Rebuilding the index sees it.
    """
    documents = _read_documents(Path(index_path), Path(run_dir), family_table, drive_table,
                                family_table_sha256)
    hashed = dict.fromkeys(SPLITS, 0)
    n_bytes = 0
    for trajectory_id in sorted(documents.entries):
        entry = documents.entries[trajectory_id]
        if entry["split"] not in ALLOWED:
            continue  # sealed: its size was checked by stat, and it is not opened
        n_bytes += len(_archive_bytes(documents, entry))
        hashed[entry["split"]] += 1
    header = documents.header
    record = {
        "ok": True,
        "run_id": header["run_id"],
        "variant": header["variant"],
        "h": header["h"],
        "n_intervals": header["n_intervals"],
        "index_digest": header["digest"],
        "family_table_sha256": header["family_table"]["sha256"],
        "drive_table_sha256": header["drive_table"]["sha256"],
        "families": dict(header["counts"]["families"]),
        "trajectories": dict(header["counts"]["trajectories"]),
        "archives_hashed": hashed,
        "bytes_hashed": n_bytes,
        "sealed": [split for split in SPLITS if split not in ALLOWED],
        "sealed_archives_checked_by_size": sum(entry["split"] not in ALLOWED
                                               for entry in documents.entries.values()),
        "test_archives_opened": 0,
    }
    log.info("Source %s verified: %s archives hashed", header["run_id"], hashed)
    return record


class Source:
    """The one reader of a run of Dataset v2.

    Parameters
    ----------
    run_dir
        The run directory, which holds `trajectories/`.
    index
        The path of the run's index, `experiments/E003/dataset-v2/index.json`.
    family_table, drive_table, family_table_sha256
        The tables and the family table's pinned hash. The defaults are the official ones.

    Making a `Source` runs steps 1 to 4 of `verify_source`, which open no archive. `load`
    reads an archive once, holds those bytes to the index's SHA-256 and parses the same bytes.
    """

    allowed = ALLOWED

    def __init__(self, run_dir: Path, index: Path, *, family_table: Path = v2_index.FAMILY_TABLE,
                 drive_table: Path = v2_index.DRIVE_TABLE,
                 family_table_sha256: str = v2_index.FAMILY_TABLE_SHA256) -> None:
        self._documents = _read_documents(Path(index), Path(run_dir), family_table, drive_table,
                                          family_table_sha256)

    @property
    def run_id(self) -> str:
        return self._documents.header["run_id"]

    @property
    def index_digest(self) -> str:
        return self._documents.header["digest"]

    @property
    def h(self) -> float:
        """The interval length in a.u."""
        return self._documents.header["h"]

    @property
    def n_intervals(self) -> int:
        return self._documents.header["n_intervals"]

    def trajectory_ids(self, split: str) -> tuple[str, ...]:
        """Return the trajectory IDs of an allowed split, sorted as strings.

        Every ID of Dataset v2 has the same width, so this is by family and then by drive in
        the order C, D, L, P, Z. It is the order of `stack`.
        """
        self._require_split(split)
        return tuple(sorted(trajectory_id for trajectory_id, entry
                            in self._documents.entries.items() if entry["split"] == split))

    def load(self, trajectory_id: str) -> dict:
        """Return one trajectory of an allowed split.

        Keys, in the order of `TRAJECTORY_KEYS`: `trajectory_id`, `family`, `class`, `split`,
        `drive`, the family's `s`, `A` and `J` from the index, and the float64 arrays

            x  (128,) bohr         t  (K + 1,) a.u.
            n  (K + 1, 128) bohr^-1
            j  (K + 1, 127) a.u.^-1, the archive's `j_link`
            v0 (128,) hartree, the static potential
            u  (K, 128) hartree, the drive of each interval

        Refused with `SourceError`: bytes that are not the index's, a file that is not an
        archive, keys that are not those of the schema, IDs that are not the index's, a
        dtype that is not float64 exactly, a shape that is not that of K and 128 sites, a
        value that is not finite, a grid that is not x = (i - 63.5) * 0.2 bohr, times that are
        not k * h, a particle number off by more than 1e-8 or a density below -1e-12 bohr^-1
        (the E001 brief's limits, which E002 also used), and a drive whose switches are not
        those the drive table gives (`expected_switches`).
        """
        entry = self._allowed_entry(trajectory_id)
        data = _archive_bytes(self._documents, entry)
        header = self._documents.header
        n_intervals = header["n_intervals"]
        name = entry["file"]
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                files = list(archive.files)
                if len(files) != len(set(files)) or set(files) != set(schema.expected_keys(
                        v2_index.SECTOR)):
                    raise SourceError(f"{name}: the keys {sorted(files)} are not those of "
                                      f"schema {schema.SCHEMA_VERSION}")
                ids = {key: archive[key] for key in schema.ID_FIELDS}
                arrays = {key: archive[key] for key in _READ}
        except SourceError:
            raise
        except Exception as error:  # a file that is not an archive of the schema
            raise SourceError(f"{name} cannot be read as a trajectory archive: {error}") from None

        expected_ids = {
            "schema_version": schema.SCHEMA_VERSION, "run_id": header["run_id"],
            "family_id": entry["family_id"],
            "system_id": schema.make_system_id(entry["family_id"], v2_index.SECTOR,
                                               header["variant"]),
            "trajectory_id": trajectory_id, "drive_id": entry["drive_id"],
            "sector": v2_index.SECTOR}
        for key, expected in expected_ids.items():
            value = ids[key]
            if value.ndim != 0 or value.dtype.kind != "U" or str(value[()]) != expected:
                raise SourceError(f"{name}: the archive's {key} is not the index's {expected!r}")
        shapes = schema.expected_shapes(v2_index.SECTOR, N_SITES, n_intervals)
        for key, values in arrays.items():
            if values.dtype != np.float64:
                raise SourceError(f"{name}: {key} is stored as {values.dtype}, not float64")
            if values.shape != shapes[key]:
                raise SourceError(f"{name}: {key} has shape {values.shape}, expected {shapes[key]}")
            if not np.isfinite(values).all():
                raise SourceError(f"{name}: {key} holds a value that is not finite")
        x, t, n, u = arrays["x"], arrays["t"], arrays["n"], arrays["u"]
        if np.abs(x - X_BOHR).max() > schema.GRID_ATOL:
            raise SourceError(f"{name}: x is not the grid (i - 63.5) * {DX_BOHR} bohr")
        if np.abs(t - np.arange(n_intervals + 1) * header["h"]).max() > schema.GRID_ATOL:
            raise SourceError(f"{name}: t is not {n_intervals + 1} samples at h = {header['h']} a.u.")
        quality = v1_windows.check_input_quality(n, x, N_ELECTRONS)
        if not quality.ok:
            raise SourceError(f"{name}: {quality.reason}")
        found = tuple(int(k) for k in np.flatnonzero(switch_mask(u)))
        expected = expected_switches(entry["drive_id"], entry["A"], entry["J"])
        if found != expected:
            raise SourceError(f"{name}: the drive switches at intervals {found}, the drive table "
                              f"gives {expected} for {entry['drive_id']} with A = {entry['A']} "
                              f"and J = {entry['J']}")
        return {"trajectory_id": trajectory_id, "family": entry["family_id"],
                "class": entry["class"], "split": entry["split"], "drive": entry["drive_id"],
                "s": entry["s"], "A": entry["A"], "J": entry["J"], "x": x, "t": t, "n": n,
                "j": arrays["j_link"], "v0": arrays["v0"], "u": u}

    def stack(self, split: str) -> dict:
        """Return every trajectory of an allowed split as arrays, in the order of `trajectory_ids`.

        Keys, in the order of `STACK_KEYS`, for T trajectories and K intervals:

            split, run_id, index_digest   str
            h                             float, a.u.
            trajectory_ids                list of T IDs
            family, class, drive          lists of T strings
            s, A, J                       (T,) int64, from the drive table
            x (128,) bohr, t (K + 1,) a.u., the same for every trajectory
            n (T, K + 1, 128), j (T, K + 1, 127), v0 (T, 128), u (T, K, 128), float64

        The static potential must be the same, bit for bit, in the five trajectories of a
        family. In float64 the 840 training trajectories take about 0.26 GB.
        """
        ids = self.trajectory_ids(split)
        if not ids:
            raise SourceError(f"The split {split!r} has no trajectory")
        n_trajectories, n_intervals = len(ids), self.n_intervals
        n = np.empty((n_trajectories, n_intervals + 1, N_SITES))
        j = np.empty((n_trajectories, n_intervals + 1, N_LINKS))
        v0 = np.empty((n_trajectories, N_SITES))
        u = np.empty((n_trajectories, n_intervals, N_SITES))
        labels: dict[str, list] = {key: [] for key in ("family", "class", "drive", "s", "A", "J")}
        x = t = None
        first_of: dict[str, int] = {}
        for index, trajectory_id in enumerate(ids):
            one = self.load(trajectory_id)
            if x is None:
                x, t = one["x"], one["t"]
            elif not (np.array_equal(x, one["x"]) and np.array_equal(t, one["t"])):
                raise SourceError(f"{trajectory_id} is stored on another grid than {ids[0]}")
            n[index], j[index], v0[index], u[index] = one["n"], one["j"], one["v0"], one["u"]
            for key in labels:
                labels[key].append(one[key])
            first = first_of.setdefault(one["family"], index)
            if not np.array_equal(v0[first], v0[index]):
                raise SourceError(f"{trajectory_id} and {ids[first]} are of one family and carry "
                                  f"different static potentials")
        log.info("Stacked %d %s trajectories of %d families", n_trajectories, split,
                 len(first_of))
        return {"split": split, "run_id": self.run_id, "index_digest": self.index_digest,
                "h": self.h, "trajectory_ids": list(ids), "family": labels["family"],
                "class": labels["class"], "drive": labels["drive"],
                "s": np.array(labels["s"], dtype=np.int64),
                "A": np.array(labels["A"], dtype=np.int64),
                "J": np.array(labels["J"], dtype=np.int64),
                "x": x, "t": t, "n": n, "j": j, "v0": v0, "u": u}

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


# ---- input rows and targets

def tokens(n: np.ndarray, j: np.ndarray, v0: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Return the input rows X of section 3 of the brief, in physical units, float64.

    For R drive rows `u` (..., R, 128), the densities `n` (..., F, 128) and currents
    `j` (..., F, 127) hold F = R + 1 frames (a whole trajectory, whose last frame is a target
    only and never enters X) or F = R frames (a prefix, as a rollout has). `v0` is (..., 128).
    Leading axes must agree. With state = [n, j] on the last axis:

        X[..., 0, :]  = [state[0], v0]                    the preparation row
        X[..., 1:, :] = [state[:R], v0 + u]               row k + 1 is interval k

    so X is (..., R + 1, 383). Inputs that are not float64 raise TypeError: the rows are built
    in the precision the brief fixes, and the caller casts afterwards.
    """
    n, j, v0, u = (_float64(value, name) for value, name in ((n, "n"), (j, "j"), (v0, "v0"),
                                                               (u, "u")))
    if n.ndim < 2 or j.ndim != n.ndim or u.ndim != n.ndim or v0.ndim != n.ndim - 1:
        raise ValueError(f"Need n (..., F, 128), j (..., F, 127), v0 (..., 128) and "
                         f"u (..., R, 128), got {n.shape}, {j.shape}, {v0.shape}, {u.shape}")
    if (n.shape[-1], j.shape[-1], v0.shape[-1], u.shape[-1]) != (N_SITES, N_LINKS, N_SITES,
                                                                  N_SITES):
        raise ValueError(f"Need 128 sites and 127 links, got n {n.shape}, j {j.shape}, "
                         f"v0 {v0.shape}, u {u.shape}")
    batch = n.shape[:-2]
    if j.shape[:-2] != batch or u.shape[:-2] != batch or v0.shape[:-1] != batch:
        raise ValueError(f"Leading axes differ: n {n.shape}, j {j.shape}, v0 {v0.shape}, "
                         f"u {u.shape}")
    rows = u.shape[-2]
    if rows < 1 or j.shape[-2] != n.shape[-2] or n.shape[-2] not in (rows, rows + 1):
        raise ValueError(f"Need F = R or R + 1 frames for R >= 1 drive rows, got {n.shape[-2]} "
                         f"frames of n, {j.shape[-2]} of j and {rows} rows of u")
    state = np.concatenate((n, j), axis=-1)[..., :rows, :]
    X = np.empty(batch + (rows + 1, ROW_WIDTH), dtype=np.float64)
    X[..., 0, :] = np.concatenate((state[..., 0, :], v0), axis=-1)
    X[..., 1:, :] = np.concatenate((state, v0[..., None, :] + u), axis=-1)
    return X


def positions(n_intervals: int) -> np.ndarray:
    """Return the rotary positions of the K + 1 rows, [0, 0, 1, ..., K - 1], int64."""
    n_intervals = _count(n_intervals, "n_intervals")
    return np.r_[0, np.arange(n_intervals)].astype(np.int64)


def targets(n: np.ndarray, j: np.ndarray, h: float) -> Targets:
    """Return the next states and the rates of section 3 of the brief, float64.

    With state = [n, j] (..., K + 1, 255): `Y = state[1:]` and `rates = diff(state) / h`, both
    (..., K, 255) along the frame axis. Row k of either belongs to interval k and to input row
    k + 1. Inputs that are not float64 raise TypeError, and h must be positive and finite.
    """
    n, j = _float64(n, "n"), _float64(j, "j")
    h = _interval(h)
    if n.ndim < 2 or j.shape[:-1] != n.shape[:-1] or (n.shape[-1], j.shape[-1]) != (N_SITES,
                                                                                    N_LINKS):
        raise ValueError(f"Need n (..., K + 1, 128) and j (..., K + 1, 127), got {n.shape} and "
                         f"{j.shape}")
    if n.shape[-2] < 2:
        raise ValueError(f"Need at least two frames, got {n.shape[-2]}")
    state = np.concatenate((n, j), axis=-1)
    return Targets(state[..., 1:, :], np.diff(state, axis=-2) / h)


# ---- scales

@dataclasses.dataclass(frozen=True)
class Scales:
    """The five scales of E003 and what they were fitted on. Made by `fit_scales`.

    s_n       bohr^-1 / a.u.  RMS of the density rate over all training trajectories,
                              intervals and sites, Z included
    s_j       a.u.^-2         RMS of the current rate, likewise over links
    sigma_n   bohr^-1         RMS of the density slice of every training input row
    sigma_j   a.u.^-1         RMS of the current slice of every training input row
    sigma_v   hartree         RMS of the potential slice of every training input row

    No mean is removed, so dividing by a scale keeps signs, relative amplitudes and zero
    current. `index_digest` is the digest of the dataset index the stack came from and
    `train_families_sha256` the SHA-256 of the canonical JSON of the sorted list of training
    family IDs (`families_sha256`).
    """

    h: float
    run_id: str
    index_digest: str
    train_families_sha256: str
    n_families: int
    n_trajectories: int
    s_n: float
    s_j: float
    sigma_n: float
    sigma_j: float
    sigma_v: float
    version: str = SCALES_VERSION

    def __post_init__(self) -> None:
        if self.version != SCALES_VERSION:
            raise ValueError(f"Scales of version {self.version!r}, expected {SCALES_VERSION!r}")
        _interval(self.h)
        for name in ("index_digest", "train_families_sha256"):
            value = getattr(self, name)
            if not (isinstance(value, str) and len(value) == 64
                    and all(c in "0123456789abcdef" for c in value)):
                raise ValueError(f"{name} must be 64 lower-case hex digits, got {value!r}")
        if not isinstance(self.run_id, str) or schema.RUN_RE.fullmatch(self.run_id) is None:
            raise ValueError(f"Not a run ID: {self.run_id!r}")
        for name in ("n_families", "n_trajectories"):
            _count(getattr(self, name), name)
        for name in ("s_n", "s_j", "sigma_n", "sigma_j", "sigma_v"):
            value = getattr(self, name)
            if (not isinstance(value, float) or isinstance(value, bool)
                    or not (math.isfinite(value) and value > 0)):
                raise ValueError(f"{name} is {value!r}: a scale must be a positive finite float")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def save(self, path: Path) -> Path:
        """Write the scales as JSON to a new file. An existing file raises FileExistsError."""
        path = Path(path)
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(self.to_dict(), indent=1, sort_keys=True,
                                    allow_nan=False) + "\n")
        return path

    @classmethod
    def load(cls, path: Path) -> Scales:
        """Read scales written by `save`. The keys must be exactly those of the record."""
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        names = {field.name for field in dataclasses.fields(cls)}
        if not isinstance(document, dict) or set(document) != names:
            raise ValueError(f"{Path(path).name} does not hold exactly the keys {sorted(names)}")
        return cls(**document)


def families_sha256(family_ids: Sequence[str]) -> str:
    """Return the SHA-256 of the canonical JSON of the sorted, distinct family IDs."""
    ids = sorted(set(family_ids))
    canonical = json.dumps(ids, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fit_scales(stack: Mapping, h: float) -> Scales:
    """Return the scales of E003 fitted on a training stack from `Source.stack("train")`.

    The rate scales are the RMS of `targets(n, j, h).rates` per field over every trajectory,
    interval and component, including the undriven Z. The input scales are the RMS of each
    slice of `tokens(n, j, v0, u)` over every row: the preparation and the K interval rows of
    every trajectory, so n[0] is counted twice per trajectory and n[K] not at all, as the
    network sees them. Each sum is taken a trajectory at a time and combined with `math.fsum`,
    so the result does not depend on the order of the trajectories.

    Refused with ValueError: a stack whose split is not "train", an `h` that is not the
    stack's, and values that are not finite or give a scale that is not positive.
    """
    if not isinstance(stack, Mapping) or stack.get("split") != TRAIN:
        split = stack.get("split") if isinstance(stack, Mapping) else None
        raise ValueError(f"Scales are fitted on the training split only, not on {split!r}")
    h = _interval(h)
    if stack.get("h") != h:
        raise ValueError(f"h = {h} a.u. is not the stack's h = {stack.get('h')} a.u.")
    n, j, v0, u = (np.asarray(stack[key]) for key in ("n", "j", "v0", "u"))
    family = list(stack["family"])
    if n.ndim != 3 or not len(n) == len(j) == len(v0) == len(u) == len(family) > 0:
        raise ValueError(f"Not a stack: n {n.shape}, j {j.shape}, v0 {v0.shape}, u {u.shape}, "
                         f"{len(family)} families")
    sums: dict[str, list[float]] = {name: [] for name in ("s_n", "s_j", "sigma_n", "sigma_j",
                                                          "sigma_v")}
    counts = dict.fromkeys(sums, 0)
    for index in range(len(n)):
        X = tokens(n[index], j[index], v0[index], u[index])
        rates = targets(n[index], j[index], h).rates
        for name, part in (("s_n", rates[:, DENSITY]), ("s_j", rates[:, CURRENT]),
                           ("sigma_n", X[:, DENSITY]), ("sigma_j", X[:, CURRENT]),
                           ("sigma_v", X[:, POTENTIAL])):
            if not np.isfinite(part).all():
                raise ValueError(f"Trajectory {index} of the stack holds a value that is not "
                                 f"finite")
            sums[name].append(float(np.square(part).sum()))
            counts[name] += part.size
    values = {name: math.sqrt(math.fsum(sums[name]) / counts[name]) for name in sums}
    return Scales(h=h, run_id=str(stack["run_id"]), index_digest=str(stack["index_digest"]),
                  train_families_sha256=families_sha256(family), n_families=len(set(family)),
                  n_trajectories=len(n), **values)


# ---- phases of a drive

def switch_mask(u: np.ndarray) -> np.ndarray:
    """Return which intervals change the drive, (..., K) bool for u (..., K, sites).

    Interval k is a field-switch interval when u[k] != u[k - 1] at any site, with u[-1] = 0:
    the drive before the first interval is zero, as the system starts from rest.
    """
    u = np.asarray(u)
    if u.ndim < 2:
        raise ValueError(f"Need u (..., K, sites), got shape {u.shape}")
    before = np.concatenate((np.zeros_like(u[..., :1, :]), u[..., :-1, :]), axis=-2)
    return (u != before).any(axis=-1)


def phase(u: np.ndarray) -> np.ndarray:
    """Return the phase of every interval, (..., K) of the strings in `PHASES`.

    quiet   before the first switch, and every interval of a drive that never switches (Z)
    onset   the first switch
    switch  every later switch
    free    every other interval after the first switch
    """
    mask = switch_mask(u)
    seen = np.cumsum(mask, axis=-1)
    labels = np.full(mask.shape, FREE, dtype=f"<U{max(map(len, PHASES))}")
    labels[seen == 0] = QUIET
    labels[mask & (seen == 1)] = ONSET
    labels[mask & (seen > 1)] = SWITCH
    return labels


# ---- reading the documents

def _read_documents(index_path: Path, run_dir: Path, family_table: Path, drive_table: Path,
                    family_table_sha256: str) -> _Documents:
    if not index_path.is_file():
        raise SourceError(f"The index {index_path} is not a file. verify_source takes "
                          f"(index_path, run_dir) and Source takes (run_dir, index)")
    if not (run_dir / v2_index.TRAJECTORIES).is_dir():
        raise SourceError(f"{run_dir} is not a run directory with {v2_index.TRAJECTORIES}/")
    try:
        index = v2_index.read(index_path)
        v2_index.check(index, family_table=family_table, drive_table=drive_table,
                       family_table_sha256=family_table_sha256)
    except v2_index.IndexRefused as error:
        raise SourceError(str(error)) from None
    header = index["header"]
    if run_dir.name != header["run_id"]:
        raise SourceError(f"The run directory is {run_dir.name!r}, the index is of run "
                          f"{header['run_id']!r}")
    entries = {entry["trajectory_id"]: dict(entry) for entry in index["trajectories"]}

    # A listing and a stat per archive: no archive is opened here.
    names = set(os.listdir(run_dir / v2_index.TRAJECTORIES))
    indexed = {entry["file"].split("/", 1)[1] for entry in entries.values()}
    if names != indexed:
        differ = sorted(names ^ indexed)
        raise SourceError(f"The trajectories directory and the index differ on {len(differ)} "
                          f"names, the first of them {differ[:3]}")
    for entry in entries.values():
        status = os.stat(run_dir / entry["file"])
        if not stat.S_ISREG(status.st_mode):
            raise SourceError(f"{entry['file']} is not a regular file")
        if status.st_size != entry["n_bytes"]:
            raise SourceError(f"{entry['file']} has {status.st_size} bytes, the index says "
                              f"{entry['n_bytes']}")
    return _Documents(run_dir, header, entries)


def _archive_bytes(documents: _Documents, entry: Mapping) -> bytes:
    """Read an archive of an allowed split once and hold its bytes to the index."""
    if entry["split"] not in ALLOWED:  # a second guard behind the callers' own
        raise Sealed(f"{entry['trajectory_id']} belongs to the sealed split {entry['split']!r}")
    data = (documents.run_dir / entry["file"]).read_bytes()
    if len(data) != entry["n_bytes"]:
        raise SourceError(f"{entry['file']} has {len(data)} bytes, the index says "
                          f"{entry['n_bytes']}")
    found = hashlib.sha256(data).hexdigest()
    if found != entry["sha256"]:
        raise SourceError(f"{entry['file']} has SHA-256 {found}, the index says {entry['sha256']}")
    return data


def _float64(value: object, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.float64:
        raise TypeError(f"{name} must be float64, got {array.dtype}")
    return array


def _interval(h: object) -> float:
    if isinstance(h, (bool, np.bool_)) or not isinstance(h, numbers.Real):
        raise TypeError(f"h must be a real number in a.u., got {h!r}")
    h = float(h)
    if not (math.isfinite(h) and h > 0):
        raise ValueError(f"h must be positive and finite, got {h}")
    return h


def _count(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if int(value) < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return int(value)
