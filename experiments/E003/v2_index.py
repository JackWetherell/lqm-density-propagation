"""The index of Dataset v2: one run's archives, their hashes and their drive parameters.

    python experiments/E003/v2_index.py runs/E003/data/v2-h100-001

writes `experiments/E003/dataset-v2/index.json`, and never replaces an existing file.

What the index holds
--------------------
One entry per trajectory, sorted by trajectory ID:

    trajectory_id  `<family>.1e.<variant>.<drive>`, the E001 grammar (`schema.py`)
    family_id, drive_id
    class, split   the family's, from the family table `experiments/E001/v1_families.csv`
    s, A, J        the family's sign and switch indices, from the drive table
                   `experiments/E003/v2_drives.csv`. A and J count intervals of h = 0.1 a.u.
    file           the archive's path relative to the run directory, `trajectories/<name>`
    sha256         SHA-256 of the archive's bytes, read when the index was built
    n_bytes        size of the archive in bytes

and a header with the run ID, the variant, h (a.u.), the number of intervals K, the number of
sites, the drives, the name and SHA-256 of both tables, counts by split and the index digest.

The digest
----------
`digest(index)` is the SHA-256 of the canonical JSON of the whole index with the header's
`digest` field left out: sorted keys, separators "," and ":", no ASCII escaping, no NaN. It
depends on the content and not on the file's layout, so the indented file on disk and the
same index in memory have one digest. Python writes floats as their shortest round-trip repr
(`0.1`), which another implementation must match to reproduce the digest.

The seal
--------
Building the index reads the bytes of every archive to hash them, test families included,
because a test archive's hash must be fixed once, by the index, before the split is sealed.
It never parses an archive: no `np.load`, no zip reader, for any split. Whether the arrays
inside are what their names say is for the generator's check and for the reader of
`e3_data.py`, which opens training and validation archives only.

What is checked
---------------
The family table must carry the pinned SHA-256 of the E003 brief. The drive table must list
exactly the families of the family table, with the same class and split, ordinals 0 to N - 1,
s = +1 or -1 and 0 < A < J < K. The run's `trajectories/` directory must hold exactly the five
archives of every family, and nothing else. `check` holds an index to the same tables
without touching any archive, and `e3_data.verify_source` adds the archives.

Only the variant `v2h100` (h = 0.1 a.u., K = 100) is known. The time-resolution follow-up at
h = 0.05 and 0.025 a.u. keeps the physical switch times and recomputes the indices (brief,
section 2), so adding a variant means deciding how A and J are recorded for it.

The modules of E001 are flat and imported by their bare names, so this module appends
`experiments/E001` to `sys.path`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

_HERE = Path(__file__).resolve().parent
_E001 = _HERE.parent / "E001"
if str(_E001) not in sys.path:
    sys.path.append(str(_E001))

import schema  # noqa: E402
import v1_sampling  # noqa: E402

INDEX_VERSION = "lqm-e003-v2-index-1"
EXPERIMENT = "E003"
DATASET = "v2"
SECTOR = "1e"
DRIVES = ("Z", "C", "P", "L", "D")
SPLITS = ("train", "validation", "test")
SEALED_SPLITS = ("test",)
N_SITES = 128
TRAJECTORIES = "trajectories"
RECORD = "record.json"


class Variant(NamedTuple):
    """One time grid of Dataset v2: the interval length h in a.u. and the number of intervals."""

    h: float
    n_intervals: int


VARIANTS = {"v2h100": Variant(0.1, 100)}

FAMILY_TABLE = _E001 / "v1_families.csv"
# Section 2 of brief.md.
FAMILY_TABLE_SHA256 = "2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d"
DRIVE_TABLE = _HERE / "v2_drives.csv"
DRIVE_COLUMNS = ("ordinal", "id", "class", "split", "s", "A", "J", "a_au", "b_au",
                 "slope_ha_per_bohr", "c_right_bohr", "c_left_bohr")
INDEX_PATH = _HERE / "dataset-v2" / "index.json"

ENTRY_KEYS = ("trajectory_id", "family_id", "class", "split", "drive_id", "s", "A", "J", "file",
              "sha256", "n_bytes")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


class IndexRefused(ValueError):
    """A table, a run directory or an index is not what Dataset v2 requires."""


class DriveRow(NamedTuple):
    """One family of the drive table: what the index needs of it."""

    ordinal: int
    family_id: str
    cls: str
    split: str
    s: int
    A: int
    J: int


class Planned(NamedTuple):
    """What the tables say an index of one variant must hold, before any archive is read.

    `header` lacks `run_id`, `counts["bytes"]` and `digest`. Each entry lacks `sha256` and
    `n_bytes`. Entries are sorted by trajectory ID.
    """

    header: dict
    entries: list[dict]


# ---- the tables

def parse_drive_table(text: str, name: str = "drive table") -> dict[str, DriveRow]:
    """Return the rows of a drive table, keyed by family ID in order of ordinal.

    Refused with IndexRefused: a header other than `DRIVE_COLUMNS`, a line with another
    number of cells, an integer column that does not hold an integer, s other than +1 or -1,
    a split that is not one of `SPLITS`, a family listed twice, and ordinals that are not
    0 to N - 1. The columns a_au to c_left_bohr are the drive's recipe and are not read here.
    """
    lines = text.splitlines()
    if not lines or tuple(lines[0].split(",")) != DRIVE_COLUMNS:
        raise IndexRefused(f"{name}: the first line must be {','.join(DRIVE_COLUMNS)}")
    rows: dict[str, DriveRow] = {}
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split(",")
        if len(cells) != len(DRIVE_COLUMNS):
            raise IndexRefused(f"{name}, line {number}: {len(cells)} cells, expected "
                               f"{len(DRIVE_COLUMNS)}")
        cell = dict(zip(DRIVE_COLUMNS, cells))
        try:
            row = DriveRow(int(cell["ordinal"]), cell["id"], cell["class"], cell["split"],
                           int(cell["s"]), int(cell["A"]), int(cell["J"]))
        except ValueError:
            raise IndexRefused(f"{name}, line {number}: ordinal, s, A and J must be integers, "
                               f"got {cell['ordinal']!r}, {cell['s']!r}, {cell['A']!r}, "
                               f"{cell['J']!r}") from None
        if row.s not in (-1, 1):
            raise IndexRefused(f"{name}, line {number}: s is {row.s}, not +1 or -1")
        if row.split not in SPLITS:
            raise IndexRefused(f"{name}, line {number}: split {row.split!r} is not one of "
                               f"{SPLITS}")
        if row.family_id in rows:
            raise IndexRefused(f"{name}, line {number}: family {row.family_id} is listed twice")
        rows[row.family_id] = row
    ordinals = sorted(row.ordinal for row in rows.values())
    if ordinals != list(range(len(rows))):
        raise IndexRefused(f"{name}: the ordinals are not 0 to {len(rows) - 1}")
    return dict(sorted(rows.items(), key=lambda item: item[1].ordinal))


def read_drive_table(path: Path) -> dict[str, DriveRow]:
    """Read a drive table from a file. See `parse_drive_table`."""
    path = Path(path)
    return parse_drive_table(path.read_text(encoding="utf-8"), path.name)


def planned(variant: str = "v2h100", *, family_table: Path = FAMILY_TABLE,
            drive_table: Path = DRIVE_TABLE,
            family_table_sha256: str = FAMILY_TABLE_SHA256) -> Planned:
    """Return what an index of `variant` must hold according to the two tables.

    Reads the two tables and nothing else. See the module docstring for what is refused.
    """
    if variant not in VARIANTS:
        raise IndexRefused(f"Unknown variant {variant!r}. Known: {sorted(VARIANTS)}")
    h, n_intervals = VARIANTS[variant]
    family_table, drive_table = Path(family_table), Path(drive_table)

    family_bytes = family_table.read_bytes()
    family_sha256 = hashlib.sha256(family_bytes).hexdigest()
    if family_sha256 != family_table_sha256:
        raise IndexRefused(f"The family table {family_table.name} has SHA-256 {family_sha256}, "
                           f"pinned {family_table_sha256}")
    try:
        family_rows, split_of = v1_sampling.read_table(family_table)
    except ValueError as error:
        raise IndexRefused(str(error)) from None
    class_of = {row.family_id: row.cls for row in family_rows}
    unknown = sorted(set(split_of.values()) - set(SPLITS))
    if unknown:
        raise IndexRefused(f"The family table holds the splits {unknown}, expected {SPLITS}")

    drive_bytes = drive_table.read_bytes()
    try:
        drives = parse_drive_table(drive_bytes.decode("utf-8"), drive_table.name)
    except UnicodeDecodeError:
        raise IndexRefused(f"The drive table {drive_table.name} is not UTF-8 text") from None
    if set(drives) != set(split_of):
        differ = sorted(set(drives) ^ set(split_of))
        raise IndexRefused(f"The drive table and the family table differ on {len(differ)} "
                           f"families, the first of them {differ[:3]}")
    for family_id, row in drives.items():
        if (row.cls, row.split) != (class_of[family_id], split_of[family_id]):
            raise IndexRefused(f"Family {family_id}: the drive table says {row.cls} and "
                               f"{row.split}, the family table {class_of[family_id]} and "
                               f"{split_of[family_id]}")
        if not 0 < row.A < row.J < n_intervals:
            raise IndexRefused(f"Family {family_id}: switch indices A = {row.A} and J = {row.J} "
                               f"are not 0 < A < J < {n_intervals}")

    entries = []
    for family_id, row in drives.items():
        system_id = schema.make_system_id(family_id, SECTOR, variant)
        for drive_id in DRIVES:
            trajectory_id = schema.make_trajectory_id(system_id, drive_id)
            entries.append({"trajectory_id": trajectory_id, "family_id": family_id,
                            "class": row.cls, "split": row.split, "drive_id": drive_id,
                            "s": row.s, "A": row.A, "J": row.J,
                            "file": f"{TRAJECTORIES}/{schema.archive_name(trajectory_id)}"})
    entries.sort(key=lambda entry: entry["trajectory_id"])
    header = {
        "index_version": INDEX_VERSION, "experiment": EXPERIMENT, "dataset": DATASET,
        "schema_version": schema.SCHEMA_VERSION, "sector": SECTOR, "variant": variant,
        "h": h, "n_intervals": n_intervals, "n_sites": N_SITES, "drives": list(DRIVES),
        "family_table": {"file": family_table.name, "sha256": family_sha256},
        "drive_table": {"file": drive_table.name,
                        "sha256": hashlib.sha256(drive_bytes).hexdigest()},
        "counts": {
            "families": {split: sum(row.split == split for row in drives.values())
                         for split in SPLITS},
            "trajectories": {split: sum(entry["split"] == split for entry in entries)
                             for split in SPLITS}},
    }
    return Planned(header, entries)


# ---- building, writing and checking

def build(run_dir: Path, *, variant: str = "v2h100", family_table: Path = FAMILY_TABLE,
          drive_table: Path = DRIVE_TABLE,
          family_table_sha256: str = FAMILY_TABLE_SHA256) -> dict:
    """Return the index of the run in `run_dir`, which holds `record.json` and `trajectories/`.

    The run ID is the name of the directory. Every archive's bytes are read once and hashed.
    No archive is parsed, test or not. Raises IndexRefused naming what is wrong.
    """
    run_dir = Path(run_dir)
    run_id = run_dir.name
    if schema.RUN_RE.fullmatch(run_id) is None:
        raise IndexRefused(f"The run directory's name {run_id!r} is not a run ID")
    if not (run_dir / RECORD).is_file() or not (run_dir / TRAJECTORIES).is_dir():
        raise IndexRefused(f"{run_id} is not a run directory: it needs {RECORD} and "
                           f"{TRAJECTORIES}/")
    plan = planned(variant, family_table=family_table, drive_table=drive_table,
                   family_table_sha256=family_table_sha256)
    expected = {entry["file"].split("/", 1)[1] for entry in plan.entries}
    names = set(os.listdir(run_dir / TRAJECTORIES))
    if names != expected:
        missing, unexpected = sorted(expected - names), sorted(names - expected)
        raise IndexRefused(f"{run_id}/{TRAJECTORIES} lacks {len(missing)} archives "
                           f"{missing[:3]} and holds {len(unexpected)} unexpected files "
                           f"{unexpected[:3]}")

    entries = []
    for entry in plan.entries:
        path = run_dir / entry["file"]
        if not path.is_file():
            raise IndexRefused(f"{entry['file']} is not a file")
        content = path.read_bytes()  # bytes only, for every split: never parsed
        entries.append({**entry, "sha256": hashlib.sha256(content).hexdigest(),
                        "n_bytes": len(content)})
    header = copy.deepcopy(plan.header)
    header["run_id"] = run_id
    header["counts"]["bytes"] = sum(entry["n_bytes"] for entry in entries)
    index = {"header": header, "trajectories": entries}
    header["digest"] = digest(index)
    return index


def digest(index: Mapping) -> str:
    """Return the SHA-256 of the canonical JSON of `index` without the header's `digest`."""
    body = copy.deepcopy(dict(index))
    body["header"] = {key: value for key, value in body.get("header", {}).items()
                      if key != "digest"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                           allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def text(index: Mapping) -> str:
    """Return the file text of an index: indented JSON with sorted keys and a final newline."""
    return json.dumps(index, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def write(index: Mapping, path: Path = INDEX_PATH) -> Path:
    """Write an index to a new file. An existing file raises FileExistsError and is kept."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text(index))
    return path


def check(index: Mapping, *, family_table: Path = FAMILY_TABLE, drive_table: Path = DRIVE_TABLE,
          family_table_sha256: str = FAMILY_TABLE_SHA256) -> None:
    """Hold an index to its digest and to the two tables. Touches no archive.

    Every field the tables determine must equal what `planned` derives from them, entry by
    entry, and the header must equal the planned header apart from the run ID, the byte
    count and the digest. The run ID must follow the grammar, every hash must be 64 hex
    digits, every size a positive integer, and the byte count their sum. Raises IndexRefused.
    """
    if not isinstance(index, Mapping) or set(index) != {"header", "trajectories"}:
        raise IndexRefused("An index holds exactly a header and a list of trajectories")
    header, entries = index["header"], index["trajectories"]
    if not isinstance(header, Mapping) or not isinstance(entries, list):
        raise IndexRefused("An index holds exactly a header and a list of trajectories")
    if header.get("digest") != digest(index):
        raise IndexRefused(f"The index's digest {header.get('digest')} is not that of its "
                           f"content, {digest(index)}")
    plan = planned(header.get("variant"), family_table=family_table, drive_table=drive_table,
                   family_table_sha256=family_table_sha256)

    run_id = header.get("run_id")
    if not isinstance(run_id, str) or schema.RUN_RE.fullmatch(run_id) is None:
        raise IndexRefused(f"The index's run ID {run_id!r} is not a run ID")
    stated = {key: value for key, value in header.items() if key not in ("run_id", "digest")}
    stated["counts"] = {key: value for key, value in dict(stated.get("counts") or {}).items()
                        if key != "bytes"}
    if stated != plan.header:
        differ = sorted(key for key in set(stated) | set(plan.header)
                        if stated.get(key) != plan.header.get(key))
        raise IndexRefused(f"The index's header differs from the tables' on {differ}")

    if len(entries) != len(plan.entries):
        raise IndexRefused(f"The index lists {len(entries)} trajectories, the tables "
                           f"{len(plan.entries)}")
    total = 0
    for entry, expected in zip(entries, plan.entries):
        if not isinstance(entry, Mapping) or set(entry) != set(ENTRY_KEYS):
            raise IndexRefused(f"An entry near {expected['trajectory_id']} does not hold "
                               f"exactly the keys {ENTRY_KEYS}")
        stated_entry = {key: entry[key] for key in expected}
        if stated_entry != expected:
            differ = sorted(key for key in expected if entry[key] != expected[key])
            raise IndexRefused(f"{entry.get('trajectory_id')}: the index's {differ} are not "
                               f"what the tables give {expected['trajectory_id']}")
        if not isinstance(entry["sha256"], str) or _SHA256_RE.fullmatch(entry["sha256"]) is None:
            raise IndexRefused(f"{entry['trajectory_id']}: no SHA-256")
        size = entry["n_bytes"]
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise IndexRefused(f"{entry['trajectory_id']}: no size")
        total += size
    if header["counts"].get("bytes") != total:
        raise IndexRefused(f"The index counts {header['counts'].get('bytes')} bytes, its "
                           f"entries {total}")


def read(path: Path) -> dict:
    """Return an index read from a file, as JSON. Nothing is checked here: see `check`."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"),
                          parse_constant=_refuse_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise IndexRefused(f"{Path(path).name} is not a JSON index: {error}") from None


def _refuse_constant(name: str) -> float:
    raise IndexRefused(f"An index holds no {name}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="The run directory of Dataset v2")
    parser.add_argument("--variant", default="v2h100", choices=sorted(VARIANTS))
    parser.add_argument("--out", type=Path, default=INDEX_PATH,
                        help="Where to write the index. An existing file is never replaced")
    args = parser.parse_args(argv)
    index = build(args.run_dir, variant=args.variant)
    write(index, args.out)
    header = index["header"]
    print(f"{sum(header['counts']['trajectories'].values())} trajectories of run "
          f"{header['run_id']}, {header['counts']['families']} families, "
          f"{header['counts']['bytes']} bytes. Digest {header['digest']}. Index: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
