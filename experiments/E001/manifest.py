"""The deterministic manifest of an E001 run, from section 5 of brief.md.

A manifest is a header and one row per stored trajectory. It records what was computed and
which bytes hold it: recipe, sector, interaction, units, grids and pulse indices (inside each
recipe), the paired zero-drive trajectory, the group key, the source revision, solver and
package versions, seeds or unseeded routines, the SHA-256 of every trajectory archive, and
the hash of the brief.

It holds nothing that differs between two builds from the same files: no timings, host names,
timestamps or absolute paths. Those go in run.json. The manifest hash is the SHA-256 of the
canonical serialisation below, so the same archives, header and rows always give the same
hash, whatever order the rows arrive in. The archives themselves are not bit-reproducible
from one solve to the next, so a repeated run has a different manifest hash and is compared
numerically.

Canonical form: UTF-8 JSON with sorted keys, separators "," and ":", no escaping of non-ASCII
characters, no NaN or infinity, rows sorted by trajectory ID. Numbers are written as Python
writes them, the shortest text that reads back as the same float64. `write` stores exactly
these bytes, so `sha256sum manifest.json` prints the manifest hash.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import schema
import validate

log = logging.getLogger("e001.manifest")

MANIFEST_VERSION = "lqm-e001-manifest-v1"
EXPERIMENT = "E001"

# Every key the header must hold. More keys are allowed if they pass the same screens.
#   manifest_version  MANIFEST_VERSION
#   experiment        EXPERIMENT
#   run_id            the run directory's ID, as in every archive
#   schema_version    schema.SCHEMA_VERSION, the archive layout
#   brief_sha256      SHA-256 of brief.md as measured against, 64 hex digits
#   source_revision   full Git commit of the code that ran, 40 hex digits
#   solver            the solver, its version and settings such as the stencil
#   packages          package name -> version, for the packages the run imports
#   seeds             every seed used, and every routine that could not be seeded
#   units             the unit system of every stored quantity
#   interaction       the electron-electron interaction and its parameters
REQUIRED_HEADER_KEYS = ("manifest_version", "experiment", "run_id", "schema_version",
                        "brief_sha256", "source_revision", "solver", "packages", "seeds", "units",
                        "interaction")

ROLES = ("calibration", "pilot", "resolution", "dataset")
ROW_KEYS = ("trajectory_id", "system_id", "family_id", "sector", "variant", "drive_id", "role",
            "group", "paired_z_id", "recipe", "file", "sha256", "n_bytes")
FILE_KEYS = ("file", "sha256", "n_bytes")
ZERO_DRIVE_ID = "Z"

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_GIT_SHA_RE = re.compile(r"[0-9a-f]{40}")

# Parts of a header key that name something run-dependent. A key is split at every character
# that is not a letter or digit, so `started_utc` and `host-name` are both caught. The match
# is case-sensitive: field names are lower case, and an upper-case family ID such as UTC or
# HOST, which may key a dict of quarantined trajectories, is data and not a field name.
_FORBIDDEN_KEY_PARTS = frozenset({
    "timestamp", "timing", "timings", "started", "finished", "elapsed", "duration", "walltime",
    "date", "utc", "host", "hostname", "platform", "cwd", "pid", "command"})
# A wall-clock duration carries seconds. Nothing in atomic units ends in `_s`.
_FORBIDDEN_KEY_SUFFIXES = ("_s", "_seconds")
# A date with a time of day, in ISO 8601 or its compact form.
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}|\d{8}T\d{6}")
# A token that starts a POSIX, home-relative or Windows absolute path. The token must begin
# the string or follow white space, a quote or one of = ( , ; so that "Ha/bohr" and
# "1 / (1 + |x - y|)" are not mistaken for paths.
_ABSOLUTE_PATH_RE = re.compile(r"""(?:^|[\s"'=(,;])(?:/[^\s/]|~/|[A-Za-z]:[\\/])""")


def file_record(path: Path) -> dict:
    """Return `{"file": name, "sha256": hex, "n_bytes": int}` for a file. No directory is kept."""
    path = Path(path)
    data = path.read_bytes()
    return {"file": path.name, "sha256": hashlib.sha256(data).hexdigest(), "n_bytes": len(data)}


def trajectory_row(*, trajectory_id: str, role: str, group: str, recipe: dict,
                   paired_z_id: str | None, file: dict) -> dict:
    """Return the manifest row of one stored trajectory.

    Parameters
    ----------
    trajectory_id
        `<family>.<sector>.<variant>.<drive>`. The system, family, sector, variant and drive
        columns are derived from it and never supplied separately.
    role
        One of `ROLES`.
    group
        The key of `families.group_key` for the family's static potential.
    recipe
        Whatever regenerates the trajectory: wells, grid, time grid, drive and pulse indices,
        with units in the key names. Opaque here, apart from having to be JSON data with
        finite numbers and no timestamp or absolute path.
    paired_z_id
        The zero-drive trajectory of the same system, or None for a zero-drive trajectory
        and for a diagnostic that has none.
    file
        The archive's `file_record`. Its name must be `schema.archive_name(trajectory_id)`.
    """
    if not isinstance(file, Mapping) or sorted(file) != sorted(FILE_KEYS):
        raise ValueError(f"file must be a file_record with exactly the keys {FILE_KEYS}")
    family_id, sector, variant, drive_id = schema.parse_trajectory_id(trajectory_id)
    row = {
        "trajectory_id": trajectory_id,
        "system_id": schema.make_system_id(family_id, sector, variant),
        "family_id": family_id, "sector": sector, "variant": variant, "drive_id": drive_id,
        "role": role, "group": group, "paired_z_id": paired_z_id, "recipe": recipe,
        "file": file["file"], "sha256": file["sha256"], "n_bytes": file["n_bytes"],
    }
    row = _plain(row, f"row {trajectory_id}")
    _check_row(row)
    return row


def build(header: dict, rows: Sequence[dict]) -> dict:
    """Assemble a manifest from a header and rows, in any order, and check all of it.

    Returns `{"header": ..., "trajectories": [...]}` as plain JSON data with the rows sorted
    by trajectory ID. Raises ValueError or TypeError when a required header key is missing, a
    row is malformed, two rows share a trajectory ID, file name or file hash, a paired
    zero-drive trajectory is not itself a row, one family carries two group keys, or anything
    holds a NaN, a timestamp, an absolute path or a run-dependent header key.
    """
    plain_rows = [_plain(row, "row") for row in rows]
    for row in plain_rows:
        _check_row(row)
    ids = [row["trajectory_id"] for row in plain_rows]
    repeated = sorted({trajectory_id for trajectory_id in ids if ids.count(trajectory_id) > 1})
    if repeated:
        raise ValueError(f"Trajectory IDs occur more than once: {repeated}")
    manifest = {"header": _plain(header, "header"),
                "trajectories": sorted(plain_rows, key=lambda row: row["trajectory_id"])}
    _check(manifest)
    return manifest


def canonical_bytes(manifest: dict) -> bytes:
    """Return the canonical serialisation of a manifest. See the module docstring."""
    _check(manifest)
    text = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)
    return text.encode("utf-8")


def sha256(manifest: dict) -> str:
    """Return the manifest hash: the SHA-256 hex digest of `canonical_bytes(manifest)`."""
    return hashlib.sha256(canonical_bytes(manifest)).hexdigest()


def write(path: Path, manifest: dict) -> str:
    """Write the canonical bytes to a new file and return the manifest hash.

    The file is created exclusively. An existing file raises FileExistsError and is left as
    it was, because a run directory is written once.
    """
    data = canonical_bytes(manifest)
    with Path(path).open("xb") as stream:
        stream.write(data)
    digest = hashlib.sha256(data).hexdigest()
    log.info("Wrote manifest %s with %d trajectories, SHA-256 %s", Path(path).name,
             len(manifest["trajectories"]), digest)
    return digest


def load(path: Path) -> dict:
    """Read a manifest file and check it as `build` does. NaN and infinity are refused."""
    def refuse(constant: str) -> None:
        raise ValueError(f"Manifest holds the non-finite constant {constant}")

    manifest = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=refuse)
    _check(manifest)
    return manifest


def verify(run_dir: Path, manifest: dict) -> list[str]:
    """Compare a manifest with the trajectory archives of a run directory.

    Returns a list of problems, empty when all is well: a listed archive that is missing, a
    file under trajectories/ that no row lists, a size or SHA-256 that differs from the row,
    an archive that fails `validate.audit_archive`, and an archive whose run ID is not the
    header's. Only trajectories/ is compared. The other files of a run are either not
    deterministic (run.json, log.txt) or written after the manifest (checks/, readout/), and
    `validate.audit_run_tree` covers them.
    """
    try:
        _check(manifest)
    except (TypeError, ValueError) as error:
        return [f"manifest is not valid: {error}"]
    directory = Path(run_dir) / "trajectories"
    rows = {row["file"]: row for row in manifest["trajectories"]}
    problems = []
    for name, row in sorted(rows.items()):
        path = directory / name
        if not path.is_file():
            problems.append(f"trajectories/{name}: listed in the manifest and missing")
            continue
        audit = validate.audit_archive(path)
        if audit["n_bytes"] != row["n_bytes"]:
            problems.append(f"trajectories/{name}: {audit['n_bytes']} bytes, manifest says "
                            f"{row['n_bytes']}")
        if audit["sha256"] != row["sha256"]:
            problems.append(f"trajectories/{name}: SHA-256 {audit['sha256']}, manifest says "
                            f"{row['sha256']}")
        problems.extend(f"trajectories/{name}: {problem}" for problem in audit["problems"])
        if audit["ok"]:
            with np.load(path, allow_pickle=False) as archive:
                run_id = archive["run_id"].item()
            if run_id != manifest["header"]["run_id"]:
                problems.append(f"trajectories/{name}: run ID {run_id!r}, manifest says "
                                f"{manifest['header']['run_id']!r}")
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(directory).as_posix()
            if not path.is_dir() and relative not in rows:
                problems.append(f"trajectories/{relative}: not listed in the manifest")
    return problems


def _plain(value: object, where: str) -> object:
    """Return a deep copy of `value` as plain JSON data, or raise naming where it is not.

    Tuples become lists and float subclasses become floats, so that a manifest in memory
    equals the same manifest read back from disk. Anything `json` would convert silently or
    refuse is an error here: non-string keys, NumPy integers and arrays, NaN and infinity.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where}: non-finite number {value!r}")
        return float(value)
    if isinstance(value, (list, tuple)):
        return [_plain(item, f"{where}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        for key in value:
            if not isinstance(key, str):
                raise TypeError(f"{where}: key {key!r} is not a string")
        return {key: _plain(item, f"{where}.{key}") for key, item in value.items()}
    raise TypeError(f"{where}: {type(value).__name__} is not JSON data. Use plain numbers, "
                    "strings, lists and dicts")


def _check(manifest: object) -> None:
    """Raise unless `manifest` is what `build` returns."""
    if not isinstance(manifest, dict) or sorted(manifest) != ["header", "trajectories"]:
        raise ValueError("A manifest has exactly the keys 'header' and 'trajectories'")
    if _plain(manifest, "manifest") != manifest:
        raise TypeError("A manifest must be plain JSON data. Build it with manifest.build")
    _check_header(manifest["header"])
    rows = manifest["trajectories"]
    if not isinstance(rows, list):
        raise ValueError("'trajectories' must be a list of rows")
    for row in rows:
        _check_row(row)

    ids = [row["trajectory_id"] for row in rows]
    if ids != sorted(set(ids)):
        raise ValueError("Rows must be sorted by trajectory ID with no ID repeated. Build the "
                         "manifest with manifest.build")
    for key in ("file", "sha256"):
        values = [row[key] for row in rows]
        repeated = sorted({value for value in values if values.count(value) > 1})
        if repeated:
            # Each archive holds its own trajectory ID, so equal bytes mean one file listed twice.
            raise ValueError(f"Rows share a {key}: {repeated}")
    for row in rows:
        if row["paired_z_id"] is not None and row["paired_z_id"] not in ids:
            raise ValueError(f"Row {row['trajectory_id']} names the zero-drive trajectory "
                             f"{row['paired_z_id']}, which is not in the manifest")
    group_of: dict[str, str] = {}
    for row in rows:
        if group_of.setdefault(row["family_id"], row["group"]) != row["group"]:
            raise ValueError(f"Family {row['family_id']} carries two group keys: "
                             f"{group_of[row['family_id']]!r} and {row['group']!r}")


def _check_header(header: object) -> None:
    if not isinstance(header, dict):
        raise ValueError("The header must be a dict")
    missing = [key for key in REQUIRED_HEADER_KEYS if key not in header]
    if missing:
        raise ValueError(f"The header lacks the required keys {missing}")
    empty = [key for key in REQUIRED_HEADER_KEYS if header[key] in (None, "", {}, [])]
    if empty:
        raise ValueError(f"The header keys {empty} are empty")
    expected = {"manifest_version": MANIFEST_VERSION, "experiment": EXPERIMENT,
                "schema_version": schema.SCHEMA_VERSION}
    for key, value in expected.items():
        if header[key] != value:
            raise ValueError(f"Header {key} is {header[key]!r}, expected {value!r}")
    patterns = {"run_id": schema.RUN_RE, "brief_sha256": _SHA256_RE, "source_revision": _GIT_SHA_RE}
    for key, pattern in patterns.items():
        if not isinstance(header[key], str) or pattern.fullmatch(header[key]) is None:
            raise ValueError(f"Header {key} is {header[key]!r}, expected to match "
                             f"{pattern.pattern}")
    if not isinstance(header["packages"], dict):
        raise ValueError("Header packages must map each package name to its version")
    _screen_keys(header, "header")
    _screen_values(header, "header")


def _check_row(row: object) -> None:
    if not isinstance(row, dict) or sorted(row) != sorted(ROW_KEYS):
        raise ValueError(f"A row has exactly the keys {ROW_KEYS}. Build it with trajectory_row")
    trajectory_id = row["trajectory_id"]
    if not isinstance(trajectory_id, str):
        raise ValueError(f"Not a trajectory ID: {trajectory_id!r}")
    family_id, sector, variant, drive_id = schema.parse_trajectory_id(trajectory_id)
    system_id = schema.make_system_id(family_id, sector, variant)
    derived = {"system_id": system_id, "family_id": family_id, "sector": sector,
               "variant": variant, "drive_id": drive_id,
               "file": schema.archive_name(trajectory_id)}
    for key, value in derived.items():
        if row[key] != value:
            raise ValueError(f"Row {trajectory_id}: {key} is {row[key]!r}, expected {value!r}")
    if row["role"] not in ROLES:
        raise ValueError(f"Row {trajectory_id}: role is {row['role']!r}, expected one of {ROLES}")
    if not isinstance(row["group"], str) or not row["group"]:
        raise ValueError(f"Row {trajectory_id}: group must be a non-empty string")
    if not isinstance(row["recipe"], dict) or not row["recipe"]:
        raise ValueError(f"Row {trajectory_id}: recipe must be a non-empty dict")
    if not isinstance(row["sha256"], str) or _SHA256_RE.fullmatch(row["sha256"]) is None:
        raise ValueError(f"Row {trajectory_id}: sha256 must be 64 lower-case hex digits")
    n_bytes = row["n_bytes"]
    if isinstance(n_bytes, bool) or not isinstance(n_bytes, int) or n_bytes <= 0:
        raise ValueError(f"Row {trajectory_id}: n_bytes must be a positive integer")

    paired = row["paired_z_id"]
    if paired is not None:
        # The undriven partner shares the static system, grid and time step, so the system ID.
        if paired != schema.make_trajectory_id(system_id, ZERO_DRIVE_ID) or paired == trajectory_id:
            raise ValueError(f"Row {trajectory_id}: paired_z_id is {paired!r}, expected None or "
                             f"the zero-drive trajectory of the same system")
    _screen_values(row, f"row {trajectory_id}")


def _screen_keys(value: object, where: str) -> None:
    """Refuse header keys that name a time of running, a duration or a machine."""
    if isinstance(value, list):
        for index, item in enumerate(value):
            _screen_keys(item, f"{where}[{index}]")
    if not isinstance(value, dict):
        return
    for key, item in value.items():
        parts = set(re.split(r"[^A-Za-z0-9]+", key))
        if parts & _FORBIDDEN_KEY_PARTS or key.endswith(_FORBIDDEN_KEY_SUFFIXES):
            raise ValueError(f"{where}: key {key!r} names a timing, a timestamp, a host or a "
                             "command. Those belong in run.json, not in the manifest")
        # Package names are data, not field names, so `packages` is screened by value only.
        if not (where == "header" and key == "packages"):
            _screen_keys(item, f"{where}.{key}")


def _screen_values(value: object, where: str) -> None:
    """Refuse any string, key or value, that holds a timestamp or an absolute path."""
    if isinstance(value, str):
        if _TIMESTAMP_RE.search(value):
            raise ValueError(f"{where}: {value!r} holds a timestamp")
        if _ABSOLUTE_PATH_RE.search(value):
            raise ValueError(f"{where}: {value!r} holds an absolute path")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _screen_values(item, f"{where}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            _screen_values(key, f"{where} key")
            _screen_values(item, f"{where}.{key}")
