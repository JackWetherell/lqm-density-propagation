"""Storage audits for E001: one trajectory archive, one run directory, one scratch directory.

Section 5 of brief.md allows reduced data on disk and nothing else. No ground state, orbital,
time-dependent state, coefficient vector or configuration-space array may be written, in any
file, by any run, test or reviewer. These audits reopen what was written and say whether that
holds. They are the second of two independent readings of schema.py: the writer checks a
payload before the first byte reaches the disk, and this module checks the bytes afterwards.
Neither imports the other.

What the audits can and cannot see
----------------------------------
A NumPy container is opened with `allow_pickle=False` and judged against an allowlist of
keys, dtypes and shapes. Other files are classified by their first bytes and by whether they
decode as UTF-8, never by their suffix alone. The audits cannot tell what the numbers in a
text file mean, and they cannot see inside a PDF or a PNG. A state printed into a log or
drawn in a figure is beyond them and stays a matter for review of the code that writes.

Hartree atomic units as in schema.py. G is the number of grid points and K the number of
intervals.
"""

from __future__ import annotations

import codecs
import hashlib
import importlib.util
import io
import json
import logging
import os
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.lib.format as npy_format

import schema

log = logging.getLogger("e001.validate")

# Keys a reviewer's archive under checks/<check-id>/independent/ may hold, each float64 with
# the dimensions given. `n` and `u` need `x` and `t` beside them and `v0` needs `x`, so that
# every shape is tied to a grid. A lone square array cannot then pass as a density.
INDEPENDENT_KEYS = {"x": 1, "t": 1, "v0": 1, "u": 2, "n": 2}
INDEPENDENT_AXES = {"v0": ("x",), "u": ("x", "t"), "n": ("x", "t")}

# What the report generator may leave under readout/, by suffix, and the content it must have.
READOUT_CONTENT = {".pdf": "pdf", ".png": "png", ".json": "json", ".md": "text",
                   ".csv": "text", ".txt": "text", ".log": "text"}

_NPY_MAGIC = b"\x93NUMPY"
_ZIP_MAGICS = (b"PK\x03\x04", b"PK\x05\x06")
_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_PDF_MAGIC = b"%PDF-"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Content that can carry arrays the audit has not vouched for. A raw memory map has no
# header at all, so it lands in "binary".
_OPAQUE_KINDS = frozenset({"npy", "zip", "hdf5", "pickle", "binary"})
# Suffixes that claim such content whatever the bytes say. A protocol-0 pickle is ASCII.
_PICKLE_SUFFIXES = frozenset({".pkl", ".pickle", ".joblib", ".dill"})
_HDF5_SUFFIXES = frozenset({".h5", ".hdf5", ".hdf", ".he5"})
_NUMPY_SUFFIXES = frozenset({".npy", ".npz"})
_OPAQUE_SUFFIXES = (_PICKLE_SUFFIXES | _HDF5_SUFFIXES | _NUMPY_SUFFIXES
                    | frozenset({".dat", ".bin", ".raw", ".mmap", ".memmap"}))


class _ArchiveAudit(NamedTuple):
    """The public result of `audit_archive` with what the run-tree audit also needs."""

    result: dict
    unvouched: bool  # the file holds something the allowlist has no name or type for
    run_id: str | None


def audit_archive(path: Path) -> dict:
    """Reopen one trajectory archive and apply every rule of schema.py to it.

    The rules are those of the schema docstring: the exact key set of the archive's sector,
    0-d fixed-width Unicode IDs that match the grammar and agree with each other, float64
    arrays of the shapes `schema.expected_shapes` gives for one G >= 2 and K >= 1, finite
    values, `x` increasing and `t` starting at zero, each with steps equal to their mean to
    within `schema.GRID_ATOL`. In addition the file name must equal
    `schema.archive_name(trajectory_id)`.

    Never raises on a bad archive. A file that cannot be read or opened is a problem.

    Returns
    -------
    dict
        `ok` (no problems), `problems` (list of str), `file` (the name, no directory),
        `sha256` and `n_bytes` of the file as read, and `sector`, `n_points` (G) and
        `n_intervals` (K), each None when it could not be established.
    """
    return _audit_archive(Path(path)).result


def audit_run_tree(run_dir: Path) -> dict:
    """Audit every file under a run directory against the E001 layout. The storage audit.

    Layout, relative to the run directory:

        run.json, manifest.json         JSON
        log.txt                         text
        trajectories/<archive>.npz      must pass `audit_archive`
        checks/<check-id>/outcome.json  JSON
        checks/<check-id>/residuals.csv text
        checks/<check-id>/independent/<name>.npz
                                        float64 keys from x, t, v0, u, n with shapes that agree
        readout/...                     .pdf, .png, .json, .md, .csv, .txt or .log, at any depth

    Every other file is a problem: `.npy`, pickles, HDF5, memory maps, unknown names, a known
    name in the wrong folder, a symbolic link, a file or directory that cannot be read. A
    file whose bytes do not match what its place promises is a problem too, for example a
    `log.txt` that is a NumPy file. All trajectory archives must carry one run ID.

    An empty or partly written run directory is not a problem in itself. Whether every
    planned trajectory is present is for `manifest.verify` and the checker's coverage.

    Returns
    -------
    dict
        `ok`, `problems` (paths relative to `run_dir`), `files` and `bytes` (regular files
        found and their total size), `trajectory_archives` (files under trajectories/ that
        pass `audit_archive`) and `state_files`.

        `state_files` counts files that hold or could hold a state: an archive with a key
        outside its allowlist, a complex, object or structured array, a member NumPy cannot
        load without pickle or a hidden duplicate member, any NumPy file, pickle, HDF5 file
        or unrecognised binary file that the layout does not provide for, and any file that
        cannot be read. A misnamed archive, a wrong shape, a float32 array or a non-finite
        value is a problem and not a state file. The brief requires this count to be zero.
    """
    run_dir = Path(run_dir)
    result = {"ok": False, "problems": [], "files": 0, "bytes": 0, "trajectory_archives": 0,
              "state_files": 0}
    problems: list[str] = result["problems"]
    if not run_dir.is_dir():
        problems.append("not a directory")
        return result

    run_ids: dict[str, str] = {}
    for path, relative, _, kind in _files(run_dir, result):
        rule = _layout_rule(relative)

        if rule == "trajectory":
            audit = _audit_archive(path)
            problems.extend(f"{relative}: {problem}" for problem in audit.result["problems"])
            result["trajectory_archives"] += audit.result["ok"]
            result["state_files"] += audit.unvouched
            if audit.run_id is not None:
                run_ids.setdefault(audit.run_id, relative)
        elif rule == "independent":
            found, unvouched = _audit_independent(path)
            problems.extend(f"{relative}: {problem}" for problem in found)
            result["state_files"] += unvouched
        elif rule is None:
            problems.append(f"{relative}: not part of the run layout ({_describe(path, kind)})")
            result["state_files"] += _could_hold_state(kind, path.suffix)
        else:
            problem = _content_problem(path, rule, kind)
            if problem is not None:
                problems.append(f"{relative}: {problem}")
                result["state_files"] += kind in _OPAQUE_KINDS

    if len(run_ids) > 1:
        examples = ", ".join(f"{run_id!r} in {where}" for run_id, where in sorted(run_ids.items()))
        problems.append(f"trajectory archives carry more than one run ID: {examples}")
    result["ok"] = not problems
    log.info("Run tree %s: %d files, %d bytes, %d trajectory archives, %d state files, %d problems",
             run_dir.name, result["files"], result["bytes"], result["trajectory_archives"],
             result["state_files"], len(problems))
    return result


def audit_scratch_tree(root: Path) -> dict:
    """Screen a worker's scratch directory, where there is no layout to hold files to.

    Every NumPy file is opened from its headers alone. That is stricter than
    `allow_pickle=False`: nothing is unpickled and no array data is read, so a large file
    costs nothing. A file is flagged when it holds a complex, object or structured array (an
    object array is what NumPy refuses to load without pickle), or a real array that looks
    like configuration space: square and two-dimensional, or with more than two dimensions.
    Pickles, HDF5 files and binary files of unrecognised type are flagged for a human to
    look at, because the audit cannot see into them. PDF, PNG and compiled Python files are
    listed without a flag. Text files are counted and not listed.

    An `.npz` that passes `audit_archive` in full is a trajectory archive. It is listed and
    counted, and the shape heuristics are not applied to it, since its arrays are named
    reduced fields.

    This is a screen and not a proof. A real one-dimensional array, or a real array of shape
    (frames, points), is indistinguishable from a density here whatever it holds.

    Returns
    -------
    dict
        As `audit_run_tree`, with `state_files` counting the flagged files, plus `listing`:
        one dict per listed file with `file` (path relative to `root`), `kind`, `n_bytes`,
        `arrays` (a list of `key`, `dtype` and `shape`) and `flags`.
    """
    root = Path(root)
    result = {"ok": False, "problems": [], "files": 0, "bytes": 0, "trajectory_archives": 0,
              "state_files": 0, "listing": []}
    problems: list[str] = result["problems"]
    if not root.is_dir():
        problems.append("not a directory")
        return result

    for path, relative, n_bytes, kind in _files(root, result):
        suffix = path.suffix.lower()
        arrays: list[tuple[str, np.dtype, tuple[int, ...]]] = []
        flags: list[str] = []
        if kind in ("npy", "zip"):
            arrays, flags = _list_arrays(path, kind)
            # Only a file with a contract name can pass the full audit, so only such a file
            # is read in full. Any other .npz is judged from its headers, whatever its size.
            if kind == "zip" and _has_archive_name(path) and _audit_archive(path).result["ok"]:
                kind = "trajectory archive"
                result["trajectory_archives"] += 1
            else:
                for key, dtype, shape in arrays:
                    flags.extend(f"{key or 'array'}: {flag}" for flag in _array_flags(dtype, shape))
        elif kind in ("pickle", "hdf5") or suffix in _PICKLE_SUFFIXES | _HDF5_SUFFIXES:
            flags.append("pickle or HDF5 container: cannot be inspected without loading it")
        elif suffix in _NUMPY_SUFFIXES:
            flags.append(f"has a NumPy suffix but holds {kind} content")
        elif kind == "binary":
            flags.append("binary file of unrecognised type: needs a human")
        elif kind not in ("pdf", "png", "pyc"):
            continue  # text and empty files hold nothing this screen can judge

        result["listing"].append({
            "file": relative, "kind": kind, "n_bytes": n_bytes,
            "arrays": [{"key": key, "dtype": str(dtype), "shape": list(shape)}
                       for key, dtype, shape in arrays],
            "flags": flags,
        })
        problems.extend(f"{relative}: {flag}" for flag in flags)
        result["state_files"] += bool(flags)

    result["ok"] = not problems
    log.info("Scratch tree %s: %d files, %d bytes, %d listed, %d flagged", root.name,
             result["files"], result["bytes"], len(result["listing"]), result["state_files"])
    return result


def _audit_archive(path: Path) -> _ArchiveAudit:
    result = {"ok": False, "problems": [], "file": path.name, "sha256": None, "n_bytes": None,
              "sector": None, "n_points": None, "n_intervals": None}
    problems: list[str] = result["problems"]
    try:
        data = path.read_bytes()
    except OSError as error:
        problems.append(f"cannot be read: {error.strerror or error}")
        return _ArchiveAudit(result, True, None)
    result["sha256"] = hashlib.sha256(data).hexdigest()
    result["n_bytes"] = len(data)

    # The members are loaded from the bytes that were hashed, so the two cannot disagree.
    arrays, present, unloadable = _load_members(data)
    problems.extend(unloadable)
    unvouched = bool(unloadable)

    ids: dict[str, str] = {}
    for name in schema.ID_FIELDS:
        if name not in arrays:
            continue
        value = arrays[name]
        if value.shape != () or value.dtype.kind != "U":
            problems.append(f"ID field {name!r} must be a 0-d fixed-width Unicode array, found "
                            f"dtype {value.dtype} with shape {value.shape}")
            unvouched |= value.dtype.kind in "cOV"
        else:
            ids[name] = value.item()

    sector = ids.get("sector")
    if sector in schema.N_ELECTRONS:
        result["sector"] = sector
        required = allowed = schema.expected_keys(sector)
    else:
        if sector is not None:
            problems.append(f"sector is {sector!r}, expected one of {sorted(schema.N_ELECTRONS)}")
        # Without a sector, P_same can be neither demanded nor refused.
        required, allowed = schema.expected_keys("1e"), schema.expected_keys("2e")
    for key in present:
        if key not in allowed:
            problems.append(f"unexpected key {key!r} ({_held(arrays, key)})")
            unvouched = True
    problems.extend(f"missing key {key!r}" for key in required if key not in present)

    id_problems, trajectory_id = _id_problems(ids)
    problems.extend(id_problems)
    if trajectory_id is not None and path.name != schema.archive_name(trajectory_id):
        problems.append(f"file name is {path.name!r}, expected "
                        f"{schema.archive_name(trajectory_id)!r} for trajectory {trajectory_id!r}")

    x, t = arrays.get("x"), arrays.get("t")
    shapes = None
    if _is_float64(x, 1) and _is_float64(t, 1):
        n_points, n_intervals = x.size, t.size - 1
        if n_points >= 2 and n_intervals >= 1:
            result["n_points"], result["n_intervals"] = n_points, n_intervals
            # The 2e shapes are the 1e shapes plus P_same, so they serve either sector.
            shapes = schema.expected_shapes("2e", n_points, n_intervals)
            problems.extend(_grid_problems("x", x, starts_at_zero=False))
            problems.extend(_grid_problems("t", t, starts_at_zero=True))
        else:
            problems.append(f"need G >= 2 and K >= 1, found G = {n_points} and K = {n_intervals}")
    else:
        problems.append("shapes not checked: G and K cannot be read from x and t")

    for name in schema.ARRAY_FIELDS:
        if name not in arrays:
            continue
        value = arrays[name]
        if value.dtype != np.float64:
            problems.append(f"{name!r} has dtype {value.dtype}, expected float64")
            unvouched |= value.dtype.kind in "cOV"
        elif not np.isfinite(value).all():
            problems.append(f"{name!r} holds non-finite values")
        if shapes is not None and value.shape != shapes[name]:
            problems.append(f"{name!r} has shape {value.shape}, expected {shapes[name]}")

    result["ok"] = not problems
    return _ArchiveAudit(result, unvouched, ids.get("run_id"))


def _audit_independent(path: Path) -> tuple[list[str], bool]:
    """Return the problems of a reviewer's archive and whether it could hold a state."""
    try:
        data = path.read_bytes()
    except OSError as error:
        return [f"cannot be read: {error.strerror or error}"], True
    arrays, present, problems = _load_members(data)
    unvouched = bool(problems)

    for key in present:
        if key not in INDEPENDENT_KEYS:
            problems.append(f"unexpected key {key!r} ({_held(arrays, key)})")
            unvouched = True

    usable: dict[str, np.ndarray] = {}
    for key, n_dimensions in INDEPENDENT_KEYS.items():
        if key not in arrays:
            continue
        value = arrays[key]
        if value.dtype != np.float64:
            problems.append(f"{key!r} has dtype {value.dtype}, expected float64")
            unvouched |= value.dtype.kind in "cOV"
        elif value.ndim != n_dimensions:
            problems.append(f"{key!r} has {value.ndim} dimensions, expected {n_dimensions}")
        else:
            usable[key] = value
    for key, axes in INDEPENDENT_AXES.items():
        absent = [axis for axis in axes if axis not in present]
        if key in present and absent:
            problems.append(f"{key!r} needs {absent} beside it to fix its shape")

    n_points = usable["x"].size if "x" in usable else None
    n_frames = usable["t"].size if "t" in usable else None
    expected = {"v0": (n_points,), "u": (None if n_frames is None else n_frames - 1, n_points),
                "n": (n_frames, n_points)}
    for key, shape in expected.items():
        if key in usable and None not in shape and usable[key].shape != shape:
            problems.append(f"{key!r} has shape {usable[key].shape}, expected {shape}")
    return problems, unvouched


def _load_members(data: bytes) -> tuple[dict[str, np.ndarray], list[str], list[str]]:
    """Load every member of an .npz held in memory, without pickle.

    Returns the arrays that loaded, the names of all members, and a list of problems. Each
    problem here means the file holds something the audit cannot vouch for: it is not a zip,
    a member is not an array, a member will not load without pickle, or a name occurs twice
    so that NumPy shows one copy and hides the other.
    """
    if not data.startswith(_ZIP_MAGICS):
        return {}, [], ["not an .npz archive: no zip signature"]
    arrays: dict[str, np.ndarray] = {}
    present: list[str] = []
    problems: list[str] = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            problems.append(f"member names occur more than once: {repeated}")
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            present = list(dict.fromkeys(npz.files))
            for key in present:
                try:
                    value = npz[key]
                except Exception as error:  # an audit reports whatever goes wrong and never raises
                    problems.append(f"key {key!r} cannot be loaded with allow_pickle=False: "
                                    f"{error}")
                    continue
                if isinstance(value, np.ndarray):
                    arrays[key] = value
                else:
                    problems.append(f"member {key!r} is not a NumPy array")
    except Exception as error:  # a damaged zip can fail in several ways, all of them a problem
        problems.append(f"cannot be opened as an .npz archive: {error}")
    return arrays, present, problems


def _held(arrays: dict[str, np.ndarray], key: str) -> str:
    """Say what an unexpected key holds, for a problem message."""
    if key not in arrays:
        return "unloadable"
    return f"{arrays[key].dtype}, shape {arrays[key].shape}"


def _id_problems(ids: dict[str, str]) -> tuple[list[str], str | None]:
    """Check the ID fields against the grammar and each other. Also return a valid trajectory ID.

    A trajectory ID parses in one way only, because no part may contain a dot. Requiring each
    other field to equal the part it implies is therefore the same as rule 2 of the schema.
    """
    problems = []
    version = ids.get("schema_version")
    if version is not None and version != schema.SCHEMA_VERSION:
        problems.append(f"schema_version is {version!r}, expected {schema.SCHEMA_VERSION!r}")
    run_id = ids.get("run_id")
    if run_id is not None and schema.RUN_RE.fullmatch(run_id) is None:
        problems.append(f"invalid run ID {run_id!r}")
    trajectory_id = ids.get("trajectory_id")
    if trajectory_id is None:
        return problems, None
    try:
        family_id, sector, variant, drive_id = schema.parse_trajectory_id(trajectory_id)
    except ValueError as error:
        problems.append(str(error))
        return problems, None
    implied = {"family_id": family_id, "sector": sector, "drive_id": drive_id,
               "system_id": schema.make_system_id(family_id, sector, variant)}
    for name, value in implied.items():
        if name in ids and ids[name] != value:
            problems.append(f"{name} is {ids[name]!r} but trajectory_id {trajectory_id!r} "
                            f"implies {value!r}")
    return problems, trajectory_id


def _is_float64(value: np.ndarray | None, n_dimensions: int) -> bool:
    return value is not None and value.dtype == np.float64 and value.ndim == n_dimensions


def _grid_problems(name: str, values: np.ndarray, *, starts_at_zero: bool) -> list[str]:
    """Rule 4: increasing, with every step equal to the mean step to within GRID_ATOL."""
    if not np.isfinite(values).all():
        return []  # reported as non-finite, and a spacing means nothing here
    problems = []
    steps = np.diff(values)
    if not (steps > 0).all():
        problems.append(f"{name!r} does not increase")
    elif np.abs(steps - steps.mean()).max() > schema.GRID_ATOL:
        problems.append(f"{name!r} is not uniformly spaced to within {schema.GRID_ATOL:g}")
    if starts_at_zero and abs(values[0]) > schema.GRID_ATOL:
        problems.append(f"{name!r} starts at {values[0]!r}, expected zero")
    return problems


def _files(root: Path, result: dict) -> Iterator[tuple[Path, str, int, str]]:
    """Yield every readable regular file under `root`, in sorted order.

    Each item is the path, its POSIX path relative to `root`, its size in bytes and its
    content kind. Files and bytes are counted into `result`, and whatever cannot be looked
    at is added to its problems instead of being skipped in silence:

    - a symbolic link, which is never followed, since it could point at a state file outside
      the tree and a run directory has to stand on its own;
    - a directory that cannot be listed;
    - a file that cannot be read, which also counts as a state file, because an unread file
      cannot be vouched for.
    """
    problems: list[str] = result["problems"]

    def unlistable(error: OSError) -> None:
        relative = Path(error.filename).relative_to(root).as_posix()
        problems.append(f"{relative}: directory cannot be listed: {error.strerror}")

    for directory, subdirectories, names in os.walk(root, followlinks=False, onerror=unlistable):
        subdirectories.sort()
        for name in sorted(subdirectories + names):
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                problems.append(f"{relative}: symbolic link, not followed")
            elif name in names and not path.is_file():
                problems.append(f"{relative}: not a regular file")
            elif name in names:
                result["files"] += 1
                try:
                    n_bytes, head, is_text = _scan(path)
                except OSError as error:
                    problems.append(f"{relative}: cannot be read: {error.strerror}")
                    result["state_files"] += 1
                    continue
                result["bytes"] += n_bytes
                yield path, relative, n_bytes, _kind(head, is_text, n_bytes)


def _has_archive_name(path: Path) -> bool:
    try:
        schema.trajectory_id_from_archive_name(path.name)
    except ValueError:
        return False
    return True


def _scan(path: Path) -> tuple[int, bytes, bool]:
    """Return a file's size in bytes, its first 16 bytes and whether it is UTF-8 text.

    Text means: decodes as UTF-8 and holds no NUL byte. Raw float64 or complex128 data fails
    both tests almost surely. Read in chunks, so a large scratch file is never held in RAM.
    """
    decoder = codecs.getincrementaldecoder("utf-8")()
    n_bytes, head, is_text = 0, b"", True
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            if n_bytes == 0:
                head = chunk[:16]
            n_bytes += len(chunk)
            if is_text:
                try:
                    decoder.decode(chunk)
                except UnicodeDecodeError:
                    is_text = False
                is_text = is_text and b"\x00" not in chunk
    if is_text:
        try:
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            is_text = False
    return n_bytes, head, is_text


def _kind(head: bytes, is_text: bool, n_bytes: int) -> str:
    """Classify a file by content: npy, zip, hdf5, pdf, png, pickle, pyc, text, binary, empty."""
    if n_bytes == 0:
        return "empty"
    if head.startswith(_NPY_MAGIC):
        return "npy"
    if head.startswith(_ZIP_MAGICS):
        return "zip"
    for magic, kind in ((_HDF5_MAGIC, "hdf5"), (_PDF_MAGIC, "pdf"), (_PNG_MAGIC, "png"),
                        (importlib.util.MAGIC_NUMBER, "pyc")):
        if head.startswith(magic):
            return kind
    # Pickle protocols 2 to 5 open with the PROTO opcode and the protocol number. Protocols
    # 0 and 1 have no signature and are caught by suffix or as an unknown file.
    if len(head) >= 2 and head[0] == 0x80 and 2 <= head[1] <= 5:
        return "pickle"
    return "text" if is_text else "binary"


def _layout_rule(relative: str) -> str | None:
    """Return what the layout expects at this relative path, or None if it expects nothing."""
    parts = relative.split("/")
    name = parts[-1]
    if len(parts) == 1:
        return {"run.json": "json", "manifest.json": "json", "log.txt": "text"}.get(name)
    if parts[0] == "trajectories" and len(parts) == 2 and name.endswith(".npz"):
        return "trajectory"
    if parts[0] == "checks" and len(parts) == 3:
        return {"outcome.json": "json", "residuals.csv": "text"}.get(name)
    if parts[0] == "checks" and len(parts) == 4 and parts[2] == "independent" \
            and name.endswith(".npz"):
        return "independent"
    if parts[0] == "readout":
        return READOUT_CONTENT.get(Path(name).suffix)
    return None


def _content_problem(path: Path, rule: str, kind: str) -> str | None:
    """Check that a file's bytes are what its place in the layout promises."""
    if rule == "json":
        if kind != "text":
            return f"expected JSON, found {kind} content"
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except ValueError as error:
            return f"not valid JSON: {error}"
        return None
    if rule == "text":
        return None if kind in ("text", "empty") else f"expected text, found {kind} content"
    return None if kind == rule else f"expected {rule}, found {kind} content"


def _could_hold_state(kind: str, suffix: str) -> bool:
    return kind in _OPAQUE_KINDS or suffix.lower() in _OPAQUE_SUFFIXES


def _describe(path: Path, kind: str) -> str:
    """Describe an out-of-place file for a problem message, with array headers if it has any."""
    if kind not in ("npy", "zip"):
        return f"{kind} content"
    arrays, unreadable = _list_arrays(path, kind)
    held = [f"{key or 'array'}: {dtype}, shape {shape}" for key, dtype, shape in arrays]
    return f"{kind} content; " + "; ".join(held + unreadable)


def _list_arrays(path: Path, kind: str) -> tuple[list[tuple[str, np.dtype, tuple[int, ...]]],
                                                 list[str]]:
    """Read the key, dtype and shape of every array in a .npy file or a zip of them.

    Only the headers are read. Returns the arrays and a list of what could not be read. The
    key of a bare .npy file is the empty string.
    """
    arrays, unreadable = [], []
    try:
        if kind == "npy":
            with path.open("rb") as stream:
                arrays.append(("", *_npy_header(stream)))
        else:
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if not name.endswith(".npy"):
                        unreadable.append(f"member {name!r} is not a NumPy array")
                        continue
                    try:
                        with archive.open(name) as stream:
                            arrays.append((name[: -len(".npy")], *_npy_header(stream)))
                    except Exception as error:  # reported, never raised
                        unreadable.append(f"member {name!r} has no readable header: {error}")
    except Exception as error:  # reported, never raised
        unreadable.append(f"cannot be read as a NumPy file: {error}")
    return arrays, unreadable


def _npy_header(stream) -> tuple[np.dtype, tuple[int, ...]]:
    version = npy_format.read_magic(stream)
    readers = {(1, 0): npy_format.read_array_header_1_0, (2, 0): npy_format.read_array_header_2_0}
    if version not in readers:
        raise ValueError(f"unsupported .npy format version {version}")
    shape, _, dtype = readers[version](stream)
    return dtype, shape


def _array_flags(dtype: np.dtype, shape: tuple[int, ...]) -> list[str]:
    """Say why an array of this dtype and shape could be a state, or return nothing."""
    if dtype.hasobject:
        return ["object array, which NumPy cannot load without pickle"]
    if dtype.kind == "c":
        return [f"complex array ({dtype}, shape {shape})"]
    if dtype.kind == "V":
        return [f"structured array ({dtype}, shape {shape}), whose fields could be two parts "
                "of a state"]
    if dtype.kind in "fiu":
        if len(shape) > 2:
            return [f"real array with more than two dimensions (shape {shape}), "
                    "which looks like configuration space"]
        if len(shape) == 2 and shape[0] == shape[1] and shape[0] > 1:
            return [f"square real array (shape {shape}), which looks like configuration space"]
    return []
