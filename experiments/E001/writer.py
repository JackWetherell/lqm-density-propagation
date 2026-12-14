"""Strict writer of E001 trajectory archives, from section 5 of brief.md.

The writer is the last gate before the disk. `check_payload` enforces every rule in the
docstring of `schema.py`, and `write_trajectory` calls it before any file is opened, so a
payload that carries anything but the allowed reduced fields creates no file at all. A
wavefunction has no key, no shape and no dtype that passes.

This module must not import iDEA. It shares nothing with the validator of reopened archives
but `schema.py`.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from pathlib import Path

import numpy as np

import schema

log = logging.getLogger("e001.writer")


class RejectedPayload(ValueError):
    """A payload that breaks the file contract. Nothing was written."""


def check_payload(payload: Mapping[str, np.ndarray]) -> None:
    """Raise RejectedPayload naming the first rule of `schema.py` that the payload breaks.

    The checks run in this order: the sector, the key set (unexpected keys before missing
    ones), the ID fields and their agreement, then the type, dtype, shape and finiteness of
    every array, and last the uniform spacing of `x` and `t`. No value is coerced: a list, a
    Python string, a float32 array or an array subclass such as a memory map is a rejection.
    """
    if not isinstance(payload, Mapping):
        raise RejectedPayload(f"The payload must be a mapping, got {type(payload).__name__}")
    not_text = [key for key in payload if not isinstance(key, str)]
    if not_text:
        raise RejectedPayload(f"Keys must be strings, got {not_text!r}")

    # Rule 1: the keys are exactly those of the sector.
    if "sector" not in payload:
        raise RejectedPayload("Missing key 'sector'")
    sector = _id_value(payload, "sector")
    if sector not in schema.N_ELECTRONS:
        raise RejectedPayload(f"Unknown sector {sector!r}")
    expected = schema.expected_keys(sector)
    unexpected = sorted(set(payload) - set(expected))
    if unexpected:
        raise RejectedPayload(f"Unexpected keys {unexpected}: an archive holds only the "
                              f"fields of schema {schema.SCHEMA_VERSION}")
    missing = [key for key in expected if key not in payload]
    if missing:
        raise RejectedPayload(f"Missing keys {missing}")

    # Rule 2: the IDs are fixed-width Unicode, follow the grammar and agree with each other.
    ids = {name: _id_value(payload, name) for name in schema.ID_FIELDS}
    if ids["schema_version"] != schema.SCHEMA_VERSION:
        raise RejectedPayload(f"schema_version is {ids['schema_version']!r}, "
                              f"not {schema.SCHEMA_VERSION!r}")
    if schema.RUN_RE.fullmatch(ids["run_id"]) is None:
        raise RejectedPayload(f"Invalid run_id {ids['run_id']!r}")
    try:
        family_id, id_sector, variant, drive_id = schema.parse_trajectory_id(ids["trajectory_id"])
    except ValueError as error:
        raise RejectedPayload(f"Invalid trajectory_id: {error}") from None
    system_id = schema.make_system_id(family_id, id_sector, variant)
    for name, value in (("family_id", family_id), ("sector", id_sector), ("drive_id", drive_id),
                        ("system_id", system_id)):
        if ids[name] != value:
            raise RejectedPayload(f"{name} is {ids[name]!r}, but trajectory_id "
                                  f"{ids['trajectory_id']!r} says {value!r}")

    # Rule 3: every array is float64 of the expected shape with finite values.
    arrays = [key for key in expected if key not in schema.ID_FIELDS]
    for name in arrays:
        value = payload[name]
        if type(value) is not np.ndarray:
            raise RejectedPayload(f"{name} must be a numpy.ndarray, got {type(value).__name__}")
        if value.dtype != np.float64:
            raise RejectedPayload(f"{name} has dtype {value.dtype}, not float64")
    if payload["x"].ndim != 1 or payload["x"].size < 2:
        raise RejectedPayload(f"x has shape {payload['x'].shape}, not (G,) with G >= 2")
    if payload["t"].ndim != 1 or payload["t"].size < 2:
        raise RejectedPayload(f"t has shape {payload['t'].shape}, not (K + 1,) with K >= 1")
    shapes = schema.expected_shapes(sector, payload["x"].size, payload["t"].size - 1)
    for name in arrays:
        if payload[name].shape != shapes[name]:
            raise RejectedPayload(f"{name} has shape {payload[name].shape}, not {shapes[name]} "
                                  f"for G = {payload['x'].size} and K = {payload['t'].size - 1}")
        if not np.isfinite(payload[name]).all():
            raise RejectedPayload(f"{name} holds a non-finite value")

    # Rule 4: x and t are uniform, x increasing and t starting at zero.
    if not _is_uniform(payload["x"]):
        raise RejectedPayload("x does not increase with uniform spacing")
    if abs(payload["t"][0]) > schema.GRID_ATOL:
        raise RejectedPayload(f"t starts at {payload['t'][0]!r}, not zero")
    if not _is_uniform(payload["t"]):
        raise RejectedPayload("t does not increase with uniform spacing")


def write_trajectory(directory: Path, payload: Mapping[str, np.ndarray]) -> dict:
    """Write one trajectory archive and return its name, SHA-256 and size.

    The payload is checked before anything touches the disk. The archive is an uncompressed
    NPZ named `schema.archive_name(trajectory_id)` in `directory`, which must already exist.
    Creation is exclusive: an existing file raises FileExistsError and is left untouched. The
    archive is then reopened with `allow_pickle=False`, and its keys and contents compared
    with the payload. A failure after creation removes the partial file and raises.

    Returns
    -------
    dict
        `{"file": name, "sha256": hex digest of the file, "n_bytes": size of the file}`.
        `np.savez` gives every member the fixed zip date 1980-01-01 and stores it
        uncompressed, so the bytes of the file, and with them the digest, depend on the
        payload alone and not on when it was written.
    """
    check_payload(payload)
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not an existing directory: {directory}")
    keys = schema.expected_keys(str(payload["sector"][()]))
    name = schema.archive_name(str(payload["trajectory_id"][()]))
    path = directory / name

    # Mode "x" fails if the file exists, so nothing is ever overwritten. A failure here
    # leaves the existing file alone: only a file this call created is removed below.
    handle = path.open("xb")
    try:
        with handle:
            np.savez(handle, allow_pickle=False, **{key: payload[key] for key in keys})
        with np.load(path, allow_pickle=False) as archive:
            if tuple(archive.files) != keys:
                raise OSError(f"{name} reopened with keys {archive.files}, expected {list(keys)}")
            for key in keys:
                stored = archive[key]
                if (stored.dtype != payload[key].dtype or stored.shape != payload[key].shape
                        or not np.array_equal(stored, payload[key])):
                    raise OSError(f"{name}: field {key} does not read back as written")
        content = path.read_bytes()
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    record = {"file": name, "sha256": hashlib.sha256(content).hexdigest(),
              "n_bytes": len(content)}
    log.info("Wrote %s, %d bytes", name, record["n_bytes"])
    return record


def _id_value(payload: Mapping[str, np.ndarray], name: str) -> str:
    """Return an ID field as a Python string, or reject it if it is not a 0-d Unicode array."""
    value = payload[name]
    if type(value) is not np.ndarray or value.ndim != 0 or value.dtype.kind != "U":
        described = f"{value.dtype} array of shape {value.shape}" if isinstance(
            value, np.ndarray) else type(value).__name__
        raise RejectedPayload(f"{name} must be a 0-d array of fixed-width Unicode, "
                              f"got {described}")
    return str(value[()])


def _is_uniform(values: np.ndarray) -> bool:
    """Return whether the values increase with uniform spacing to within GRID_ATOL."""
    spacing = (values[-1] - values[0]) / (values.size - 1)
    ideal = values[0] + spacing * np.arange(values.size)
    return bool(spacing > 0 and np.abs(values - ideal).max() <= schema.GRID_ATOL)
