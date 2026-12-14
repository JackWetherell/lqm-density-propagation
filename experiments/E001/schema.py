"""File contract for E001 trajectory archives, from section 5 of brief.md.

One NPZ archive holds one trajectory and nothing but reduced data. This module is the single
statement of what an archive may contain. The writer checks a payload against it before the
first byte reaches the disk, and the validator checks an archive after reopening it. Neither
adds a field without a new schema version.

Hartree atomic units: positions in bohr, times in a.u., energies and potentials in hartree,
densities in bohr^-1. G is the number of interior grid points and K the number of intervals.

Rules for a valid payload or archive
------------------------------------
1. The keys are exactly `expected_keys(sector)`. Any other key is a rejection, whatever it
   holds. A wavefunction, orbital, coefficient vector or configuration-space array has no key.
2. Every ID field is a 0-d array of fixed-width Unicode (dtype kind "U"). `schema_version`
   equals SCHEMA_VERSION. The IDs match the grammar below and agree with each other:
   `system_id == make_system_id(family_id, sector, variant)` for some variant, and
   `trajectory_id == make_trajectory_id(system_id, drive_id)`.
3. Every array field has dtype float64 exactly, the shape given by `expected_shapes` for one
   consistent G >= 2 and K >= 1, and only finite values. Complex, object, integer, float32 and
   structured dtypes are rejections.
4. `x` increases with uniform spacing and `t` starts at zero with uniform spacing, each to
   within GRID_ATOL.
5. Archives are loaded with `allow_pickle=False`.

No observable is divided by the norm. `norm2` records the squared norm of the state at each
frame, and every other diagnostic is the raw sum over the unnormalised state.
"""

from __future__ import annotations

import re
from typing import NamedTuple

SCHEMA_VERSION = "lqm-e001-v1"

# Sector ID -> number of electrons N. D(a, b) = dx * sum |a - b| / (2 N) uses this N.
N_ELECTRONS = {"1e": 1, "2e": 2}

# Largest allowed departure from uniform spacing in x (bohr) and t (a.u.).
GRID_ATOL = 1e-12

# The left population and P_same split space at this position: x < cut is left, x >= cut right.
X_CUT_BOHR = 0.0


class Field(NamedTuple):
    """One array field: its shape in terms of G and K, its units and what it holds."""

    shape: tuple[str, ...]
    units: str
    meaning: str
    sectors: tuple[str, ...] = ("1e", "2e")


ID_FIELDS = ("schema_version", "run_id", "family_id", "system_id", "trajectory_id", "drive_id",
             "sector")

ARRAY_FIELDS: dict[str, Field] = {
    "x": Field(("G",), "bohr", "Interior grid positions"),
    "v0": Field(("G",), "hartree", "Static potential"),
    "t": Field(("K+1",), "a.u.", "Sample times"),
    "u": Field(("K", "G"), "hartree",
               "Perturbation per electron. Row k acts on the interval from t[k] to t[k+1]"),
    "n": Field(("K+1", "G"), "bohr^-1", "Raw spin-summed density. n[0] is the initial density"),
    "j_link": Field(("K+1", "G-1"), "a.u.^-1",
                    "Particle flux on the link from point i to i+1, positive towards larger x"),
    "norm2": Field(("K+1",), "1", "Squared norm of the state"),
    "X": Field(("K+1",), "bohr", "First moment dx * sum x n"),
    "X2": Field(("K+1",), "bohr^2", "Second moment dx * sum x^2 n"),
    "N_left": Field(("K+1",), "1", "Population at x < X_CUT_BOHR"),
    "E_kin": Field(("K+1",), "hartree", "Kinetic energy expectation"),
    "E_int": Field(("K+1",), "hartree", "Interaction energy expectation, zero for one electron"),
    "P_same": Field(("K+1",), "1", "Probability that both electrons are on the same side of the cut",
                    sectors=("2e",)),
}

_DIMENSIONS = {"G": lambda g, k: g, "G-1": lambda g, k: g - 1,
               "K": lambda g, k: k, "K+1": lambda g, k: k + 1}

# ID grammar. A drive ID is upper case with at most one sign, so that spelling the sign as a
# lower-case letter in a file name cannot collide with another drive.
FAMILY_RE = re.compile(r"[A-Z][A-Z0-9]{0,7}")
VARIANT_RE = re.compile(r"[a-z][a-z0-9]{0,7}")
DRIVE_RE = re.compile(r"[A-Z][A-Z0-9]{0,3}[+-]?[A-Z0-9]{0,3}")
RUN_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")


def expected_keys(sector: str) -> tuple[str, ...]:
    """Return every key an archive of this sector must hold, IDs first."""
    _require_sector(sector)
    arrays = tuple(name for name, field in ARRAY_FIELDS.items() if sector in field.sectors)
    return ID_FIELDS + arrays


def expected_shapes(sector: str, n_points: int, n_intervals: int) -> dict[str, tuple[int, ...]]:
    """Return the shape of each array field for G = n_points and K = n_intervals."""
    _require_sector(sector)
    if n_points < 2 or n_intervals < 1:
        raise ValueError(f"Need G >= 2 and K >= 1, got G = {n_points}, K = {n_intervals}")
    return {name: tuple(_DIMENSIONS[d](n_points, n_intervals) for d in field.shape)
            for name, field in ARRAY_FIELDS.items() if sector in field.sectors}


def make_system_id(family_id: str, sector: str, variant: str) -> str:
    """Return `<family>.<sector>.<variant>`, one Hamiltonian on one grid and time step."""
    _require_sector(sector)
    _require_match(FAMILY_RE, family_id, "family ID")
    _require_match(VARIANT_RE, variant, "variant")
    return f"{family_id}.{sector}.{variant}"


def make_trajectory_id(system_id: str, drive_id: str) -> str:
    """Return `<system_id>.<drive>`."""
    parts = system_id.split(".")
    if len(parts) != 3:
        raise ValueError(f"Not a system ID: {system_id!r}")
    make_system_id(*parts)
    _require_match(DRIVE_RE, drive_id, "drive ID")
    return f"{system_id}.{drive_id}"


def parse_trajectory_id(trajectory_id: str) -> tuple[str, str, str, str]:
    """Split a trajectory ID into family, sector, variant and drive, checking each part."""
    parts = trajectory_id.split(".")
    if len(parts) != 4:
        raise ValueError(f"Not a trajectory ID: {trajectory_id!r}")
    family_id, sector, variant, drive_id = parts
    make_trajectory_id(make_system_id(family_id, sector, variant), drive_id)
    return family_id, sector, variant, drive_id


def archive_name(trajectory_id: str) -> str:
    """Return the file name of a trajectory: its ID with + and - spelled p and m, plus .npz."""
    family_id, sector, variant, drive_id = parse_trajectory_id(trajectory_id)
    spelled = drive_id.replace("+", "p").replace("-", "m")
    return f"{family_id}.{sector}.{variant}.{spelled}.npz"


def trajectory_id_from_archive_name(name: str) -> str:
    """Invert `archive_name`."""
    if not name.endswith(".npz"):
        raise ValueError(f"Not a trajectory archive name: {name!r}")
    parts = name[: -len(".npz")].split(".")
    if len(parts) != 4:
        raise ValueError(f"Not a trajectory archive name: {name!r}")
    drive_id = parts[3].replace("p", "+").replace("m", "-")
    return make_trajectory_id(make_system_id(*parts[:3]), drive_id)


def _require_sector(sector: str) -> None:
    if sector not in N_ELECTRONS:
        raise ValueError(f"Unknown sector {sector!r}. Expected one of {sorted(N_ELECTRONS)}")


def _require_match(pattern: re.Pattern[str], value: str, what: str) -> None:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ValueError(f"Invalid {what}: {value!r}")
