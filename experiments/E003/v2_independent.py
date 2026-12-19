"""Independent reference for E003 Dataset v2 (brief section 2): the numerical reviewer's route.

Written by the independent numerical reviewer from the equations of the E003 task and brief, after
the predictions in ``review/v2_predictions.md`` were committed. It reads the family table itself and
draws the drives itself. Its only project import is the reviewer's own frozen E001 route,
``experiments/E001/independent.py`` (grid, Gaussian wells and two one-electron propagators). It
imports nothing from the E003 generator, the E001 recipe or any adapter, and reads no solver output.
Every state lives in RAM only and is reduced to densities and link currents before a function
returns. Nothing here writes a file.

Units: Hartree atomic units. Positions in bohr, times in a.u., potentials in hartree, densities in
bohr^-1, link currents in a.u. of time^-1. Real arrays are float64 and states complex128.

Problem (task and brief, section 2)
-----------------------------------
* One electron on ``x[i] = (i - 63.5) * 0.2`` bohr, i = 0..127, Dirichlet walls at +-12.9 bohr,
  three-point kinetic operator ``-(psi[i+1] - 2 psi[i] + psi[i-1]) / (2 dx**2)``.
* ``H_k = T + diag(v0 + u[k])``, constant on ``[t_k, t_{k+1})``, ``t_k = k h``. At h = 0.1 there are
  100 intervals and 101 frames. Refined steps h = 0.05 and 0.025 keep the physical switch times, so
  the switch indices become 2A, 2J and 4A, 4J (integer arithmetic).
* Start: the ground state of ``T + diag(v0)`` normalised by ``dx * sum(abs(psi)**2) = 1``. Never
  renormalised afterwards.
* Observables: ``n[i] = abs(psi[i])**2`` and ``j_link[l] = Im(conj(psi[l]) psi[l+1]) / dx`` on the
  127 interior links, positive towards larger x.
* Static potential: ``v0 = -sum_r A_r exp(-(x - c_r)**2 / (2 w_r**2))`` from the populated
  ``A, c, w`` columns of ``experiments/E001/v1_families.csv``.
* Drive draw: families enumerated train, validation, test, file order within each split, ordinal i
  from zero; ``rng = Generator(PCG64(20261218 + i))``, ``s = int(rng.choice([-1, 1]))``,
  ``A = 2 * int(rng.integers(2, 16))``, ``J = 2 * int(rng.integers(20, 41))``.
* ``V = s * 2 * F * x``; ``G(x, c) = 0.16 exp(-(x - c)**2 / (2 * 0.55**2))``; ``G_R`` at the
  rightmost well centre + 0.5 bohr, ``G_L`` at the leftmost centre - 0.5 bohr (a single well's
  centre serves as both). Rows: Z 0; C V; P V for A <= k < J else 0; L G_R; D 0 for k < A, G_R for
  A <= k < J, G_R + G_L for k >= J.

Readings of the brief taken here (``review/v2_predictions.md``, section 9): single-well bumps at
``c + 0.5`` and ``c - 0.5``; ``a_au = A / 10`` and ``b_au = J / 10`` (the double nearest the
physical time, where ``0.1 * A`` differs by one ulp for some A); the drive table's ``c_right_bohr``
and ``c_left_bohr`` are the bump centres and ``slope_ha_per_bohr`` is ``2 s F``.

Routes and kernels
------------------
* ``reference``: tridiagonal spectral propagation (``one_electron_spectral`` of the E001 route).
  ``scipy.linalg.eigh_tridiagonal`` (LAPACK dstev) for the ground state and for every distinct
  interval Hamiltonian; each frame of a run of identical drive rows is taken spectrally from the
  start of that run; NumPy matrix products (BLAS) and ``numpy.exp`` for the phases. The propagator
  is exact for a piecewise-constant drive, so there is no time-stepping error.
* ``cross_check``: dense ``numpy.linalg.eigh`` (LAPACK dsyevd) ground state and one Chebyshev
  expansion of ``exp(-i h H_k)`` per interval with a matrix-free stencil and ``scipy.special.jv``
  (``one_electron_chebyshev`` of the E001 route).
* Shared with the candidate (iDEA, described to me as ARPACK ``eigsh`` plus ``expm_multiply``, not
  read): NumPy, IEEE double arithmetic, the OpenBLAS build, and the reading of the brief.
  Not shared: the eigensolver, the exponential, the sparse containers, the drive builder.

The E001 route is loaded from its file under a private module name, so that no other module called
``independent`` on ``sys.path`` or in ``sys.modules`` can stand in for it.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np

_HERE = Path(__file__).resolve().parent
_E001_DIR = _HERE.parent / "E001"
if str(_E001_DIR) not in sys.path:
    sys.path.append(str(_E001_DIR))

_ROUTE_MODULE_NAME = "lqm_e003_reviewer_e001_route"


def _load_e001_route() -> ModuleType:
    """Load the reviewer's frozen E001 route from its file under a private module name."""
    if _ROUTE_MODULE_NAME in sys.modules:
        return sys.modules[_ROUTE_MODULE_NAME]
    path = _E001_DIR / "independent.py"
    spec = importlib.util.spec_from_file_location(_ROUTE_MODULE_NAME, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the E001 reviewer route from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[_ROUTE_MODULE_NAME] = module  # dataclasses look the module up while it executes
    spec.loader.exec_module(module)
    return module


_route = _load_e001_route()

FAMILY_TABLE = _E001_DIR / "v1_families.csv"
FAMILY_TABLE_SHA256 = "2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d"
SPLIT_ORDER: tuple[str, ...] = ("train", "validation", "test")
CLASSES: tuple[str, ...] = ("single", "symmetric", "asymmetric")
SEED_BASE = 20261218

N_POINTS = 128
DX_BOHR = 0.2
WALL_BOHR = 12.9
N_INTERVALS_BASE = 100  # intervals at h = 0.1
H_BASE_AU = 0.1
# Accepted interval lengths and their refinement factors m (switch indices m A and m J).
REFINEMENT: dict[float, int] = {0.1: 1, 0.05: 2, 0.025: 4}

BUMP_HEIGHT_HA = 0.16
BUMP_WIDTH_BOHR = 0.55
BUMP_OFFSET_BOHR = 0.5

DRIVES: tuple[str, ...] = ("Z", "C", "P", "L", "D")

DRIVE_TABLE_COLUMNS: tuple[str, ...] = (
    "ordinal", "id", "class", "split", "s", "A", "J", "a_au", "b_au",
    "slope_ha_per_bohr", "c_right_bohr", "c_left_bohr",
)


@dataclass(frozen=True)
class Family:
    """One row of the family table, with its draw ordinal.

    ``wells`` holds (depth in hartree, centre in bohr, standard deviation in bohr) for each
    populated well, in column order. ``F_ha_per_bohr`` is the tabulated amplitude F (the slope
    is 2 s F).
    """

    ordinal: int
    family_id: str
    family_class: str
    split: str
    wells: tuple[tuple[float, float, float], ...]
    F_ha_per_bohr: float


# --------------------------------------------------------------------------------------------
# Family table and drive draw
# --------------------------------------------------------------------------------------------


def _parse_wells(row: dict[str, str]) -> tuple[tuple[float, float, float], ...]:
    wells = []
    for r in ("1", "2"):
        cells = [row[f"{name}{r}"].strip() for name in ("A", "c", "w")]
        if all(cells):
            wells.append(tuple(float(cell) for cell in cells))
        elif any(cells):
            raise ValueError(f"Family {row['id']}: well {r} is partly populated: {cells}")
    if not wells:
        raise ValueError(f"Family {row['id']} has no populated well")
    return tuple(wells)


@functools.lru_cache(maxsize=1)
def families() -> tuple[Family, ...]:
    """Return every family in draw order: train, validation, test, file order within each split.

    Verifies the SHA-256 of the table first. The ordinal of a family is its index in this tuple.
    """
    raw = FAMILY_TABLE.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != FAMILY_TABLE_SHA256:
        raise ValueError(f"{FAMILY_TABLE} has SHA-256 {digest}, expected {FAMILY_TABLE_SHA256}")
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    unknown = {row["split"] for row in rows} - set(SPLIT_ORDER)
    if unknown:
        raise ValueError(f"Unknown splits in the family table: {sorted(unknown)}")
    ordered = [row for split in SPLIT_ORDER for row in rows if row["split"] == split]
    out = []
    for ordinal, row in enumerate(ordered):
        if row["class"] not in CLASSES:
            raise ValueError(f"Family {row['id']} has unknown class {row['class']!r}")
        out.append(Family(
            ordinal=ordinal,
            family_id=row["id"],
            family_class=row["class"],
            split=row["split"],
            wells=_parse_wells(row),
            F_ha_per_bohr=float(row["F"]),
        ))
    if len({fam.family_id for fam in out}) != len(out):
        raise ValueError("Family IDs in the table are not unique")
    return tuple(out)


def family(family_id: str) -> Family:
    """Return the family with this ID."""
    for fam in families():
        if fam.family_id == family_id:
            return fam
    raise KeyError(f"No family {family_id!r} in the table")


def draw(ordinal: int) -> tuple[int, int, int]:
    """Return ``(s, A, J)`` for a zero-based ordinal, in the brief's NumPy draw order."""
    rng = np.random.Generator(np.random.PCG64(SEED_BASE + ordinal))
    s = int(rng.choice([-1, 1]))
    switch_a = 2 * int(rng.integers(2, 16))
    switch_j = 2 * int(rng.integers(20, 41))
    return s, switch_a, switch_j


def drive_parameters(family_id: str) -> dict:
    """Return the realised drive parameters of one family (one row of `drive_table`)."""
    fam = family(family_id)
    s, switch_a, switch_j = draw(fam.ordinal)
    centres = [centre for _, centre, _ in fam.wells]
    return {
        "ordinal": fam.ordinal,
        "id": fam.family_id,
        "class": fam.family_class,
        "split": fam.split,
        "s": s,
        "A": switch_a,
        "J": switch_j,
        "a_au": switch_a / 10,
        "b_au": switch_j / 10,
        "slope_ha_per_bohr": s * 2 * fam.F_ha_per_bohr,
        "c_right_bohr": max(centres) + BUMP_OFFSET_BOHR,
        "c_left_bohr": min(centres) - BUMP_OFFSET_BOHR,
    }


def drive_table() -> list[dict]:
    """Return one dict per family in draw order with the columns of `DRIVE_TABLE_COLUMNS`."""
    return [drive_parameters(fam.family_id) for fam in families()]


def _format_cell(value: object) -> str:
    if isinstance(value, bool):
        raise TypeError("Booleans have no place in the drive table")
    if isinstance(value, float):
        return repr(value)
    return str(value)


def drive_table_csv() -> str:
    """Return the drive table as CSV text: header, one line per family, ``\\n`` after every line.

    Floats are written with ``repr`` and integers plain. The SHA-256 of these bytes (UTF-8) is the
    value frozen in ``review/v2_drive_table.sha256``.
    """
    lines = [",".join(DRIVE_TABLE_COLUMNS)]
    for row in drive_table():
        lines.append(",".join(_format_cell(row[column]) for column in DRIVE_TABLE_COLUMNS))
    return "\n".join(lines) + "\n"


def drive_table_sha256() -> str:
    """Return the SHA-256 hex digest of `drive_table_csv` encoded as UTF-8."""
    return hashlib.sha256(drive_table_csv().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


def refinement(h_au: float) -> tuple[float, int]:
    """Return the canonical interval length and its refinement factor m for an accepted h."""
    for canonical, factor in REFINEMENT.items():
        if abs(h_au - canonical) <= 1e-15:
            return canonical, factor
    raise ValueError(f"h_au = {h_au!r} is not one of {sorted(REFINEMENT)}")


def grid() -> np.ndarray:
    """Return ``x`` (128,) in bohr, built as a half-integer index times 0.2 (exactly mirrored)."""
    x = _route.grid(N_POINTS, DX_BOHR)
    wall = 0.5 * (N_POINTS + 1) * DX_BOHR
    if abs(wall - WALL_BOHR) > 1e-12:
        raise ValueError(f"The grid puts the walls at {wall} bohr, not {WALL_BOHR}")
    return x


def bump(x_bohr: np.ndarray, centre_bohr: float) -> np.ndarray:
    """Return ``G(x, c) = 0.16 exp(-(x - c)**2 / (2 * 0.55**2))`` in hartree."""
    return BUMP_HEIGHT_HA * np.exp(-((x_bohr - centre_bohr) ** 2) / (2.0 * BUMP_WIDTH_BOHR**2))


def drive_rows(family_id: str, drive_id: str, h_au: float = H_BASE_AU) -> np.ndarray:
    """Return the drive ``u`` (K, 128) in hartree; row k acts on ``[t_k, t_{k+1})``."""
    if drive_id not in DRIVES:
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {DRIVES}")
    _, factor = refinement(h_au)
    params = drive_parameters(family_id)
    x = grid()
    n_intervals = N_INTERVALS_BASE * factor
    first, second = params["A"] * factor, params["J"] * factor
    u = np.zeros((n_intervals, N_POINTS), dtype=np.float64)
    tilt = params["slope_ha_per_bohr"] * x
    right = bump(x, params["c_right_bohr"])
    left = bump(x, params["c_left_bohr"])
    if drive_id == "C":
        u[:] = tilt
    elif drive_id == "P":
        u[first:second] = tilt
    elif drive_id == "L":
        u[:] = right
    elif drive_id == "D":
        u[first:second] = right
        u[second:] = right + left
    return u


def inputs(family_id: str, drive_id: str, h_au: float = H_BASE_AU) -> dict[str, np.ndarray]:
    """Return ``x`` (128,), ``t`` (K+1,), ``v0`` (128,) and ``u`` (K, 128) for one trajectory."""
    canonical, factor = refinement(h_au)
    x = grid()
    n_intervals = N_INTERVALS_BASE * factor
    return {
        "x": x,
        "t": np.arange(n_intervals + 1, dtype=np.float64) * canonical,
        "v0": _route.gaussian_wells(x, family(family_id).wells),
        "u": drive_rows(family_id, drive_id, canonical),
    }


def _check_split(family_id: str, allow_held_out: bool) -> None:
    fam = family(family_id)
    if fam.split != "train" and not allow_held_out:
        raise ValueError(
            f"Family {family_id} belongs to the {fam.split} split. Pass allow_held_out=True "
            "only where the protocol admits a held-out trajectory"
        )


# --------------------------------------------------------------------------------------------
# Propagation
# --------------------------------------------------------------------------------------------


def propagate(
    x_bohr: np.ndarray, v0: np.ndarray, u: np.ndarray, h_au: float
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate the ground state of ``T + diag(v0)`` under ``u`` by tridiagonal spectral steps.

    Returns ``n`` (K+1, G) in bohr^-1 and ``j_link`` (K+1, G-1) in a.u., raw and never renormalised.
    Any drive array is accepted, so tests can propagate mirrored or reversed drives.
    """
    out = _route.one_electron_spectral(x_bohr, v0, u, h_au)
    return out["n"], out["j_link"]


def propagate_chebyshev(
    x_bohr: np.ndarray, v0: np.ndarray, u: np.ndarray, h_au: float
) -> tuple[np.ndarray, np.ndarray]:
    """Same as `propagate` by the second route: dense ground state, Chebyshev step per interval."""
    out = _route.one_electron_chebyshev(x_bohr, v0, u, h_au)
    return out["n"], out["j_link"]


def reference(
    family_id: str, drive_id: str, h_au: float = H_BASE_AU, *, allow_held_out: bool = False
) -> dict[str, np.ndarray]:
    """Return the reviewer's reference trajectory of one family and drive.

    Keys: ``x`` (128,) bohr, ``t`` (K+1,) a.u., ``v0`` (128,) Ha, ``u`` (K, 128) Ha, ``n``
    (K+1, 128) bohr^-1 and ``j_link`` (K+1, 127) a.u. of time^-1, all float64, with K = 100, 200 or
    400 for h = 0.1, 0.05 or 0.025. Deterministic. A family outside the training split raises
    ValueError unless ``allow_held_out`` is set.
    """
    _check_split(family_id, allow_held_out)
    canonical, _ = refinement(h_au)
    case = inputs(family_id, drive_id, canonical)
    n, j_link = propagate(case["x"], case["v0"], case["u"], canonical)
    return {**case, "n": n, "j_link": j_link}


def cross_check(
    family_id: str, drive_id: str, h_au: float = H_BASE_AU, *, allow_held_out: bool = False
) -> dict[str, np.ndarray]:
    """Return the same keys as `reference` from the Chebyshev route."""
    _check_split(family_id, allow_held_out)
    canonical, _ = refinement(h_au)
    case = inputs(family_id, drive_id, canonical)
    n, j_link = propagate_chebyshev(case["x"], case["v0"], case["u"], canonical)
    return {**case, "n": n, "j_link": j_link}


# --------------------------------------------------------------------------------------------
# Reference-free guards on stored arrays (predictions, sections 3 to 5)
# --------------------------------------------------------------------------------------------


def continuity_residual(
    n: np.ndarray, j_link: np.ndarray, h_au: float, dx_bohr: float
) -> np.ndarray:
    """Return ``c_k = (n[k+1] - n[k]) / h + D_x((j[k] + j[k+1]) / 2)``, shape (K, G).

    ``D_x`` is the lattice divergence with zero flux through both walls.
    """
    mean_flux = 0.5 * (j_link[:-1] + j_link[1:])
    padded = np.zeros((mean_flux.shape[0], mean_flux.shape[1] + 2))
    padded[:, 1:-1] = mean_flux
    return (n[1:] - n[:-1]) / h_au + (padded[:, 1:] - padded[:, :-1]) / dx_bohr


def continuity_ratio(n: np.ndarray, j_link: np.ndarray, h_au: float, dx_bohr: float) -> float:
    """Return ``rho_c = sum_k ||c_k||_1 / sum_k ||(n[k+1] - n[k]) / h||_1`` for one trajectory."""
    residual = continuity_residual(n, j_link, h_au, dx_bohr)
    rate = (n[1:] - n[:-1]) / h_au
    return float(np.abs(residual).sum() / np.abs(rate).sum())


def bond_real_part(n_frame: np.ndarray, j_frame: np.ndarray, dx_bohr: float) -> np.ndarray:
    """Return ``Re(conj(psi_l) psi_{l+1}) = sqrt(n_l n_{l+1} - dx**2 j_l**2)``, clipped at zero.

    Valid while the phase step per link is below pi / 2.
    """
    return np.sqrt(np.maximum(n_frame[:-1] * n_frame[1:] - (dx_bohr * j_frame) ** 2, 0.0))


def switch_response_ratio(
    n_frame: np.ndarray,
    j_frame: np.ndarray,
    j_new_next: np.ndarray,
    j_old_next: np.ndarray,
    du: np.ndarray,
    h_au: float,
    dx_bohr: float,
) -> float:
    """Return ``R = dx sum(j_new - j_old) / (-h sum_l (du_{l+1} - du_l) Re_l)`` (sections 4.1, 4.2).

    ``n_frame`` and ``j_frame`` describe the state at the switch frame, ``j_new_next`` the current
    one interval later under the new row, ``j_old_next`` the same under the old row (zeros from
    rest), and ``du`` the new row minus the old row. R is 1 to O(h^2) for a tilt.
    """
    weight = bond_real_part(n_frame, j_frame, dx_bohr)
    predicted = -h_au * float(np.dot(np.diff(du), weight))
    measured = dx_bohr * float(np.sum(j_new_next - j_old_next))
    return measured / predicted
