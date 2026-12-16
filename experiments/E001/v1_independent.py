"""Independent reference route for the one-electron sector of Dataset v1 (v1_protocol.md).

Written by the independent numerical reviewer from the equations of ``brief.md`` (sections 2, 4
and 5) and ``v1_protocol.md`` (sections 2 to 6) alone, after ``review/v1_predictions.md`` was
frozen. It imports the reviewer's own frozen modules ``independent`` and ``box_independent`` and
nothing from the solver adapter, its recipes, its sampler, its pre-flight, its checker or its
tests, and it reads none of their outputs. Every state lives in RAM only and is reduced to
densities and scalars before a function returns. Nothing here writes a file and nothing is cached
between calls.

Units: Hartree atomic units. Positions in bohr, times in a.u., energies and potentials in hartree,
densities in bohr^-1. Real arrays are float64 and states are complex128. G is the number of interior
grid points and K the number of intervals.

Problem
-------
* Families: the rows of `TABLE` (``v1_families.csv``), read at every call. One or two Gaussian
  wells ``(A, c, w)``, a tilt F in hartree per bohr, a pulse length m and a second pulse start q,
  both in intervals.
* Box: ``box_independent.VARIANTS["g408"]``, read at every call. Grid
  ``x[i] = (i - (G - 1) / 2) * dx`` with Dirichlet walls one spacing beyond each end sample. The
  interval length is ``box_independent.DT_AU``.
* Static potential: ``v0(x) = -sum_r A_r exp(-(x - c_r)**2 / (2 w_r**2))``.
* Drives (brief, section 4), with ``P[k] = 1`` for ``0 <= k < m``, ``Q[k] = 1`` for
  ``q <= k < q + m``, zero elsewhere, and row ``u[k]`` acting on the interval ``[t[k], t[k+1])``:

  - ``Z``: zero.
  - ``T+``: ``+F x P[k]``. ``T-``: ``-F x P[k]``.
  - ``B+``: ``+F x (P[k] - Q[k])``. ``B-``: ``-F x (P[k] - Q[k])``.
  - ``L``: ``+0.08 exp(-(x - cR - 0.5)**2 / (2 * 0.55**2)) P[k]``, cR the largest well centre.
  - ``W``: ``+0.04 v0(x) P[k]``.
* Start: the ground state of the undriven Hamiltonian. The state is never renormalised.

Route
-----
``independent.one_electron_spectral``: one LAPACK tridiagonal decomposition for the ground state
and one per run of identical drive rows, every sample taken spectrally from the start of its run.
There is no time stepping, so nothing accumulates along a run. The propagator is the one frozen
for the calibration and used again in the box study and the L and W validation. What is new here
is the table reader and the builder of all seven drives, so ``test_v1_independent.py`` rebuilds
the inputs from the brief's formulas with the standard library and repeats the propagation with
kernels this route does not use.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import box_independent as bi
import independent as ind

# The frozen table of families. Read whenever a function is called, so a test may point this at a
# small table with shorter pulses.
TABLE: Path = Path(__file__).resolve().parent / "v1_families.csv"

# The one box of Dataset v1, looked up in ``box_independent.VARIANTS`` whenever a function is
# called.
VARIANT = "g408"

SECTORS: tuple[str, ...] = ("1e",)
DRIVE_IDS: tuple[str, ...] = ("Z", "T+", "T-", "B+", "B-", "L", "W")

# Sign s of the tilt: the drive is ``s F x`` times the pulse pattern.
_TILT_SIGN: dict[str, float] = {"T+": 1.0, "T-": -1.0, "B+": 1.0, "B-": -1.0}

# Drive L of brief.md, section 4: +0.08 g(x, cR + 0.5, 0.55) P[k] hartree.
L_AMPLITUDE_HA = 0.08
L_OFFSET_BOHR = 0.5
L_WIDTH_BOHR = 0.55
# Drive W of brief.md, section 4: +0.04 v0(x) P[k].
W_FRACTION = 0.04

_REQUIRED_COLUMNS = ("id", "class", "A1", "c1", "w1", "A2", "c2", "w2", "F", "m", "q")

# Numerical kernels of the route, and which of them the candidate also uses. The candidate is
# iDEA 1.1.0 behind the project's adapter, described to the reviewer in earlier studies as: ground
# states by scipy.sparse.linalg.eigsh, intervals by scipy.sparse.linalg.expm_multiply. The reviewer
# had read neither the adapter nor its recipes for Dataset v1 when writing this.
KERNELS: dict[str, str] = {
    "1e.reference": (
        "independent.one_electron_spectral: scipy.linalg.eigh_tridiagonal (LAPACK dstev) for the "
        "ground state and for the Hamiltonian of every run of identical drive rows (two runs for "
        "T, L and W, four for B); NumPy matrix products (BLAS zgemv and zgemm) and numpy.exp for "
        "the phases. No sparse matrix, no eigsh, no expm_multiply, no time stepping."
    ),
    "1e.cross_check": (
        "Used in test_v1_independent.py only. (a) independent.one_electron_chebyshev on the real "
        "grid: numpy.linalg.eigh (LAPACK dsyevd) on the dense matrix for the ground state, own "
        "Chebyshev expansion of exp(-i H dt) per interval with a matrix-free three-point "
        "stencil, scipy.special.jv. (b) On small grids, a dense Hamiltonian written with the "
        "standard library's math.exp from the brief's formulas, numpy.linalg.eigh for the ground "
        "state and scipy.linalg.expm (Pade) for one interval, applied interval by interval with "
        "the row index written out. (b) shares no input builder and no propagator with "
        "1e.reference; (a) shares the input builder."
    ),
    "shared_with_the_candidate": (
        "NumPy, IEEE double arithmetic, the OpenBLAS build bundled with NumPy and SciPy (BLAS "
        "level 1 to 3 and LAPACK), numpy.exp, and the parsing of the table's decimal strings by "
        "Python's float. Not shared, as described to the reviewer: the ARPACK eigensolver, "
        "expm_multiply, the scipy.sparse containers and iDEA itself."
    ),
    "shared_by_all_reviewer_routes": (
        "The reviewer's reading of brief.md and v1_protocol.md: the column meanings of the table, "
        "cR as the largest well centre, the bump of L at cR + 0.5 with 0.55 as the w of "
        "g(x, c, w), the sign of W, P and Q as half-open index ranges, row k acting on "
        "[t[k], t[k+1]). Two builders by one author (this module's and the test's) share that "
        "reading. The comparison of x, v0 and u with the stored arrays and the reference-free "
        "relations of the tests (first driven sample, lattice f-sum rule, sign of the work, "
        "energy by segments) are the guards."
    ),
}


# --------------------------------------------------------------------------------------------
# The table of families
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class V1Family:
    """One row of the family table.

    ``wells`` holds one ``(depth_ha, centre_bohr, width_bohr)`` triple per Gaussian well,
    ``tilt_ha_per_bohr`` is F, ``pulse_intervals`` is m and ``second_pulse_start`` is q. ``split``
    is carried for the reviewer's bookkeeping and never enters a trajectory.
    """

    family_id: str
    family_class: str
    wells: tuple[tuple[float, float, float], ...]
    tilt_ha_per_bohr: float
    pulse_intervals: int
    second_pulse_start: int
    split: str


def _parse_row(row: dict[str, str]) -> V1Family:
    family_id = row["id"]
    wells = [(float(row["A1"]), float(row["c1"]), float(row["w1"]))]
    second = (row["A2"], row["c2"], row["w2"])
    if any(field != "" for field in second):
        if any(field == "" for field in second):
            raise ValueError(f"Family {family_id!r} has an incomplete second well: {second!r}")
        wells.append((float(second[0]), float(second[1]), float(second[2])))
    for depth_ha, _, width_bohr in wells:
        if not (depth_ha > 0.0 and width_bohr > 0.0):
            raise ValueError(f"Family {family_id!r} has a well without depth or width")
    return V1Family(
        family_id=family_id,
        family_class=row["class"],
        wells=tuple(wells),
        tilt_ha_per_bohr=float(row["F"]),
        pulse_intervals=int(row["m"]),
        second_pulse_start=int(row["q"]),
        split=row.get("split") or "",
    )


def families() -> dict[str, V1Family]:
    """Return the rows of `TABLE` keyed by family ID, in table order. Reads the file every call."""
    with Path(TABLE).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in _REQUIRED_COLUMNS if name not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{TABLE} lacks the columns {missing}")
        table: dict[str, V1Family] = {}
        for row in reader:
            family = _parse_row(row)
            if not family.family_id or family.family_id in table:
                raise ValueError(f"{TABLE} has an empty or repeated id {family.family_id!r}")
            table[family.family_id] = family
    if not table:
        raise ValueError(f"{TABLE} holds no family")
    return table


def cases() -> list[tuple[str, str, str, str]]:
    """Return every ``(family_id, "1e", "g408", drive_id)``, in table order then drive order."""
    return [
        (family_id, sector, VARIANT, drive_id)
        for family_id in families()
        for sector in SECTORS
        for drive_id in DRIVE_IDS
    ]


# --------------------------------------------------------------------------------------------
# Inputs built from the brief and the protocol
# --------------------------------------------------------------------------------------------


def _layout() -> ind.Variant:
    variants = bi.VARIANTS  # looked up on the module at every call, so a test may replace entries
    if VARIANT not in variants:
        raise ValueError(f"box_independent.VARIANTS has no {VARIANT!r}")
    return variants[VARIANT]


def rightmost_centre_bohr(wells: tuple[tuple[float, float, float], ...]) -> float:
    """Return cR, the largest well centre of ``(depth_ha, centre_bohr, width_bohr)`` triples."""
    if not wells:
        raise ValueError("A family needs at least one well")
    return max(float(centre_bohr) for _, centre_bohr, _ in wells)


def pulse_pattern(n_intervals: int, pulse_intervals: int, second_pulse_start: int,
                  drive_id: str) -> np.ndarray:
    """Return the integer pattern of a drive over the K intervals, shape (K,).

    ``Z``: zeros. ``T+``, ``T-``, ``L``, ``W``: ``P[k]``. ``B+``, ``B-``: ``P[k] - Q[k]``. Here
    ``P[k] = 1`` for ``0 <= k < m`` and ``Q[k] = 1`` for ``q <= k < q + m``. The sign of a tilt and
    the spatial shape are applied by `drive_rows`.

    Raises
    ------
    ValueError
        For an unknown drive, for ``m < 1`` or ``q < 0``, or when a pulse the drive uses does not
        fit inside the K intervals.
    """
    if drive_id not in DRIVE_IDS:
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {DRIVE_IDS}")
    m, q = int(pulse_intervals), int(second_pulse_start)
    k = np.arange(n_intervals)
    pattern = np.zeros(n_intervals, dtype=np.int64)
    if drive_id == "Z":
        return pattern
    if m < 1 or m > n_intervals:
        raise ValueError(f"A pulse of {m} intervals does not fit in {n_intervals}")
    pattern += (k < m).astype(np.int64)  # P[k]
    if drive_id in ("B+", "B-"):
        if q < 0 or q + m > n_intervals:
            raise ValueError(f"A second pulse at {q} of {m} intervals does not fit in "
                             f"{n_intervals}")
        pattern -= ((k >= q) & (k < q + m)).astype(np.int64)  # Q[k]
    return pattern


def drive_rows(x_bohr: np.ndarray, v0: np.ndarray, n_intervals: int, family: V1Family,
               drive_id: str) -> np.ndarray:
    """Return the per-electron drive in hartree, shape (K, G).

    Parameters
    ----------
    x_bohr, v0
        Grid (G,) in bohr and the family's static potential (G,) in hartree on that grid.
    n_intervals
        K, the number of intervals.
    family
        The row of the table: wells (for cR), F, m and q.
    drive_id
        One of `DRIVE_IDS`.

    Notes
    -----
    Row k acts on ``[t[k], t[k+1])``. A row is the spatial shape times the integer pattern of
    `pulse_pattern`: ``+F x`` for ``T+`` and ``B+``, ``-F x`` for ``T-`` and ``B-``,
    ``+0.08 exp(-(x - cR - 0.5)**2 / (2 * 0.55**2))`` for ``L`` and ``+0.04 v0(x)`` for ``W``.
    """
    pattern = pulse_pattern(n_intervals, family.pulse_intervals, family.second_pulse_start,
                            drive_id)
    x_bohr = np.asarray(x_bohr, dtype=np.float64)
    u = np.zeros((n_intervals, x_bohr.size), dtype=np.float64)
    if drive_id == "Z":
        return u
    if drive_id in _TILT_SIGN:
        shape = _TILT_SIGN[drive_id] * family.tilt_ha_per_bohr * x_bohr
    elif drive_id == "L":
        centre_bohr = rightmost_centre_bohr(family.wells) + L_OFFSET_BOHR
        shape = L_AMPLITUDE_HA * np.exp(-((x_bohr - centre_bohr) ** 2) / (2.0 * L_WIDTH_BOHR**2))
    else:  # "W"
        shape = W_FRACTION * np.asarray(v0, dtype=np.float64)
    u[pattern == 1] = shape
    u[pattern == -1] = -shape
    return u


def _inputs(family: V1Family, drive_id: str) -> dict[str, np.ndarray]:
    layout = _layout()
    x = ind.grid(layout.n_points, layout.dx_bohr)
    t = np.arange(layout.n_intervals + 1, dtype=np.float64) * bi.DT_AU
    v0 = ind.gaussian_wells(x, family.wells)
    return {"x": x, "t": t, "v0": v0, "u": drive_rows(x, v0, layout.n_intervals, family, drive_id)}


def _check_case(family_id: str, sector: str, variant: str, drive_id: str) -> V1Family:
    """Return the family of a case of `cases`, or raise ValueError."""
    table = families()
    if (family_id not in table or sector not in SECTORS or variant != VARIANT
            or drive_id not in DRIVE_IDS):
        raise ValueError(f"Not a case of Dataset v1: {(family_id, sector, variant, drive_id)!r}")
    return table[family_id]


def case_inputs(family_id: str, sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return ``x`` (G,), ``t`` (K+1,), ``v0`` (G,) and ``u`` (K, G) of one case, all float64.

    Reads `TABLE` and ``box_independent.VARIANTS`` at call time. Raises ValueError for a case
    outside `cases`.
    """
    return _inputs(_check_case(family_id, sector, variant, drive_id), drive_id)


# --------------------------------------------------------------------------------------------
# Public interface
# --------------------------------------------------------------------------------------------


def reference(family_id: str, sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return the independent trajectory of one case of `cases`.

    Keys: ``x`` (G,) in bohr, ``t`` (K+1,) in a.u., ``v0`` (G,) and ``u`` (K, G) in hartree, and
    ``n`` (K+1, G), the raw density in bohr^-1 at every sample. All float64, computed in RAM.
    Deterministic: a repeated call returns the same arrays. The table and the box are read at call
    time and nothing is cached.

    Raises
    ------
    ValueError
        For a case outside `cases`, or for a pulse that does not fit the box's intervals.
    """
    inputs = case_inputs(family_id, sector, variant, drive_id)
    reduced = ind.one_electron_spectral(inputs["x"], inputs["v0"], inputs["u"], bi.DT_AU)
    return {**inputs, "n": reduced["n"]}


def diagnostics(family_id: str, sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return `reference` plus the reviewer's own reduced diagnostics of the same trajectory.

    Adds ``norm2``, ``X`` (bohr), ``X2`` (bohr^2), ``N_left``, ``E_kin`` (hartree), each (K+1,),
    and ``j_link`` (K+1, G-1) in a.u.^-1, positive towards increasing x, as defined in section 5
    of the brief. The density is the same array as in `reference`, bit for bit. No state is
    returned.
    """
    inputs = case_inputs(family_id, sector, variant, drive_id)
    reduced = ind.one_electron_spectral(inputs["x"], inputs["v0"], inputs["u"], bi.DT_AU)
    extra = {key: reduced[key] for key in ("n", "norm2", "X", "X2", "N_left", "E_kin", "j_link")}
    return {**inputs, **extra}


def lowest_energies(family_id: str, count: int = 2) -> np.ndarray:
    """Return the lowest ``count`` one-electron energies of a family's undriven box, in hartree."""
    family = families().get(family_id)
    if family is None:
        raise ValueError(f"Unknown family {family_id!r}")
    inputs = _inputs(family, "Z")
    return ind.one_electron_energies(inputs["x"], inputs["v0"], count=count)


def density_sha256(n: np.ndarray) -> str:
    """Return the SHA-256 of ``np.ascontiguousarray(n, dtype="<f8").tobytes()`` as hex digits."""
    return hashlib.sha256(np.ascontiguousarray(n, dtype="<f8").tobytes()).hexdigest()


# --------------------------------------------------------------------------------------------
# The protocol's measures that decide nothing (section 6), as the reviewer defines them
# --------------------------------------------------------------------------------------------


def share_outside_central(n: np.ndarray, dx_bohr: float, central_points: int = 128) -> np.ndarray:
    """Return ``dx`` times the sum of ``n`` (..., G) outside the central block, shape (...).

    The block is the central ``central_points`` grid points, by index. ``G - central_points`` must
    be even and non-negative.
    """
    excess = n.shape[-1] - central_points
    if excess < 0 or excess % 2:
        raise ValueError(f"{central_points} points are not a central block of {n.shape[-1]}")
    edge = excess // 2
    return dx_bohr * (n[..., :edge].sum(axis=-1) + n[..., n.shape[-1] - edge:].sum(axis=-1))


def wall_populations(n: np.ndarray, dx_bohr: float, width_bohr: float = 1.0) -> np.ndarray:
    """Return the population of the outermost ``width_bohr`` at each end, shape (..., 2).

    The outermost ``round(width_bohr / dx_bohr)`` points at each end are summed, left end first.
    The count is by index: a floating comparison of positions with the wall is ambiguous for the
    point that sits exactly ``width_bohr`` from it.
    """
    count = int(round(width_bohr / dx_bohr))
    if count < 1 or 2 * count > n.shape[-1]:
        raise ValueError("The width does not fit the grid")
    return dx_bohr * np.stack([n[..., :count].sum(axis=-1), n[..., -count:].sum(axis=-1)], axis=-1)
