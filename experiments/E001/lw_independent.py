"""Independent reference route for the E001 L and W validation (lw_protocol.md, Revision 1).

Written by the independent numerical reviewer from the equations of ``brief.md`` (sections 2 and 4)
and ``lw_protocol.md`` alone, after ``review/lw_predictions.md`` was frozen. It imports the
reviewer's own frozen modules ``independent`` and ``box_independent`` and nothing from the solver
adapter, its recipes, its checker or its tests, and it reads none of their outputs. Every state
lives in RAM only and is reduced to densities and scalars before a function returns. Nothing here
writes a file and nothing is cached between calls.

Units: Hartree atomic units. Positions in bohr, times in a.u., energies and potentials in hartree,
densities in bohr^-1. Real arrays are float64 and states are complex128. G is the number of interior
grid points, K the number of intervals and N the number of electrons.

Problem
-------
* Systems: the sentinels S3, D3 and A3, read from ``box_independent.FAMILIES`` at every call.
* Boxes: ``g408`` and ``g808``, read from ``box_independent.VARIANTS`` at every call. Grid
  ``x[i] = (i - (G - 1) / 2) * dx`` with Dirichlet walls one spacing beyond each end sample.
* Static potential: ``v0(x) = -sum_r A_r exp(-(x - c_r)**2 / (2 w_r**2))``, evaluated on each grid.
* Drives (brief, section 4), with ``P[k] = 1`` for ``0 <= k < m`` and zero elsewhere, m the
  family's first pulse length, and row ``u[k]`` acting on the interval ``[t[k], t[k+1])``:

  - ``Z``: zero.
  - ``L``: ``+0.08 exp(-(x - cR - 0.5)**2 / (2 * 0.55**2)) P[k]`` hartree, cR the largest well
    centre. A repulsive bump just right of the rightmost well.
  - ``W``: ``+0.04 v0(x) P[k]``. The wells deepen together by four percent.
* Start: the ground state of the undriven Hamiltonian. The state is never renormalised.

Routes
------
* ``1e``: ``independent.one_electron_spectral``. One LAPACK tridiagonal decomposition per distinct
  drive row, every frame taken spectrally from the start of its run of identical rows.
* ``2e``: ``box_independent.two_electron_block_chebyshev``. Hand-assembled Kronecker sum, ground
  state by inverse iteration, Chebyshev expansion of the exponential serving a block of frames.

Both propagators are the ones frozen for the box study and take any drive array. What is new here
is the drive builder and the measures of the protocol, so ``test_lw_independent.py`` rebuilds the
inputs from the brief's formulas with the standard library and checks both drives against a dense
matrix exponential, against the dense subspace route, against the zero-interaction limit and
against two relations that need no reference.

The second half of the module holds the reviewer's own definitions of the protocol's measures
(sections 3, 5 and 6), frozen before any result existed. Every mass and every restricted sum is
defined by grid index, never by comparing a position with a radius: the walls of the smaller box
and the probe radii are grid points of the larger one, and a floating-point comparison there
depends on the rounding of a half-integer times the spacing.
"""

from __future__ import annotations

import numpy as np

import box_independent as bi
import independent as ind

SECTORS: tuple[str, ...] = ("1e", "2e")
DRIVE_IDS: tuple[str, ...] = ("Z", "L", "W")

# Drive L of brief.md, section 4: +0.08 g(x, cR + 0.5, 0.55) P[k] hartree.
L_AMPLITUDE_HA = 0.08
L_OFFSET_BOHR = 0.5
L_WIDTH_BOHR = 0.55
# Drive W of brief.md, section 4: +0.04 v0(x) P[k].
W_FRACTION = 0.04

# Coverage rule, fixed in review/lw_predictions.md (section 0) before any computation: the groups
# below are added in this order while the projected single-thread CPU time to recompute all of
# CASES stays at or below 780 s. Groups 3 and 5 are added one case at a time.
_GROUP_1E: tuple[tuple[str, str, str, str], ...] = tuple(
    (family_id, "1e", variant, drive_id)
    for family_id in ("S3", "D3", "A3")
    for variant in ("g408", "g808")
    for drive_id in DRIVE_IDS
)
_GROUP_2E_DRIVEN_G408: tuple[tuple[str, str, str, str], ...] = tuple(
    (family_id, "2e", "g408", drive_id)
    for family_id in ("S3", "D3", "A3")
    for drive_id in ("L", "W")
)
_GROUP_2E_DRIVEN_G808: tuple[tuple[str, str, str, str], ...] = (
    ("S3", "2e", "g808", "L"),
    ("D3", "2e", "g808", "L"),
    ("A3", "2e", "g808", "L"),
    ("D3", "2e", "g808", "W"),
    ("A3", "2e", "g808", "W"),
    ("S3", "2e", "g808", "W"),
)
_GROUP_2E_Z_G408: tuple[tuple[str, str, str, str], ...] = tuple(
    (family_id, "2e", "g408", "Z") for family_id in ("S3", "D3", "A3")
)
_GROUP_2E_Z_G808: tuple[tuple[str, str, str, str], ...] = tuple(
    (family_id, "2e", "g808", "Z") for family_id in ("S3", "D3", "A3")
)
PRIORITY_ORDER: tuple[tuple[str, str, str, str], ...] = (
    _GROUP_1E + _GROUP_2E_DRIVEN_G408 + _GROUP_2E_DRIVEN_G808 + _GROUP_2E_Z_G408 + _GROUP_2E_Z_G808
)

# Number of cases of PRIORITY_ORDER that the rule admitted. The timing sample (S3, Z, one full
# trajectory through `reference`, one thread) gave 0.12 and 0.73 CPU-seconds for one electron on
# g408 and g808, and 12.15 and 51.38 CPU-seconds for two, with a peak of 1.35 GiB. An L or W case
# is projected at 1.5 times the sample for one electron and 1.1 times for two. Cumulative
# projection after each group: 10 s, 90 s, 430 s, 466 s and 620 s. Every group fits under 780 s, so
# the rule admitted all 36 cases of the protocol and left nothing out.
_ADMITTED = 36

# The frozen cases as (family_id, sector, variant, drive_id), in priority order.
CASES: tuple[tuple[str, str, str, str], ...] = PRIORITY_ORDER[:_ADMITTED]

# Cases of the protocol that the rule left out of CASES. `reference` refuses them.
LEFT_OUT: tuple[tuple[str, str, str, str], ...] = PRIORITY_ORDER[_ADMITTED:]

# Numerical kernels of each route, and which of them the candidate also uses. The candidate is
# iDEA 1.1.0 behind the project's adapter, described to the reviewer in the box study as: ground
# states by scipy.sparse.linalg.eigsh, intervals by scipy.sparse.linalg.expm_multiply. The reviewer
# had read neither the adapter nor its recipes for this study when writing this.
KERNELS: dict[str, str] = {
    "1e.reference": (
        "independent.one_electron_spectral: scipy.linalg.eigh_tridiagonal (LAPACK dstev) for the "
        "ground state and for each of the two distinct interval Hamiltonians; NumPy matrix "
        "products (BLAS zgemm) and numpy.exp for the phases. No sparse matrix, no eigsh, no "
        "expm_multiply, no time stepping. Shared with the candidate: NumPy, IEEE double "
        "arithmetic, the OpenBLAS build."
    ),
    "1e.cross_check": (
        "Used in test_lw_independent.py only, on small grids. A dense Hamiltonian written with "
        "the standard library's math.exp from the brief's formulas, numpy.linalg.eigh for the "
        "ground state and scipy.linalg.expm (Pade) for one interval, applied interval by interval "
        "with the row index made explicit. Shares no input builder and no propagator with "
        "1e.reference."
    ),
    "2e.reference": (
        "box_independent.two_electron_block_chebyshev: sparse Kronecker sum assembled by hand as "
        "coordinate triplets; ground state by inverse iteration with scipy.sparse.linalg.splu "
        "(SuperLU) at a rigorous lower bound; own Chebyshev expansion of exp(-i H tau) serving a "
        "block of frames per recurrence; scipy.special.jv. Shared with the candidate: the "
        "scipy.sparse CSR container, its arithmetic and its matrix-vector product, NumPy, IEEE "
        "arithmetic, the OpenBLAS build. Not shared: eigsh (ARPACK), expm_multiply, "
        "scipy.sparse.kron."
    ),
    "2e.cross_check": (
        "Used in test_lw_independent.py only, on small grids. (a) independent."
        "two_electron_dense_spectral on the exchange-symmetric subspace: numpy.linalg.eigh, no "
        "sparse matrix, no time stepping, no Chebyshev, fed with inputs rebuilt by the standard "
        "library. (b) The zero-interaction limit against twice the one-electron density. (c) Each "
        "drive row repeated twice at half the interval."
    ),
    "shared_by_all_reviewer_routes": (
        "The reviewer's reading of brief.md and lw_protocol.md: the centre cR + 0.5 and the width "
        "0.55 of the bump as the w of g(x, c, w), the sign of W, the first pulse length m, the "
        "index convention of P[k]. Two builders by one author (this module's and the test's) "
        "share that reading. The checker's comparison of x, v0 and u with the stored arrays, and "
        "the two reference-free relations of the tests (the first driven sample and the sign of "
        "the work), are the guards."
    ),
}


# --------------------------------------------------------------------------------------------
# Inputs built from the brief and the protocol
# --------------------------------------------------------------------------------------------


def _layout(variant: str) -> ind.Variant:
    variants = bi.VARIANTS  # looked up on the module at every call, so a test may replace entries
    if variant not in variants:
        raise ValueError(f"Unknown variant {variant!r}. Expected one of {sorted(variants)}")
    return variants[variant]


def _family(family_id: str) -> bi.Family:
    families = bi.FAMILIES  # looked up on the module at every call, so a test may replace the table
    if family_id not in families:
        raise ValueError(f"Unknown family {family_id!r}. Expected one of {sorted(families)}")
    return families[family_id]


def rightmost_centre_bohr(wells: tuple[tuple[float, float, float], ...]) -> float:
    """Return cR, the largest well centre of ``(depth_ha, centre_bohr, width_bohr)`` triples."""
    if not wells:
        raise ValueError("A family needs at least one well")
    return max(float(centre_bohr) for _, centre_bohr, _ in wells)


def drive_rows(
    x_bohr: np.ndarray,
    v0: np.ndarray,
    n_intervals: int,
    wells: tuple[tuple[float, float, float], ...],
    pulse_intervals: int,
    drive_id: str,
) -> np.ndarray:
    """Return the per-electron drive in hartree, shape (K, G).

    Parameters
    ----------
    x_bohr, v0
        Grid (G,) in bohr and static potential (G,) in hartree on that grid.
    n_intervals
        K, the number of intervals.
    wells
        ``(depth_ha, centre_bohr, width_bohr)`` of every well; only the centres are used, for L.
    pulse_intervals
        m. Rows ``0 ... m - 1`` carry the drive and every later row is zero.
    drive_id
        ``"Z"``, ``"L"`` or ``"W"``.

    Notes
    -----
    Row k acts on ``[t[k], t[k+1])``. ``L`` is ``+0.08 exp(-(x - cR - 0.5)**2 / (2 * 0.55**2))`` and
    ``W`` is ``+0.04 v0(x)``, both on the active rows.
    """
    u = np.zeros((n_intervals, x_bohr.size), dtype=np.float64)
    if drive_id == "Z":
        return u
    if drive_id not in DRIVE_IDS:
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {DRIVE_IDS}")
    if pulse_intervals < 1 or pulse_intervals > n_intervals:
        raise ValueError(f"Pulse of {pulse_intervals} intervals does not fit in {n_intervals}")
    if drive_id == "L":
        centre_bohr = rightmost_centre_bohr(wells) + L_OFFSET_BOHR
        shape = L_AMPLITUDE_HA * np.exp(-((x_bohr - centre_bohr) ** 2) / (2.0 * L_WIDTH_BOHR**2))
    else:
        shape = W_FRACTION * np.asarray(v0, dtype=np.float64)
    u[:pulse_intervals] = shape
    return u


def case_inputs(family_id: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return ``x`` (G,), ``t`` (K+1,), ``v0`` (G,) and ``u`` (K, G) for one family, box and drive.

    Reads ``box_independent.FAMILIES`` and ``box_independent.VARIANTS`` at call time.
    """
    layout, family = _layout(variant), _family(family_id)
    x = ind.grid(layout.n_points, layout.dx_bohr)
    t = np.arange(layout.n_intervals + 1, dtype=np.float64) * bi.DT_AU
    v0 = ind.gaussian_wells(x, family.wells)
    u = drive_rows(x, v0, layout.n_intervals, family.wells, family.pulse_intervals, drive_id)
    return {"x": x, "t": t, "v0": v0, "u": u}


# --------------------------------------------------------------------------------------------
# Public interface
# --------------------------------------------------------------------------------------------


def _check_case(family_id: str, sector: str, variant: str, drive_id: str) -> None:
    case = (family_id, sector, variant, drive_id)
    if case not in CASES:
        raise ValueError(f"Not a frozen case: {case!r}")


def _propagate(sector: str, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return ``n``, ``norm2``, ``energy_frames`` and ``field_free_energy_ha`` of one trajectory."""
    x, v0, u = inputs["x"], inputs["v0"], inputs["u"]
    if sector == "1e":
        reduced = ind.one_electron_spectral(x, v0, u, bi.DT_AU)
        dx = float(x[1] - x[0])
        field_free = reduced["E_kin"] + dx * (reduced["n"] @ v0)
        frames = np.array(
            [start for start, _ in ind.constant_runs(u)] + [u.shape[0]], dtype=np.int64
        )
        return {"n": reduced["n"], "norm2": reduced["norm2"], "energy_frames": frames,
                "field_free_energy_ha": field_free[frames]}
    if sector == "2e":
        reduced = bi.two_electron_block_chebyshev(x, v0, u, bi.DT_AU)
        return {key: reduced[key]
                for key in ("n", "norm2", "energy_frames", "field_free_energy_ha")}
    raise ValueError(f"Unknown sector {sector!r}. Expected one of {SECTORS}")


def reference(family_id: str, sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return the independent trajectory of one case of `CASES`.

    Keys: ``x`` (G,) in bohr, ``t`` (K+1,) in a.u., ``v0`` (G,) and ``u`` (K, G) in hartree per
    electron, and ``n`` (K+1, G), the raw spin-summed density in bohr^-1 at every sample. All
    float64, computed in RAM. Deterministic: a repeated call returns the same arrays. The grid and
    the family are read from ``box_independent.VARIANTS`` and ``box_independent.FAMILIES`` at call
    time and nothing is cached.

    Raises
    ------
    ValueError
        For a case outside `CASES`.
    """
    _check_case(family_id, sector, variant, drive_id)
    inputs = case_inputs(family_id, variant, drive_id)
    return {**inputs, "n": _propagate(sector, inputs)["n"]}


def diagnostics(family_id: str, sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return `reference` plus the reviewer's own reduced diagnostics of the same trajectory.

    Adds ``norm2`` (K+1,), ``energy_frames`` and ``field_free_energy_ha``: the expectation of the
    undriven Hamiltonian at the first sample of every run of identical drive rows and at the last
    sample. The density is the same array as in `reference`, bit for bit.
    """
    _check_case(family_id, sector, variant, drive_id)
    inputs = case_inputs(family_id, variant, drive_id)
    return {**inputs, **_propagate(sector, inputs)}


# --------------------------------------------------------------------------------------------
# The protocol's measures, as the reviewer defines them (lw_protocol.md, sections 3, 5 and 6)
# --------------------------------------------------------------------------------------------


def central_slice(n_large_points: int, n_central_points: int) -> slice:
    """Return the slice of the central ``n_central_points`` of a grid of ``n_large_points``.

    Both counts must have the same parity, so that the central block of the larger grid is a
    grid of the same spacing centred on the same point.
    """
    excess = n_large_points - n_central_points
    if excess < 0 or excess % 2:
        raise ValueError(
            f"{n_central_points} points are not a central block of {n_large_points} points"
        )
    return slice(excess // 2, excess // 2 + n_central_points)


def nested_measures(
    n_small: np.ndarray,
    n_large: np.ndarray,
    dx_bohr: float,
    n_electrons: int,
    central_points: tuple[int, ...] = (408, 208, 168, 128),
) -> dict[str, np.ndarray | dict[int, np.ndarray]]:
    """Return the distances and masses of the protocol for one system and drive.

    Parameters
    ----------
    n_small, n_large
        Densities (K+1, G_small) and (K+1, G_large) in bohr^-1 on nested grids of spacing
        ``dx_bohr``; the smaller grid is the central block of the larger one.
    n_electrons
        N.
    central_points
        Sizes of the central blocks for the restricted distances and the outer masses. None may
        exceed ``G_small``.

    Returns
    -------
    dict
        ``D`` (K+1,): ``dx sum |a - b| / (2 N)`` on the larger grid with the smaller density
        extended by zeros. ``restricted``: for each block size, the same sum over the central
        block only. ``mass_outside``: for each block size, ``dx`` times the sum of the larger
        density over every point outside the central block. All sums are by index, so a grid
        point that sits on a wall of the smaller box belongs to the outside.

    Notes
    -----
    Nothing is renormalised or interpolated. ``D - restricted[G_small] = mass_outside[G_small] /
    (2 N)`` up to the round-off of the sums.
    """
    if n_small.ndim != 2 or n_large.ndim != 2 or n_small.shape[0] != n_large.shape[0]:
        raise ValueError("Densities must have shapes (K+1, G_small) and (K+1, G_large)")
    g_small, g_large = n_small.shape[1], n_large.shape[1]
    block = central_slice(g_large, g_small)
    difference = np.abs(n_large[:, block] - n_small)
    outside_small = dx_bohr * (
        n_large[:, : block.start].sum(axis=1) + n_large[:, block.stop :].sum(axis=1)
    )
    # Outside the smaller grid its extension is zero, so |a - b| there is |b| itself.
    outside_abs = dx_bohr * (
        np.abs(n_large[:, : block.start]).sum(axis=1) + np.abs(n_large[:, block.stop :]).sum(axis=1)
    )
    scale = dx_bohr / (2.0 * n_electrons)
    restricted: dict[int, np.ndarray] = {}
    mass_outside: dict[int, np.ndarray] = {}
    for points in central_points:
        inner = central_slice(g_small, points)
        restricted[points] = scale * difference[:, inner].sum(axis=1)
        large_inner = central_slice(g_large, points)
        mass_outside[points] = dx_bohr * (
            n_large[:, : large_inner.start].sum(axis=1) + n_large[:, large_inner.stop :].sum(axis=1)
        )
    return {
        "D": scale * difference.sum(axis=1) + outside_abs / (2.0 * n_electrons),
        "restricted": restricted,
        "mass_outside": mass_outside,
        "mass_outside_small_grid": outside_small,
    }


def first_above(series: np.ndarray, level: float) -> int | None:
    """Return the first sample index at which ``series`` exceeds ``level``, or None.

    The last sample inside the level, in the protocol's sense, is this index minus one.
    """
    above = np.flatnonzero(np.asarray(series) > level)
    return int(above[0]) if above.size else None


def edge_population(n: np.ndarray, dx_bohr: float, width_bohr: float = 1.0) -> np.ndarray:
    """Return the population of the outermost ``width_bohr`` at each end, shape (K+1, 2).

    The outermost ``round(width_bohr / dx_bohr)`` points at each end are summed, left end first.
    """
    count = int(round(width_bohr / dx_bohr))
    if count < 1 or 2 * count > n.shape[1]:
        raise ValueError("The edge width does not fit the grid")
    return dx_bohr * np.stack([n[:, :count].sum(axis=1), n[:, -count:].sum(axis=1)], axis=1)


def allowance_probe(
    wall_bohr: float,
    inner_bohr: float,
    source_bohr: float,
    t_end_au: float,
    speed_bohr_per_au: float,
) -> dict[str, float]:
    """Return the probe time and radius of the protocol's allowance (section 6).

    What is shed starts within ``+-source_bohr`` at t >= 0 and travels at most at
    ``speed_bohr_per_au``. It cannot reach the wall before ``t_e = (wall - source) / speed`` and
    must reach it by ``t_l = t_end - (wall - inner) / speed`` to be back inside ``+-inner_bohr`` by
    ``t_end_au``. At ``t_p = (t_e + t_l) / 2`` all of it lies at or beyond
    ``r_p = wall - speed (t_l - t_e) / 2``. Returns ``t_e``, ``t_l``, ``t_p`` and ``r_p``.
    """
    earliest = (wall_bohr - source_bohr) / speed_bohr_per_au
    latest = t_end_au - (wall_bohr - inner_bohr) / speed_bohr_per_au
    return {
        "t_e": earliest,
        "t_l": latest,
        "t_p": 0.5 * (earliest + latest),
        "r_p": wall_bohr - 0.5 * speed_bohr_per_au * (latest - earliest),
    }


def mass_at_or_beyond(n_sample: np.ndarray, dx_bohr: float, radius_bohr: float) -> float:
    """Return the mass of one sample (G,) at grid points with ``|x| >= radius_bohr``, by index.

    The number of points kept at each end is ``round((wall - radius) / dx)`` with the wall one
    spacing beyond the end sample, so a grid point that sits on the radius is kept whatever the
    rounding of its position.
    """
    n_points = n_sample.shape[-1]
    wall_bohr = 0.5 * (n_points + 1) * dx_bohr
    count = int(round((wall_bohr - radius_bohr) / dx_bohr))
    if count < 0 or 2 * count > n_points:
        raise ValueError(f"Radius {radius_bohr} bohr lies outside the grid")
    if count == 0:
        return 0.0
    return float(dx_bohr * (n_sample[:count].sum() + n_sample[-count:].sum()))
