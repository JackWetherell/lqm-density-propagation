"""Independent reference route for the E001 box study (box_protocol.md, Revision 1).

Written by the independent numerical reviewer from the equations of ``brief.md`` (sections 2, 4
and 5) and ``box_protocol.md`` alone. It imports nothing from the solver adapter or its recipes and
reads none of their outputs. Every state lives in RAM only and is reduced to densities and scalars
before a function returns. Nothing here writes a file and nothing is cached between calls.

Units: Hartree atomic units. Positions in bohr, times in a.u., energies and potentials in hartree,
densities in bohr^-1. Real arrays are float64 and states are complex128. G is the number of interior
grid points and K the number of intervals.

Problem
-------
* Systems: the sentinels S3, D3 and A3 of the brief's pilot table, restated in `FAMILIES`.
* Grid: ``x[i] = (i - (G - 1) / 2) * dx`` with Dirichlet walls one spacing beyond each end sample.
  The boxes of the study are in `VARIANTS` (three candidates, the reference and, from protocol
  Revision 2, the certifier); each smaller grid is the central block of every larger one, bitwise.
* Static potential: ``v0(x) = -sum_r A_r exp(-(x - c_r)**2 / (2 w_r**2))``, evaluated on each grid.
* Drives: ``Z`` is zero. ``B+`` is ``+F x (P[k] - Q[k])`` with ``P[k] = 1`` for ``0 <= k < m`` and
  ``Q[k] = 1`` for ``q <= k < q + m``. Row ``u[k]`` acts on the interval ``[t[k], t[k+1])``.
* Start: the ground state of the undriven Hamiltonian. The state is never renormalised.

Routes
------
* ``1e``: the tridiagonal spectral route of ``independent.py``. One LAPACK tridiagonal
  decomposition per distinct drive row, every frame taken spectrally from the start of its run.
* ``2e``: the hand-assembled Kronecker sum and the inverse-iteration ground state of
  ``independent.py``, then a Chebyshev expansion of the exponential that serves several frames at
  once (`chebyshev_block_states`). The Chebyshev vectors of a constant Hamiltonian do not depend on
  time, so one recurrence gives every frame of a block, each with its own Bessel coefficients. The
  block restarts from its own last frame. This cuts the matrix-vector products per interval by
  about three against one expansion per interval, which is what lets the 408-point box fit the
  checker's budget. ``test_box_independent.py`` compares it with the one-interval stepper and with
  the dense subspace route of ``independent.py``.

`reference` reads `VARIANTS` and `FAMILIES` when it is called, so a test may patch both tables.
Nothing assumes a wall position or a number of intervals.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import scipy.sparse
import scipy.special

import independent as ind

LOGGER = logging.getLogger(__name__)

DT_AU = 0.05  # Interval length of every variant.

# Frames served by one Chebyshev recurrence in the two-electron route.
BLOCK_INTERVALS = 10

SECTORS: tuple[str, ...] = ("1e", "2e")
DRIVE_IDS: tuple[str, ...] = ("Z", "B+")


@dataclass(frozen=True)
class Family:
    """One row of the brief's pilot table (section 4).

    ``wells`` holds one ``(depth_ha, centre_bohr, width_bohr)`` triple per Gaussian well,
    ``tilt_ha_per_bohr`` is F, ``pulse_intervals`` is m and ``second_pulse_start`` is q.
    """

    wells: tuple[tuple[float, float, float], ...]
    tilt_ha_per_bohr: float
    pulse_intervals: int
    second_pulse_start: int


# The three sentinels, restated by hand from the csv block of brief.md, section 4.
FAMILIES: dict[str, Family] = {
    "S3": Family(wells=((2.2, 0.5, 1.35),),
                 tilt_ha_per_bohr=0.050, pulse_intervals=20, second_pulse_start=120),
    "D3": Family(wells=((2.4, -1.5, 0.95), (2.4, 1.5, 0.95)),
                 tilt_ha_per_bohr=0.050, pulse_intervals=20, second_pulse_start=120),
    "A3": Family(wells=((2.5, -1.5, 0.95), (2.1, 1.5, 1.05)),
                 tilt_ha_per_bohr=0.050, pulse_intervals=20, second_pulse_start=120),
}

# The four boxes of box_protocol.md, section 1 (walls at +-12.9, 16.9, 20.9 and 40.9 bohr), and the
# certifier box of Revision 2 (walls at +-80.9 bohr), which is never a candidate or the reference.
VARIANTS: dict[str, ind.Variant] = {
    "nom": ind.Variant(n_points=128, dx_bohr=0.2, n_intervals=640),
    "wide": ind.Variant(n_points=168, dx_bohr=0.2, n_intervals=640),
    "g208": ind.Variant(n_points=208, dx_bohr=0.2, n_intervals=640),
    "g408": ind.Variant(n_points=408, dx_bohr=0.2, n_intervals=640),
    "g808": ind.Variant(n_points=808, dx_bohr=0.2, n_intervals=640),
}

# Reviewer's own box, outside the protocol and outside CASES: walls at +-100.9 bohr. The shortest
# path from the wells to a wall and back to +-20.9 bohr is 180.9 bohr, and the lattice's largest
# group velocity is 1 / dx = 5 bohr per a.u., so nothing can return within 32 a.u. One electron
# only.
UNBOUNDED_VARIANT = ind.Variant(n_points=1008, dx_bohr=0.2, n_intervals=640)

# The first 48 frozen cases as (family_id, sector, variant, drive_id): every sentinel, sector and
# drive on the four boxes of Revision 1. Their order never changes.
#
# Coverage rule for two electrons, fixed in review/box_predictions.md (section 0) before any
# computation: priority groups (B+ on g208, B+ on g408, B+ on nom and wide, then Z on g208, on g408,
# on nom and wide) are added in that order while the projected single-thread time to recompute all
# of CASES stays at or below 240 s. The timing sample (S3, ground state plus 40 intervals, one
# thread) projected 1.2, 2.1, 3.1 and 13.1 CPU-seconds per trajectory on nom, wide, g208 and g408,
# about 120 s for all 48 cases, so the rule admitted every group and nothing was dropped.
_BOX_CASES: tuple[tuple[str, str, str, str], ...] = tuple(
    (family_id, sector, variant, drive_id)
    for family_id in ("S3", "D3", "A3")
    for sector in SECTORS
    for variant in ("nom", "wide", "g208", "g408")
    for drive_id in DRIVE_IDS
)

# Certifier box, one electron: all six cases.
_CERTIFIER_1E: tuple[tuple[str, str, str, str], ...] = tuple(
    (family_id, "1e", "g808", drive_id)
    for family_id in ("S3", "D3", "A3")
    for drive_id in DRIVE_IDS
)

# Certifier box, two electrons, B+ only, in the order fixed in review/box_predictions_addendum.md
# (section A0) before any computation on this box: A3 (no mirror symmetry), D3, S3. Cases are added
# in that order while the projected single-thread time to recompute all of CASES stays at or below
# 270 s. The timing sample (A3, one thread) gave 1.8 CPU-seconds for a one-electron trajectory and
# 13.0 s for the ground state plus 4.5 s per 40 intervals, that is 85 s, for a two-electron one,
# with a peak of 1.4 GiB. With the 106 s of the first 48 cases that projects 202 s for one case and
# 288 s for two, so the rule admitted A3 alone. The projection was too high: a full two-electron
# trajectory on this box measured 52 to 54 CPU-seconds, because the set-up does not scale with the
# number of intervals. The rule was applied as frozen, on the projection.
_CERTIFIER_2E_ORDER: tuple[tuple[str, str, str, str], ...] = (
    ("A3", "2e", "g808", "B+"),
    ("D3", "2e", "g808", "B+"),
    ("S3", "2e", "g808", "B+"),
)
_CERTIFIER_2E_ADMITTED = 1

# The frozen cases: the 48 of Revision 1 first, unchanged, then the certifier cases.
CASES: tuple[tuple[str, str, str, str], ...] = (
    _BOX_CASES + _CERTIFIER_1E + _CERTIFIER_2E_ORDER[:_CERTIFIER_2E_ADMITTED]
)

# Two-electron certifier cases that the rule above left out of CASES. `reference` computes them by
# the same frozen route, 52 to 54 CPU-seconds each as measured. Protocol Revision 3 has the checker
# compare them too, so all 57 cases cost about 280 CPU-seconds on one thread.
EXTRA_CASES: tuple[tuple[str, str, str, str], ...] = _CERTIFIER_2E_ORDER[_CERTIFIER_2E_ADMITTED:]

# Numerical kernels of each route, and which of them the candidate also uses. The candidate is
# iDEA 1.1.0 behind the project's adapter, described to the reviewer as: ground states by
# scipy.sparse.linalg.eigsh, intervals by scipy.sparse.linalg.expm_multiply. The reviewer had read
# neither the adapter nor its recipes when writing this.
KERNELS: dict[str, str] = {
    "1e.reference": (
        "Tridiagonal spectral route of independent.py. scipy.linalg.eigh_tridiagonal (LAPACK "
        "dstev) for the ground state and for every distinct interval Hamiltonian; NumPy matrix "
        "products (BLAS zgemm) and numpy.exp for the phases. No sparse matrix, no eigsh, no "
        "expm_multiply, no time stepping. Shared with the candidate: NumPy, IEEE double "
        "arithmetic, the OpenBLAS build."
    ),
    "1e.cross_check": (
        "Used in test_box_independent.py only. numpy.linalg.eigh (LAPACK dsyevd) for the ground "
        "state; one Chebyshev expansion of exp(-i H dt) per interval with a matrix-free "
        "three-point stencil; scipy.special.jv. Shared with the candidate: NumPy and IEEE "
        "arithmetic. Shared with 1e.reference: the input builder (grid, v0, u) and the density "
        "reduction."
    ),
    "2e.reference": (
        "Sparse Kronecker sum assembled by hand as coordinate triplets (no scipy.sparse.kron); "
        "ground state by inverse iteration with scipy.sparse.linalg.splu (SuperLU) at a rigorous "
        "lower bound from scipy.linalg.eigh_tridiagonal, deterministic uniform start vector; own "
        "Chebyshev expansion of exp(-i H tau) serving a block of frames per recurrence, combined "
        "by one NumPy matrix product (BLAS dgemm); scipy.special.jv for the Bessel coefficients. "
        "Shared with the candidate: the scipy.sparse CSR container, its arithmetic and its "
        "matrix-vector product, NumPy, IEEE arithmetic, the OpenBLAS build. Not shared: eigsh "
        "(ARPACK), expm_multiply, scipy.sparse.kron."
    ),
    "2e.cross_check": (
        "Used in test_box_independent.py only, on small grids. (a) The one-interval Chebyshev "
        "stepper of independent.py, which shares the CSR operator and the ground state with "
        "2e.reference but not the block recurrence. (b) The dense spectral route on the "
        "exchange-symmetric subspace of independent.py: numpy.linalg.eigh, no sparse matrix, no "
        "time stepping, no Chebyshev. Shared with 2e.reference: the input builder (grid, v0, u, "
        "interaction formula)."
    ),
    "shared_by_all_reviewer_routes": (
        "The input builder of this module (grid, wells, pulse indices) and the reviewer's reading "
        "of brief.md and box_protocol.md. A misreading would pass every comparison between the "
        "reviewer's routes; the checker's comparison of x, v0 and u with the stored arrays is the "
        "guard."
    ),
}


# --------------------------------------------------------------------------------------------
# Inputs built from the brief and the protocol
# --------------------------------------------------------------------------------------------


def _layout(variant: str) -> ind.Variant:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Expected one of {sorted(VARIANTS)}")
    return VARIANTS[variant]


def _family(family_id: str) -> Family:
    if family_id not in FAMILIES:
        raise ValueError(f"Unknown family {family_id!r}. Expected one of {sorted(FAMILIES)}")
    return FAMILIES[family_id]


def wall_bohr(layout: ind.Variant) -> float:
    """Return the wall position ``(G + 1) / 2 * dx`` in bohr: one spacing beyond the end sample."""
    return 0.5 * (layout.n_points + 1) * layout.dx_bohr


def drive_rows(x_bohr: np.ndarray, n_intervals: int, family: Family, drive_id: str) -> np.ndarray:
    """Return the per-electron drive in hartree, shape (K, G).

    ``Z`` is zero. ``B+`` is ``+F x (P[k] - Q[k])`` with ``P[k] = 1`` for ``0 <= k < m`` and
    ``Q[k] = 1`` for ``q <= k < q + m``, zero elsewhere. Row k acts on ``[t[k], t[k+1])``.
    """
    u = np.zeros((n_intervals, x_bohr.size), dtype=np.float64)
    if drive_id == "Z":
        return u
    if drive_id != "B+":
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {DRIVE_IDS}")
    m, q = family.pulse_intervals, family.second_pulse_start
    if m < 1 or q < 0 or q + m > n_intervals:
        raise ValueError(f"Pulses m = {m}, q = {q} do not fit in {n_intervals} intervals")
    k = np.arange(n_intervals)
    sign = (k < m).astype(np.int64) - ((k >= q) & (k < q + m)).astype(np.int64)  # P[k] - Q[k]
    tilt = family.tilt_ha_per_bohr * x_bohr
    u[sign == 1] = tilt
    u[sign == -1] = -tilt
    return u


def _inputs(layout: ind.Variant, family: Family, drive_id: str) -> dict[str, np.ndarray]:
    x = ind.grid(layout.n_points, layout.dx_bohr)
    t = np.arange(layout.n_intervals + 1, dtype=np.float64) * DT_AU
    return {
        "x": x,
        "t": t,
        "v0": ind.gaussian_wells(x, family.wells),
        "u": drive_rows(x, layout.n_intervals, family, drive_id),
    }


def case_inputs(family_id: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return ``x`` (G,), ``t`` (K+1,), ``v0`` (G,) and ``u`` (K, G) for one family, box and drive.

    Reads `FAMILIES` and `VARIANTS` at call time.
    """
    return _inputs(_layout(variant), _family(family_id), drive_id)


# --------------------------------------------------------------------------------------------
# Two electrons: Chebyshev expansion serving a block of frames
# --------------------------------------------------------------------------------------------

# (-i) (a + i b) = b - i a, applied to an array of (real, imaginary) pairs after reversing each
# pair.
_TIMES_MINUS_I = np.array([1.0, -1.0])


def chebyshev_block_coefficients(alpha_one: float, count: int) -> np.ndarray:
    """Return the real coefficients ``c[j, m] = (2 - delta_m0) J_m((j + 1) alpha_one)``.

    With ``w_m = (-i)**m T_m(y)`` they give ``exp(-i (j + 1) alpha_one y) = sum_m c[j, m] w_m`` for
    y in [-1, 1] and j = 0...count-1. Shape (count, M + 1). The series is cut one term after the
    last coefficient above ``independent.CHEBYSHEV_DROP`` in any row.
    """
    if alpha_one <= 0.0 or count < 1:
        raise ValueError("alpha_one must be positive and count at least 1")
    alphas = alpha_one * np.arange(1, count + 1)
    largest = float(alphas[-1])
    orders = np.arange(int(np.ceil(largest) + 80 + 12.0 * largest ** (1.0 / 3.0)))
    bessel = scipy.special.jv(orders[None, :], alphas[:, None])
    last = int(np.flatnonzero((np.abs(bessel) > ind.CHEBYSHEV_DROP).any(axis=0))[-1])
    if last + 2 > orders.size:
        raise RuntimeError(f"Chebyshev series not converged within {orders.size} terms")
    coefficients = 2.0 * bessel[:, : last + 2]
    coefficients[:, 0] *= 0.5
    return coefficients


def chebyshev_block_states(
    scaled: scipy.sparse.csr_matrix,
    coefficients: np.ndarray,
    phases: np.ndarray,
    psi: np.ndarray,
    basis: np.ndarray,
) -> np.ndarray:
    """Return ``exp(-i H (j + 1) dt) psi`` for every row j of ``coefficients``.

    Parameters
    ----------
    scaled
        ``(H - centre) / half_width``, real symmetric with spectrum in [-1, 1], shape (n, n).
    coefficients
        Rows of `chebyshev_block_coefficients` for ``alpha_one = half_width * dt``, shape (s, M+1).
    phases
        ``exp(-i centre (j + 1) dt)``, shape (s,).
    psi
        State at the start of the block, complex (n,), C-contiguous.
    basis
        Work array of shape (at least M+1, 2 n), float64. Overwritten.

    Returns
    -------
    numpy.ndarray
        Complex array of shape (s, n).

    Notes
    -----
    ``w_m = (-i)**m T_m(A) psi`` obeys ``w_0 = psi``, ``w_1 = -i A psi`` and
    ``w_{m+1} = -2i A w_m + w_{m-1}``. Each ``w_m`` is held as interleaved real and imaginary
    parts, so the real matrix acts on both parts in one product and the final combination with the
    real coefficients is one real matrix product.
    """
    size = psi.size
    n_terms = coefficients.shape[1]
    if basis.shape[0] < n_terms or basis.shape[1] != 2 * size:
        raise ValueError("basis work array has the wrong shape")
    basis[0] = psi.view(np.float64)
    product = scaled @ basis[0].reshape(size, 2)
    np.multiply(product[:, ::-1], _TIMES_MINUS_I, out=basis[1].reshape(size, 2))
    for m in range(2, n_terms):
        product = scaled @ basis[m - 1].reshape(size, 2)
        target = basis[m].reshape(size, 2)
        np.multiply(product[:, ::-1], 2.0 * _TIMES_MINUS_I, out=target)
        target += basis[m - 2].reshape(size, 2)
    states = np.ascontiguousarray(coefficients @ basis[:n_terms]).view(np.complex128)
    states *= phases[:, None]
    return states


def two_electron_block_chebyshev(
    x_bohr: np.ndarray,
    v0: np.ndarray,
    u: np.ndarray,
    dt_au: float,
    *,
    interacting: bool = True,
    block: int = BLOCK_INTERVALS,
    with_flux: bool = False,
) -> dict[str, np.ndarray]:
    """Propagate two electrons on the product grid, several frames per Chebyshev recurrence.

    Parameters
    ----------
    x_bohr, v0
        Grid (G,) in bohr and static potential (G,) in hartree.
    u
        Per-electron drive (K, G) in hartree; row k acts on ``[t[k], t[k+1])``.
    dt_au
        Interval length in a.u.
    interacting
        False drops the pair term (exact limit used in tests).
    block
        Largest number of frames served by one recurrence.
    with_flux
        Also return the link flux at every frame.

    Returns
    -------
    dict
        ``n`` (K+1, G) in bohr^-1, the raw spin-summed density; ``norm2`` (K+1,);
        ``energy_frames``, the first frame of every run of identical drive rows and the last
        frame; ``field_free_energy_ha``, the expectation of the undriven Hamiltonian at those
        frames; ``ground_energy_ha`` and ``ground_residual_ha`` (residual norm of the
        Euclidean-unit ground vector); and with ``with_flux`` the particle flux ``j_link``
        (K+1, G-1) in a.u.^-1, positive towards increasing x. Each frame is reduced as soon as its
        block exists and no state is returned or kept.
    """
    if block < 1:
        raise ValueError("block must be at least 1")
    dx = float(x_bohr[1] - x_bohr[0])
    n_points = x_bohr.size
    n_intervals = u.shape[0]
    pair = ind.soft_coulomb(x_bohr) if interacting else None
    h0 = ind.kronecker_sum_hamiltonian(dx, v0, pair)
    # The interaction is non-negative, so twice the one-electron ground energy bounds E0 below.
    lower = 2.0 * float(ind.one_electron_energies(x_bohr, v0, count=1)[0]) - 1e-3
    energy, vector, residual = ind.inverse_iteration_ground_state(h0, lower)
    identity = scipy.sparse.identity(h0.shape[0], format="csr")

    out: dict[str, np.ndarray] = {
        "n": np.empty((n_intervals + 1, n_points)),
        "norm2": np.empty(n_intervals + 1),
        "ground_energy_ha": np.float64(energy),
        "ground_residual_ha": np.float64(residual),
    }
    if with_flux:
        out["j_link"] = np.empty((n_intervals + 1, n_points - 1))

    def reduce(k: int, state: np.ndarray) -> None:
        grid_state = state.reshape(n_points, n_points)
        probability = grid_state.real**2 + grid_state.imag**2
        out["n"][k] = dx * (probability.sum(axis=1) + probability.sum(axis=0))
        out["norm2"][k] = dx**2 * probability.sum()
        if with_flux:
            out["j_link"][k] = (
                (grid_state[:-1, :].conj() * grid_state[1:, :]).imag.sum(axis=1)
                + (grid_state[:, :-1].conj() * grid_state[:, 1:]).imag.sum(axis=0)
            )

    def field_free_energy(state: np.ndarray) -> float:
        parts = state.view(np.float64).reshape(-1, 2)
        return float(dx**2 * np.vdot(parts, h0 @ parts))

    runs = ind.constant_runs(u)
    energy_frames: list[int] = []
    energies: list[float] = []
    psi = np.ascontiguousarray((vector / dx).astype(np.complex128))
    del vector
    reduce(0, psi)
    basis = np.empty((0, 2 * psi.size))
    for start, stop in runs:
        energy_frames.append(start)
        energies.append(field_free_energy(psi))
        drive_diagonal = (u[start][:, None] + u[start][None, :]).ravel()
        hamiltonian = (h0 + scipy.sparse.diags(drive_diagonal, format="csr")).tocsr()
        lowest, highest = ind.gershgorin_bounds(hamiltonian)
        centre = 0.5 * (highest + lowest)
        half_width = 0.505 * (highest - lowest)  # enclosure widened by one percent
        scaled = ((hamiltonian - centre * identity) / half_width).tocsr()
        frames_per_block = min(block, stop - start)
        coefficients = chebyshev_block_coefficients(half_width * dt_au, frames_per_block)
        phases = np.exp(-1j * centre * dt_au * np.arange(1, frames_per_block + 1))
        if basis.shape[0] < coefficients.shape[1]:
            basis = np.empty((coefficients.shape[1], 2 * psi.size))
        k = start
        while k < stop:
            count = min(frames_per_block, stop - k)
            states = chebyshev_block_states(scaled, coefficients[:count], phases[:count], psi,
                                            basis)
            for j in range(count):
                reduce(k + 1 + j, states[j])
            psi = states[count - 1].copy()
            del states
            k += count
    energy_frames.append(n_intervals)
    energies.append(field_free_energy(psi))
    del psi, basis
    out["energy_frames"] = np.array(energy_frames, dtype=np.int64)
    out["field_free_energy_ha"] = np.array(energies)
    return out


# --------------------------------------------------------------------------------------------
# Public interface
# --------------------------------------------------------------------------------------------

_REFERENCE_KEYS = ("x", "t", "v0", "u", "n")


def _check_case(family_id: str, sector: str, variant: str, drive_id: str) -> None:
    case = (family_id, sector, variant, drive_id)
    if case not in CASES and case not in EXTRA_CASES:
        raise ValueError(f"Not a frozen case: {case!r}")


def _propagate(sector: str, inputs: dict[str, np.ndarray], *, with_flux: bool) -> dict:
    x, v0, u = inputs["x"], inputs["v0"], inputs["u"]
    if sector == "1e":
        reduced = ind.one_electron_spectral(x, v0, u, DT_AU)
        dx = float(x[1] - x[0])
        field_free = reduced["E_kin"] + dx * (reduced["n"] @ v0)
        frames = np.array([start for start, _ in ind.constant_runs(u)] + [u.shape[0]],
                          dtype=np.int64)
        out = {"n": reduced["n"], "norm2": reduced["norm2"], "energy_frames": frames,
               "field_free_energy_ha": field_free[frames]}
        if with_flux:
            out["j_link"] = reduced["j_link"]
        return out
    if sector == "2e":
        return two_electron_block_chebyshev(x, v0, u, DT_AU, with_flux=with_flux)
    raise ValueError(f"Unknown sector {sector!r}. Expected one of {SECTORS}")


def reference(family_id: str, sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return the independent trajectory of one case of `CASES` or `EXTRA_CASES`.

    Keys: ``x`` (G,) in bohr, ``t`` (K+1,) in a.u., ``v0`` (G,) and ``u`` (K, G) in hartree per
    electron, and ``n`` (K+1, G), the raw spin-summed density in bohr^-1 at every frame. All
    float64, computed in RAM. Deterministic: a repeated call returns the same arrays. The grid and
    the pulse are read from `VARIANTS` and `FAMILIES` at call time and nothing is cached.
    """
    _check_case(family_id, sector, variant, drive_id)
    inputs = case_inputs(family_id, variant, drive_id)
    reduced = _propagate(sector, inputs, with_flux=False)
    return {**inputs, "n": reduced["n"]}


def diagnostics(family_id: str, sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return `reference` plus the reviewer's own reduced diagnostics of the same trajectory.

    Adds ``norm2`` (K+1,), ``j_link`` (K+1, G-1) in a.u.^-1 (particle flux on interior links,
    positive towards increasing x), ``energy_frames`` and ``field_free_energy_ha`` (expectation of
    the undriven Hamiltonian at the first frame of every run of identical drive rows and at the
    last frame). For two electrons also ``ground_energy_ha`` and ``ground_residual_ha``. The
    density is the same array as in `reference`, bit for bit.
    """
    _check_case(family_id, sector, variant, drive_id)
    inputs = case_inputs(family_id, variant, drive_id)
    return {**inputs, **_propagate(sector, inputs, with_flux=True)}


def unbounded_diagnostics(family_id: str, drive_id: str = "B+") -> dict[str, np.ndarray]:
    """Return the one-electron trajectory in the reviewer's own box, `UNBOUNDED_VARIANT`.

    Same keys as `diagnostics`. Not a frozen case and not part of the protocol: it is the
    reviewer's test of how far the 408-point reference is from a domain with no return.
    """
    inputs = _inputs(UNBOUNDED_VARIANT, _family(family_id), drive_id)
    return {**inputs, **_propagate("1e", inputs, with_flux=True)}
