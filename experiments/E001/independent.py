"""Independent reference routes for the E001a calibration (brief.md, section 3).

Written by the independent numerical reviewer from the equations of the brief alone. It imports
nothing from the solver adapter and reads none of its outputs. Every state lives in RAM only and is
reduced to densities and scalars before a function returns. Nothing here writes a file.

Units: Hartree atomic units. Positions in bohr, times in a.u., energies and potentials in hartree,
densities in bohr^-1. Real arrays are float64 and states are complex128. G is the number of interior
grid points and K the number of intervals.

Problem (brief, sections 2 and 3)
---------------------------------
* Grid: ``x[i] = (i - (G - 1) / 2) * dx`` with Dirichlet walls one spacing beyond each end sample.
* Kinetic matrix: tridiagonal, diagonal ``1 / dx**2``, neighbours ``-1 / (2 dx**2)``.
* Static potential: ``v0(x) = -sum_r A_r exp(-(x - c_r)**2 / (2 w_r**2))``, the two-well anchor.
* Interaction for two electrons: ``1 / (1 + abs(x_i - x_j))``.
* Drive: row ``u[k]`` is a potential per electron, constant on the interval ``[t[k], t[k+1])``.
* Start: the ground state of the undriven Hamiltonian. The state is never renormalised.
* Density: ``n_i = abs(psi_i)**2`` for one electron, with ``dx * sum(abs(psi)**2) = 1``. For two,
  ``n_i = dx * sum_j (abs(psi_ij)**2 + abs(psi_ji)**2)`` with ``dx**2 * sum(abs(psi)**2) = 1``.

Routes
------
The drive is piecewise constant, so the exact propagator is a product of exponentials of constant
Hamiltonians. Each route below evaluates those exponentials to round-off in its own way.

* ``1e`` primary: tridiagonal spectral. LAPACK tridiagonal eigensolver for every distinct interval
  Hamiltonian, each frame taken spectrally from the start of its run of identical drive rows.
* ``1e`` second route: dense symmetric eigensolver for the start state, then one Chebyshev
  expansion of the exponential per interval with a matrix-free three-point stencil.
* ``2e`` primary: sparse Kronecker sum assembled by hand as coordinate triplets, ground state by
  inverse iteration with a sparse LU factorisation at a rigorous lower bound, then one Chebyshev
  expansion of the exponential per interval.
* ``2e`` second route (small grids only): dense spectral propagation on the exchange-symmetric
  subspace, whose matrix is built element by element. No sparse matrix, no time stepping.

Traps that the routes are built to avoid
----------------------------------------
* The opposite tilt and the uniformly shifted tilt are propagated with their own Hamiltonians.
  Neither is obtained by reflecting or re-phasing another trajectory, so the reflection and
  uniform-potential invariances are tested and not assumed.
* In a spectral route the zero-drive trajectory is stationary by construction (an eigenvector times
  a phase). There it tests round-off only. In a Chebyshev route it is a real test.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
import scipy.special

LOGGER = logging.getLogger(__name__)

# Sector ID -> number of electrons N.
N_ELECTRONS: dict[str, int] = {"1e": 1, "2e": 2}

# Anchor of brief section 3: (depth in hartree, centre in bohr, width in bohr) for each well.
ANCHOR_WELLS: tuple[tuple[float, float, float], ...] = ((2.0, -1.5, 1.1), (2.0, 1.5, 1.1))

WALL_BOHR = 12.9  # Dirichlet walls at +-WALL_BOHR on every calibration grid.
DT_AU = 0.05  # Interval length.
TILT_HA_PER_BOHR = 0.05  # Magnitude of the tilt slope.
UNIFORM_HA = 0.1  # Spatially constant potential of the uniform-potential check, per electron.

# Largest Chebyshev coefficient that is dropped. The truncation error of one interval is then
# below 1e-16 in the 2-norm, under the round-off of the recurrence itself.
CHEBYSHEV_DROP = 1e-17

# Ground-state inverse iteration stops when the residual norm of the Euclidean-unit vector falls
# below this (hartree) or stops improving. The brief admits a ground state at 1e-9.
GROUND_RESIDUAL_TARGET_HA = 5e-13
GROUND_RESIDUAL_LIMIT_HA = 1e-10

# A ground vector is accepted as nodeless when no component is below minus this fraction of its
# largest component. Far tails sit at the round-off of the linear solves and may carry either sign.
NODELESS_TAIL = 1e-9


@dataclass(frozen=True)
class Variant:
    """One grid and time layout: G interior points of spacing dx_bohr and K intervals."""

    n_points: int
    dx_bohr: float
    n_intervals: int


@dataclass(frozen=True)
class Drive:
    """A rectangular pulse: slope * x + uniform on intervals first_active...last_active inclusive.

    ``last_active < first_active`` means no active interval (zero drive).
    """

    slope_ha_per_bohr: float
    uniform_ha: float
    first_active: int
    last_active: int


VARIANTS: dict[str, Variant] = {
    "nom": Variant(n_points=128, dx_bohr=0.2, n_intervals=640),
    "red": Variant(n_points=32, dx_bohr=25.8 / 33.0, n_intervals=640),
    "k40": Variant(n_points=128, dx_bohr=0.2, n_intervals=40),
}

DRIVES: dict[str, Drive] = {
    "Z": Drive(0.0, 0.0, 0, -1),
    "T+": Drive(+TILT_HA_PER_BOHR, 0.0, 0, 19),
    "T-": Drive(-TILT_HA_PER_BOHR, 0.0, 0, 19),
    "T+U": Drive(+TILT_HA_PER_BOHR, UNIFORM_HA, 0, 19),
    "D+": Drive(+TILT_HA_PER_BOHR, 0.0, 5, 24),
}

_VARIANT_DRIVES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("nom", ("Z", "T+", "T-", "T+U")),
    ("red", ("Z", "T+", "T-")),
    ("k40", ("D+",)),
)

# The sixteen calibration cases as (sector, variant, drive_id).
CASES: tuple[tuple[str, str, str], ...] = tuple(
    (sector, variant, drive_id)
    for sector in ("1e", "2e")
    for variant, drive_ids in _VARIANT_DRIVES
    for drive_id in drive_ids
)

# Numerical kernels of each route, and which of them the candidate also uses. The candidate is
# iDEA 1.1.0, described to the reviewer as: ground states by scipy.sparse.linalg.eigsh, intervals
# by scipy.sparse.linalg.expm_multiply. The reviewer had not read the adapter when writing this.
KERNELS: dict[str, str] = {
    "1e.reference": (
        "Tridiagonal spectral route. scipy.linalg.eigh_tridiagonal (LAPACK dstev) for the ground "
        "state and for every distinct interval Hamiltonian; NumPy matrix products (BLAS zgemm) "
        "and numpy.exp for the phases. No sparse matrix, no eigsh, no expm_multiply, no time "
        "stepping. Shared with the candidate: NumPy, IEEE double arithmetic, the OpenBLAS build."
    ),
    "1e.cross_check": (
        "numpy.linalg.eigh (LAPACK dsyevd) on the dense one-electron matrix for the ground state; "
        "own Chebyshev expansion of exp(-i H dt) per interval with an own matrix-free three-point "
        "stencil; scipy.special.jv for the Bessel coefficients. Shared with the candidate: NumPy "
        "and IEEE arithmetic only. Shared with 1e.reference: the input builder (grid, v0, u) and "
        "the density reduction."
    ),
    "2e.reference": (
        "Sparse Kronecker sum assembled by hand as coordinate triplets (no scipy.sparse.kron); "
        "ground state by inverse iteration with scipy.sparse.linalg.splu (SuperLU) at a rigorous "
        "lower bound from scipy.linalg.eigh_tridiagonal, deterministic uniform start vector; own "
        "Chebyshev expansion of exp(-i H dt) per interval; scipy.special.jv. Shared with the "
        "candidate: the scipy.sparse CSR container, its arithmetic and its matrix-vector product, "
        "NumPy, IEEE arithmetic. Not shared: eigsh (ARPACK), expm_multiply, scipy.sparse.kron. "
        "The CSR product is tested against a matrix-free stencil in test_independent.py."
    ),
    "2e.cross_check": (
        "Dense spectral route on the exchange-symmetric subspace (pairs i <= j), matrix built "
        "element by element; numpy.linalg.eigh (LAPACK dsyevd) for every distinct interval "
        "Hamiltonian; frames taken spectrally from the start of each run of identical drive rows. "
        "No sparse matrix, no eigsh, no expm_multiply, no time stepping, no Chebyshev. Shared with "
        "the candidate: NumPy, IEEE arithmetic, the OpenBLAS build. Shared with 2e.reference: the "
        "input builder (grid, v0, u, interaction formula). Available on small grids only (red)."
    ),
}


# --------------------------------------------------------------------------------------------
# Inputs built from the brief
# --------------------------------------------------------------------------------------------


def grid(n_points: int, dx_bohr: float) -> np.ndarray:
    """Return the interior positions ``x[i] = (i - (G - 1) / 2) * dx`` in bohr, shape (G,).

    Built as an exact half-integer index times the spacing, so that ``x[G-1-i] == -x[i]`` holds
    exactly in floating point.
    """
    return (np.arange(n_points, dtype=np.float64) - 0.5 * (n_points - 1)) * dx_bohr


def gaussian_wells(
    x_bohr: np.ndarray, wells: tuple[tuple[float, float, float], ...] = ANCHOR_WELLS
) -> np.ndarray:
    """Return ``v0(x) = -sum_r A_r exp(-(x - c_r)**2 / (2 w_r**2))`` in hartree, shape of x."""
    x_bohr = np.asarray(x_bohr, dtype=np.float64)
    v0 = np.zeros_like(x_bohr)
    for depth_ha, centre_bohr, width_bohr in wells:
        v0 = v0 - depth_ha * np.exp(-((x_bohr - centre_bohr) ** 2) / (2.0 * width_bohr**2))
    return v0


def soft_coulomb(x_bohr: np.ndarray) -> np.ndarray:
    """Return the interaction ``1 / (1 + abs(x_i - x_j))`` in hartree, shape (G, G)."""
    return 1.0 / (1.0 + np.abs(x_bohr[:, None] - x_bohr[None, :]))


def drive_rows(x_bohr: np.ndarray, n_intervals: int, drive: Drive) -> np.ndarray:
    """Return the per-electron drive in hartree, shape (K, G).

    Row k acts on the interval ``[t[k], t[k+1])``. Rows ``first_active...last_active`` hold
    ``slope * x + uniform`` and every other row is zero.
    """
    u = np.zeros((n_intervals, x_bohr.size), dtype=np.float64)
    if drive.last_active >= drive.first_active:
        if drive.first_active < 0 or drive.last_active >= n_intervals:
            raise ValueError(f"Active intervals of {drive} lie outside 0...{n_intervals - 1}")
        u[drive.first_active : drive.last_active + 1] = (
            drive.slope_ha_per_bohr * x_bohr + drive.uniform_ha
        )
    return u


def case_inputs(variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return ``x`` (G,), ``t`` (K+1,), ``v0`` (G,) and ``u`` (K, G) for one calibration case."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Expected one of {sorted(VARIANTS)}")
    if drive_id not in DRIVES:
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {sorted(DRIVES)}")
    layout = VARIANTS[variant]
    x = grid(layout.n_points, layout.dx_bohr)
    wall = 0.5 * (layout.n_points + 1) * layout.dx_bohr
    if abs(wall - WALL_BOHR) > 1e-12:
        raise ValueError(f"Variant {variant!r} puts the walls at {wall} bohr, not {WALL_BOHR}")
    t = np.arange(layout.n_intervals + 1, dtype=np.float64) * DT_AU
    return {"x": x, "t": t, "v0": gaussian_wells(x), "u": drive_rows(x, layout.n_intervals,
                                                                     DRIVES[drive_id])}


def _check_case(sector: str, variant: str, drive_id: str) -> None:
    if (sector, variant, drive_id) not in CASES:
        raise ValueError(f"Not a calibration case: {(sector, variant, drive_id)!r}")


def _spacing(x_bohr: np.ndarray) -> float:
    return float(x_bohr[1] - x_bohr[0])


def constant_runs(u: np.ndarray) -> list[tuple[int, int]]:
    """Split the intervals into runs of identical drive rows.

    Returns a list of ``(start, stop)`` with the run covering intervals ``start...stop-1``, that is
    frames ``start...stop``. Rows are compared exactly.
    """
    runs: list[tuple[int, int]] = []
    start = 0
    for k in range(1, u.shape[0] + 1):
        if k == u.shape[0] or not np.array_equal(u[k], u[start]):
            runs.append((start, k))
            start = k
    return runs


# --------------------------------------------------------------------------------------------
# Reductions shared by the routes (states in, densities and scalars out)
# --------------------------------------------------------------------------------------------


def moments(n: np.ndarray, x_bohr: np.ndarray) -> dict[str, np.ndarray]:
    """Return ``X = dx sum x n`` (bohr), ``X2 = dx sum x**2 n`` (bohr^2) and ``N_left``.

    ``n`` has shape (..., G). ``N_left`` is the population at x < 0.
    """
    dx = _spacing(x_bohr)
    return {
        "X": dx * (n @ x_bohr),
        "X2": dx * (n @ x_bohr**2),
        "N_left": dx * n[..., x_bohr < 0.0].sum(axis=-1),
    }


def _reduce_one_electron(frames: np.ndarray, x_bohr: np.ndarray) -> dict[str, np.ndarray]:
    """Reduce one-electron states of shape (K+1, G), normalised with dx, to stored observables."""
    dx = _spacing(x_bohr)
    n = frames.real**2 + frames.imag**2
    t_psi = frames / dx**2
    t_psi[:, :-1] -= frames[:, 1:] / (2.0 * dx**2)
    t_psi[:, 1:] -= frames[:, :-1] / (2.0 * dx**2)
    out = {
        "n": n,
        "norm2": dx * n.sum(axis=1),
        "E_kin": dx * np.einsum("ki,ki->k", frames.conj(), t_psi).real,
        "E_int": np.zeros(frames.shape[0]),
        "j_link": (frames[:, :-1].conj() * frames[:, 1:]).imag / dx,
    }
    out.update(moments(n, x_bohr))
    return out


# --------------------------------------------------------------------------------------------
# Chebyshev expansion of exp(-i H dt), used by the stepping routes
# --------------------------------------------------------------------------------------------


def chebyshev_coefficients(alpha: float) -> np.ndarray:
    """Return c_m with ``exp(-i alpha y) = sum_m c_m T_m(y)`` for y in [-1, 1], complex (M+1,).

    ``c_m = (2 - delta_m0) (-i)**m J_m(alpha)``. The series is cut after the last coefficient
    above CHEBYSHEV_DROP in magnitude.
    """
    if alpha < 0.0:
        raise ValueError("alpha must be non-negative")
    orders = np.arange(0, int(np.ceil(alpha)) + 80)
    bessel = scipy.special.jv(orders, alpha)
    last = int(np.flatnonzero(np.abs(bessel) > CHEBYSHEV_DROP)[-1])
    powers = np.array([1.0, -1.0j, -1.0, 1.0j])[orders[: last + 2] % 4]  # (-i)**m, exact
    coefficients = 2.0 * bessel[: last + 2] * powers
    coefficients[0] *= 0.5
    return coefficients


def chebyshev_step(
    apply_scaled: Callable[[np.ndarray], np.ndarray],
    coefficients: np.ndarray,
    phase: complex,
    psi: np.ndarray,
) -> np.ndarray:
    """Return ``exp(-i H dt) psi`` by the Chebyshev recurrence.

    ``apply_scaled(v)`` returns ``((H - centre) / half_width) v`` whose spectrum lies in [-1, 1],
    ``coefficients`` are those of ``chebyshev_coefficients(half_width * dt)`` and ``phase`` is
    ``exp(-i centre dt)``.
    """
    previous = psi
    current = apply_scaled(psi)
    total = coefficients[0] * psi + coefficients[1] * current
    for c_m in coefficients[2:]:
        following = 2.0 * apply_scaled(current) - previous
        total += c_m * following
        previous, current = current, following
    return phase * total


def _scaled_bounds(lowest: float, highest: float) -> tuple[float, float]:
    """Return (centre, half_width) of a spectral enclosure, widened by one percent."""
    centre = 0.5 * (highest + lowest)
    half_width = 0.505 * (highest - lowest)
    return centre, half_width


# --------------------------------------------------------------------------------------------
# One electron
# --------------------------------------------------------------------------------------------


def one_electron_spectral(
    x_bohr: np.ndarray, v0: np.ndarray, u: np.ndarray, dt_au: float
) -> dict[str, np.ndarray]:
    """Propagate one electron by tridiagonal spectral decomposition. Primary 1e route.

    Parameters are ``x_bohr`` (G,), ``v0`` (G,) in hartree, ``u`` (K, G) in hartree and the
    interval length in a.u. Returns ``n`` (K+1, G) in bohr^-1 and the diagnostics of the file
    contract (``norm2``, ``X``, ``X2``, ``N_left``, ``E_kin``, ``E_int``, ``j_link``).
    """
    dx = _spacing(x_bohr)
    n_points = x_bohr.size
    n_intervals = u.shape[0]
    diagonal = 1.0 / dx**2 + v0
    neighbour = np.full(n_points - 1, -0.5 / dx**2)

    _, vectors = scipy.linalg.eigh_tridiagonal(diagonal, neighbour, lapack_driver="stev")
    ground = vectors[:, 0] * np.sign(vectors[:, 0].sum()) / np.sqrt(dx)

    frames = np.empty((n_intervals + 1, n_points), dtype=np.complex128)
    frames[0] = ground
    for start, stop in constant_runs(u):
        energies, vectors = scipy.linalg.eigh_tridiagonal(
            diagonal + u[start], neighbour, lapack_driver="stev"
        )
        amplitudes = vectors.T @ frames[start]
        elapsed = dt_au * np.arange(1, stop - start + 1)
        phases = np.exp(-1j * np.outer(elapsed, energies))
        frames[start + 1 : stop + 1] = (phases * amplitudes) @ vectors.T
    return _reduce_one_electron(frames, x_bohr)


def one_electron_chebyshev(
    x_bohr: np.ndarray, v0: np.ndarray, u: np.ndarray, dt_au: float
) -> dict[str, np.ndarray]:
    """Propagate one electron with a dense ground state and Chebyshev steps. Second 1e route.

    Same parameters and return as `one_electron_spectral`.
    """
    dx = _spacing(x_bohr)
    n_points = x_bohr.size
    n_intervals = u.shape[0]
    hop = -0.5 / dx**2
    dense = np.diag(1.0 / dx**2 + v0) + hop * (np.eye(n_points, k=1) + np.eye(n_points, k=-1))
    _, vectors = np.linalg.eigh(dense)
    ground = vectors[:, 0] * np.sign(vectors[:, 0].sum()) / np.sqrt(dx)

    frames = np.empty((n_intervals + 1, n_points), dtype=np.complex128)
    frames[0] = ground
    for start, stop in constant_runs(u):
        diagonal = 1.0 / dx**2 + v0 + u[start]
        # Gershgorin enclosure of the spectrum: diagonal +- the two neighbour magnitudes.
        centre, half_width = _scaled_bounds(
            float(diagonal.min()) - 2.0 * abs(hop), float(diagonal.max()) + 2.0 * abs(hop)
        )
        scaled_diagonal = (diagonal - centre) / half_width
        scaled_hop = hop / half_width

        def apply_scaled(v: np.ndarray, d: np.ndarray = scaled_diagonal,
                         h: float = scaled_hop) -> np.ndarray:
            out = d * v
            out[:-1] += h * v[1:]
            out[1:] += h * v[:-1]
            return out

        coefficients = chebyshev_coefficients(half_width * dt_au)
        phase = np.exp(-1j * centre * dt_au)
        for k in range(start, stop):
            frames[k + 1] = chebyshev_step(apply_scaled, coefficients, phase, frames[k])
    return _reduce_one_electron(frames, x_bohr)


def one_electron_energies(x_bohr: np.ndarray, v0: np.ndarray, count: int = 2) -> np.ndarray:
    """Return the lowest ``count`` one-electron energies in hartree, shape (count,)."""
    dx = _spacing(x_bohr)
    return scipy.linalg.eigh_tridiagonal(
        1.0 / dx**2 + v0, np.full(x_bohr.size - 1, -0.5 / dx**2),
        eigvals_only=True, select="i", select_range=(0, count - 1),
    )


# --------------------------------------------------------------------------------------------
# Two electrons, primary route: sparse Kronecker sum, inverse iteration, Chebyshev steps
# --------------------------------------------------------------------------------------------


def kronecker_sum_hamiltonian(
    dx_bohr: float, one_body: np.ndarray, pair: np.ndarray | None
) -> scipy.sparse.csr_matrix:
    """Assemble ``T (x) 1 + 1 (x) T + diag(v_i + v_j + w_ij)`` on the product grid, in hartree.

    ``one_body`` (G,) is the one-electron potential and ``pair`` (G, G) the interaction, or None
    for no interaction. The state ``psi[i, j]`` is flattened to index ``i * G + j``. The matrix is
    built from coordinate triplets, real symmetric, shape (G*G, G*G).
    """
    n_points = one_body.size
    index = np.arange(n_points * n_points).reshape(n_points, n_points)
    diagonal = 2.0 / dx_bohr**2 + one_body[:, None] + one_body[None, :]
    if pair is not None:
        diagonal = diagonal + pair
    first_lo, first_hi = index[:-1, :].ravel(), index[1:, :].ravel()  # hop of coordinate 1
    second_lo, second_hi = index[:, :-1].ravel(), index[:, 1:].ravel()  # hop of coordinate 2
    rows = np.concatenate([index.ravel(), first_lo, first_hi, second_lo, second_hi])
    cols = np.concatenate([index.ravel(), first_hi, first_lo, second_hi, second_lo])
    values = np.concatenate(
        [diagonal.ravel(), np.full(rows.size - index.size, -0.5 / dx_bohr**2)]
    )
    matrix = scipy.sparse.coo_matrix(
        (values, (rows, cols)), shape=(index.size, index.size)
    ).tocsr()
    matrix.sort_indices()
    return matrix


def gershgorin_bounds(matrix: scipy.sparse.csr_matrix) -> tuple[float, float]:
    """Return a rigorous enclosure (lowest, highest) of the spectrum of a real symmetric matrix."""
    diagonal = matrix.diagonal()
    radius = np.asarray(abs(matrix).sum(axis=1)).ravel() - np.abs(diagonal)
    return float((diagonal - radius).min()), float((diagonal + radius).max())


def inverse_iteration_ground_state(
    hamiltonian: scipy.sparse.csr_matrix, lower_bound_ha: float, max_iterations: int = 600
) -> tuple[float, np.ndarray, float]:
    """Return the lowest eigenpair of a real symmetric sparse matrix by inverse iteration.

    ``lower_bound_ha`` must lie strictly below the lowest eigenvalue, so that the shifted matrix
    is positive definite and the iteration from the uniform positive start vector converges to
    the lowest eigenvector (which is positive by Perron-Frobenius, hence not orthogonal to the
    start). Returns ``(energy_ha, vector, residual_ha)`` with a Euclidean-unit vector and
    ``residual_ha = norm(H v - E v)``. Deterministic: no random start.
    """
    size = hamiltonian.shape[0]
    shifted = (hamiltonian - lower_bound_ha * scipy.sparse.identity(size, format="csr")).tocsc()
    factor = scipy.sparse.linalg.splu(shifted)
    vector = np.full(size, 1.0 / np.sqrt(size))
    energy, residual, best = np.inf, np.inf, np.inf
    stalled = 0
    for iteration in range(1, max_iterations + 1):
        vector = factor.solve(vector)
        vector /= np.linalg.norm(vector)
        if iteration % 4:
            continue
        h_vector = hamiltonian @ vector
        energy = float(vector @ h_vector)
        residual = float(np.linalg.norm(h_vector - energy * vector))
        if residual < GROUND_RESIDUAL_TARGET_HA:
            break
        stalled = stalled + 1 if residual > 0.9 * best else 0
        best = min(best, residual)
        if stalled >= 3:
            break
    LOGGER.debug("inverse iteration: %d solves, E = %.15f Ha, residual %.3e Ha",
                 iteration, energy, residual)
    if not residual < GROUND_RESIDUAL_LIMIT_HA:
        raise RuntimeError(f"Ground state not converged: residual {residual:.3e} Ha")
    if vector.min() < -NODELESS_TAIL * vector.max():
        raise RuntimeError("Converged vector changes sign, so it is not the ground state")
    return energy, vector, residual


def _two_electron_ground(
    x_bohr: np.ndarray, v0: np.ndarray, pair: np.ndarray | None
) -> tuple[scipy.sparse.csr_matrix, float, np.ndarray, float]:
    """Return (H0, energy, Euclidean-unit ground vector, residual) on the product grid."""
    dx = _spacing(x_bohr)
    h0 = kronecker_sum_hamiltonian(dx, v0, pair)
    # The interaction is non-negative, so twice the one-electron ground energy bounds E0 below.
    lower = 2.0 * float(one_electron_energies(x_bohr, v0, count=1)[0]) - 1e-3
    energy, vector, residual = inverse_iteration_ground_state(h0, lower)
    return h0, energy, vector, residual


def two_electron_kronecker_chebyshev(
    x_bohr: np.ndarray, v0: np.ndarray, u: np.ndarray, dt_au: float, interacting: bool = True
) -> dict[str, np.ndarray]:
    """Propagate two electrons on the product grid. Primary 2e route.

    Parameters are ``x_bohr`` (G,), ``v0`` (G,) in hartree, ``u`` (K, G) in hartree per electron
    and the interval length in a.u. ``interacting=False`` drops the pair term (exact limit used in
    tests). Returns ``n`` (K+1, G) in bohr^-1 and the diagnostics of the file contract, including
    ``P_same``. Each frame is reduced as soon as it exists and no state is kept.
    """
    dx = _spacing(x_bohr)
    n_points = x_bohr.size
    n_intervals = u.shape[0]
    pair = soft_coulomb(x_bohr) if interacting else None
    h0, _, vector, _ = _two_electron_ground(x_bohr, v0, pair)
    kinetic = kronecker_sum_hamiltonian(dx, np.zeros(n_points), None)
    identity = scipy.sparse.identity(h0.shape[0], format="csr")
    left = x_bohr < 0.0
    same_side = (left[:, None] == left[None, :]).astype(np.float64)
    pair_or_zero = pair if pair is not None else np.zeros((n_points, n_points))

    out = {
        "n": np.empty((n_intervals + 1, n_points)),
        "norm2": np.empty(n_intervals + 1),
        "E_kin": np.empty(n_intervals + 1),
        "E_int": np.empty(n_intervals + 1),
        "P_same": np.empty(n_intervals + 1),
        "j_link": np.empty((n_intervals + 1, n_points - 1)),
    }

    def reduce(k: int, state: np.ndarray) -> None:
        grid_state = state.reshape(n_points, n_points)
        probability = grid_state.real**2 + grid_state.imag**2
        out["n"][k] = dx * (probability.sum(axis=1) + probability.sum(axis=0))
        out["norm2"][k] = dx**2 * probability.sum()
        out["E_kin"][k] = dx**2 * np.vdot(state, kinetic @ state).real
        out["E_int"][k] = dx**2 * (pair_or_zero * probability).sum()
        out["P_same"][k] = dx**2 * (same_side * probability).sum()
        out["j_link"][k] = (
            (grid_state[:-1, :].conj() * grid_state[1:, :]).imag.sum(axis=1)
            + (grid_state[:, :-1].conj() * grid_state[:, 1:]).imag.sum(axis=0)
        )

    psi = (vector / dx).astype(np.complex128)
    reduce(0, psi)
    for start, stop in constant_runs(u):
        drive_diagonal = (u[start][:, None] + u[start][None, :]).ravel()
        hamiltonian = (h0 + scipy.sparse.diags(drive_diagonal, format="csr")).tocsr()
        centre, half_width = _scaled_bounds(*gershgorin_bounds(hamiltonian))
        scaled = ((hamiltonian - centre * identity) / half_width).tocsr()

        def apply_scaled(v: np.ndarray, a: scipy.sparse.csr_matrix = scaled) -> np.ndarray:
            # Real matrix on the real and imaginary parts at once: no complex products.
            parts = a @ v.view(np.float64).reshape(-1, 2)
            return np.ascontiguousarray(parts).view(np.complex128).reshape(-1)

        coefficients = chebyshev_coefficients(half_width * dt_au)
        phase = np.exp(-1j * centre * dt_au)
        for k in range(start, stop):
            psi = chebyshev_step(apply_scaled, coefficients, phase, psi)
            reduce(k + 1, psi)
    del psi
    out.update(moments(out["n"], x_bohr))
    return out


def two_electron_singlet_energies(
    x_bohr: np.ndarray, v0: np.ndarray, iterations: int = 400
) -> dict[str, float]:
    """Return the two lowest energies of the exchange-symmetric (singlet) subspace, in hartree.

    The ground state comes from `inverse_iteration_ground_state`. The first excited singlet is
    found by the same inverse iteration applied to a vector that is symmetrised under exchange and
    orthogonalised against the ground state at every solve. Returns ``E0``, ``E1``, ``gap`` and
    the residual norms of both Euclidean-unit vectors.
    """
    dx = _spacing(x_bohr)
    n_points = x_bohr.size
    h0 = kronecker_sum_hamiltonian(dx, v0, soft_coulomb(x_bohr))
    lower = 2.0 * float(one_electron_energies(x_bohr, v0, count=1)[0]) - 1e-3
    e0, ground, residual0 = inverse_iteration_ground_state(h0, lower)
    factor = scipy.sparse.linalg.splu(
        (h0 - lower * scipy.sparse.identity(h0.shape[0], format="csr")).tocsc()
    )
    # Exchange-symmetric start with both parities: (x1 + x2 + x1**2 + x2**2) times the ground state.
    weight = (x_bohr + x_bohr**2)[:, None] + (x_bohr + x_bohr**2)[None, :]
    vector = weight.ravel() * ground
    e1, residual1 = np.inf, np.inf
    for iteration in range(1, iterations + 1):
        vector = factor.solve(vector)
        square = vector.reshape(n_points, n_points)
        vector = 0.5 * (square + square.T).ravel()
        vector -= (ground @ vector) * ground
        vector /= np.linalg.norm(vector)
        if iteration % 10 == 0:
            h_vector = h0 @ vector
            e1 = float(vector @ h_vector)
            residual1 = float(np.linalg.norm(h_vector - e1 * vector))
            if residual1 < 1e-11:
                break
    return {"E0": e0, "E1": e1, "gap": e1 - e0, "residual0": residual0, "residual1": residual1}


# --------------------------------------------------------------------------------------------
# Two electrons, second route: dense spectral on the exchange-symmetric subspace
# --------------------------------------------------------------------------------------------


def symmetric_subspace_matrix(
    dx_bohr: float, one_body: np.ndarray, pair: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the two-electron Hamiltonian on the exchange-symmetric subspace, element by element.

    Basis: pairs ``i <= j`` with state ``(|ij> + |ji>) / sqrt(2)`` for ``i < j`` and ``|ii>`` for
    ``i == j``. Returns ``(matrix, first, second)`` where ``matrix`` is dense (P, P) in hartree
    with ``P = G (G + 1) / 2`` and ``first``, ``second`` (P,) give the pair of each basis state.

    A hop of amplitude ``-1 / (2 dx**2)`` between two off-diagonal pairs keeps its amplitude. A hop
    between a diagonal pair ``|ii>`` and ``(|i,i+1> + |i+1,i>) / sqrt(2)`` gains a factor sqrt(2).
    """
    n_points = one_body.size
    first, second = np.triu_indices(n_points)
    n_pairs = first.size
    lookup = np.full((n_points, n_points), -1, dtype=np.int64)
    lookup[first, second] = np.arange(n_pairs)
    hop = -0.5 / dx_bohr**2

    matrix = np.zeros((n_pairs, n_pairs))
    diagonal = 2.0 / dx_bohr**2 + one_body[first] + one_body[second]
    if pair is not None:
        diagonal = diagonal + pair[first, second]
    matrix[np.arange(n_pairs), np.arange(n_pairs)] = diagonal
    for p in range(n_pairs):
        i, j = int(first[p]), int(second[p])
        if i + 1 <= j:  # raise the lower index; the target is a diagonal pair when i + 1 == j
            q = lookup[i + 1, j]
            amplitude = hop * (np.sqrt(2.0) if i + 1 == j else 1.0)
            matrix[p, q] = matrix[q, p] = amplitude
        if j + 1 < n_points:  # raise the upper index; the source is a diagonal pair when i == j
            q = lookup[i, j + 1]
            amplitude = hop * (np.sqrt(2.0) if i == j else 1.0)
            matrix[p, q] = matrix[q, p] = amplitude
    return matrix, first, second


def two_electron_dense_spectral(
    x_bohr: np.ndarray, v0: np.ndarray, u: np.ndarray, dt_au: float, interacting: bool = True
) -> dict[str, np.ndarray]:
    """Propagate two electrons spectrally on the exchange-symmetric subspace. Second 2e route.

    Same parameters as `two_electron_kronecker_chebyshev`. Returns ``n`` (K+1, G) in bohr^-1 and
    ``norm2`` (K+1,). The cost is one dense decomposition of dimension G (G + 1) / 2 per distinct
    drive row, so this is for small grids.
    """
    dx = _spacing(x_bohr)
    n_points = x_bohr.size
    n_intervals = u.shape[0]
    pair = soft_coulomb(x_bohr) if interacting else None
    h0, first, second = symmetric_subspace_matrix(dx, v0, pair)
    n_pairs = first.size
    # |c_p|**2 of a pair (i, j) adds to n_i and to n_j; a diagonal pair adds twice to n_i.
    to_density = np.zeros((n_pairs, n_points))
    np.add.at(to_density, (np.arange(n_pairs), first), 1.0)
    np.add.at(to_density, (np.arange(n_pairs), second), 1.0)

    _, vectors = np.linalg.eigh(h0)
    amplitudes_all = np.empty((n_intervals + 1, n_pairs), dtype=np.complex128)
    amplitudes_all[0] = vectors[:, 0]
    diagonal_index = np.arange(n_pairs)
    for start, stop in constant_runs(u):
        hamiltonian = h0.copy()
        hamiltonian[diagonal_index, diagonal_index] += u[start][first] + u[start][second]
        energies, vectors = np.linalg.eigh(hamiltonian)
        amplitudes = vectors.T @ amplitudes_all[start]
        elapsed = dt_au * np.arange(1, stop - start + 1)
        phases = np.exp(-1j * np.outer(elapsed, energies))
        amplitudes_all[start + 1 : stop + 1] = (phases * amplitudes) @ vectors.T
    weight = amplitudes_all.real**2 + amplitudes_all.imag**2
    del amplitudes_all
    return {"n": (weight @ to_density) / dx, "norm2": weight.sum(axis=1)}


def symmetric_subspace_energies(x_bohr: np.ndarray, v0: np.ndarray, count: int = 2) -> np.ndarray:
    """Return the lowest ``count`` singlet energies in hartree by dense decomposition.

    For small grids: one decomposition of dimension G (G + 1) / 2.
    """
    matrix, _, _ = symmetric_subspace_matrix(_spacing(x_bohr), v0, soft_coulomb(x_bohr))
    return np.linalg.eigvalsh(matrix)[:count]


# --------------------------------------------------------------------------------------------
# Public interface for the sixteen calibration cases
# --------------------------------------------------------------------------------------------

_INPUT_KEYS = ("x", "t", "v0", "u")
_OBSERVABLE_KEYS = ("j_link", "norm2", "X", "X2", "N_left", "E_kin", "E_int", "P_same")


def _primary(sector: str, variant: str, drive_id: str) -> tuple[dict, dict]:
    _check_case(sector, variant, drive_id)
    inputs = case_inputs(variant, drive_id)
    route = one_electron_spectral if sector == "1e" else two_electron_kronecker_chebyshev
    return inputs, route(inputs["x"], inputs["v0"], inputs["u"], DT_AU)


def reference(sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return the primary independent trajectory of one calibration case.

    Keys: ``x`` (G,) in bohr, ``t`` (K+1,) in a.u., ``v0`` (G,) and ``u`` (K, G) in hartree per
    electron, and ``n`` (K+1, G), the raw spin-summed density in bohr^-1 at every frame. All
    float64. Deterministic: a repeated call returns the same arrays.
    """
    inputs, reduced = _primary(sector, variant, drive_id)
    return {**inputs, "n": reduced["n"]}


def observables(sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return the primary route's inputs, density and file-contract diagnostics for one case.

    Adds to `reference`: ``j_link`` (K+1, G-1) in a.u.^-1, and ``norm2``, ``X`` (bohr), ``X2``
    (bohr^2), ``N_left``, ``E_kin`` and ``E_int`` (hartree), each (K+1,), plus ``P_same`` (K+1,)
    for two electrons. None is divided by the norm.
    """
    inputs, reduced = _primary(sector, variant, drive_id)
    extra = {key: reduced[key] for key in _OBSERVABLE_KEYS if key in reduced}
    return {**inputs, "n": reduced["n"], **extra}


def cross_check(sector: str, variant: str, drive_id: str) -> dict[str, np.ndarray]:
    """Return the same arrays as `reference` by the second route, where there is one.

    One electron: dense ground state and Chebyshev steps, every variant. Two electrons: dense
    spectral on the exchange-symmetric subspace, ``red`` only. Raises NotImplementedError for two
    electrons on 128 points, where a dense decomposition of dimension 8256 per drive row is
    outside the compute limit.
    """
    _check_case(sector, variant, drive_id)
    inputs = case_inputs(variant, drive_id)
    if sector == "1e":
        reduced = one_electron_chebyshev(inputs["x"], inputs["v0"], inputs["u"], DT_AU)
    elif variant == "red":
        reduced = two_electron_dense_spectral(inputs["x"], inputs["v0"], inputs["u"], DT_AU)
    else:
        raise NotImplementedError(
            f"No second route for {(sector, variant, drive_id)!r}: the dense spectral route is "
            "limited to the reduced grid"
        )
    return {**inputs, "n": reduced["n"]}


def lowest_energies(sector: str, variant: str) -> dict[str, float]:
    """Return the two lowest energies of a sector on a variant's grid, in hartree.

    One electron: the two lowest levels. Two electrons: the two lowest levels of the
    exchange-symmetric subspace, so ``gap`` is the singlet excitation gap of the brief's admission
    rule. Keys ``E0``, ``E1``, ``gap``.
    """
    if sector not in N_ELECTRONS:
        raise ValueError(f"Unknown sector {sector!r}")
    layout = VARIANTS[variant]
    x = grid(layout.n_points, layout.dx_bohr)
    v0 = gaussian_wells(x)
    if sector == "1e":
        e0, e1 = (float(e) for e in one_electron_energies(x, v0, count=2))
        return {"E0": e0, "E1": e1, "gap": e1 - e0}
    return two_electron_singlet_energies(x, v0)
