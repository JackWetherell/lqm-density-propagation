"""iDEA adapter for E001: ground states, interval drives and reduction in RAM.

This is the solver boundary. States exist only in RAM here. `trajectory` propagates, reduces
with `observables.reduce`, drops the evolution and returns reduced arrays alone. Nothing in
this module opens a file.

Hartree atomic units, float64 and complex128: positions in bohr, times in a.u., energies and
potentials in hartree.

How the brief maps onto iDEA-latest 1.1.0
-----------------------------------------
* Sector "1e" is `electrons="u"` and "2e" is `electrons="ud"`, both through
  `iDEA.methods.interacting`, with `stencil=3` passed explicitly (iDEA's default is 13).
* iDEA truncates its finite-difference matrix at the ends of the grid. With the three-point
  stencil that is a wall one spacing beyond each end, which is where `recipes.grid` puts it.
* `iDEA.methods.interacting.propagate` steps from frame j - 1 to frame j with `v_ptrb[j]` and
  never reads row 0. Interval k of a drive therefore goes in row k + 1, and row 0 is zero.
* iDEA takes one time step, `t[1] - t[0]`, for every interval, and one
  `scipy.sparse.linalg.expm_multiply` call per interval. There is no substep to configure.

Unseeded routines
-----------------
`iDEA.methods.interacting.solve` calls `scipy.sparse.linalg.eigsh` without a start vector.
SciPy draws it from operating-system entropy, and neither iDEA nor `np.random.seed` can pin
it. A repeated ground state agrees to rounding, never bit for bit, and its overall sign may
flip. Everything after the ground state is deterministic on the grids of E001.

The admission checks assemble the Hamiltonian here, from the equations of the brief, and do
not use `iDEA.methods.interacting.hamiltonian` or iDEA's excited states.
"""

from __future__ import annotations

import contextlib
import copy
import io
import logging

import iDEA
import numpy as np
import scipy.linalg as spla
import scipy.sparse as sps
import scipy.sparse.linalg as spsla

import observables
import recipes
import schema

log = logging.getLogger("e001.solver_idea")

# Admission limits, from section 2 of the brief.
MAX_RESIDUAL_HA = 1e-9  # eigenpair residual on a Euclidean-unit vector
MAX_NORM_ERROR = 1e-10  # |sum |psi|^2 dx^N - 1|
MAX_NEGATIVE_AMPLITUDE = 1e-10  # nodeless up to this, in units of the normalised state
MAX_EXCHANGE_ASYMMETRY = 1e-10  # max |psi(x1, x2) - psi(x2, x1)|, two electrons
MIN_GAP_HA = 1e-4  # a smaller excitation gap is flagged

# Start vector of the independent two-electron eigensolve. It must have no symmetry: a vector
# that is even under reflection would never reach the odd states of a symmetric potential.
_START_VECTOR_SEED = 0

_SECTOR_OF_ELECTRONS = {electrons: sector for sector, electrons in recipes.ELECTRONS.items()}


def build_system(family_id: str, sector: str, variant: str) -> iDEA.system.System:
    """Build the iDEA system of a family on a variant's grid.

    The static potential and the interaction are evaluated on that grid from `recipes`. The
    interaction is passed for one electron too, where iDEA ignores it.
    """
    if sector not in recipes.ELECTRONS:
        raise ValueError(f"Unknown sector {sector!r}. Expected one of {recipes.SECTORS}")
    x = recipes.grid(variant)
    return iDEA.system.System(x, recipes.static_potential(family_id, x), recipes.interaction(x),
                              electrons=recipes.ELECTRONS[sector], stencil=recipes.STENCIL)


def ground_state(system: iDEA.system.System) -> tuple[iDEA.state.ManyBodyState, dict]:
    """Solve for the ground state with iDEA and return it with its admission record.

    Never raises on a failed check: the record says `admitted: False` and why, and the caller
    quarantines the family. See `admission` for the record.
    """
    # iDEA prints one line per solve. Keep it out of the caller's stdout.
    with contextlib.redirect_stdout(io.StringIO()):
        state = iDEA.methods.interacting.solve(system, k=0)
    record = admission(system, state)
    log.info("Ground state %s on %d points: E = %s Ha, admitted %s %s", system.electrons,
             system.x.size, record["energy_ha"], record["admitted"], record["reasons"])
    return state, record


def admission(system: iDEA.system.System, state: iDEA.state.ManyBodyState) -> dict:
    """Judge whether a state is the nondegenerate ground state the brief asks for.

    Returns a JSON-serialisable dict and never raises on a failed check.

    Keys
    ----
    energy_ha
        The energy iDEA reports for the state.
    residual_ha
        ||H v - E v||_2 with v the state scaled to Euclidean length one and H assembled here.
    norm2, norm_error
        sum |psi|^2 dx^N, and its absolute distance from one.
    min_signed_amplitude, max_imaginary_amplitude
        The nodeless test. The state is scaled to physical norm one and its global phase fixed
        at the entry of largest magnitude. These are then its smallest real part and largest
        absolute imaginary part, in bohr^(-N/2). A ground state has every entry positive.
    exchange_asymmetry
        max |psi(x1, x2) - psi(x2, x1)| of the state as given. None for one electron.
    e0_independent_ha, e1_independent_ha, gap_ha
        `lowest_two_energies(system)` and their difference.
    energy_error_ha
        |energy_ha - e0_independent_ha|.
    singlet_triplet_gap_ha
        Lowest exchange-antisymmetric energy minus `e0_independent_ha`. A diagnostic only, and
        None for one electron. It is the gap iDEA's eigensolver has to resolve to return a
        pure singlet.
    limits
        The limits applied.
    admitted, reasons
        `reasons` is empty when admitted. Each reason starts with the name of the failed check:
        "shape", "finite", "residual", "norm", "node", "phase", "exchange", "gap" or "ordering".
    """
    n_electrons = schema.N_ELECTRONS[_sector(system)]
    record = {
        "sector": _sector(system),
        "n_points": int(system.x.size),
        "energy_ha": None, "residual_ha": None, "norm2": None, "norm_error": None,
        "min_signed_amplitude": None, "max_imaginary_amplitude": None,
        "exchange_asymmetry": None, "e0_independent_ha": None, "e1_independent_ha": None,
        "gap_ha": None, "energy_error_ha": None, "singlet_triplet_gap_ha": None,
        "limits": {
            "max_residual_ha": MAX_RESIDUAL_HA, "max_norm_error": MAX_NORM_ERROR,
            "max_negative_amplitude": MAX_NEGATIVE_AMPLITUDE,
            "max_exchange_asymmetry": MAX_EXCHANGE_ASYMMETRY, "min_gap_ha": MIN_GAP_HA,
            "max_energy_error_ha": MAX_RESIDUAL_HA,
        },
    }
    reasons: list[str] = []

    try:
        e0, e1 = lowest_two_energies(system)
        record.update(e0_independent_ha=e0, e1_independent_ha=e1, gap_ha=e1 - e0)
        if n_electrons == 2:
            record["singlet_triplet_gap_ha"] = _lowest_exchange_energies(system, -1, 1)[0] - e0
    except spsla.ArpackError as error:
        e0 = None
        reasons.append(f"ordering: the independent eigensolve failed, {error}")
    if e0 is not None and not record["gap_ha"] >= MIN_GAP_HA:
        reasons.append(f"gap: the lowest two energies are {record['gap_ha']:.3e} Ha apart, "
                       f"closer than {MIN_GAP_HA:.0e} Ha")

    psi = np.asarray(state.space)
    energy = float(state.energy)
    record["energy_ha"] = energy if np.isfinite(energy) else None
    if psi.shape != (system.x.size,) * n_electrons:
        reasons.append(f"shape: the state has shape {psi.shape}, "
                       f"not {(system.x.size,) * n_electrons}")
    elif not (np.isfinite(psi).all() and np.isfinite(energy) and np.any(psi)):
        reasons.append("finite: the state or its energy is not finite, or the state is zero")
    else:
        flat = psi.ravel()
        norm2 = float(np.sum(np.abs(flat) ** 2) * system.dx**n_electrons)
        unit = flat / np.linalg.norm(flat)
        residual = float(np.linalg.norm(_hamiltonian(system) @ unit - energy * unit))
        # Fix the global phase where the state is largest, then every entry should be positive.
        scaled = flat / np.sqrt(norm2)
        pivot = scaled[np.argmax(np.abs(scaled))]
        aligned = scaled * (np.conj(pivot) / abs(pivot))
        record.update(
            residual_ha=residual, norm2=norm2, norm_error=abs(norm2 - 1.0),
            min_signed_amplitude=float(np.real(aligned).min()),
            max_imaginary_amplitude=float(np.abs(np.imag(aligned)).max()),
            energy_error_ha=None if e0 is None else abs(energy - e0),
        )
        if residual > MAX_RESIDUAL_HA:
            reasons.append(f"residual: {residual:.3e} Ha exceeds {MAX_RESIDUAL_HA:.0e} Ha")
        if record["norm_error"] > MAX_NORM_ERROR:
            reasons.append(f"norm: sum |psi|^2 dx^N differs from one by "
                           f"{record['norm_error']:.3e}, more than {MAX_NORM_ERROR:.0e}")
        if record["min_signed_amplitude"] < -MAX_NEGATIVE_AMPLITUDE:
            reasons.append(f"node: the smallest signed amplitude is "
                           f"{record['min_signed_amplitude']:.3e}, below "
                           f"-{MAX_NEGATIVE_AMPLITUDE:.0e}, so the state changes sign")
        if record["max_imaginary_amplitude"] > MAX_NEGATIVE_AMPLITUDE:
            reasons.append(f"phase: the state is not real up to a global phase, largest "
                           f"imaginary amplitude {record['max_imaginary_amplitude']:.3e}")
        if n_electrons == 2:
            record["exchange_asymmetry"] = float(np.abs(psi - psi.T).max())
            if record["exchange_asymmetry"] > MAX_EXCHANGE_ASYMMETRY:
                reasons.append(f"exchange: max |psi(x1, x2) - psi(x2, x1)| is "
                               f"{record['exchange_asymmetry']:.3e}, more than "
                               f"{MAX_EXCHANGE_ASYMMETRY:.0e}")
        # A Hermitian eigenpair with residual r has an exact eigenvalue within r of its energy,
        # so an admissible ground state reproduces the independent lowest energy to within the
        # residual limit. Anything else is a different state, or an ordering iDEA got wrong.
        if e0 is not None and record["energy_error_ha"] > MAX_RESIDUAL_HA:
            reasons.append(f"ordering: iDEA's energy {energy:.12f} Ha is not the independent "
                           f"lowest energy {e0:.12f} Ha")

    record["admitted"] = not reasons
    record["reasons"] = reasons
    return record


def lowest_two_energies(system: iDEA.system.System) -> tuple[float, float]:
    """Return the lowest two energies in hartree, without iDEA's eigensolver or Hamiltonian.

    The Hamiltonian is assembled here from the system's grid and static potential, the
    three-point kinetic matrix and `recipes.interaction`. For one electron these are the
    lowest two eigenvalues of the tridiagonal matrix, from LAPACK. For two electrons they are
    the lowest two in the exchange-symmetric subspace, the singlets, found by projecting onto
    symmetrised pairs of grid points and running ARPACK in shift-invert mode from a fixed
    start vector. Antisymmetric states cannot appear, so their ordering against the singlets
    never enters.
    """
    if _sector(system) == "1e":
        h = _one_body_hamiltonian(system.x, system.v_ext)
        energies = spla.eigh_tridiagonal(h.diagonal(), h.diagonal(1), eigvals_only=True,
                                         select="i", select_range=(0, 1))
        return float(energies[0]), float(energies[1])
    e0, e1 = _lowest_exchange_energies(system, +1, 2)
    return e0, e1


def idea_safe_rows(u: np.ndarray) -> np.ndarray:
    """Return the drive as iDEA can sum it: no row that is non-zero yet exactly zero at the
    last grid point.

    For two electrons iDEA 1.1.0 builds the perturbation of a step as a sum of Kronecker
    products held in SciPy's DIA format (`interacting.propagate_step`). A diagonal that ends
    in exact zeros is stored shorter, the two products then have equal offsets and unequal
    stored widths, and SciPy's DIA addition raises ValueError instead of padding. A drive
    that is a Gaussian, such as L and W, underflows to exactly zero far from the wells, so on
    a wide grid every driven step fails. A tilt is non-zero everywhere and a zero row has no
    diagonal at all, which is why Z, T and B never met this.

    The smallest positive float at the last point of such a row makes the diagonal full
    width. It adds at most 1e-323 hartree to a diagonal entry of the perturbation, and the
    Hamiltonian's diagonal is of order 1 / dx^2, so the Hamiltonian iDEA propagates with is
    bit for bit the one the drive defines. Only the copy handed to iDEA is changed: the
    drive that is stored and checked stays the recipe's.
    """
    rows = np.array(u, dtype=np.float64, copy=True)
    needs = rows.any(axis=1) & (rows[:, -1] == 0.0)
    rows[needs, -1] = np.nextafter(0.0, 1.0)
    return rows


def evolve(system: iDEA.system.System, state: iDEA.state.ManyBodyState, u: np.ndarray,
           dt_au: float) -> np.ndarray:
    """Propagate a fresh copy of `state` under a drive and return the state at every frame.

    Parameters
    ----------
    system, state
        The iDEA system and the state at t = 0. `state` is not modified.
    u
        Drive per electron by interval in hartree, shape (K, G). Row k acts on the interval
        from k * dt_au to (k + 1) * dt_au.
    dt_au
        Time step in a.u.

    Returns
    -------
    np.ndarray
        complex128, shape (K + 1, G) for one electron or (K + 1, G, G) for two. Frame 0 is the
        initial state. The array lives in RAM and must never be written anywhere.
    """
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 2 or u.shape[0] < 1 or u.shape[1] != system.x.size:
        raise ValueError(f"The drive must have shape (K, {system.x.size}) with K >= 1, "
                         f"got {u.shape}")
    if not np.isfinite(u).all() or not (np.isfinite(dt_au) and dt_au > 0):
        raise ValueError("The drive must be finite and the time step positive")
    if np.shape(state.space) != (system.x.size,) * system.count:
        raise ValueError(f"The state has shape {np.shape(state.space)}, not "
                         f"{(system.x.size,) * system.count}")
    # iDEA steps from frame j - 1 to frame j with v_ptrb[j] and never reads row 0.
    v_ptrb = np.zeros((u.shape[0] + 1, u.shape[1]))
    v_ptrb[1:] = idea_safe_rows(u)
    # iDEA reads only t[1] - t[0] and the length of t.
    t = np.arange(u.shape[0] + 1) * dt_au
    # iDEA copies the state itself. This copy keeps the guarantee independent of that.
    evolution = iDEA.methods.interacting.propagate(system, copy.deepcopy(state), v_ptrb, t)
    return np.asarray(evolution.td_space, dtype=np.complex128)


def trajectory(system: iDEA.system.System, state: iDEA.state.ManyBodyState, u: np.ndarray,
               dt_au: float) -> dict[str, np.ndarray]:
    """Propagate, reduce and return reduced arrays only.

    Arguments as for `evolve`. Returns the dict of `observables.reduce`. The evolution is
    dropped before this function returns.
    """
    psi_t = evolve(system, state, u, dt_au)
    try:
        return observables.reduce(psi_t, system.x, _sector(system))
    finally:
        del psi_t


def payload(case: recipes.Case, run_id: str,
            reduced: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Assemble the archive payload of a case: every key of `schema.expected_keys`, no other.

    The grid, static potential, times and drive come from `recipes` for the case, and the
    observables from `reduced`. The stored drive is therefore the recipe's drive: `reduced`
    must come from `trajectory` called with `recipes.drive` of the same case. Raises
    ValueError if `reduced` lacks a field or holds one this function does not know, so that
    nothing is dropped or passed on silently.
    """
    keys = schema.expected_keys(case.sector)
    from_recipe = ("x", "v0", "t", "u")
    wanted = set(keys) - set(schema.ID_FIELDS) - set(from_recipe)
    if set(reduced) != wanted:
        raise ValueError(f"Reduced fields do not match sector {case.sector}: missing "
                         f"{sorted(wanted - set(reduced))}, unexpected "
                         f"{sorted(set(reduced) - wanted)}")
    system_id = schema.make_system_id(case.family_id, case.sector, case.variant)
    x = recipes.grid(case.variant)
    fields = {
        "schema_version": np.array(schema.SCHEMA_VERSION),
        "run_id": np.array(run_id),
        "family_id": np.array(case.family_id),
        "system_id": np.array(system_id),
        "trajectory_id": np.array(schema.make_trajectory_id(system_id, case.drive_id)),
        "drive_id": np.array(case.drive_id),
        "sector": np.array(case.sector),
        "x": x,
        "v0": recipes.static_potential(case.family_id, x),
        "t": recipes.times(case.variant),
        "u": recipes.drive(case.family_id, case.drive_id, case.variant),
        **reduced,
    }
    return {key: fields[key] for key in keys}


def _sector(system: iDEA.system.System) -> str:
    if system.electrons not in _SECTOR_OF_ELECTRONS:
        raise ValueError(f"E001 runs electrons {sorted(_SECTOR_OF_ELECTRONS)}, "
                         f"got {system.electrons!r}")
    return _SECTOR_OF_ELECTRONS[system.electrons]


def _one_body_hamiltonian(x_bohr: np.ndarray, v0_ha: np.ndarray) -> sps.csr_matrix:
    """Return T + v0 for one electron: 1/dx^2 + v0 on the diagonal, -1/(2 dx^2) beside it.

    The first and last rows carry no extra term, which is the wavefunction held at zero one
    spacing beyond each end.
    """
    dx = x_bohr[1] - x_bohr[0]
    beside = np.full(x_bohr.size - 1, -0.5 / dx**2)
    return sps.diags([beside, 1.0 / dx**2 + v0_ha, beside], [-1, 0, 1], format="csr")


def _hamiltonian(system: iDEA.system.System) -> sps.csr_matrix:
    """Return the static Hamiltonian of the brief on the system's grid.

    For two electrons, index i * G + k holds psi[i, k]: h (x) 1 + 1 (x) h + diag(W), with W
    from `recipes.interaction` and not from the system.
    """
    h = _one_body_hamiltonian(system.x, system.v_ext)
    if _sector(system) == "1e":
        return h
    eye = sps.identity(system.x.size, format="csr")
    pair = sps.diags(recipes.interaction(system.x).ravel())
    return (sps.kron(h, eye) + sps.kron(eye, h) + pair).tocsr()


def _lowest_exchange_energies(system: iDEA.system.System, parity: int,
                              count: int) -> tuple[float, ...]:
    """Return the lowest `count` two-electron energies of one exchange parity, in hartree.

    `parity` +1 keeps psi(x1, x2) = psi(x2, x1) and -1 its negative. The columns of `basis`
    are the orthonormal vectors (|i, k> + parity |k, i>) / sqrt(2) for i < k, with |i, i>
    added for parity +1. The Hamiltonian commutes with exchange, so its projection onto them
    has exactly the eigenvalues of that parity.

    The energies lie above N min(v0), since the kinetic energy and the interaction are
    positive. Shift-invert about that bound turns the lowest energies into the largest
    eigenvalues, which ARPACK separates well even when two of them are close.
    """
    n = system.x.size
    i, k = np.triu_indices(n, k=1)
    pairs = np.arange(i.size)
    rows = np.concatenate([i * n + k, k * n + i])
    columns = np.concatenate([pairs, pairs])
    values = np.concatenate([np.full(i.size, np.sqrt(0.5)), np.full(i.size, parity * np.sqrt(0.5))])
    size = i.size
    if parity == +1:
        same = np.arange(n)
        rows = np.concatenate([rows, same * n + same])
        columns = np.concatenate([columns, i.size + same])
        values = np.concatenate([values, np.ones(n)])
        size += n
    basis = sps.csr_matrix((values, (rows, columns)), shape=(n * n, size))
    projected = (basis.T @ _hamiltonian(system) @ basis).tocsc()
    start = np.random.default_rng(_START_VECTOR_SEED).standard_normal(size)
    energies = spsla.eigsh(projected, k=count, sigma=system.count * float(system.v_ext.min()),
                           which="LM", v0=start, tol=0, return_eigenvectors=False)
    return tuple(float(energy) for energy in np.sort(energies))
