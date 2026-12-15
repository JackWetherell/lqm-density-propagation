---
name: scipy-1.17-behaviour
description: '`eigsh` start vector and shift-invert use, `eigh_tridiagonal`, `expm_multiply` step selection and its determinism threshold (2026-12-13)'
metadata:
  type: reference
---

# SciPy 1.17.1 behaviour that iDEA inherits

Checked 2026-12-13 by reading the installed SciPy 1.17.1 source and running small probes. Paths are relative to `scipy/sparse/linalg/`. Recheck after any SciPy change.

## `eigsh` start vector

- With `v0=None`, `eigsh` calls `np.random.default_rng(rng)` (`_eigen/arpack/arpack.py:1773`) and draws the start vector from `rng.uniform(-1, 1)` (line 344). With `rng=None` that is fresh OS entropy.
- `np.random.seed` has no effect on it. Six solves, each preceded by `np.random.seed(0)`, gave both overall signs and no two bitwise-equal densities.
- iDEA passes neither `v0` nor `rng`, so the state cannot be seeded through iDEA's interface.
- The overall sign of the wavefunction is arbitrary between runs. The density is unaffected. If raw wavefunctions are ever compared across runs, fix the global phase by a stated convention first.
- `tol=0` means machine precision. `ncv` defaults to `min(n, max(2k + 1, 20))`.

## `expm_multiply`, single-step form

- `_expm_multiply_simple` (`_expm_multiply.py:214-277`) subtracts `mu = trace(A) / n` from the diagonal before anything else, then chooses a Taylor degree `m*` and a scaling count `s` from the 1-norm of the shifted matrix, with tolerance `2**-53`. Quote the shifted norm when explaining a choice of `m*` and `s`. The unshifted norm is about twice as large for a kinetic-dominated Hamiltonian.
- iDEA exposes none of this. "No substep to configure" is true of iDEA. SciPy still takes `s` internal scaling steps, and `s` is 1 only while the shifted norm stays below the largest `theta` it can use.
- The Taylor loop stops early when two successive terms fall below `tol` times the running sum (`_expm_multiply.py:291-303`), so the work per interval depends on the state as well as the matrix.
- **Determinism threshold.** While the shifted `||dt * A||_1` is at most `2 * ell * p_max * (p_max + 3) * theta[55] / 55`, about 63 for a single vector, `_fragment_3_1` uses the exact norm (`_expm_multiply.py:542`). Above it, the choice of `m*` and `s` uses `onenormest` on matrix powers, which draws from NumPy's legacy global RNG (`_onenormest.py:214`, `267`). Above that threshold the step selection may vary between runs unless `np.random.seed` is set. For two electrons with the three-point stencil the shifted norm is roughly `2 * dt / dx**2`.
- Reproduce the selection for a given system by calling `_trace`, `_exact_1_norm`, `LazyOperatorNormInfo` and `_fragment_3_1` from `scipy.sparse.linalg._expm_multiply` in a scratch probe. These are private names and may move.

## An independent lowest-energies check (run 2026-12-13)

- **One electron.** `scipy.linalg.eigh_tridiagonal(d, e, eigvals_only=True, select="i", select_range=(0, 1))` is LAPACK, deterministic and shares no kernel with ARPACK. Without `eigvals_only=True` it returns `(w, v)`, and indexing that as if it were `w` fails late.
- **Two electrons, one exchange parity at a time.** Build a sparse isometry `B` whose columns are `(|i,k> + p |k,i>) / sqrt(2)` for `i < k` (plus `|i,i>` for `p = +1`), and diagonalise `B.T @ H @ B`. Because `H` commutes with exchange, the projected matrix has exactly the eigenvalues of that parity, so the ordering of singlets against triplets never enters.
- **Shift-invert.** `eigsh(M.tocsc(), k=2, sigma=s, which="LM", v0=start, tol=0)` with `s` a strict lower bound of the spectrum (N times the minimum of the external potential works when the kinetic matrix and the interaction are positive). It needs a fraction of the time of `which="SA"` and separates close eigenvalues. Sort the result yourself.
- **The start vector must have no symmetry.** A vector of ones in a symmetrised basis is even under reflection, and Lanczos then reaches the odd states of a mirror-symmetric potential only through rounding. In the symmetric double well the first excited singlet is odd. Use a seeded `np.random.default_rng(seed).standard_normal(n)` and record the seed.
- `eigsh` raises `scipy.sparse.linalg.ArpackNoConvergence`, a subclass of `ArpackError`. Catch `ArpackError` where a failed check must be recorded and not raised.
- Dense `np.linalg.eigh` of the full two-electron matrix is the reference for tests on a dozen points. Classify its eigenvectors by `sum(psi * psi.T)`, which is +1 or -1.

## Step selection on grids other than the first (run 2026-12-13)

- The selection is a function of the shifted 1-norm alone while that norm is below the determinism threshold. Halving the grid spacing at a fixed time step quadruples the norm, and SciPy then moves to a higher Taylor degree and may take two scaling steps. Reproduce the choice for every new grid and time step with the private helpers listed above, for the free and the driven matrix, before trusting bitwise repeatability.
- The drive changes the norm in the fourth digit only, so free and driven intervals get the same degree. Their cost still differs by a few percent, because the Taylor loop stops on the state.

## Corrections from counting the products (run 2026-12-14)

- **Count what the loop really takes.** Wrap `scipy.sparse.linalg.expm_multiply` for one driven and one free interval, rebuild the shifted matrix and the selection with the private helpers, and repeat the core loop of `_expm_multiply_simple_core` with a counter. On four grids, starting from the ground state, the loop ran to the full degree on both intervals. The early stop did not fire.
- The "few percent" between driven and free intervals in the entry above was not a state effect I can stand behind. An undriven and a driven run differed by no more than repeated samples of one run did, and per-drive mean times in a run record agreed.
- "The fourth digit only" holds while the tilt at the far corner of the box stays below the deepest well. On a much larger box the driven norm was larger in the second digit. The degree was still the same there, but check it.
