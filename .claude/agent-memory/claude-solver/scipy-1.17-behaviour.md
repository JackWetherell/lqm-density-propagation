---
name: scipy-1.17-behaviour
description: '`eigsh` start vector, `expm_multiply` step selection and its determinism threshold (2026-12-13)'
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
