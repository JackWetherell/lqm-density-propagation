---
name: idea-1.1.0-source-map
description: File and line for each convention, behaviour the names do not reveal, and the one-electron and near-degenerate cases (2026-12-13)
metadata:
  type: reference
---

# iDEA 1.1.0 source map

Checked 2026-12-13 against the installed `iDEA-latest` 1.1.0 with SciPy 1.17.1 and NumPy 2.4.6. Paths are relative to the iDEA package directory. Find it with `.venv/bin/python -c "import iDEA; print(iDEA.__file__)"`. Line numbers shift between releases, so recheck after any version change.

## Where each convention lives

- **Stencil default.** `system.py:23`, `stencil: int = 13`. Allowed values are 3 to 13, odd, checked at `system.py:69-76`.
- **Grid spacing.** `system.py:39`, `dx = x[1] - x[0]`. Nothing checks that the grid is uniform.
- **Kinetic matrix and boundaries.** `methods/non_interacting.py:34-91`. A banded matrix built with `np.diag`, with no wrap-around and no edge correction. Every point outside the grid is treated as zero. For `stencil=3` that is exactly a hard wall one spacing beyond each end. For wider stencils it is zero padding over several ghost points and not an odd reflection, so the formal order is lost next to the walls.
- **Many-body Hamiltonian.** `methods/interacting.py:82-127`, DIA format on CPU. The interacting kinetic operator reuses the single-particle one (`interacting.py:43`).
- **Ground state.** `methods/interacting.py:288`, `eigsh(H.tocsr(), k=level, which="SA")` with no `v0`, `tol`, `ncv`, `maxiter` or `rng`. `level` comes from `_estimate_level` at line 246, `(|N_up - N_down| + 1)**2 * count * (k + 1)`, which is 2 for `"ud"` and `k=0`.
- **Normalisation.** `interacting.py:293`, each eigenvector is scaled so that `sum |psi|^2 dx^count = 1`.
- **Propagation loop.** `interacting.py:484-486` skips `j = 0`. `propagate_step` reads `v_ptrb[j, :]` at line 410 and `td_space[j - 1]` at line 420, and writes `td_space[j]` at line 422.
- **Time step.** `interacting.py:469`, `dt = t[1] - t[0]`, used for every step. The values of `t` beyond the first two are never read, only its length.
- **Exponential.** `interacting.py:421`, one `spsla.expm_multiply(-1.0j * dt * Hp, wavefunction)` per interval on CPU.
- **Density observable.** `observables.py:146-174`. Line 164 divides every frame by its norm. The static branch at lines 120-131 does not renormalise.

## Things the names do not tell you

- `propagate` accepts `H=` and `GPU=` after `t`. On the E000 grid, passing `H` saved nothing measurable, because the per-call build is a few milliseconds.
- The GPU path (`interacting.py:325-361`, `390-407`) is a different integrator. When CuPy has no `expm_multiply` it scales by `int(norm) + 1` substeps of a Taylor series cut at relative 1e-16. Nothing verified on CPU carries over to it.
- `non_interacting.propagate` uses the same row and `dt` convention (`non_interacting.py:400`, `465`, `478`), but applies `expm_multiply` per orbital.
- `solve` prints one line to stdout on every call. `propagate` draws a tqdm bar on stderr on every call. `TQDM_DISABLE=1` silences the bar (verified with tqdm 4.70.1). The stdout line needs a redirect.
- `antisymmetrize` (`interacting.py:216-230`) filters duplicate states out of `fulls` and `energies` by mask, but truncates `spaces` and `spins` by count. For `k > 0` the returned `space` may not match the returned `full` and `energy`. Only `k=0` with `"ud"` has been used and checked.
- iDEA relies on `eigsh` returning eigenvalues in ascending order. SciPy 1.17.1 documents "sorted by algebraic value" for `which="SA"` with eigenvectors returned (`eigsh` docstring, under `return_eigenvectors`). I read that and did not test it. A residual check alone cannot tell the ground state from an excited one, so add an independent test that the state is the lowest.
- `softened_interaction` is a Python double loop over the grid, fine at 79 points and quadratic beyond.
- The direct density formula, the sum of both marginals, is exact for `"ud"` because the two spin factors are orthogonal. Derive it again for any other electron string.

## One electron through `interacting` (run 2026-12-13)

- `electrons="u"` works in `solve` and `propagate`. `_estimate_level` gives 4, so `eigsh` is asked for four states of the one-body matrix. The interaction term is the scalar `0.0` (`interacting.py:116-122`), so `v_int` is ignored but must still be passed to `System` with shape (G, G).
- `state.space` has shape (G,) and `td_space` (K+1, G). The row convention is the same as for two electrons. A test with a different drive on every interval, compared step by step with a dense `expm`, pins every row at once.
- `non_interacting.propagate_step` divides each orbital by its norm after every step (`non_interacting.py`, the two lines after each `expm_multiply`). That path hides norm drift, like the density observable. Compare densities with it, never norms.
- `non_interacting.solve` prints unless `silent=True`. `interacting.solve` has no such argument: wrap it in `contextlib.redirect_stdout(io.StringIO())`.

## Near-degenerate states (run 2026-12-13)

- **Singlet and triplet close together.** `solve` asks `eigsh` for the lowest two states of the full two-electron matrix, which holds both exchange parities. When the lowest symmetric and antisymmetric energies approach each other, the returned "ground state" is a mixture of the two. Its eigenpair residual stays at rounding, its energy is right, and it can still be positive everywhere, so neither a residual test nor a nodeless test sees it. Only `max |psi - psi.T|` does. The admixture grows as the splitting shrinks, long before exact degeneracy.
- The spin-summed density of such a mixture is the weighted sum of the two pure densities, because the cross term is antisymmetric and cancels between the two marginals. The error is therefore invisible in norm and particle number.
- The gap inside the symmetric sector can be large while the singlet-triplet splitting is tiny (two wells far apart). Record both. They answer different questions.
- **`antisymmetrize` duplicate filter** (`interacting.py:216-230`) drops state n when `np.allclose(|full_n|, |full_n+1|)`. Two states that differ only by a sign change in a region of negligible amplitude would trip it, and then `state.energy` belongs to the next state while `state.space` stays the first. I read this and did not see it fire. An eigenpair residual computed with the returned energy would expose it.
- `ManyBodyEvolution.__init__` deep-copies `space`, `spin` and `full`, and `propagate` fills frame 0 from that copy. The caller's state is not modified (tested bitwise). Passing a `copy.deepcopy` anyway costs nothing and removes the dependence on that detail.

## Added 2026-12-19 (E003)

- The one-electron ground state from `interacting.solve` is a real float64 vector, so its initial link current is exactly zero. Verified with iDEA 1.1.0.
