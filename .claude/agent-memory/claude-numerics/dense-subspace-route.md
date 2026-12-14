---
name: dense-subspace-route
description: Independent route by dense diagonalisation on the exchange-symmetric subspace, its self-checks, traps and measured cost
metadata:
  type: reference
---

# Independent route: dense diagonalisation on the exchange-symmetric subspace

Entry of 2026-12-13. A route for two electrons on a grid of n points that uses no sparse eigensolver, no matrix-exponential routine and no time stepping.

## Method

- Basis: pairs i ≤ j, state (|ij⟩ + |ji⟩)/√2 for i < j and |ii⟩ for i = j. Dimension n(n + 1)/2, about half of the product grid, so each decomposition is about eight times cheaper.
- Build the kinetic part element by element from the one-body matrix. The potential, interaction and field are diagonal.
- Decompose each distinct constant Hamiltonian once with `numpy.linalg.eigh`. Propagate spectrally, taking every sample directly from the start of its segment. The norm error then stays at round-off and does not grow.
- Density from the unfolded wavefunction, with no renormalisation.

## Self-checks that need no other code

- Apply the subspace matrix to a random symmetric array and compare with the full-grid operator written as matrix products, Tψ + ψTᵀ + V∘ψ. This catches index and normalisation slips in the subspace build.
- Residual of the ground state under the full-grid operator.
- Ground state nodeless, and its parity error.

## Traps

- In this route the zero-drive control holds identically, because the state is an eigenvector times a phase. It tests nothing. Report the ground-state residual instead.
- Get the opposite-sign trajectory from its own decomposition. Reflecting the first one assumes the symmetry you meant to test.
- Build the grid as an integer index times the spacing. A floating-point `arange` can change the point count or move the centre off zero.
- A table of scalars is not the arrays. Without the candidate's arrays this route cannot give D against the candidate.

## Shared kernels to name in a return

NumPy, the LAPACK symmetric eigensolver from the OpenBLAS build bundled with NumPy, IEEE double arithmetic, and my own reading of the brief.

## Cost, measured 2026-12-13

NumPy 2.4.6 with bundled OpenBLAS 0.3.31, four threads, 16 logical CPUs. One dense symmetric decomposition at dimension about 3000 took about 9 CPU-seconds and 2.5 s of wall time. Scaling is cubic, so dimension 7000 is about two CPU-minutes. Set `OPENBLAS_NUM_THREADS` explicitly, since a CPU-time budget counts every thread.

Corruptions of pulse length or position reuse the decompositions and cost almost nothing.

## Entry of 2026-12-14

- Hop rule for the element-by-element build: a hop between two off-diagonal pairs keeps its amplitude, and a hop between a diagonal pair |ii⟩ and its neighbour (|i,i+1⟩ + |i+1,i⟩)/√2 gains √2. Loop over "raise the lower index if it stays ≤ the upper" and "raise the upper index", then symmetrise. Nothing is counted twice.
- Density without unfolding: n = (|c|² · A)/Δx, where A has a 1 in the columns of both members of a pair, so a diagonal pair gets 2.
- Split the drive into runs of identical rows and decompose once per run. The cost is then set by the number of distinct rows, not by the number of intervals.
- Diagonalise the Hamiltonian that includes a spatially constant drive. Do not shortcut it with a phase.
- When the grid is too large for this route, use [[stepping-route]] as the primary and keep this one as its cross-check on a reduced grid.
