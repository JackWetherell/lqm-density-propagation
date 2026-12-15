---
name: stepping-route
description: Independent full-product-grid route with no ARPACK and no expm_multiply - inverse-iteration ground state plus a Chebyshev exponential per interval, its candidate-free validations, traps and measured cost
metadata:
  type: reference
---

# Independent route: inverse iteration and Chebyshev steps on the full product grid

Entry of 2026-12-14. For two electrons on a grid too large for [[dense-subspace-route]]. Methods and costs only.

## Method

- **Operator.** Assemble the Kronecker sum by hand as coordinate triplets (diagonal, hop of coordinate 1, hop of coordinate 2) and convert to CSR. Flatten ψ[i, j] to i·G + j. This avoids `scipy.sparse.kron`.
- **Ground state.** Inverse iteration with one sparse LU (`scipy.sparse.linalg.splu`) of H − σ. Take σ a little below N times the lowest one-body level, which is a rigorous lower bound when the interaction is non-negative. The shifted matrix is then positive definite, and the uniform positive start vector cannot be orthogonal to the positive ground vector, so convergence to the ground state is guaranteed and deterministic. Stop on the residual of the Euclidean-unit vector, with a stall test.
- **First excited singlet.** Same factorisation. After every solve, symmetrise under exchange, project out the ground vector and normalise. Start from an exchange-symmetric vector with both parities.
- **Stepping.** One Chebyshev expansion of exp(−iH·dt) per interval: enclose the spectrum with Gershgorin bounds widened by a percent, scale to [−1, 1], coefficients (2 − δ)(−i)^m J_m(half-width·dt) from `scipy.special.jv`, cut at a fixed drop threshold near 1e-17. Rebuild the scaled operator only when the drive row changes.
- **Reduce each frame as soon as it exists.** Keep one state in RAM and never a stack of frames.

## Traps

- Build (−i)^m from a four-entry lookup. A complex power leaves round-off in what should be exact units.
- A real CSR matrix times a complex vector: view the vector as an (n, 2) real array and multiply once. No complex products and no dtype cast per call.
- Far tails of an inverse-iteration vector sit at the round-off of the solves and may carry either sign. Test "nodeless" with a small relative floor, not with `min > 0`.
- Norm drifts linearly at about one ulp per step. That is the floor for stationarity in a stepping route, where zero drive is a real test (unlike a spectral route).
- Include a spatially constant drive in the operator and let the spectral centre absorb it. Do not re-phase another trajectory, or the uniform-potential control tests nothing.

## Validations that need no candidate

1. Dense `scipy.linalg.expm` product on a tiny grid, with a third assembly by `numpy.kron`.
2. The dense subspace route on a small grid.
3. Zero interaction: the pair density is exactly N times the one-electron density from a tridiagonal spectral solve, and P_same is p² + (1 − p)².
4. Step halving: each drive row repeated twice at half the interval must agree to round-off. This probes the truncation at another argument on the full-size grid.
5. Work-energy residual and norm on the full-size run.
6. CSR product against a matrix-free stencil Tψ + ψTᵀ + Vψ.
7. Mutation check of my own tests: copy the files to scratch, break one line at a time (a √2, a hop amplitude, a truncation threshold, a drive index, a sign), and confirm some test fails. Worth doing when every test passes on the first run.

## Shared kernels to name

SciPy CSR container, its arithmetic and its matrix-vector product (shared with any candidate that uses `scipy.sparse`), NumPy, IEEE arithmetic. Not shared with an ARPACK plus `expm_multiply` candidate: the eigensolver, the exponential, the Kronecker assembly. My two routes share the input builder (grid, potential, drive, interaction formula), so test those against the brief by hand.

## Cost, measured 2026-12-14

One thread. Product grid of about 16 thousand unknowns with five nonzeros per row: factorisation plus about thirty solves took under 0.1 s. About 23 products per interval at a scaled argument near 3, and about 15 thousand products with per-frame reduction took 2.4 CPU-seconds. A repeated call reproduced every array bitwise.

## Entry of 2026-12-15: several frames per Chebyshev recurrence

- The Chebyshev vectors of a constant Hamiltonian do not depend on time, so one recurrence serves a block of frames, each with its own Bessel coefficients. Restart each block from its own last frame.
- With w_m = (-i)^m T_m(A) psi the recurrence is w_{m+1} = -2i A w_m + w_{m-1} and the coefficients (2 - delta) J_m(j alpha) are real. Hold w_m as interleaved real pairs, so the real matrix acts once, and combine all frames with one real matrix product. Accumulating frame by frame is memory-bound and slower.
- Size the Bessel table as ceil(alpha) + 80 + 12 alpha^(1/3) and raise if the cut is not inside it.
- A test of the coefficients through cos(m arccos y) is good to about m ulp only. Scale its tolerance with the order.
- Mutants that survive by right: a per-frame global phase, and a tighter spectral enclosure on small grids. The guard for the second is the norm on the full-size run. A reversed sign of i passes every density test and fails only the flux and the state tests.
- Ten frames per recurrence cut the products per interval by about three.

Cost, measured 2026-12-15, one thread: 166 thousand unknowns, 640 intervals with per-frame reduction, about 12 CPU-seconds, ground state by sparse LU about 1 s, 0.4 GiB. 653 thousand unknowns: 52 to 54 CPU-seconds, ground state 13 s, 1.4 GiB.

A sample of a few intervals over-projects when factorisation, tables and first-touch allocation dominate (mine by 60 %). Time two lengths and use the slope.

## Entry of 2026-12-15, second measurement

- The block propagator takes any drive array, so a new drive needs only a new input builder. Test the builder against the brief with the standard library (`math.exp`, point by point), and the propagation against a dense `scipy.linalg.expm` per interval with the row index written out. Neither shares the builder or a propagator with the route.
- A drive with two runs of identical rows cost the same as an undriven trajectory to within a few percent.
- Cost, one thread: 166 thousand unknowns, 640 intervals, 11.5 to 12.3 CPU-seconds, 0.36 GiB. 653 thousand unknowns: 49 to 51 CPU-seconds, 1.36 GiB. The tridiagonal spectral route for one electron: about 0.15 s at four hundred points, about 1 s at eight hundred and about 9 s at sixteen hundred, for a drive with two runs of identical rows. Every archive recomputed in a second process had the same SHA-256.
- A mutation harness in a scratch copy (one changed line, `pytest -x`, about one CPU-second per mutant for a two-second test file) is cheap enough to run on every new module. Check afterwards that the pristine copy still passes: a mutant "killed" by a test that fails anyway proves nothing.

## Entry of 2026-12-15, third measurement and a method

- Cost at about 1.2 million unknowns, 640 intervals: 134 to 181 CPU-seconds per trajectory with two or three other single-thread jobs on the machine, peak 2.5 GiB. Scaled from the idle timings above it would be about 105 s. Save the density of each case as soon as it exists, so that a stopped job keeps what it has.
- **Testing a claim that a patched input leaves an operator bit for bit unchanged.** Build the operator through the library's own construction with the patched input and compare its bytes with the operator assembled directly from the unpatched input. Then propagate with two other values that should be equally invisible (bitwise equal states) and with one that should be visible (a change well above round-off), so that the comparison is shown to have teeth. Finally reproduce the fault the patch works around with the unpatched input. On the real grids only the diagonal needs comparing, as arrays, which costs nothing.
