---
name: cost-estimation
description: How to time a few trajectories, and what drives the cost (2026-12-13)
metadata:
  type: reference
---

# Estimating trajectory cost

Written 2026-12-13 during onboarding, with iDEA 1.1.0 and SciPy 1.17.1 on one CPU thread. The measured timings of the accepted E000 run are in its `run.json` under `timings_s`. Read them there and do not copy them here.

## Method

1. Build the brief's system on its real grid in a scratch probe, with `stencil` passed explicitly.
2. Time each stage separately, best of three: `hamiltonian`, `solve`, `propagate`, iDEA's density observable and the direct density. Redirect stdout and stderr so the progress bar is not part of the measurement.
3. Record the state size in bytes, `n_times * n_points**count * 16`, against the density, `n_times * n_points * 8`.
4. Multiply by the trajectory count, add the ground states (one per distinct static system) and return the estimate before generating anything. Anything over ten minutes goes to the lead first.

## What drives the cost

- **State size.** Every matrix-vector product touches `n_points**count` complex numbers. A third electron multiplies it by `n_points`.
- **Matrix-vector products per interval.** `m* * s` from SciPy's selection, which grows with `dt / dx**2`. Refining the grid at a fixed box therefore costs more than the growth in state size alone.
- **Per-interval overhead in iDEA.** `propagate_step` rebuilds the perturbation operator with two `kron` calls, adds it to `H` and rescales it on every interval, including undriven ones. Under a profiler on the E000 grid this was roughly a third of the propagate time, so the cost is not all in the products.
- **Intervals.** Cost is linear in the number of intervals. Undriven intervals cost the same as driven ones.
- **Ground states.** One per distinct static system. Small next to a propagation on the E000 grid, and it grew faster than the propagation when I refined the grid.
- **iDEA's density observable.** A Python loop over frames, grid points and spins with a deep copy per frame. On the E000 grid it cost about a quarter of a propagation. The direct density is negligible.
- **Disk.** The raw wavefunction is `2 * n_points` times larger than the density for two electrons. Whether to keep it for every trajectory is a brief-level decision.

## Things that did not matter

- Passing a prebuilt `H` to `propagate`. The build is a few milliseconds.
- BLAS thread count. The products are SciPy DIA sparse products, not BLAS calls. Pin `OPENBLAS_NUM_THREADS=1` anyway, so that parallel processes do not oversubscribe and so that runs match the E000 precedent.
