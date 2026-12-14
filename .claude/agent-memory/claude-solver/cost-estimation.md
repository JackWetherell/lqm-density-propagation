---
name: cost-estimation
description: How to time a few trajectories, measure peak memory and scale a short run, and what drives the cost (2026-12-13)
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

## Additions from the second timing task (2026-12-13)

- **One process per case.** `resource.getrusage(RUSAGE_SELF).ru_maxrss` is a high-water mark for the whole process, in KiB on Linux. Time each grid in its own interpreter, or the largest case hides the others.
- **A short run under-reports memory.** `propagate` allocates the whole evolution with `np.zeros`, and the pages are committed only as frames are written. Peak memory of a full run is the resident size after the ground state, plus `n_times * n_points**count * 16` bytes, plus the reduction's temporaries.
- **Reduction temporaries** can be measured without a long propagation: fill an array of the full evolution's shape with random numbers and reduce that. Chunking the reduction keeps them to a few tens of MiB.
- **Scaling a long case.** Time about twenty driven and twenty free intervals separately and scale each by its count. The ground state, the reduction and the write are timed on their own and added.
- **Rule of thumb, one thread, this machine.** About 10 to 14 ns per complex amplitude per matrix-vector product, where the number of products per interval is the Taylor degree times the scaling count. The lower figure came from the case with more products per interval. I did not separate iDEA's fixed work per interval from the products, so treat the range as an envelope.
- **Disk.** An uncompressed NPZ adds about 5 kB of container to the numeric payload for some twenty members. The numeric payload is exactly eight bytes per number, so compute it from the schema's shapes and check one written file against it.
- **Ground states are cheap beside a propagation** on every grid tried, including the independent admission solves. Shift-invert on the projected matrix is faster than iDEA's own `eigsh`.
