---
name: cost-estimation
description: How to time a few trajectories, attribute peak memory, judge scatter and linearity, size an archive exactly, and what drives the cost (2026-12-14)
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

## Additions from the box-size timing task (2026-12-14)

Methods only. The numbers are in the lead's report for that study.

- **Split a phase without running it twice.** In the probe process, replace `iDEA.methods.interacting.solve` and `observables.reduce` with wrappers that accumulate wall and CPU time, then call `solver_idea.ground_state` and `solver_idea.trajectory` as the runner does. Both are looked up through their modules at call time, so the wrappers are used. Solve against admission, and evolve against reduce, fall out by subtraction.
- **Attribute the peak to a phase.** `ru_maxrss` only rises, so reading it after the ground state, after the trajectory and after the write shows which phase set it. `/proc/self/statm` gives the current resident size.
- **The runner's per-trajectory peak is the process high-water mark.** In a single-process run every case after the largest one reports the largest one's peak. Say so beside any table taken from a run record.
- **A temporary variant** for a scaling sample needs no change to the module: `recipes.VARIANTS[name] = base._replace(n_intervals=k)` inside the probe process.
- **Linearity needs three points or more.** With two interval counts the run-to-run scatter looked like an intercept of several percent. Four counts gave an intercept consistent with zero.
- **Timing scatter on this machine** (eight cores, two threads each, turbo). Single-thread samples differ by a few percent when the machine is quiet. A run record showed one family about a third slower on all of its drives. Timed again in a fresh process it was no slower than the rest, and its matrix takes the same Taylor degree. Re-time before blaming physics for a spread, and quote the load beside a timing.
- **The drive does not change the cost** while the degree is the same. A run record with per-trajectory times confirms it without new compute: compare means by drive.
- **The Taylor degree is a step function of the shifted norm.** Compute the norm and `_fragment_3_1` from the matrix alone for each family, no ground state needed, and compare with `_theta`. The norm creeps up as the box grows at fixed spacing, because empty space moves the mean diagonal, and during a tilt once its value at the far corner exceeds the deepest well.
- **Time is not proportional to the number of amplitudes over a large change of size.** The cost per amplitude per product rises when the vector and the stored diagonals outgrow the per-core cache. Measure the large grid, do not scale from the small one.
- **Exact archive size without a run.** `np.savez` into `io.BytesIO` with zero arrays of `schema.expected_shapes` gives the byte count of a written archive exactly. Each character of an ID string is four bytes.
- **Keep the checkout clean from scratch probes.** `sys.dont_write_bytecode = True` before importing the experiment's modules, and `-p no:cacheprovider` for pytest in scratch copies.

## Additions from a much larger box (2026-12-14)

- **The drive can change the degree after all.** On the largest box of that study the tilt at the far corner exceeded the deepest well by enough to push the driven shifted norm past a step of `_theta`, so driven intervals took one more product than free ones, in both sectors. The selection stayed deterministic. Check the driven and the free matrix separately on every new box, and expect the drive to enter the cost as extra products times driven intervals.
- **Check memory before a large case.** The evolution is `(K + 1) * G**N * 16` bytes and sets the peak. Compare it with `free -g` first. The admission's sparse factorisation is the peak of the ground-state phase and stays well below it.
- **Run a multi-minute case alone, in the background, and wait for the notification.** Finish code, tests and mutation copies first, so nothing else is on the machine while it is timed. Do the remaining short cases afterwards, one process at a time.
- **Past the last-level cache the cost per amplitude keeps rising.** When the stored diagonals no longer fit, time grows well beyond the ratio of amplitudes. A short probe scaled by interval count predicted the full run to about a tenth.

## Added 2026-12-19 (E003)

- To bracket the cost of a refined step, scale between "time grows with the number of matrix-vector products" (SciPy's Taylor degree and scaling count, computed from the matrices alone) and "time grows with the number of intervals".
