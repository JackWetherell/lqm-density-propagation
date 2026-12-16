---
name: window-compatibility-checks
description: Checking a stored dataset against a multi-frame training scheme through the existing window builder - alignment from the first moment, a sealed split by structure, and traps of slices, mutation harnesses and random splits
metadata:
  type: reference
---

# Checking a dataset against a training scheme

Entry of 2026-12-16, from the worker's return, written here by the lead. Methods, costs and pitfalls only. Related: [[windows-and-alignment]], [[pitfalls]], [[repeats-by-content]].

## Alignment from stored data

- Use the fourth difference of the first moment and fit one amplitude to the pattern the drive's slopes predict, (F[j] - F[j-1] - F[j-2] + F[j-3]) / 2. Thresholding rows fails when two switches are two rows apart, and the third difference has several times less contrast.
- Fit the amplitude instead of assuming -N dt^2: a coarse lattice does not give the continuum force.
- Two drives that first differ at row q must part in the density at frame q + 1. This is an alignment check from solver data that needs no force model.
- A drive that scales the static potential exerts no net force on a ground state, so it cannot be aligned through the first moment.
- Check future independence at every start with one poisoned copy restored row by row, not a copy per start.
- Write each check as a function of one trajectory's arrays that takes the builder as an argument. The same check then runs on the real builder and on a one-fault copy of it.

## A sealed split

- Make the seal structural: an object for a sealed archive that raises on any field but the IDs, the grid, the times and the drive.
- A verdict of "incomplete" when a check did not run and none failed, so that a run of sealed families alone is not a pass.

## Pitfalls

- A slice past the end returns fewer rows silently, where the pipeline's own target function raises.
- A mutation harness on a copy outside Git kills by fixture error. Make the copy a scratch repository and run the unmutated copy first.
- A random 12-of-80 split leaves some held-out extremes outside the training range. Compute it and never assume it.
- Scratch under /tmp is lost on a restart.

## Cost

- Per trajectory at 128 of 408 points and 640 intervals, one thread: the full set of checks about 65 ms, content repeats about 45 ms, the sealed path 26 ms.
