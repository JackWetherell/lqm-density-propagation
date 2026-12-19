---
name: tilts-boxes-and-interference
description: Reasoning about a linear tilt in boxes of different size, why a small escaped wave moves the density at first order, and pitfalls of nested grids (2026-12-14)
metadata:
  type: reference
---

# Tilts, boxes and interference

Written 2026-12-14 after a task that compared one system in boxes of several sizes. Methods and pitfalls only.

## A tilt is a uniform hopping phase

- On a lattice with hard walls, `i d(psi)/dt = (T + v + F(t) x) psi` and `phi = exp(i chi(t) x) psi` with `chi' = F` give `i d(phi)/dt = (T_chi + v) phi`. `T_chi` is the kinetic matrix with hoppings multiplied by `exp(-i chi dx)` above the diagonal and its conjugate below. Diagonal terms, the interaction included, commute with the transformation. The density is unchanged.
- Consequence: the value of `F x` at a far wall has no local meaning. Two boxes with the same formula for the tilt differ only in where the lattice stops.
- **Check that ran.** A dense one-electron lattice of two dozen points: length gauge with one exact exponential per interval, against the velocity gauge with M exponential-midpoint substeps per interval. The density difference fell by four for every doubling of M. Reversing the sign of the phase gave a difference as large as the response, so the check can tell.

## Static-field ionisation estimates

- Compare `F * wall` with the binding energy: the lowest energy below zero for one electron, and the one-electron ground energy minus the two-electron one for two. A tunnel exit exists inside the box only when `F * wall` exceeds it.
- The triangular-barrier exponent is `2 (2 I)^(3/2) / (3 F)`. Compare the barrier time, exit distance over `sqrt(2 I)`, with the pulse length before using a static picture at all. A pulse much shorter than that is a kick of momentum `F * duration`, the same everywhere.

## A pitfall I walked into: D is first order in a small amplitude

- I predicted the effect of a change that acts only on escaped electrons from the escaped mass, and was wrong by orders of magnitude.
- A wave of squared norm mu that later overlaps the main density changes the density through the cross term, so the distance D moves by up to about `sqrt(mu)` times the phase imprinted on it, and not by mu. The bound from Cauchy and Schwarz is D at most the norm of the difference of the two states.
- The difference of two states that evolve under the same Hamiltonian afterwards keeps its norm, while D between their densities can grow as that difference spreads into the region where the main state is large. D can therefore keep rising long after the cause has ended.
- Estimate with amplitudes, then measure.

## A diagnostic drive without touching the recipes

- `solver_idea.trajectory` takes any drive array of the right shape. A one-off drive, for example the tilt held constant beyond a radius, needs no recipe and must not be stored as a trajectory.
- Compare its density in RAM with the reduced archive of the standard run, loaded with `allow_pickle=False`, and let only scalars leave the process.

## Nested grids

- Grids built as `(i - (G - 1) / 2) * dx` are bitwise equal on their common central block, because the half-integers are exact. Potentials and drives evaluated from the same formulas on them are then bitwise equal there too.
- The wall of the smaller grid is a site of the larger one. Selecting "inside the smaller box" by `abs(x) < wall + dx / 2` picks up those two wall sites. Select by index block.
- A comparison such as `abs(x) > wall` is decided by rounding at that site. On one wall the site came out equal to the literal and was left out, on two others it came out one unit in the last place above and was counted. A "mass beyond the wall" computed that way is not the same quantity from wall to wall. Use the index block, or a stated tolerance.

## Added 2026-12-19 (E003)

- Times `k * h` agree bit for bit at common times when h is a base step divided by a power of two. Counting time in integer ticks of the finest step makes switch comparisons exact, so refining h cannot move a switch by a row.
