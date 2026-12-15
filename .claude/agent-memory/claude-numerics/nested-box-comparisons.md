---
name: nested-box-comparisons
description: Comparing one system in nested boxes with hard walls - the difference field and its source, exact relations and which of them are tautologies, the square-root law for returned amplitude, certifying a reference box with a larger one, and which hand estimates held
metadata:
  type: reference
---

# Comparing nested boxes, and certifying a reference box

Entries of 2026-12-14 and 2026-12-15. Methods only. Box a inside box b, same spacing, a's grid the central block of b's. D is the L1 distance of the zero-extended densities over 2N.

## The one picture that gives everything

The difference of the two states on the grid of a obeys a's own Schrödinger equation with a source: the hop times b's amplitude at a's wall point, on a's edge site. From it:

- **Causality.** Nothing differs before amplitude reaches a's wall. The lattice's largest group velocity is 1/dx for the three-point stencil, with an Airy tail a few sites wide. Give the frames before which no departure is possible and check them: a drive error on one grid shows up as a departure that is too early only if it beats this limit, so the guard is weak and an independent density is still needed.
- **A rigorous ceiling** on D from the larger run alone (one electron): the norm of the difference grows at most like the hop times the wall amplitude. Linear in amplitude, so loose by two orders, but it never fails.
- **The square root.** |n_a - n_b| integrated is at most the norm of the difference times the sum of the norms (Cauchy-Schwarz). Returned amplitude interferes with the bound amplitude, so D goes like the square root of the returned mass. A bound linear in returned mass is not a bound.

## Exact relations, and which test nothing

- D = inside part + (mass of b outside a)/(2N). So D depends on the outside only through its total mass.
- D >= outside mass/N - |N_a - N_b|/(2N), and the triangle inequality in all three orderings. Both hold for any arrays. They test the comparison code, never a trajectory. Say so, and predict that a wrong trajectory passes them.
- For a reference R checked by a larger box C on the grid of a: |D_aR - D_aC| <= rho + |net mass difference inside a|/(2N) + |N_R - N_C|/(2N) <= 2 rho + slack, with rho the distance of R and C restricted to a's grid. Also true for any arrays. The factor 2 is attained on squeezed grids.
- Nested sums of non-negative terms are ordered only to one ulp of the summation.
- A wall of the smaller box is a grid point of the larger one. A comparison `|x| > wall` then depends on the rounding of half-integer times dx: work it out by hand, and define masses by index.

## A net current cannot certify anything

The stored link flux is a net current. A returning wave under a stronger outgoing one never shows as inward (threshold one third in amplitude for speeds 1:3), and two outgoing trains of different speed show inward flux with no reflection. Check both with a larger box before trusting an "inward mass". The mass beyond a surface falling is sufficient for a return and not necessary.

## Certifying with a larger box

- Before the larger box's own round trip at the largest group velocity, the restricted distance is the reference's error, exactly.
- After it, bound the larger box by the mass able to return. A ballistic argument ("it must be beyond radius r at time t") needs the emission time as well as the emission place: a pulse emits at both edges. The speed limit alone gives a radius that needs neither assumption: path still to travel <= speed limit times time left.
- A "largest over the run" at a far radius mixes in slow components that can never return. Read the far mass at one time, before first wall contact.
- When a rule takes the earliest time over several systems and each time carries a bracket, the bracket of the result is the earliest lower end and the earliest upper end over the systems, not the limiting system's own bracket.
- For one electron a box too large to be reached and returned from is cheap in a tridiagonal spectral route. Use it to measure the certifier itself.

## How the hand predictions fared

- Reliable: exact relations, kinematic times, ordering of crossings, ratios of crossing times between walls (linear in wall distance), which sector and family departs first, the square-root law, maxima within stated ranges.
- Unreliable: anything set by the fast tail of an emitted spectrum. My sizes for the reference's own error were high by more than an order and my times early by several units. Give those two orders of range.
- Wrong: an "early regime" in which D is just the mass beyond the wall. A growing front interferes with its own reflection, and the fast precursor is back on the bound density before the mass is measurable. Predict only the exact floor there.
- A tilt on a near-harmonic well emits little; a narrow bump or a change of depth emits more. Check which drive is the most demanding before a study settles on one.
