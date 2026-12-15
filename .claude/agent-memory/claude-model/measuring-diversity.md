---
name: measuring-diversity
description: Methods and traps for measuring how much distinct physics a set of density trajectories holds - singular modes, Gram and covariance routes for example vectors, linear-response checks, leave-one-out spans, and how to test such measures
metadata:
  type: reference
---

# Measuring the diversity of trajectories on reduced arrays

2026-12-14, first task that measured a dataset instead of a forecast. NumPy 2.4.6, one BLAS thread. Everything here was run unless marked. Methods and traps only. Related: [[testing-forecast-code]], [[pitfalls]], [[design-arithmetic]].

## Measures that worked

- **Modes of a response.** SVD of `dn = n - n[0]` with frames as rows. Report the number of modes at two weight thresholds and the participation ratio `(sum s^2)^2 / sum s^4`. A share of 99 % of the squared weight is a 10 % error in the L2 norm and 99.99 % is 1 %, which is the easier way to say what a threshold means.
- **Independent examples.** Lay the input frames and target frames of each stride-one start end to end (with n0 subtracted) and take the Gram matrix of those vectors. Its participation ratio and its mode counts say how many linearly independent examples a trajectory holds. Build the vectors with the shared window builder and its target function, never by slicing.
- **Pooling across trajectories.** A Gram matrix cannot be added to another. The covariance `E^T E / |E|_F^2` can, has the same nonzero eigenvalues, and gives each trajectory one unit of weight. Sum it over a family or a sector and take `eigvalsh`.
- **Leave-one-out span.** Project one family's pooled response on the r leading right singular vectors of all the others. Form the residual and square it. `1 - captured` loses a small share to cancellation. Report the same share for the basis's own samples beside it, since a held-out share only means something against the in-sample one.
- **Linear-response checks as data diagnostics.** (a) Responses to a drive and its negative: `sum |a + b| / sum |a - b|` is zero in linear response and grows in proportion to the kick strength, which is itself a sanity check. (b) A drive that is another drive minus its own delayed copy: the response must be the same difference of responses. Read the delay from the drive arrays and verify the relation between the two drive arrays before comparing densities, or the formula is applied to drives it does not cover.
- **A free cross-check.** `sum |n[t+1] - n[t]| / sum |n[t] - n[0]|` is exactly the copy baseline's one-step relative error over the whole trajectory. Computing it both ways ties a new measure to the scoring code. They agreed to the last digit.

## Traps

- **A window short against the period makes one direction dominate.** If the frames of an example span a small part of an oscillation, every example is mostly "the current displacement, repeated", and the participation ratio sits near one whatever happens later. That is a true statement about the examples and a harsh headline. Give the thresholded mode counts beside it and say which error level each corresponds to.
- **Thresholded counts are shares of weight, not ranks.** Adding an exact copy of a family leaves the span unchanged and can still change a count, because the copied family now weighs double. Compare "all but one" with the set that never had it. A difference of one or two modes between two pooled sets is not evidence of anything.
- **Singular vectors beyond the rank are arbitrary.** A test that projects on mode r + 1 of a rank-r basis has no defined answer.
- **"Must not see itself" faults need a target that would win.** If the family under test is left in its own basis, nothing changes unless that family's shape would become a leading mode. Design the toy so that it would (more trajectories on the new shape than the others have on any one shape), or the fault survives. Same for a drive held out inside a family.
- **`(n0 + dn) - n0` is not `dn`.** It rounds, and it rounds differently for `-dn`. A toy that is exactly antisymmetric before the round trip gives 1e-17, not zero, after it.
- **Memory.** One covariance of a 16-frame example on 128 points is 2,048 squared values, 33.5 MB. A scratch probe that kept one per trajectory for 144 trajectories held 4.8 GB. Accumulate by family, count, add to the sector total and discard. Two passes over the families give the leave-one-out counts with three matrices in memory.
- **Class is not in an archive.** The trajectory files carry family, sector and drive. The class of a family is in the manifest's recipe, so a summary by class needs it passed in.
- **Driven is a property of the drive array.** Read it from `u`, not from the drive label, and test with a trajectory whose label and array disagree.

## Cost

- 168 trajectories of 641 frames on 128 points, one thread: about 67 s for everything. The per-trajectory Gram matrices (633 squared, from vectors of 2,048) and the 50 eigendecompositions of 2,048 squared (0.45 s each) dominate. The 24 SVDs of 42,000 by 128 for the leave-one-out spans are a few seconds together.
- A planted-fault run of 99 faults over two modules took 80 s. Six survived the first test file. Each survivor was a missing test, not an equivalent fault.

## Reading the result

- A linear span says nothing about whether the map from history to future differs between systems. Two families can share every shape and still have different frequencies. State that beside any novelty number.
- A count that saturates as families are added shows that the shapes are shared within the range that was sampled. It cannot show what a wider sampling law would add.
