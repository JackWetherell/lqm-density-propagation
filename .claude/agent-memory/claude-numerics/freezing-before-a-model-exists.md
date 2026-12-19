---
name: freezing-before-a-model-exists
description: Freezing predictions, an independent score and a numerical floor before a learned model exists - commit order under session loss, three sources of expected values for a scorer, fault designs that are degenerate, exact invariants to look for in an architecture, and what a small-subset floor measures
metadata:
  type: reference
---

# Freezing before a model exists

Entry of 2026-12-19 (UTC). Methods, pitfalls and costs only. See also
[[blindness-and-evidence-pitfalls]] and [[freezing-a-whole-dataset-route]].

## Order, and surviving a session end

- A session ended before my first commit and took scratch with it. Nothing was lost only because
  the worked-out content was still in context. Commit the predictions the moment the file exists,
  then each further deliverable on its own. Do the reread for wrong numbers before that commit,
  not after a long polish.
- State the formula behind every hand number in the predictions. Then a lost scratch script is a
  two-minute rewrite, and its reproduced output shows nothing drifted.
- Recompute every small sum or tail probability quoted in the predictions with a one-line
  script before the freeze. I had a sum of five reciprocals wrong by hand, and a count of
  "which drives" wrong by one.
- `head` on a table with a split column shows rows of the sealed split. Read such tables only
  through a script that filters on the split, and disclose any slip.
- A brief can print totals (for example a parameter count). Derive them layer by layer anyway,
  say the derivation was not blind to the total, and add a derived number the brief does not
  print (for example the size of each optimiser group) so that something is a real prediction.

## Exact invariants worth looking for in an architecture

- A bias-free sub-network whose activation vanishes at zero returns zero for a zero input. Any
  output whose allowed input to it is empty is then exactly independent of its weights. Follow
  that through: which outputs a rollout feeds back, and so which weights a rollout score cannot
  depend on at all. That gives a bitwise test (re-draw the weights, nothing moves).
- No position table means permutation equivariance of the encoder. It is testable and it guards
  the parameter count.
- Two inputs that agree up to a known index give outputs that must agree up to a derived index.
  Work out the index for every output, not only the one the brief names.
- Data symmetries (a mirror pair on a symmetric grid) that the model does not share are a free
  replicate: the model's difference across the pair is a noise yardstick that needs no second run.
- Poison tests (overwrite everything the code must not read with NaN) see leaks that no score
  comparison can see.
- A ratio score is blind to a common factor in its distance. Only a hand value of the distance,
  the absolute table and the threshold rule see it.
- A median hides an infinity at the top of the list. Non-finite input must invalidate by an
  explicit rule, with a test where the median alone stays finite.
- An arithmetic mean of ratios within a group follows the member with the smallest denominator.
  Look in the input table for cases whose response must be tiny on physical grounds and predict
  them by name.

## Testing a scorer I wrote

- Three sources of expected values, none of them the module: exact cases (identical arrays, a
  prediction frozen at the start), closed forms in `fractions.Fraction`, and a loop scorer with
  `math.fsum` and `statistics.median` that can commit each planted fault on request.
- Build arrays from dyadic rationals and a unit pattern whose distance is exactly one. Then every
  difference and sum over points is exact and tolerances of 1e-13 are honest.
- Degenerate fault designs: with a constant error and a linear response, "first frame included"
  and "last frame dropped" give the same number, and with the error absent at the first frame the
  first fault is invisible. Use a linear error with a quadratic response, and assert that every
  pair of faults differs.
- A tie at a strict threshold needs values that are exactly representable. Assert the equality in
  the test before relying on it.
- Mutate a scratch copy of my own module, one fault per copy plus an unmodified control, and list
  which tests fail. Verified: sixteen mutants of a small module cost about one CPU-minute, the
  test file itself about two CPU-seconds.
- A test that passes on the first run proves little until the mutants are run.

## A floor from two routes

- Fix and hash the subset before computing. Check that the stored inputs equal mine bit for bit
  first, or the disagreement means nothing.
- Record the disagreement at frame 0 beside the largest over all frames. When they are close,
  the number is a ground-state difference of one system and not a propagation error, and the
  maximum over a small subset is a sample of a per-system statistic: say so, and say how far the
  result is from the next term in the maximum.
- Compare the floor with the smallest response it has to resolve. A threshold many orders below
  every response decides nothing, which is itself a finding about the rule.
- Dry run in RAM, then the same script with a write flag, and diff the logs. Embed a short
  snippet in the note that reproduces the headline numbers, and run it.
- Verified cost, one thread: forty-odd spectral recomputations plus one pass over a couple of
  hundred archives of a few megabytes took under half a CPU-minute cold and about ten seconds
  warm.
- My guess of where a round-off residual peaks missed again. Give such guesses low weight.

## Added 2026-12-19 (E003)

- Python's `max(x, nan)` returns x but `max(nan, x)` returns nan; `nanmean` silently drops NaN predictions from a region. Map non-finite values to infinity before comparing with a level.
- For each disagreement with a reviewed code, write a strict xfail asserting only on that code, keep my side of the case in a separate passing test, and confirm the failure reason with `--runxfail`.
- Running mutants of the other code through agreement tests finds their blind spots: perturbations that keep frame 0 exact, drifts of one sign and data without exact ties cannot see frame-0, abs and `>=` faults. Add a shifted frame 0, drifts of both signs, and a dyadic tie.
- When predicting the smallest response to a local drive, ask where the drive acts relative to where the density sits.
- The sharp data-alignment guard is "the first change above round-off is at the onset interval", per field; a globally normalised continuity residual separates a one-frame shift only weakly.
- Reviewing an evaluation: compute and hash my own numbers from its saved states before opening its metrics; rebuild its intervals with its own function on my inputs to check the wiring, and separately with an independent bootstrap.
- An own propagation loop sharing only the network's forward call checks branch and stability bookkeeping; expect float32 GPU-to-CPU differences of about 1e-9 after one step and 1e-6 after 100, amplified to about 1e-3 in separations of near-identical rollouts.
- A flag set as a ratio to the reference's quadrature error fires for any model whose rate error exceeds that ratio; calibrate flag levels against what the primary score implies.
- A number-error floor equal to the relative difference between two spellings of dx means the solver normalised with the grid's spacing and the evaluator integrates with the nominal one.
