---
name: freezing-a-whole-dataset-route
description: Freezing an independent route for every trajectory of a table-driven dataset before it is generated - order of commits, hand estimates that respect a test split, surviving a session restart, cost of the one-electron spectral route per family, and test ideas that worked
metadata:
  type: reference
---

# Freezing a route for a whole table-driven dataset

Entry of 2026-12-16 (UTC). Methods, costs and pitfalls only.

## Order that worked

1. Predictions, committed alone. Then module and tests. Then the list of output hashes, with the source blobs (`git hash-object`), the hash of the list and the hash of my sealed measures in the commit message.
2. Hand estimates over a table of inputs: a scratch script that evaluates closed forms and one-dimensional quadratures, solves no eigenproblem, and **skips rows of the test split when it reads the table**. State each formula in the predictions so the second part can recompute every hand number from the table alone. Then the predictions need no per-family table.
3. Reread the predictions for drafting leftovers before the commit. I had left a "no:" correction and a half-rewritten range inside two table cells and caught them only on the reread.

## A session can end mid-task, and scratch can vanish with it

- Verified: after a restart the whole scratch directory was gone (scripts, logs, a run in progress). The worktree kept its commit and its uncommitted files.
- So: commit each freeze as soon as it exists. Keep scratch scripts short enough to recreate. Run anything over a minute in the background with a progress line, and write its outputs only at the end so a partial file can never be mistaken for a finished one.
- After an interruption, first look for a surviving process and for outputs, and compare the frozen file's hash with the commit. Only then rerun. Count the interrupted run against the compute allowance at its full cost.
- A sealed file in scratch may not survive. Its hash in a commit message lets a deterministic recomputation be verified later, so say in the return that it can be rebuilt.

## Tests that carried weight

- A table reader is new code even when the propagator is frozen. Restate a few rows by hand in the test, rebuild x, v0 and u with `math.exp` point by point, and compare. With `pytest -x` this one test killed most builder mutants first.
- Build the same inputs through the earlier frozen builders by pointing the new module at a small table holding the earlier families. Bitwise equality ties the new builder to the old ones.
- The exact lattice quartic coefficient of [[derive-first-method]] (item 13) verified numerically on three potentials: with it the first driven sample of a tilt is predicted to order dt⁴, so the test resolves the stencil term and the quartic term separately. Assert that both terms are well above the tolerance, or the test is slack.
- Corruptions in two variants each: stored and used arrays both wrong (the input comparison fires first), and used only (the density comparison alone fires). Predict the first failing sample from the first differing row: a row k is felt at sample k + 1.
- One lattice step of a drive amplitude may stay under a density limit at the first driven sample and cross it a sample or two later. Assert a small window, not sample 1.
- Idea not yet tried: run the mutants again with the hand-input test deselected, to learn which physics guard would catch each builder fault on its own.

## Environment

- Verified: `TMPDIR=<scratch>/tmp` makes pytest's `tmp_path` land in scratch while the test command stays exactly as given (no `--basetemp`).
- Verified: an experiment directory may hold a `conftest.py` that is not mine; pytest loads it for my tests. I did not open it. Disclose it.

## Cost, one thread, about four hundred points and several hundred intervals

- Tridiagonal spectral route: a drive with two runs of identical rows about 0.15 CPU-seconds, four runs about 0.24, undriven about 0.12. Seven drives of one family about 1.3 CPU-seconds with diagnostics and reductions. A few thousand trajectories fit in minutes.
- Chebyshev stepping as a cross-check on the same grid: under 0.1 CPU-seconds a trajectory.
- A test file with about twenty real-grid trajectories and about a hundred corrupted propagations: about 30 CPU-seconds. Thirty mutants with `-x`: about 80 CPU-seconds in all.

## Scoring against the run (second part, 2026-12-16, from the return, written here by the lead)

- Quote every heredoc that carries Markdown (`<<'EOF'`), and grep the output for a backtick: an unquoted one runs the backticks as commands.
- One scoring pass that keeps verification for all families and physics for train and validation only keeps a test split sealed. Disclose that a verification worst case may sit in a test family.
- To reproduce a checker's headline to the last digit, use its own dx convention (x[1] - x[0], not the nominal spacing).
- Edits to tracked inputs (table, hash list, route) go in a scratch clone at the run revision, with the check run from the clone root.
- Ask of every comparison where its case list comes from. A list read from the checkout can be shortened.
- When predicting the checks a missing system fails, include any "every frozen case compared" count.
- Record the lead's branch head before and after a review: it can move while the review runs.
- Hand estimates that held: closed-form single-well frequency and amplitude, ranking by a barrier integral, ordering of drives. That did not: a one-well kinetic energy applied to double wells, wall-population ranges, a "still rising" claim, and where round-off residuals are largest.
