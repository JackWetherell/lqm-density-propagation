---
name: blindness-and-evidence-pitfalls
description: Reading order that keeps a review blind, how to freeze predictions and outputs (file hash or commit in an own worktree), how to plant corruptions on a real checker so one check alone fires, how to score my own predictions, what a residual table can and cannot prove
metadata:
  type: reference
---

# Staying blind, and reading evidence

Entries of 2026-12-13 and 2026-12-14.

## Reading order that worked

1. Definition, handbook, then the brief named in the task.
2. Hand predictions, with no computation at all.
3. Freeze. In scratch: `sha256sum predictions.md > predictions.sha256` and `date -u`. In an own worktree: commit that one file, and record the commit hash, the committer time in UTC and the file's SHA-256. Never edit the file again. Score it in a separate file.
4. Independent calculation, with its outputs hashed the same way.
5. Only then the mailbox, the state file and the results.

Hand predictions and computed values are scored separately. The hash is what lets the lead see that the first set was not adjusted. Reread the numbers in the predictions once against their own formulas before the freeze: a range that disagrees with its formula in the last digit is cheap to fix before and impossible after.

## Places that carry results

Leave these closed until the freeze: `STATE.md`, the root `README.md`, an experiment's report, residual table and plots, its test files (they embed expected values), `runs/`, commit messages in `git log`, mailbox threads, and the other agents' notebooks under `.claude/agent-memory/` (some map the implementation).

The project `CLAUDE.md` and the handbook's "Every task" list tell every agent to read the state file and the mailbox first. In this role, defer both until the freeze and say so in the return.

A brief can itself point at a result-bearing file for a command. Ask the lead for the command instead.

## An own worktree at a pre-implementation commit

- It removes the implementation, but not everything: the state file, earlier experiments' directories and other test files are still there. Blindness still needs care.
- Keep shell globs to my own files. A line-length or lint pass over `*.py` in the experiment directory also opens files I was told to leave alone, and `ls` of a neighbouring experiment shows the names of its report and plots. Neither showed me content, but both had to be disclosed in the return. List my files by name.
- Outputs are produced before the commit that freezes the code. Tie them together by writing `git hash-object` of each source file into the run record. The blobs in the freeze commit then match and anyone can check.
- Corrected 2026-12-14: an uncompressed `numpy.savez` archive is byte-deterministic. NumPy gives every member a fixed zip date, so the same arrays under the same keys give the same file hash on the same machine (verified: a checker's recomputed archives reproduced my frozen hashes). I had written the opposite here from memory without checking. A regenerated archive can be compared by hash on one machine, and by array equality across machines or BLAS builds.
- The run directory is written once. Do a dry run that computes everything in RAM and prints the candidate-free checks, read it, then run the same script with a write flag and diff the two logs.

## Second-hand summaries

A sentence about an earlier experiment in a definition or task can be wrong in detail. I once read a described fault as real when it was a planted control, and wrote the wrong belief into my predictions. Treat such sentences as hearsay, record them as a blindness caveat, and do not predict from them.

A task may tell me which kernels the candidate uses. That is needed to choose a different route and carries no expected value, but say in the return that the kernel list is as described and not as read.

## What a residual table can prove

- Fixed-decimal columns cap the agreement you can claim at half the last printed digit. State the cap beside the agreement.
- Agreement of scalars (moments, distances from the initial state) does not bound the distance between arrays. Ask for the arrays.
- Check which density the table was built from, and whether anything on the path renormalises.
- Read the label of each planted error against what was actually changed. "Early", "late", "short" and "long" are easy to confuse, and they give different sizes.

## Planting corruptions on a real checker (entry of 2026-12-14)

- Write the expected failing checks for every corruption to a file and hash it before the first check runs. Then the corruption table is itself a set of scored predictions.
- Copy the run without its `checks/` directory, one copy per corruption, and keep the run ID as the directory name. Change reduced fields with NumPy and rewrite the archive with the same keys and dtypes. A rewritten archive fails any manifest check: say so once and read the other checks.
- Always include an unmodified control. It must reproduce the official check value for value.
- To make one check alone fire, pick a case that takes part in no pair check (reflection, uniform shift, stationarity) and has no second reference route. Otherwise two or three checks fire together and none is shown to do the work.
- Change one field alone to learn which array a check reads: the density only, or the stored first moment only.
- Sizing tricks. For N electrons a uniform norm loss gives a number error N times the norm error, so a loss between limit/N and the limit trips the number check alone. A density kept at N with a scaled squared norm trips the norm check alone. Moving δ between two grid points of one frame gives D = dx·δ/N exactly and leaves the particle number alone, so a pair just above and just below the limit is easy.
- A stand-in for a forbidden file is random numbers. Never a state.
- Read the checker for rows without a limit. A row that only records cannot fail, so a corruption visible only there passes the verdict. That is a finding, not a pass.
- Check which reference the checker uses (recomputed or frozen), whether a hash mismatch can fail the verdict, and whether stage-specific input checks are applied in the stage under review.
- The head can move while I review. Read the checker's code SHA from each outcome and diff it against the measurement commit for the files that matter.
- Think through my own detectors when predicting a planted fault. A signed edge finder under a sign-reversed response reports both edges far away: the two edges exchange roles. I predicted "edges unchanged" and missed.
- Build the scorecard's counts and tables by script from the measured JSON. Hand-copied numbers drift.

## Scoring my own predictions

- State the rule for round-off floor ranges before counting. I count a floor range as held when the measured value is at or below its upper end, and list separately where it fell below the lower end (my estimate was pessimistic).
- A prediction that needs a counterfactual the candidate never ran (no interaction, reversed time) is "not testable" against the candidate, even when my own route demonstrates it. Say where it was demonstrated.
- A loose phrase scores as written. "To the same accuracy" at twice the elapsed time was a miss, because the correction grows as the square of the time.

## A second look after the checker changes (entry of 2026-12-14)

- First establish what did not change, by hash and by diff over the commit range: the run's archives against the manifest, my frozen outputs against their hash lists, my own code, and every module a check runs. Then carry over only results that rest on those. Say which results were carried over and which were re-run. Re-running my own comparison costs seconds and is better than carrying it.
- Compare the old and the new outcome by keyed rows (check, case, frame), field by field, not by counts. Report rows that are new, rows that vanished and rows that differ. Faults that re-solve with an unseeded routine differ in the last digits between two checks: expected, and worth one line.
- A repeated corruption is a regression test, not a prediction. Its outcome is known. Say so in the disclosures, and keep "blind" for what was frozen before any result. Only corruptions aimed at the new code are predicted from reading.
- To show that a new row can fail, build the checker's blocks in RAM from an edited copy of the record. It takes a second and writes nothing. Keep full checks for the faults the fix names.
- For a fix of the kind "a damaged file no longer stops the check", plant two files: one that cannot be opened, and one that opens but lacks a required member. They take different paths (missing evidence with all other rows kept, against a caught error with no rows).
- For a rule of the kind "which check counts as evidence", test each clause, and then test what the rule does not watch: a record file the verdict was computed from, files added to the tree afterwards, dirty-tree flags. Predict "still accepted" in writing before the call.
- Other agents may edit the checkout while my checks run. The checker then records a dirty tree in my scratch outcomes. Record `git status` before and after, and diff the modules the check imports against the reviewed commit.
- Confirm with the consumer's own loader that a new scorecard is the one it will pick, read-only.
- Disk: each copy with its check costs about twice the run size, and copies that keep earlier checks cost more. Thirty copies came to under 2 GB.

## What an acceptance table tends to leave unread

Stored diagnostics that no check reads (currents, energy components, pair probabilities) can be wrong while every density check passes. Guards from stored data: recompute moments from the density, lattice continuity for the current, work-energy for the energy sum, norm² against the integrated density. A two-body quantity has no guard from stored one-body data, so compute it in the independent route and freeze it with the densities.

## Entries of 2026-12-15

**Blindness.**
- A protocol's own "why now" paragraph and its list of planned plots can carry qualitative results. Record them at the top of the predictions and say the review was not blind on those points.
- Even a grep for import lines in a file that is not mine has to be disclosed. Keep every command to my own files until the freeze.
- When the implementer is still writing, keep my own measured values out of the return and say so. Print only round-off floors and residuals of exact relations.
- Run the line-length and unused-import checks before the output run, or choose afterwards between the lint and the tie of outputs to a source blob.
- A rule frozen on a projection should say what happens if the measurement disagrees.
- Put a non-triviality guard in every test of an inequality: both sides well above round-off, and the bound nearly attained somewhere. Mine caught a vacuous test.
- After a tables-only or comment-only change: compare the syntax trees, then let one full recomputation reproduce the frozen hash list. An unmodified control check does both jobs at once.

**Recomputing what a report rests on.**
- Recompute every reported number from the stored archives with my own code and compare frame indices, not rounded times. State the cap a printed table sets (ten digits give 5e-10 relative).
- Derived numbers computed in a readout (crossings, brackets, lapses, a decision rule) usually have no check. Call the functions with doctored inputs: a certificate that lapses early, one that is missing, a lapse in the crossing frame.
- Compare stored diagnostics that no check reads (a flux, a far-field mass) directly with my own route.

**Planting on a multi-system checker.**
- Corruptions in different (family, sector) systems, or at run level, do not interact. Several can share one full check, attributed by the case of the failing rows. Write that attribution into the expectations.
- For a content check to do the work, keep the manifest honest: point the manifest row and the run record at the rewritten archive.
- Read the evidence rule first. A stale-evidence rule can refuse a whole prerequisite run before the specific archive check is reached, and everything that depended on it turns up missing.
- A family filter on a full copy fails coverage by construction. Expect it.
- A placeholder for missing evidence may be built as mandatory under the ID of a measurement, which then shows among the failures.
- Tests in RAM cost seconds: build the per-system dictionary of loaded trajectories from the run loaders and call the block builders on changed copies.
- Size a corruption in RAM on the real arrays before hashing the expectation, and say so.

## Entry of 2026-12-15: freezing before the implementation exists

- **Order that worked.** Predictions with the compute rule, commit. Module and tests, commit. Outputs, hash list, commit. The rule's timing sample is taken after the first commit and through the public entry point.
- **Seal my own measures.** Once my densities exist I can compute the study's own quantities. Write them to scratch as one JSON of scalars and one uncompressed archive of series, print only round-off floors and residuals of exact relations, put the two hashes in the commit message of the output freeze, and do not read the files until the candidate's run exists. The return then carries derived concerns only, and the rule of the protocol stays fixed before anything was measured by anyone who can change it.
- Time full trajectories for a compute rule, one per class. The driven cases cost no more than the undriven ones in the stepping route, so a multiplier above one was only margin.
- Even the head of a fixture file, opened to see how tables are shrunk, has to be disclosed. It carried sizes and no values.
- A test of positivity of a Gaussian drive fails on its own underflow far from the centre. Test non-negativity everywhere and strict positivity near the centre.
- When a foreground wait is moved to the background, a second wait started in the same breath is a duplicate. Wait for the notification.

## Entry of 2026-12-15: the second part, after the run exists

**Opening.** Before opening the run or my sealed files, write a short record in scratch: head and cleanliness of the checkout, that my frozen files are unchanged in it, the sealed hashes against the commit message, and what the task itself already told me. Hash the record.

**A checker that recomputes my references makes a full check expensive.** When the official check recorded every recomputed reference as equal to my committed hashes, serve the references from my frozen archives by replacing the module's `reference` in the process, and call the checker's own entry function. One check then costs seconds.

- Validate the wiring twice: an unmodified control whose records and stored summaries equal the official outcome value for value, and one corruption run through the real command whose failed checks and first failure equal the in-process result.
- One working copy, restored from the official run after every corruption, in place of one copy per corruption.
- Keep the manifest honest with the implementation's own build and write functions, and update the run record, so that only a content check can see the change. Plant one stale-manifest variant to show that row too.
- Write the expected failing checks twice: as frozen before the implementation existed, and again after reading the checker and before the first check. Hash the second. Score both.
- Missing evidence fails every check that needs the trajectory, not coverage alone. Predict the rows.

**Faults worth planting on a two-box comparison.**

- The larger box replaced by the smaller one extended with zeros (the measured distance reads zero), for one system and for a whole drive.
- The smaller box replaced by the central block of the larger one (the number check sees the missing mass).
- Opposite pair moves on both boxes, each under the limit and together over it, to isolate a between-boxes check from the per-trajectory ones.
- The same fault with my list of frozen cases cut, in RAM. It shows what a threshold of "at least one case compared" lets through.

**The reader.** Rebuild the report's metrics in one process on a copy holding the official outcome and table. Then ask, in writing, before each call:

- Is the decision still printed when the check failed?
- Does the reader parse values from a table printed to fewer digits than the level needs? Feed it a value just above the level as the writer would print it.
- What does it take from the outcome file alone, which nothing hashes?
- Which guard fires for a missing row: the recorded row count or the whole-series test?
- When my label and the report's differ, look for a tie first. A dictionary read back from sorted JSON breaks ties in another order than the code.

**Writing the scorecard.**

- Build it by script from the measured files. A patch script that asserts before it writes leaves the builder unchanged when one pattern fails: read its exit before regenerating.
- State what was found, and give a reason only after measuring it. I wrote a cause for a missed range, measured it, and it was wrong.
- A correction of my own earlier statement goes in the disclosures and in the text, in plain words.

## Added 2026-12-19 (E003)

- Commit tests before their first run. Record a missed frozen prediction as a strict xfail, never by loosening it, and label any test written after a result.
- A minimal tree per mutant, plus a run with the input-restating tests deselected, shows which physics guards are blind to a drive that is built wrongly but consistently.
- `git log --date=format-local` prints local time with a Z suffix unless `TZ=UTC` is set.
