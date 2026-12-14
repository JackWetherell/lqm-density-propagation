---
name: blindness-and-evidence-pitfalls
description: Reading order that keeps a review blind, how to freeze predictions and outputs (file hash or commit in an own worktree), what a residual table can and cannot prove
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
- A zip archive written by `numpy.savez` carries timestamps (read, not verified), so compare a regenerated archive by array equality and use the file hash only for the frozen file itself.
- The run directory is written once. Do a dry run that computes everything in RAM and prints the candidate-free checks, read it, then run the same script with a write flag and diff the two logs.

## Second-hand summaries

A sentence about an earlier experiment in a definition or task can be wrong in detail. I once read a described fault as real when it was a planted control, and wrote the wrong belief into my predictions. Treat such sentences as hearsay, record them as a blindness caveat, and do not predict from them.

A task may tell me which kernels the candidate uses. That is needed to choose a different route and carries no expected value, but say in the return that the kernel list is as described and not as read.

## What a residual table can prove

- Fixed-decimal columns cap the agreement you can claim at half the last printed digit. State the cap beside the agreement.
- Agreement of scalars (moments, distances from the initial state) does not bound the distance between arrays. Ask for the arrays.
- Check which density the table was built from, and whether anything on the path renormalises.
- Read the label of each planted error against what was actually changed. "Early", "late", "short" and "long" are easy to confuse, and they give different sizes.

## What an acceptance table tends to leave unread

Stored diagnostics that no check reads (currents, energy components, pair probabilities) can be wrong while every density check passes. Guards from stored data: recompute moments from the density, lattice continuity for the current, work-energy for the energy sum, norm² against the integrated density. A two-body quantity has no guard from stored one-body data, so compute it in the independent route and freeze it with the densities.
