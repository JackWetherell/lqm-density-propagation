---
name: blindness-and-evidence-pitfalls
description: Reading order that keeps a review blind, how to freeze predictions, what a residual table can and cannot prove
metadata:
  type: reference
---

# Staying blind, and reading evidence

Entry of 2026-12-13.

## Reading order that worked

1. Definition, handbook, then the brief named in the task.
2. Hand predictions written to scratch.
3. Freeze: `sha256sum predictions.md > predictions.sha256` and `date -u`. Never edit the file again. Score it in a separate file.
4. Independent calculation, with its outputs hashed the same way.
5. Only then the mailbox, the state file and the results.

Hand predictions and computed values are scored separately. The hash is what lets the lead see that the first set was not adjusted.

## Places that carry results

Leave these closed until the freeze: `STATE.md`, the root `README.md`, an experiment's report, residual table and plots, its test files (they embed expected values), `runs/`, commit messages in `git log`, mailbox threads, and the other agents' notebooks under `.claude/agent-memory/` (some map the implementation).

The project `CLAUDE.md` and the handbook's "Every task" list tell every agent to read the state file and the mailbox first. In this role, defer both until the freeze and say so in the return.

A brief can itself point at a result-bearing file for a command. Ask the lead for the command instead.

## Second-hand summaries

A sentence about an earlier experiment in a definition or task can be wrong in detail. I once read a described fault as real when it was a planted control, and wrote the wrong belief into my predictions. Treat such sentences as hearsay, record them as a blindness caveat, and do not predict from them.

## What a residual table can prove

- Fixed-decimal columns cap the agreement you can claim at half the last printed digit. State the cap beside the agreement.
- Agreement of scalars (moments, distances from the initial state) does not bound the distance between arrays. Ask for the arrays.
- Check which density the table was built from, and whether anything on the path renormalises.
- Read the label of each planted error against what was actually changed. "Early", "late", "short" and "long" are easy to confuse, and they give different sizes.
