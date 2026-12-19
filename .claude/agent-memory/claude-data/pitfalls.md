---
name: pitfalls
description: Reflection and families, duplicates that hashes miss, leak checks and split assignment, screens on manifest content, shared-checkout and task-boundary traps
metadata:
  type: reference
---

# Pitfalls

## 2026-12-13 · Reflection and families

- Reflect by reversing the grid axis, `n[..., ::-1]`. That is x → −x only when the grid is symmetric about zero. A `linspace` grid is symmetric to rounding and not bit for bit, so test `x + x[::-1]` against a tolerance, never with `==`.
- The exact symmetry is the joint reflection of v₀, u and n. A sign-flipped drive gives the mirror trajectory only when v₀ is itself mirror-symmetric and u is odd. For an asymmetric v₀ the mirror partner of (v₀, u) lives on the reflected potential, which is a different static system.
- Under "split by static system", drives related by sign, amplitude or timing on one system are already together. A family ID only does work across systems.
- n₀ is a content fingerprint of a static system at fixed interaction and particle number (Hohenberg and Kohn, proposal page 2). It is blind to a constant added to v₀, as it should be. Comparing n₀ and reversed n₀ across splits is a cheap leak test.

## 2026-12-13 · Duplicates that hashes miss

- Solver output is not bit-reproducible between runs (see the `claude-solver` definition). A regenerated copy of a system has a different file hash, so a hash-overlap test cannot see it. Only a content comparison with a tolerance can.
- A file that holds several systems would put one file hash into two splits. Write one array file per system, or hash per system.

## 2026-12-13 · Shared checkout

- Notebooks are tracked files. When another agent writes its notebook, `git status --porcelain` in the main checkout becomes non-empty until the lead commits, because untracked files count. The E000 adapter's provenance would record that as `code_dirty: true`. Run `git status --short` yourself before trusting "the tree is clean", and report which paths were dirty.
- `data/` does not exist until the first dataset is built. It is absent from worktrees and clones.
- 2026-12-13, second task. The lead committed and started importing my uncommitted modules while I was still writing them, and `HEAD` moved under me. Fix the public names, constants and the keys of every returned dict at the first write, and treat them as frozen from then on. Internal refactors are safe, renames are not.
- A task's "do not open" list covers read-only commands as well. Before a multi-file `grep`, check every path against it. I put one forbidden file into a grep to learn what a caller passed me. The command was refused, and I should not have written it. The interface in the task is the contract. If it leaves something open, say so in the return.
- Tests that plant stand-in forbidden files (complex arrays, pickles, signature bytes) leave them in pytest's temporary directories. A scratch audit run over those directories flags every one. Keep pytest's base directory out of the audited tree or remove it afterwards, and tell the lead that the suite does this by design.

## 2026-12-13 · Leak checks and split assignment

- Read the grid spacing from `x` and it is not bit for bit the nominal value. A distance that is "exactly one" by hand comes out one rounding step below. Compare with a tolerance.
- De-duplicating entries by system ID before a content comparison lets a second, different n₀ hide behind the first entry of that ID. Key the de-duplication on the ID together with a digest of the array.
- Densities on different grids cannot be compared point by point. Count the pairs that were skipped and report the number. A system that exists only on another grid is otherwise a silent pass.
- Never compare across particle numbers. The same shape at two electron counts is two systems, and the distance carries N in its normalisation.
- Keeping groups together while meeting exact split counts is a packing problem. First fit in permuted order treats a group like any other unit and distributes groups in proportion to the split sizes, but it can fail near the end when only single places are left. Placing all groups first never fails for a few small groups, and it sends every group to the first split, which is a bias. I kept first fit and made the failure an error for the brief to resolve.
- A key that identifies an analytic potential needs a canonical form: round the parameters, merge terms that coincide, drop terms of zero weight, sort, build the mirror image the same way and take whichever sorts first. Add 0.0 after rounding to remove a negative zero. `repr` of a rounded float is the short decimal text.
- Sorting IDs as strings puts "S10" before "S2". Say which order a seeded permutation is applied to, or another implementation cannot reproduce the assignment.

## 2026-12-13 · Screens on manifest content

- A screen on key names catches run-dependent fields (`started_utc`, `timings_s`, `hostname`), and it also hits data that happens to be used as a key. Upper-case IDs such as UTC or HOST and package names such as `host` are data. Match field names case-sensitively and exempt mappings whose keys are names of things.
- An absolute-path pattern has to leave "Ha/bohr", "1 / (1 + |x − y|)" and URLs alone. Requiring the path to begin a token, after white space, a quote or one of `= ( , ;`, did that.
- A second guard behind a first one (here `allow_nan=False` behind a finiteness check) cannot be killed by a mutation test. That is expected and worth a line in the return.
- A test helper that names a file from the payload's own ID raises on a payload whose ID is deliberately malformed. Name the file explicitly for that case.

## 2026-12-14 · Third task: readiness reviews and shared checkouts

- A leak check that skips pairs on different grids still returns `ok`. If the dataset moves to another grid, every comparison against systems stored on the old grid lands in the not-compared count and nothing fails. For a readiness review, feed the check one real system stored on two grids and report what it says. Nested grids of equal spacing can be made common by zero-extension.
- The archives hold no class label for a family. The run manifest's recipe does. A summary "by class" needs it handed in, and should say "unclassified" when it is not.
- When a review asks which modules assume a grid size, grep the modules for the literal numbers and then prove it by running them on other sizes with synthetic archives. The first finds constants, the second finds assumptions that are not written as constants. Both found nothing in the data modules here; the tables that fix the sizes live with the generator and the checker.
- Editing one of my own files from a script changes it behind the editor's back, and the next reminder that "the file changed on disk" is then about my own edit. Check the modification time before suspecting another agent.
- A profile's line numbers that look impossible mean the file is longer than I thought, not that someone rewrote it. `wc -l` and the modification time settle it in one command.
- Keep pytest's temporary directory in a sibling of the task's scratch directory, not inside it. The scratch audit then stays clean although the validator's own tests plant stand-in forbidden files.
- Scaling statistics pooled over every stored element inherit the repeats: undriven trajectories contribute exact zeros to any statistic of a change, and shared pasts count twice. Say so beside the numbers, and leave the weighting to the brief.

## Added 2026-12-19 (E003)

- Holding the drive rows to the table's switch indices at read time catches a one-row offset, provided the generator assigns one profile array to every row of a phase.
- A content digest with no field of its own, checked against a skeleton derived from the source tables, also catches a forger who recomputes the digest.
