---
name: pitfalls
description: Reflection and families, duplicates that hashes miss, shared-checkout traps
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
