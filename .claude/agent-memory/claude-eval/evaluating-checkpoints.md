---
name: evaluating-checkpoints
description: Deterministic GPU evaluation with torch 2.16, cost per checkpoint, checks that tie an evaluation to its training run, and figure pitfalls (2026-12-19)
metadata:
  type: reference
---

# Evaluating checkpoints

- With torch 2.16.0 on an RTX 4090, `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8` and TF32 off gives bit-identical repeats; the SDPA forward pass accepts it. Verified 2026-12-19.
- A strong, free check: loading a checkpoint and recomputing the score the training loop logged for that epoch must reproduce it bit for bit.
- About 33 s per checkpoint for an E003-sized evaluation including training-family rollouts; about 75 MB of saved states per seed.
- Run from the main checkout with relative paths, so recorded commands hold no absolute path; copy metrics into the worktree rather than writing the main checkout's tracked files.
- A median of about 36 family values is discrete, so intervals from different bootstrap generators can land on identical ends.
- `np.quantile` with linear interpolation returns NaN when an infinite value is a neighbour of the quantile; count infinities beside every interval.
- Matplotlib: a figure legend placed outside the axes collides with a subtitle; put legends in an empty band inside an axes.
- Mutation tests: commit first, plant a fault with `sed`, restore with `git checkout -- <file>`.
