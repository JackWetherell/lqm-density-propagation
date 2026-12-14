---
name: pitfalls
description: Traps in baselines, scoring, precision, drive indexing and position inputs found before any model code existed
metadata:
  type: reference
---

# Pitfalls

Found on 2026-12-13 while reading the proposal, the E000 code and the agent definitions. None has been exercised against a trained model yet. Each says how it was established.

## Baselines and scoring

- **Copy and linear extrapolation cannot move in a free rollout from rest.** The first window is all n₀, so copy returns n₀ and linear extrapolation returns 2n₀ − n₀ = n₀, at every later step as well. Neither sees the drive. In that mode both equal the undriven trajectory and are one baseline, not two. They only differ from each other, and from a frozen trajectory, when scored one step ahead on exact frames or after a warm start. (Algebra.)
- **Subtracting the undriven density changes nothing by itself.** (n̂ − n_und) − (n − n_und) = n̂ − n, so any difference metric is unchanged. The subtraction only matters once the error is divided by the size of the true response, and that ratio is undefined where the response is zero, such as an undriven control or the frames before a drive starts. (Algebra.)
- **Linear extrapolation needs two frames.** With a one-frame window it uses more history than the model it is compared with.

## Precision

- **float32 floor.** Casting a two-electron density on a 79-point grid with Δx = 0.2 bohr to float32 and back gives D of order 10⁻⁸. Adding 80 float32 increments to a float32 state raises it to order 10⁻⁷. Adding the same float32 increments to a float64 state leaves order 10⁻¹¹. (Run on a synthetic double-Gaussian density, NumPy 2.4.6. Not solver data.)
- **Method.** Run the network in float32 if wanted, but keep the rollout state and all metrics in float64. Form n − n₀ and any standardisation in float64 and cast last. Otherwise a weak response is quantised at the resolution of the full density.
- This also touches the comparison of input designs. A design that feeds the full density in float32 carries coarser frame-to-frame differences than one that feeds n − n₀. Keep that out of the comparison by doing the subtraction before the cast in both.

## Drive indexing

- Two conventions exist. The token convention indexes a drive by the interval it acts on, with interval k starting at density frame k. iDEA's propagation array is offset by one row from that. The E000 adapter converts between them in `interval_drive` and `to_idea_perturbation`. Ask which convention a dataset's drive array uses and what its first axis length is before building a window.
- The E000 output layout stores the density, grid, times and signs. It stores no drive and no static potential, so a token cannot be built from files in that layout alone.
- A switch-off test checks window code against itself. A switch-on check ties it to the data: the first frame that differs from n₀ is the one after the first non-zero drive token. It needs a trajectory whose drive starts after frame 0.

## Grid and patches

- 79 is prime, so no patch size divides the E000 grid. Adding the two wall points, where the density is zero by the boundary condition, gives 81 = 9 × 9 and keeps the reflection symmetry. Adding one wall point gives 80 = 10 × 8 and breaks it. With walls at ±8 bohr a round spacing of 0.125 gives 127 interior points, not 128.

## Position inputs

- The design puts the patch centre and the relative time into the token as two plain numbers and embeds them linearly. How well attention can then pick out a place and a lag depends on where the normalisation sits. (Analysis only, not tested.)
  - With no normalisation before the first attention, a score is linear in the key's coordinates. Under the softmax it can favour one edge of the window or the oldest or newest frame. It cannot peak at "same patch, one frame earlier", because that needs a term quadratic in the key's own coordinate.
  - With LayerNorm before the attention (pre-norm), the division by the vector's norm supplies that quadratic term, so a peak at a position chosen by the query is possible. Its sharpness depends on the size of the coordinate columns relative to the field part of the embedding, so the scaling of x and t is not a detail.
  - My first version of this note claimed the limit for every layout. Working through LayerNorm showed that was wrong for pre-norm.
- If a model fails to use history or distance, rule out the position input before reading the failure as physics.

## Working in this repository

- Two pieces of code build windows: the dataset builder for training and the rollout for inference. An off-by-one between them would not show in either one's own tests. Compare them directly on exact frames.
- `mail.py inbox` and `thread` fetch the mailbox branch and leave the working tree untouched. `git status` was unchanged after both.
- In a session without Grep and Glob tools, `grep -rn` and `find` through Bash do the same job.
