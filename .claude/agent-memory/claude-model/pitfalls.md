---
name: pitfalls
description: Traps in baselines, scoring, row alignment, precision, drive indexing, position inputs and forecasting several frames at once, from reading the design, from the first NumPy baseline and rollout code, and from checking that code against an eight-frame proposal
metadata:
  type: reference
---

# Pitfalls

Found on 2026-12-13 while reading the proposal, the E000 code and the agent definitions. None has been exercised against a trained model yet. Each says how it was established.

## Baselines and scoring

- **Copy and linear extrapolation cannot move in a free rollout from rest.** The first window is all n₀, so copy returns n₀ and linear extrapolation returns 2n₀ − n₀ = n₀, at every later step as well. Neither sees the drive. In that mode both equal the undriven trajectory and are one baseline, not two. They only differ from each other, and from a frozen trajectory, when scored one step ahead on exact frames or after a warm start. (Algebra.)
- **Subtracting the undriven density changes nothing by itself.** (n̂ − n_und) − (n − n_und) = n̂ − n, so any difference metric is unchanged. The subtraction only matters once the error is divided by the size of the true response, and that ratio is undefined where the response is zero, such as an undriven control or the frames before a drive starts. (Algebra.)
- **Linear extrapolation needs two frames.** With a one-frame window it uses more history than the model it is compared with.

Added 2026-12-13 after writing the NumPy baselines, rollout and metrics. Each was run unless marked.

- The first entry above holds bit for bit, not only in algebra: `2*x - x == x` for every finite float, so a cold rollout of linear extrapolation stays exactly at n₀ and its relative error is exactly one.
- **Row alignment of a prediction array.** Keep the forecast of frame t in row t, with row 0 the given initial density. If the array slips so that row t holds the one-step forecast of frame t + 1, the copy baseline scores a perfect zero. Requiring row 0 to equal n₀ does not catch this, because copy's forecast of frame 1 is n₀. A scoring function cannot detect the slip. Only the producer's tests can, by hand values on a marker trajectory.
- **A predictor's wrong shape broadcasts silently.** A scalar or a one-point answer assigned into a row fills it. Check the shape before storing.
- **Frame 0 enters no mean and no extremum.** It is given, not forecast. Including it dilutes the mean error by a guaranteed zero.
- **Horizons measured from the start dilute a warm start.** The seed frames are exact by construction, so a mean over frames 1 ... h counts them as zero error. Scoring a seeded restart needs its own statement of which frames enter the error and the response, and from where the horizon runs. (Reasoning, not run. No such score existed yet.)
- **An undriven run can come out "resolved".** That happens if the drift that went into the floor was measured on other runs than the one being scored. Either every undriven drift goes into the floor, or the ratio is withheld by drive label. (Reasoning.)
- **A resolved rule that takes the floor as an argument does not enforce the floor's lower bound.** A floor of zero quotes a ratio for any nonzero response. Decide whether the function refuses such a floor or trusts its caller, and say which.
- **Number drift needs a reference.** Against the nominal electron count, the copy baseline inherits the solver's own number error. Against the true trajectory's count it does not. Say which one a score uses.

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

## Forecasting several frames at once

Added 2026-12-14 while checking the one-step rollout and metrics against a proposal to predict eight frames and commit one. Probes were run in scratch. Nothing was implemented.

- **A one-step loop refuses a block of frames, by design.** The shape check that stops a wrong answer broadcasting into a row also stops an (H, G) answer. A multi-horizon rollout is a second function, not a relaxed check.
- **One-step baselines already have forecasts by horizon.** A seeded rollout of H steps from exact frames up to k gives the H-step forecast, and each step j reads drive row k + j, which is the allowed prefix. For copy it equals n[k] exactly and for linear extrapolation it equals n[k] + h·(n[k] − n[k−1]) to rounding. Only the scoring by horizon is missing.
- **Copy and linear extrapolation agree with themselves perfectly in a free rollout.** The consistency between consecutive calls is zero for both, from rest and after a warm start (to rounding for linear). A consistency score therefore cannot rank them and is no evidence of accuracy. Scored between two calls on exact frames instead, copy's consistency is the one-step change of the true density. Say which of the two a number is.
- **"Later drives" depends on the horizon.** A causality check that changes every drive row after k and demands unchanged output is a statement about horizon one. For horizon h the rows that must not matter start at k + h, and row k + h − 1 must matter for a predictor that sees the drive. The two-schedule test needs a positive control: a cheat that reads one row too far has to fail at exactly one horizon earlier.
- **A masked horizon is not a NaN.** Metrics that refuse values that are not finite will refuse a forecast array padded with NaN at the end of a trajectory. Carry an explicit boolean mask, and count the masked slots by hand: with H horizons the last H − 1 calls lose 1 + 2 + ... + (H − 1) slots.
- **A NumPy window builder carries no gradient.** A paired training pass needs the first prediction, with its gradient, as the newest row of the second window. The safe construction is the builder's window on exact frames with exactly that one row replaced, compared element for element with the builder's own window on detached values.
- **A window that carries drives only up to interval k cannot feed a horizon above one.** The extra drive rows have to travel through the same builder that training uses, or two pieces of code decide which rows a forecast may see.
- **Reviewing a gap is not reviewing correctness.** Checking my own rollout and metrics against a new requirement shows what is missing. It does not make their existing behaviour independently reviewed.

## Working in this repository

- Two pieces of code build windows: the dataset builder for training and the rollout for inference. An off-by-one between them would not show in either one's own tests. Compare them directly on exact frames. (2026-12-13: with one shared builder the comparison is still worth running, because the rollout chooses which rows and which interval index to hand it. A "teacher" predictor that returns the true next frame makes the comparison possible. See [[testing-forecast-code]].)
- A rollout seeded with a slice of a trajectory pads its past with the slice's first frame, not with the true initial density. The window comparison catches it for any history longer than one frame. (Run.)
- `mail.py inbox` and `thread` fetch the mailbox branch and leave the working tree untouched. `git status` was unchanged after both.
- In a session without Grep and Glob tools, `grep -rn` and `find` through Bash do the same job.

## Added 2026-12-19 (E003)

- `Module.to(dtype=float32)` also casts float64 buffers, and a later cast back cannot restore the bits. Set buffers again from their source values after the cast. Verified with torch 2.16.0.
- If callers cast rows to float32 before `forward`, standardising in float64 inside the model buys nothing. Harmless for whole fields, not for differences such as n - n0.
- Two quadratic fallbacks differ at k = 1: falling back to linear (rate r0) or padding with the rest state (rate 2 r0). Pin the choice by hand on the squares 1, 4, 9, 16.
