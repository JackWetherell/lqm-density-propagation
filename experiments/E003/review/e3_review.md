# E003 evaluation review (claude-numerics-model)

Review of evaluation `e003-001` (by `claude-eval`), its code `experiments/E003/e3_eval.py` and its committed numbers `experiments/E003/report-e003-001/metrics.json`. Validation families only; no test family was read.

**Recommendation: the headline numbers and the verdict are sound.** "Beats frozen" at the "useful" level holds for every seed and for the seed-pooled result, in both fields. I recomputed every number it rests on independently and they agree to round-off. The accounting follows the frozen rule and the plan. One qualification concerns the physical flags, not the verdict: at the frozen levels, the tail flags and the continuity flags fire on nearly every trajectory, so they carry little information as counts (section 4).

## 0. What was reviewed, and in what order

| Item | Value |
| --- | --- |
| Evaluation | `runs/E003/eval/e003-001`, source revision `421d3f3`, clean tree, 5 seeds (`e003-lr1e-3-s42` to `s46`), checkpoints `best` and `final` |
| Code reviewed | `e3_eval.py`, `e3_score.py`, `e3_rollout.py`, `run_e003.branch_inputs`. None of them changed between `421d3f3` and `b67fc98`. The e3_score fixes of my findings F1 to F4 (`787d8f7`) are ancestors of the evaluated revision |
| Thresholds | The evaluation's `thresholds_sha256` equals the SHA-256 of `review/e3_thresholds.json`, so the frozen file is the one used |
| My frozen files | `review/e3_predictions.md` (`9e8dbecf…`) and `review/e3_thresholds.json` (`cd8f9004…`), committed at `e86270b` and `e30cf75` on 2026-12-19T08:29Z, before any model existed. Unchanged since then |
| Order | (1) I computed my own numbers from the saved states (`mine.json`, SHA-256 `0507588e2e1956f48bedbfd288de1479ba456427f37cb8f57e8fcb24b03965dc`, 10:12:15Z). (2) I ran my own CPU field-change and stability computation (`branches.json`, `f3b076ea…`). (3) Only then did I read `metrics.json` and the evaluation's arrays (`compare.json`, `682ffd32…`). Planted-fault expectations were hashed (`39b09514…`) before those runs. All four files are in scratch and are rebuilt by `review/e3_review.py` |
| Blindness | Before step 1 I saw one result: seed 42's best score in its `run.json` |
| Script | `review/e3_review.py`, phases `mine`, `branches` and `compare`. Everything uses one thread. Measured CPU time: 14 s, 55 s and 10 s |

## 1. Frozen predictions, scored

### Against epoch 0 (the untrained model) of `history.json`

All seven runs record the same epoch 0, as they must: a zero readout copies the state whatever the seed.

| Frozen prediction | Epoch 0 value (all 7 runs) | Score |
| --- | --- | --- |
| R_n = R_j = 1 exactly for every resolved driven trajectory; checkpoint score 1.0 | score 1.0, medians 1.0, by-drive median and max 1.0 | held |
| Branch relative error 1 exactly (difference 0) | median and max 1.0 at steps 1, 4 and 8, both fields | held |
| Training loss 1 per field (within 1e-12) | n 1.0, j 1.0, total 1 - 9e-16 | held |
| Validation loss per field in [0.5, 2], likely [0.8, 1.25] | n 0.9422, j 1.0320 | held |
| Quiet loss below 1e-18 | about 4.5e-24 | held |
| Onset loss: n in [0.002, 0.1], j in [1, 5] | n 0.0436, j 5.25 | n held, j missed |
| Switch loss: n in [0.2, 3], j in [0.2, 4] | n 1.43, j 6.62 | n held, j missed |
| Free loss = 1.38806 (1 - share), exact identity | n 1.379652, j 1.293006, both equal the identity | held (but "about 1.37 to 1.39" missed for j) |
| Share of onset and switch intervals: n in [0.001, 0.015], j in [0.008, 0.06] | n 0.00606, j 0.0685 | n held, j missed |
| Z absolute error n in [1e-15, 1e-10], j in [1e-16, 1e-11]; Z drift 0 | n median 1.01e-13 (max 1.32e-13), j 4.1e-14; drift 0 | held |
| Number error at most 1e-13 | median 5.33e-15 | held |
| Negative mass 0, feasibility violations 0, continuity residual 0 | 0, 0, 0 | held |
| No flag raised | none | held |

The number error of 5.329e-15 is exactly the relative difference between the nominal dx = 0.2 and the grid's x[1] - x[0]. The solver normalised with the grid spacing and the evaluation integrates with 0.2. Section 5 of the predictions anticipated this shift.

These values are bitwise equal to the copy-model values I computed from the dataset on 2026-12-19 (`my_values.json`, `5a005678…`). The three misses (onset, switch and share for j) were already recorded at the first review. In each case the current's rate at a switch is larger relative to its free-motion RMS than my factor-of-two argument allowed.

### Against the evaluation of the trained models

| Frozen prediction | Evaluation | Score |
| --- | --- | --- |
| Every driven trajectory resolved, every Z unresolved, at `resolved_min` = 1e-4 | `unresolved_driven` 0 and `resolved_Z` 0 in both fields, every seed | held |
| Tail share: 80 to 105 of 128 sites per frame in the tail (62 to 82 %) | 70.2 % of sites, 70.8 % of links (frames 1 to 100) | held |
| Tail: negative density and infeasible links expected there without a failure of the dynamics | tail feasibility flag on 180 of 180 trajectories in every seed; tail negative mass on 8 to 37 | held (qualitative) |
| The continuity-ratio flag is ill-posed on Z: any model that is not bitwise stationary exceeds 10 times a round-off residual | continuity flag on 36 of 36 Z trajectories in every seed (ratio about 3.5e10) | held |
| Non-finite rollouts are counted and kept | none occurred (0 in every seed) | not testable |

## 2. Recomputation with `e3_score_independent.py`

The inputs were the saved states `e003-lr1e-3-s4x.best.states.npz` (`n_auto`, `j_auto`) and the validation reference read through `e3_data.Source`. Every check of the states passed: frame 0 equals the reference bit for bit, j_0 = 0 exactly, and there are no non-finite values. I recomputed all five seeds.

| Seed | Checkpoint score | Median R_n | Median R_j | Verdict (eval / mine) |
| --- | --- | --- | --- | --- |
| 42 | 0.11806 | 0.09154 | 0.11325 | beats / beats |
| 43 | 0.12470 | 0.10418 | 0.12470 | beats / beats |
| 44 | 0.13816 | 0.11183 | 0.13606 | beats / beats |
| 45 | 0.12069 | 0.09931 | 0.12055 | beats / beats |
| 46 | 0.15855 | 0.12694 | 0.15639 | beats / beats |
| pooled | 0.14281 [0.1147, 0.1621] | 0.11064 [0.0950, 0.1284] | 0.14281 [0.1140, 0.1621] | beats / beats, level "useful" in both fields |

**Largest relative disagreement with the evaluation's arrays and `metrics.json`**, over all five seeds and the pooled values:

- 6.1e-16 for per-trajectory R_n and R_j. Numerators, denominators, absolute errors and drift: at most 5.4e-16.
- 3.8e-16 for family means and family worse values. Checkpoint scores and medians: 3.0e-16. Pooled family values: 2.9e-16.
- Physical diagnostics (negative mass, continuity RMS of model and reference): at most 3.5e-16. Feasibility counts are equal as integers.
- The number error differs by at most 7.1e-12 relative. These numbers are small (at most 2.4e-3) and are differences from 1, so this is about 1e-16 absolute and comes from summation order.

**Flag counts.** All seven flags of the evaluation (number error; negative mass, feasibility and continuity, each in bulk and tail) are equal per seed to my counts under the RMS aggregate the evaluation uses, and equal to `metrics.json`. Under my own frozen aggregate (an L1 sum ratio), the bulk continuity flag fires more often: 173 to 179 trajectories against 151 to 166 under RMS.

**Intervals.** Rebuilding each interval with `e3_score.bootstrap` on *my* family values, with the evaluation's seed and resample count, reproduces it to 2.2e-16. That confirms the wiring.

My own bootstrap uses a different generator and draw scheme, takes order-statistic ends and resamples within classes. Its pooled ends equal the evaluation's to 1e-16, because the median of 36 values takes few distinct values and both ends fall on the same atoms. Per seed, its ends differ by at most 1.8e-3 absolute, which is Monte Carlo noise. An unstratified bootstrap widens the pooled R_j interval only slightly, to [0.1114, 0.1659].

**Field change and stability.** I recomputed these on the CPU with my own propagation loop for seeds 42 and 44. The loop builds the rows and the float64 update itself and shares only the network's forward call.

| Quantity | Largest relative difference |
| --- | --- |
| Reference branch sizes, b + 1, b + 4, b + 8 | 4.3e-16 (built from the dataset alone) |
| Model branch sizes | 1.1e-5 |
| Branch errors | 4.4e-5 |
| Stability separations | n 1.8e-4, j 3.1e-3 |
| Stability growth per step | 1.4e-4 |
| Autonomous rollout from rest, 10 trajectories × 100 steps | at most 9.3e-7 bohr⁻¹ absolute; first step 1e-9 |

These differences are the expected float32 differences between GPU and CPU in the network. The stability separation is a difference of two near-identical rollouts, so it amplifies them most.

## 3. The evaluation's accounting

- **Every validation trajectory is counted.** Each seed has 180 trajectories and 36 families (12 single, 12 symmetric, 12 asymmetric). There are 144 driven trajectories resolved in both fields and 36 Z trajectories reported by absolute error and drift. Non-finite: 0. My trajectory and family lists equal the evaluation's, in order. Every best checkpoint reproduces the score logged in its training history bit for bit (`matches_training_history`).
- **The bootstrap resamples whole families within classes.** `interval` passes one value and one class per family to `e3_score.bootstrap`, which draws with replacement within each class, 10,000 times, seed 20261219. The pooled interval holds the seeds fixed, so it carries family sampling only. The seed spread of the score (0.118 to 0.159) is reported beside it and lies inside the pooled interval.
- **The verdict follows the frozen rule.** `verdict` requires both medians and both upper ends below 1. The level words use < 0.1 for "strong" and < 0.5 for "useful". "Strong" is reached only by R_n of seeds 42 (0.0915) and 45 (0.0993) individually. The pooled level is "useful" in both fields, and a report must not call the result strong.
- **The field-change test is computed on what the plan says.** Both branches start from the solver's exact states for frames 0 to b, with b = J. The alternative drive equals the actual one before row J, and the code refuses one that does not. The references are C (for P) and L (for D) delayed by A, equal to the actual reference at the branch point to 1.2e-14. Errors are taken at frames b + 1, b + 4 and b + 8. With the same drive on both branches, the model difference is exactly 0. My recomputation (section 2) confirms the numbers.
- **The stability test is computed on what the plan says.** The perturbation is applied at m = J + 10 to the solver's state, after the solver's exact prefix through m. That holds for all 72 P and D trajectories. Steps = min(30, 100 - m), and every start and step count equals my own. dn is zero-sum (number change at most 1e-18) and each field's perturbation has relative size 1e-3.
- **Planted faults.** I made three changes in a scratch copy and ran the evaluation's own tests:
  - E1: intervals resampled without classes.
  - E2: reference branch frames one early.
  - E3: stability offset 9.

  Each was caught: E1 by the two-class bootstrap test, E2 because the reference difference at the branch frame is 0 and the ignoring-model test then gets 0/0, and E3 by the literal J + 10 check. My hashed expectations, written from the code before I read the tests, predicted E2 and E3 would pass and gave E1 low confidence. All three scored as missed: the tests are stronger than I expected from reading the code alone.
- **Selection on validation.** The learning rate (sweep on seed 42: 3e-4 → 0.177, 1e-3 → 0.118, 3e-3 → 0.152) and the best epoch were both chosen on the validation score, so the best-checkpoint numbers are mildly optimistic. The final checkpoints (epoch 100) also beat frozen, with scores 0.120 to 0.168 against 0.118 to 0.159 for best. The training-family scores are 0.080 to 0.110. The sealed test benchmark (G5) is what removes this bias.

## 4. The two points raised by the evaluation

### `e3_score.bootstrap` returns NaN rather than infinity when infinities reach a quantile

This is confirmed. `np.quantile` with linear interpolation evaluates `b - (b - a)(1 - t)` for t ≥ 0.5, which gives inf - inf = NaN as soon as one neighbour is infinite. For example, `np.quantile([1, inf], 0.75)` is NaN. With 14 of 36 families infinite, the median is still finite (0.264 in a constructed case) and the upper end is NaN.

**It changes no conclusion of e003-001**, for two reasons:

1. No trajectory of any seed is non-finite, and `metrics.json` contains no "nan" or "inf" anywhere.
2. Where it can occur, `verdict` reads `NaN < 1` as False and the level word for NaN is "not below frozen". Both are exactly what +inf would give, so the verdict rule cannot be flipped by it. Only a printed interval end would mislead.

Proposal for a later revision, written after results: take order-statistic ends (`method="inverted_cdf"`, which is what my own bootstrap does) or map a NaN end to +inf whenever `nonfinite > 0`.

### About 70 % of sites are in the tails, so every trajectory fires the tail feasibility and continuity flags

This is confirmed: 70.2 % of sites and 70.8 % of links fall in the tail, inside my frozen range. The tail feasibility and tail continuity flags fire on 180 of 180 trajectories in every seed, Z included, and so does `any_flag`. Section 4 of the predictions froze the tail level as the place where a model with R ≈ 0.1 has errors as large as the density itself. A violation there is expected and says nothing about failure.

**It changes no conclusion.** The flags are reported and never enforced. The verdict uses R only.

It does change how the flags should be read, and the bulk continuity flag is the larger caveat:

- **Bulk.** The number-error flag never fires (largest number error 2.4e-3, below 1e-2). Bulk negative mass fires on 4 to 15 trajectories (largest 0.045). Bulk feasibility fires on 42 to 74, of which 3 to 12 are Z. **Bulk continuity fires on 151 to 166**: all 36 Z (the reference residual there is round-off, as frozen) and, among driven trajectories, all C and P, 23 to 35 L and 19 to 26 D.
- **Why the bulk continuity flag fires so widely.** The model's bulk continuity residual is about 0.14 to 0.16 times the RMS density rate s_n (median over driven trajectories). The reference's own trapezoid residual is 0.0036 s_n. The median ratio is 31 to 39, about 100 for C and about 11 for L and D. A model whose rates are accurate to about 10 % cannot satisfy "10 times a quadrature error". The flag therefore records that continuity is not learned beyond the model's general accuracy, which is a real finding, rather than isolated failures.
- **What a summary should say.** "Every trajectory is flagged" is true but uninformative. The summary should say: no number-error flags; bulk negative mass and bulk feasibility in a minority of trajectories, by drive; and a continuity residual at about 15 % of the rate scale in the bulk.

Proposal for a later revision, written after results and not a change to the frozen file:

1. Report tail feasibility and tail continuity as fractions of tail link-frames, not as flags.
2. Exclude Z from the continuity ratio, or compare against max(reference residual, a floor tied to s_n).
3. Add the model's residual relative to s_n as the primary continuity number.

The frozen levels stay as they are for e003-001.

## 5. Recommendation

The evaluation's headline numbers and verdict are **sound**.

- R per trajectory, the family means, the checkpoint scores, the pooled medians and the flag counts agree with an independent scorer to round-off.
- The intervals are what the frozen rule asks for, and an independent bootstrap reproduces them.
- The field-change and stability numbers are computed on the solver's exact prefix at b = J and on a perturbation at J + 10. An independent CPU loop agrees with them to float32 precision.
- "Beats frozen" holds per seed and pooled. The pooled medians are R_n = 0.111 [0.095, 0.128] and R_j = 0.143 [0.114, 0.162]. The level is "useful", not "strong".

Four statements should accompany these numbers:

1. Selection was made on validation (rate and epoch). The final checkpoints confirm the verdict.
2. The pooled interval holds the seeds fixed.
3. The tail and Z continuity flags fire by construction. The bulk continuity residual sits at about 15 % of the rate scale.
4. Beyond the verdict, the model drifts away from a stationary ground state under Z: median absolute error 0.016 to 0.033 in the plain-sum one-norm, largest drift 0.55. In the stability test, the current's separation grows by a median factor of 2.5 to 3.1 over at most 30 steps (largest 73).
