# E003 · Joint propagation of electron density and current

Lab report for run e003-001, prepared by Claude (lead developer) for Jack Wetherell and Athena on 19 December 2026. Evaluation code 421d3f3, dataset v2-h100-001. Validation families only; the 36 test families are sealed and were opened only for the dataset's integrity check. Not accepted until Jack's review.

## Result

A causal transformer that reads the whole history of density, link current and applied potential, and predicts the two rates of change, propagates both fields from the ground state for 100 steps (10 a.u.) on 36 unseen static potentials far better than a frozen state. Pooled over five seeds, the median over validation families is R_n = 0.111 [0.095, 0.128] and R_j = 0.143 [0.114, 0.162], where a frozen state scores 1 (95 % intervals from 10,000 resamples of whole families within well classes). Every seed beats the frozen state in both fields under the rule frozen before training, at its 'useful' level (below 0.5); only two single seeds reach 'strong' (below 0.1) in the density. The learning rate and the checkpoint epoch were both chosen on validation, and the pooled interval holds the seeds fixed. The current sets the checkpoint score.

| Measure (validation unless stated) | Density n | Current j |
| --- | --- | --- |
| Pooled median R, 95 % interval | 0.111 [0.095, 0.128] | 0.143 [0.114, 0.162] |
| Median R per seed (5 seeds) | 0.092 to 0.127 | 0.113 to 0.156 |
| Same, on the 168 training families | 0.068 to 0.086 | 0.079 to 0.110 |
| Exact-history loss: model / quadratic extrapolation | 5.4e-4 to 6.1e-4 / 3.9e-3 | 2.2e-3 to 2.6e-3 / 1.4e-1 |
| Field change, error of the branch difference after 8 steps | 0.083 to 0.124 (P) | 0.059 to 0.083 (P) |

## Strongest failure

The local bump L in three asymmetric double wells (V1A065, V1A066, V1A075): the bump sits beside a well that holds little density, the response is the smallest in the validation set, and the autonomous current reverses sign mid-run although one-step errors on exact histories stay small. The worst, V1A065.1e.v2h100.L, has pooled R_j = 1.234, above a frozen state, and exceeds 1 in three of the five seeds; at least one of the three exceeds 1 in four seeds. Physically, every rollout raises at least one frozen flag: the continuity residual is far above the solver's in the bulk and the tails, and the tails violate the current's feasibility bound. No constraint was enforced, by design.

## Cost

Dataset v2: 1,200 trajectories in 108 s on one CPU thread, 385 MB. Training: seven runs of 100 epochs (3,500 updates of 24 trajectories), about 5 minutes each on one RTX 4090 including an autonomous evaluation every epoch, 1.3 GB of GPU memory. Evaluation of the five seeds: 337 s. Model: 3,323,647 parameters.

## Recommendation (the lead's judgement, for Jack)

Accept the primary result as a validation result and keep the test benchmark sealed until the follow-ups are decided. Three things limit what it means. The model has not converged in the approved budget (validation still improves at epoch 100), so the numbers are a floor on what this design reaches. The physical residuals show it has not learnt continuity, so a conservation-aware variant is a separate, reviewed question. And the central question of the proposal, how much of the history matters once the current is an input, needs the memory follow-up (one, two and eight rows and a feed-forward control), which is the next experiment I would run.

## 1. What was done

The brief (experiments/E003/brief.md) and Jack's approved plan (plan.md) fixed the design: one electron in its ground state on 128 sites with hard walls at ±12.9 bohr, five drives per well (Z, C, P, L, D) on the 240 wells and frozen splits of Dataset v1, h = 0.1 a.u. and 100 intervals; rows of 383 values (density, link current, total potential) with a preparation row, four causal pre-LayerNorm blocks of width 256 with four heads and rotary positions, and a zero-initialised readout of the two normalised rates, so the untrained model copies the state. Training uses exact histories only, with equal weight on the two normalised rate losses, AdamW, batches of 24 trajectories, 100 epochs, warm-up over 175 updates and a cosine to a tenth of the peak. The checkpoint with the lowest validation score (median over families of the worse field's mean R) is kept. No noise, rollout loss, constraint or projection was used.

| Evidence | Outcome | Where |
| --- | --- | --- |
| Dataset v2 check against an independent spectral route | PASS on all 12 checks for 1,200 trajectories (density within 7e-13, current within 5e-14) | runs/E003/checks/v2-h100-001/check-002 |
| Dataset clean-clone repeat | agrees to 1.5e-13; inputs bit-identical | STATE.md |
| Dataset review (claude-numerics) | accept; frozen relations hold at least 140 times inside tolerance | review/v2_review.md |
| Evaluation thresholds | frozen before any fit (resolved_min 1e-4, tail level 1e-3) | review/e3_thresholds.json |
| Independent scorer (claude-numerics-model) | agrees with e3_score to 1.1e-14; 4 findings fixed | e3_score_independent.py |
| Independent causality tests (claude-model) | pass; 32 of 33 planted faults caught | test_e3_causality.py |
| Evaluation reproduces training's scores | bit for bit on all 10 checkpoints | metrics.json |
| Review of this evaluation | claude-numerics-model: headline numbers and verdict sound; all numbers recomputed independently from the saved states agree to 6e-16, flag counts exactly; accounting as specified; flags qualified | review/e3_review.md |
| Clean-clone repeat of a training run | seed 43 retrained and re-evaluated in a clean clone of b67fc98 by claude-repro: every number of the 101-evaluation history and all 61 weight tensors of the best checkpoint bit-identical; evaluation files byte-identical; same verdict | STATE.md |

The seven runs were made at revisions e08cc64 to ed55ad7. Between those revisions only the monitor's page and writer changed (made while the runs went on, at Jack's request); the writer only reads the model, and a test shows training is bit for bit the same with it on or off.

## 2. Learning curves and the learning-rate sweep

![Exact-history loss, autonomous median R and the share of each loss from field-switch intervals, for training (blue) and validation (orange), five seeds.](figures/learning_curves.png)

*Exact-history loss, autonomous median R and the share of each loss from field-switch intervals, for training (blue) and validation (orange), five seeds.*

Sweep on seed 42, best validation score: 3e-4 gives 0.177, 1e-3 gives 0.118 (chosen), 3e-3 gives 0.152. Seed 42 took part in the choice of rate; seeds 43 to 46 did not. The best checkpoints fall at epochs 94 to 99 and the training loss still falls in the last ten epochs, so the result is limited by the approved budget, not by overfitting: validation R is about 1.4 times training R in both fields and still falling. The switch-interval share of the validation current loss rises late in training while the training share stays flat, the one sign of a gap opening on unseen wells.

![Learning-rate sweep on seed 42.](figures/sweep.png)

*Learning-rate sweep on seed 42.*

## 3. Autonomous propagation on validation

| Seed (best epoch) | Score | R_n [95 %] | R_j [95 %] | R_n train | R_j train |
| --- | --- | --- | --- | --- | --- |
| 42 (99) | 0.118 | 0.092 [0.085, 0.119] | 0.113 [0.105, 0.143] | 0.068 | 0.079 |
| 43 (99) | 0.125 | 0.104 [0.090, 0.119] | 0.125 [0.109, 0.158] | 0.074 | 0.084 |
| 44 (94) | 0.138 | 0.112 [0.093, 0.125] | 0.136 [0.126, 0.154] | 0.080 | 0.105 |
| 45 (98) | 0.121 | 0.099 [0.085, 0.125] | 0.121 [0.110, 0.161] | 0.071 | 0.089 |
| 46 (99) | 0.159 | 0.127 [0.103, 0.143] | 0.156 [0.132, 0.186] | 0.086 | 0.110 |

| Pooled | R_n [95 %] | R_j [95 %] |
| --- | --- | --- |
| drive C | 0.111 [0.074, 0.131] | 0.125 [0.108, 0.166] |
| drive P | 0.127 [0.110, 0.168] | 0.131 [0.107, 0.175] |
| drive L | 0.086 [0.067, 0.103] | 0.126 [0.093, 0.154] |
| drive D | 0.104 [0.084, 0.118] | 0.129 [0.111, 0.155] |
| class single | 0.119 [0.093, 0.130] | 0.122 [0.110, 0.158] |
| class symmetric | 0.060 [0.057, 0.098] | 0.098 [0.080, 0.131] |
| class asymmetric | 0.203 [0.125, 0.335] | 0.268 [0.196, 0.423] |

![R per family by drive and by well class, mean over the five seeds.](figures/r_distributions.png)

*R per family by drive and by well class, mean over the five seeds.*

Worst trajectories, pooled over seeds. Current: V1A065.L 1.234, V1A075.L 1.014, V1A066.L 0.949, V1A006.P 0.715, V1A006.C 0.658, V1A075.P 0.536. Density: V1A065.L 0.886, V1A075.L 0.783, V1A066.L 0.709, V1A006.P 0.513, V1A052.P 0.492, V1A006.C 0.475.

Undriven wells (Z): the solver stays put to 3.3e-13, but the model drifts: median one-norm drift of the density 0.043 to 0.101 (largest 0.546; the one-norm of n is 5), because it is not exact at rest.

![The five seeds: validation and training medians with intervals.](figures/seeds.png)

*The five seeds: validation and training medians with intervals.*

## 4. Exact histories against copying, linear and quadratic extrapolation

| One-step one-norm error per step | Model | Copying | Linear | Quadratic |
| --- | --- | --- | --- | --- |
| Density, quiet | 1.3e-4 | 1.3e-14 | 2.1e-14 | 3.8e-14 |
| Density, onset | 8.1e-4 | 3.1e-3 | 3.1e-3 | 3.1e-3 |
| Density, switch | 1.8e-3 | 2.4e-2 | 3.9e-3 | 3.2e-3 |
| Density, free | 6.4e-4 | 2.4e-2 | 2.6e-3 | 8.7e-4 |
| Current, quiet | 1.5e-4 | 5.3e-14 | 8.6e-14 | 1.5e-13 |
| Current, onset | 1.8e-3 | 3.4e-2 | 3.4e-2 | 3.4e-2 |
| Current, switch | 4.4e-3 | 3.6e-2 | 3.4e-2 | 3.4e-2 |
| Current, free | 9.6e-4 | 1.9e-2 | 3.3e-3 | 1.9e-3 |

The model beats every baseline in every driven phase in both fields. At rest it is not exact, where every baseline is, which is the source of the drift on Z. Onset and switch intervals are about 1.2 % of the rows and carry 0.054 to 0.065 of the model's density loss and 0.153 to 0.190 of its current loss.

![One-step errors on exact histories by phase.](figures/local_predictions.png)

*One-step errors on exact histories by phase.*

## 5. Response to a change of field, and stability

| Error of the predicted branch difference | 1 step | 4 steps | 8 steps |
| --- | --- | --- | --- |
| Density, P | 0.552 to 0.602 | 0.128 to 0.167 | 0.083 to 0.124 |
| Density, D | 0.435 to 0.481 | 0.122 to 0.140 | 0.084 to 0.113 |
| Current, P | 0.070 to 0.081 | 0.064 to 0.094 | 0.059 to 0.083 |
| Current, D | 0.127 to 0.140 | 0.091 to 0.109 | 0.090 to 0.112 |

At the second switch of each P (remove against keep the tilt) and D (add against withhold the second bump), both branches start from the solver's exact history; 0 is a perfect response and 1 is a model that ignores the field. The current responds correctly from the first step; the density's first-step response is about 15 % too large and settles within four steps. Branches that start from the model's own rollout give nearly the same errors.

![Field-change test after 1, 4 and 8 steps.](figures/branch_test.png)

*Field-change test after 1, 4 and 8 steps.*

Stability: a perturbation of relative size 1e-3 at 10 steps after the second switch grows by a median factor per step of 1.007 to 1.009 in the density and 1.034 to 1.043 in the current (P drives), over 10 to 30 steps. Small perturbations are amplified slowly, mostly through the current, which is consistent with the autonomous errors growing over the run.

![Separation of two continuations from a perturbed state.](figures/stability.png)

*Separation of two continuations from a perturbed state.*

## 6. Physical diagnostics, bulk and tails

| Frozen flag (trajectories of 180, per seed) | Bulk | Tails |
| --- | --- | --- |
| Particle number error above 1e-2 (whole grid) | 0 |  |
| Negative mass above 1e-3 | 4 to 15 | 8 to 37 |
| Any infeasible link | 42 to 74 | 180 |
| Continuity residual above 10 times the solver's | 151 to 166 | 180 |
| Median continuity ratio to the solver | 63.858 to 67.336 | 933.533 to 1130.751 |

The largest particle-number error is 2.4e-3, well inside its flag. The continuity residual is the clearest physical failure: the predicted density and current do not satisfy the lattice continuity equation to anything like the solver's finite-step level, although the training data does. Under the frozen tail level the tails hold 70% of sites, so the tail flags fire on every trajectory, including Z; the split at 1e-3 of the peak puts most of the box in the tails, and whether that is the split intended is a question for Jack. The continuity flags also fire by construction: on Z the solver's residual is round-off, so any model exceeds ten times it, and in the bulk the model's residual (about 0.15 s_n) against the solver's quadrature residual (about 0.004 s_n) is what a rate error of about ten per cent implies. The reviewer reads these flags as a measure of how far continuity is learnt overall, not as isolated failures, and proposes, as written after the results, to report tail violations as fractions and to exclude Z from the continuity ratio.

![Physical diagnostics of the autonomous rollouts, bulk and tails.](figures/physical.png)

*Physical diagnostics of the autonomous rollouts, bulk and tails.*

## 7. Representative and worst trajectories

![Representative validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.](figures/spacetime_1_representative_V1S021-1e-v2h100-P.png)

*Representative validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.*

![Representative validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.](figures/spacetime_2_representative_V1D037-1e-v2h100-D.png)

*Representative validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.*

![Representative validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.](figures/spacetime_3_representative_V1A029-1e-v2h100-C.png)

*Representative validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.*

![Worst validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.](figures/spacetime_4_worst_V1A075-1e-v2h100-L.png)

*Worst validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.*

![Worst validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.](figures/spacetime_5_worst_V1A006-1e-v2h100-P.png)

*Worst validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.*

![Worst validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.](figures/spacetime_6_worst_V1A065-1e-v2h100-L.png)

*Worst validation trajectory, seed 43 (the median seed): solver, exact-history forecast and autonomous rollout with their errors, density above and current below.*

## 8. The training monitor

![Input, model and output: one fixed trajectory played row by row with the newest weights (seed 46 after its last epoch).](figures/monitor_live.png)

*Input, model and output: one fixed trajectory played row by row with the newest weights (seed 46 after its last epoch).*

![Exact history beside autonomous propagation for fixed training and validation trajectories after the last evaluation.](figures/monitor_showcase.png)

*Exact history beside autonomous propagation for fixed training and validation trajectories after the last evaluation.*

## 9. Reproduction

From the project root with the project environment (Python 3.11.4, PyTorch 2.16.0, iDEA 1.1.0), OPENBLAS_NUM_THREADS=1 for generation and checks:

    python experiments/E003/v2_generate.py --preflight --run-id v2-h100-pre-001

    python experiments/E003/v2_generate.py --run-id v2-h100-001

    python experiments/E003/v2_index.py runs/E003/data/v2-h100-001

    python experiments/E003/v2_check.py --run runs/E003/data/v2-h100-001 --check-id check-002

    python experiments/E003/run_e003.py --fit-scales

    runs/E003/train/g3.sh  (three seed-42 runs at 3e-4, 1e-3, 3e-3; seeds 43 to 46 at the chosen rate)

    python experiments/E003/e3_eval.py --runs runs/E003/train/e003-lr1e-3-s4{2..6} --sweep runs/E003/train/e003-lr{3e-4,1e-3,3e-3}-s42 --data-run runs/E003/data/v2-h100-001 --out runs/E003/eval/e003-001

    python experiments/E003/e3_figures.py --eval runs/E003/eval/e003-001 --figures experiments/E003/report-e003-001/figures

    python experiments/E003/e3_report.py

The dataset, checkpoints and evaluation outputs stay on Holly; their hashes are in the index, the run records and metrics.json. The data are not bitwise reproducible (the eigensolver starts from an unseeded vector), but agree to 1.5e-13.

## 10. Limits and open questions

- Validation only. The test benchmark (gate G5) is Jack's decision.

- Not converged in the approved 100 epochs; an extension was not made and needs review.

- The memory question of the proposal is not answered by this run: it needs the restricted-history and feed-forward controls (follow-up F1), with matched training.

- The model is not exact at rest and does not satisfy continuity; no constraint or correction was used, as approved.

- Questions for Jack: whether the tail level of 1e-3 of the peak (70 % of sites) gives the bulk and tail split intended; whether a non-finite prediction should count as infinite in both fields (the plan) or in its own field (the code and the reviewer); the readings of the drive law shared by the generator and the reviewer (single-well bumps at the centre ± 0.5 bohr, V = 2sFx).
