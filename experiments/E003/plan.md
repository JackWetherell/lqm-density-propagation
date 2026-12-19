# E003 work plan: joint propagation of electron density and current

Written by Claude from the brief in [brief.md](brief.md), SHA-256 `d7d82702ed8b1011bc1bb15b9efd5fbb72d5408dfed82d68b938b47b680be3df`. All quantities are in Hartree atomic units.

## Approval

Jack approved this plan on 18 December 2026 ("Proceed with E003 as proposed"), which accepts the recommended column of section 3, with these additions and constraints. They take precedence over the text below.

- Retain the brief's architecture, equal weighting of the normalised density and current losses, and the 100-epoch budget.
- Separate training and validation curves for both exact-history prediction and autonomous propagation, each field shown separately.
- Record the contribution of field-switch intervals to each loss throughout training, alongside the field-change branch tests.
- Report physical violations separately in the bulk and in the low-density tails.
- Leave physical constraints unenforced in the primary experiment. Do not extend training or introduce corrective mechanisms (injected noise, rollout losses, constraints, projections) without review.
- Update the monitor accordingly, in particular its input, model and output section.
- Autonomous propagation on the model's own predictions, as an integrator, is the property under test. Training with rollouts is a later question.

## Errata

- **2026-12-19.** Section 2 says the driven training denominators are at least 9. That came from P trajectories only. Over all driven training trajectories the smallest are 1.45 (density, `V1A017.1e.v2h100.L`) and 0.90 (current, `V1A033.1e.v2h100.L`): L and D in asymmetric double wells, where the bump sits beside a well that holds little density (found by `claude-numerics-model`). Z denominators are at most 2.4 × 10⁻¹¹. The reviewer froze `resolved_min` at 10⁻⁴, not the 10⁻⁸ proposed here; both classify Dataset v2 identically. Frozen values: [review/e3_thresholds.json](review/e3_thresholds.json).
- **2026-12-19.** Section 3 says the switch rows are about 1 % of the loss. On the training set they are 0.6 % of the density loss and 6.8 % of the current loss under copying, because the onset current rate is the peak force.

The gates of section 1 still apply: data generation (G2), the measured runs (G3), any follow-up (G4) and the sealed test benchmark (G5) each wait for Jack's go-ahead.

## 1. One-page summary

**Checkout.**

- Holly, `main` at `ed241d4`, clean and equal to `origin/main`. It holds PR #16, which replaced the E003 brief with the joint density and current design.
- The only process running is the E002 monitor server on `127.0.0.1:8765`. GPU idle, 1.8 TB free.
- The mailbox has no E003 thread and nothing newer than 17 December.

**Data audit.**

| Record | Status for E003 |
| --- | --- |
| Dataset v2 | **Does not exist.** No protocol, archive, manifest, run directory or branch on Holly or the remote, so there is nothing to preserve or reconcile |
| Dataset v1 (`v1-1e-001`, 1,680 trajectories) | **Incompatible on every axis:** 408 points with walls at ±40.9 bohr, a 0.05 a.u. step over 32 a.u., and drives T, B, L at 0.08 Ha, and W. Cropping is excluded by the brief. Kept as history |
| `v1_families.csv` | **Reusable.** SHA-256 `2ec30b4c…a8d` verified, with 168, 36 and 36 families per split |
| E001 grid variant `nom` | **Identical to the v2 grid** (128 points, 0.2 bohr, walls ±12.9 bohr). The pilot used it with other families and drives, so no trajectory carries over |
| `solver_idea.evolve` | **Reusable unchanged.** It already keeps the unused row 0 and puts interval k in row k+1, one exact step per row |
| `observables.reduce`, `independent.one_electron_spectral` | **Reusable.** Both compute `j_link = Im(conj(ψᵢ) ψᵢ₊₁) / dx` with `dx Σ|ψ|² = 1`, which is the brief's convention. I checked the sign against the lattice continuity equation |
| E001 checks | **Missing check.** The signed current was compared with the independent route only as an informational diagnostic (`check.diagnostic_blocks`), so it decided nothing. E003 makes it mandatory |
| `STATE.md` | **Stale.** It still names E002b as current and its branch as unpushed. PR #14 merged it, with no report, review or reproduction |

**Brief checks I could do from the equations (training families only, in RAM, nothing written, not evidence).**

| Check | Result |
| --- | --- |
| Parameter count of a stand-in with the brief's shape | 3,323,647, as the brief says |
| Drive draw | V1D001 is ordinal 56 with slope +0.044, on from 2.6 to 5.6 a.u., matching the proposal. A is even in 4 to 30 and J even in 40 to 80 |
| Rate scales, all 840 training trajectories including Z | s_n = 4.81 × 10⁻³ bohr⁻¹/a.u., s_j = 4.18 × 10⁻³ a.u.⁻² |
| One step as a share of the field RMS | Density 0.44 %, current 6.7 % |
| Counterfactual references (P kept on equals C delayed by A) | Agree to 1.0 × 10⁻¹⁴ |
| Reference continuity residual (trapezoid) at h = 0.1 | RMS / s_n: median 1.6 × 10⁻³, max 1.1 × 10⁻² |
| Reference feasibility (Δx²j² ≤ nᵢnᵢ₊₁) | Holds everywhere |
| Z drift | 6 × 10⁻¹⁴ |

**Exact-history baselines in the brief's loss units.** Copying scores about 1 by construction.

| Field and phase | Linear extrapolation | Quadratic extrapolation |
| --- | --- | --- |
| Density, free motion | 0.009 to 0.027 | 0.0003 to 0.009 |
| Current, free motion | 0.012 to 0.10 | 0.0002 to 0.29 |
| Current, at a switch | **3 to 7 (worse than copying)** | **3 to 7** |

**Scientific risks.**

1. **Switches are rare in the loss.** At a switch the current's rate jumps while the density stays smooth, as the proposal predicts. Switch rows are about 1 % of the loss, so a model that extrapolates smoothly can score well overall and still ignore the field. The field-change branch test and the per-phase losses exist to catch this.
2. **Rollout is an integrator.** Errors accumulate, and number, continuity and feasibility are left unconstrained by design. They are measured, never enforced.
3. **Short budget.** 3,500 updates is short for a 3.3 million parameter transformer. If the training loss is still falling steeply at epoch 100, I will report that and not extend without your word.
4. **Few independent wells.** Only 168, so the training rollout curve is needed to tell overfitting apart from instability under feedback.
5. **Walls matter for L and D.** Against walls at ±20.9 bohr, the closed box differs by up to 3.9 % (density) and 14 % (current) of the largest response for L and D, and under 0.7 % for C and P. The closed box is the system by design, so this is reported beside the model error, not as an error.
6. **Tails are poorly conditioned.** Current in low-density tails is weakly constrained, and feasibility violations are likely to appear there first.

**Resources on Holly.** Measured on the GPU with a stand-in on random tensors, to be re-measured.

| Item | Cost |
| --- | --- |
| Generation, 1,200 trajectories through iDEA | about 2 min of CPU, about 0.4 GB, no wavefunction on disk |
| Independent spectral route on all 1,200 | about 30 s |
| One update, 24 × 101 × 383 | 5.5 ms, 0.23 GiB |
| Rollout of 180 validation or 840 training trajectories | 0.4 s or 1.8 s |
| One primary run of 100 epochs with full evaluation | about 3 min |
| Learning-rate sweep, then five seeds | about 25 min in total |
| All follow-ups together | about 2 h of GPU |

**Subagents.** 8 spawns for the primary experiment and 4 more if every follow-up goes ahead, so 12 in total. They are drawn from 7 definitions: the 5 that exist and 2 new ones, `claude-eval` and `claude-interp`. At most 3 run at once. See section 4.

**Decisions for you.** Listed in section 3.

**Go-aheads you control.**

- G1, this plan.
- G2, data generation.
- G3, the learning-rate sweep and measured runs.
- G4, any follow-up.
- G5, the sealed test benchmark.

## 2. Primary experiment design

**Data, Dataset v2 at h = 0.1.**

- 240 families × 5 drives on 128 sites, walls ±12.9 bohr, 101 frames.
- Stored per trajectory: `x`, `t`, `v0` (static), `u[100,128]`, `n[101,128]`, `j_link[101,127]` and E001's reduced diagnostics, all float64.
- Never stored: wavefunctions (including temporary files), clipped or renormalised fields, or a drive row 100.

**Inputs, frozen from training families.**

- Each field is divided by one positive scalar, its training RMS: n by about 0.110, j by about 6.2 × 10⁻³, v by about 0.88 Ha. This keeps signs, relative amplitudes and zero current.
- Rate targets are differences of the float64 observables divided by h and s_q, cast to float32 afterwards.
- The five scalars live as buffers in every checkpoint, and in `scales.json` with the SHA-256 of the dataset index and of the training family list. A checkpoint refuses data whose index hash differs.

**Model** (`Config(width=256, blocks=4, head_width=64, mlp_factor=4, d_in=383, d_out=255)`).

| Part | Specification |
| --- | --- |
| Projection | Affine 383 to 256, then the 256-value marker added to row 0 only |
| Blocks | Four pre-LayerNorm blocks with GELU |
| Positions | RoPE on queries and keys, 32 pairs per head, base 10,000, positions 0, 0, 1, …, 99 |
| Mask | Boolean, built from row index |
| Readout | Final LayerNorm, then affine 256 to 255 with weights and bias initialised to zero |
| Update | `next_q = q + h s_q z_q`, computed in float64 during rollout |
| Wider models | Widths 512 and 768 are configuration only (12,938,495 and 28,844,799 parameters) |

**Training.**

- AdamW (0.9, 0.999), weight decay 0.01 on matrices only, dropout 0, global gradient clip 1.0, float32 with TF32 off.
- Batches of 24 whole trajectories: 35 updates per epoch, 100 epochs, 3,500 updates.
- The permutation for each epoch comes from `SeedSequence([seed, epoch])`.

**Schedule.**

- Linear warm-up over 175 updates (5 epochs), then cosine down to 10 % of peak at update 3,500.
- With so few updates the warm-up must be short, and a floor of 10 % keeps the last epochs useful.
- Peak learning rate: a pre-registered sweep over 3 × 10⁻⁴, 1 × 10⁻³ and 3 × 10⁻³ on seed 42, scored on autonomous validation. The winner is then run with seeds 42 to 46.

**Evaluation every epoch.**

- Exact-history losses for n and j separately, split into initial response, switch and free motion.
- Autonomous rollout of all 180 validation trajectories.
- Every 5 epochs, autonomous rollout of all 840 training trajectories.

**Selection and stopping.**

- Train all 100 epochs and select the best checkpoint by the score below. That equals early stopping with unlimited patience and costs about a minute.
- The untrained model scores exactly 1 and cannot be selected. If you prefer a true stop, the alternative is patience of 30 epochs after epoch 30.

**Scores, frozen by the reviewer before any fit.**

- R_q is per trajectory and field, as in the brief, summed over steps 1 to 100.
- A trajectory is resolved when its denominator is at least 10⁻⁸. Driven training denominators are at least 9, and Z's are about 10⁻¹².
- **Checkpoint score:** the median over the 36 validation families of max(R̄_n, R̄_j), where R̄_q is the family's mean over C, P, L and D. Taking the worse field per family means improving one field cannot hide failure in the other.
- **Non-finite predictions:** R = ∞ for that trajectory in both fields, counted and kept.
- **Z:** absolute error and drift.

**Verdict on validation.**

- "Beats frozen" needs both medians below 1, with the upper end of a 95 % interval below 1.
- Intervals come from 10,000 resamples of whole families within each class.
- Levels: below 0.5 useful, below 0.1 strong.

**Physical flags, reported and never enforced.**

- |dx Σn − 1| > 10⁻².
- Negative mass > 10⁻³.
- Any link with Δx²j² > nᵢnᵢ₊₁.
- Continuity residual above 10 times the reference's at the same step.
- Wrong sign of the central current during free motion.

## 3. Decisions for you

| # | Decision | Recommended | Alternative |
| --- | --- | --- | --- |
| 1 | Peak learning rate | Three-point sweep on seed 42, selected on validation, then 5 seeds | Fix 1 × 10⁻³ and skip the sweep |
| 2 | Joint checkpoint score | Median over families of max(R̄_n, R̄_j) | Separate eligibility (both below 1), then the mean of the two |
| 3 | Stopping | Train all 100 epochs and select the best checkpoint | Patience of 30 epochs after epoch 30 |
| 4 | Prefix for the field-change test | The solver's exact history through t = b for both branches. The model's own rollout to b is reported second | Rollout prefix first |
| 5 | Stability perturbation | Smooth zero-sum perturbation of n and a matching one of j, relative size 10⁻³, at a moving frame 10 steps after b. Track separation for 30 steps | Size 10⁻², or perturb n only |
| 6 | Input scaling | Per-field training RMS scalars, no mean removal | Fixed physical constants |
| 7 | Precision | float32 network, float64 targets and rollout state | float32 throughout |
| 8 | Seeds | 42 to 46 | 3 seeds |
| 9 | New agent definitions | Add `claude-eval` and `claude-interp` and update `.claude/subagents.md` | Fold their work into `claude-model` |
| 10 | Feed-forward control size (follow-up) | Match the parameter count: 383 to 1,536 to 1,536 to 255 | Match the width |
| 11 | Matching across h (follow-up) | Same number of updates (3,500) and epochs, scales refitted per h | Same number of supervised transitions |
| 12 | Publication | Local branch `claude/e003`. Pushes and mailbox messages on your word | |

## 4. Subagents

Each spawn gets its own mailbox address, the thread `E003`, a self-contained brief, its own worktree `.claude/worktrees/e003-<address>` on branch `claude/e003-<address>`, files no other agent touches, and an instruction to commit after every file. I write the model, rollout, trainer, monitor and report myself, and merge each worktree.

| # | Address (definition) | Stage | Task | Wave |
| --- | --- | --- | --- | --- |
| 1 | `claude-solver` | M1, M2 | v2 recipes for any h, the realised drive table, generation driver | A |
| 2 | `claude-numerics` | M1, M2 | Blind predictions from the equations, its own drive table and spectral route for n and j, planted faults, dataset review | A |
| 3 | `claude-repro` | M2 | Clean-clone repeat of pre-flight, generation and check | B |
| 4 | `claude-data` | M3 | Sealed reader, 383-value tokens, scales, indexing tests | B |
| 5 | `claude-model` | M4 | Copying, linear and quadratic baselines for both fields, and independent causality tests | C |
| 6 | `claude-numerics-model` (`claude-numerics`) | M4, M5 | Freezes thresholds and the score before any fit, computes R independently, reviews reconstruction and causality | C |
| 7 | `claude-eval` (**new**) | M6 | Branch tests, stability, physical diagnostics, family-bootstrap intervals, figures | D |
| 8 | `claude-repro-train` (`claude-repro`) | M7 | Clean-clone repeat of training and evaluation | D |
| 9 | `claude-model-memory` (`claude-model`) | F1 | Windows of 1, 2 and 8 rows and the feed-forward control | F |
| 10 | `claude-interp` (**new**) | F2 | Probes of the next current change, controls, activation interventions | F |
| 11 | `claude-solver-h` (`claude-solver`) | F3 | Datasets at h = 0.05 and 0.025 | F |
| 12 | `claude-numerics-followup` (`claude-numerics`) | F1 to F3 | Review of the follow-ups | after F |

## 5. Stages in dependency order

### M0. Branch and state record (lead, 30 min, at G1)

- Create `claude/e003` from `ed241d4`.
- Commit `experiments/E003/brief.md`, a byte copy of `UPDATE.md` with its SHA-256, plus your answers to section 3.
- **Update `STATE.md` here:**
  - Current experiment becomes E003, with base `ed241d4`.
  - E002b is closed as merged in PR #14 at `9e2156b`, with no report, review or reproduction.
  - Add the data audit above.
  - Add each later freeze (protocol, drive table, defaults, scores) with its hash as it happens.
- Add the two agent definitions if decision 9 is accepted.

### M1. Recipe, protocol and blind predictions (no trajectory stored)

| | |
| --- | --- |
| Owners | `claude-solver`, lead (protocol), `claude-numerics` (blind) |
| Files | `v2_recipes.py`, `v2_drives.csv`, `v2_protocol.md`, `test_v2_recipes.py`, `v2_independent.py`, `review/v2_predictions.md` |
| Reuse | `recipes.read_family_table`, `recipes.static_potential`, `independent.gaussian_wells`, `independent.one_electron_spectral` |
| Commands | `.venv/bin/python experiments/E003/v2_recipes.py --freeze --h 0.1`, then `--verify` |
| Accept | The table regenerates bit for bit and equals the reviewer's independent table. Rows of P and D are hand-checked at A and J. The family-table SHA is unchanged. Switch times are kept when h is refined |
| Evidence | SHA-256 of the table and protocol, the reviewer's frozen predictions |

### M2. Pre-flight, generation, check, reproduction (at G2)

| | |
| --- | --- |
| Owners | `claude-solver` (driver), lead (official runs), `claude-numerics`, `claude-repro` |
| Files | `v2_generate.py`, `v2_check.py`, `v2_index.py`, tests, `dataset-v2/index.json` (hashes and metadata only) |
| Reuse | `solver_idea.build_system`, `ground_state`, `admission`, `evolve`, `observables.reduce`, `schema.expected_shapes`, `writer`, `manifest`, `faults` |
| Commands | `v2_generate.py --preflight --run-id v2-h100-pre-001`, `v2_generate.py --run-id v2-h100-001`, `v2_check.py --run runs/E003/data/v2-h100-001 --check-id check-001` |
| Paths | `runs/E003/data/v2-h100-001`, `v2-h100-r01` (clean clone), `v2-walls-001` (sensitivity, in RAM, numbers only) |

Checks, each paired with a planted fault that must fail:

- **Admission.** E001's ground-state thresholds on all 240 wells, plus zero initial current.
- **Shapes and dtypes.** Float64 everywhere, no drive row 100, an invalid file is refused.
- **Two routes, mandatory for both fields.** Proposed tolerances, which the reviewer freezes: max |Δn| ≤ 10⁻¹⁰ bohr⁻¹ and max |Δj| ≤ 10⁻¹⁰ a.u. E001c reached about 10⁻¹².
- **Planted faults.** A reversed current, a one-row drive shift and charge loss must each fail.
- **Timing.** P and D equal Z through frame A and first differ at A+1. P equals C delayed by A, and D's first bump equals L delayed by A.
- **Conservation.** Number to 10⁻¹⁰, Z drift, and the continuity residual recorded per trajectory as the reference level.
- **Seal.** Test families receive integrity verdicts only. No descriptive measure, figure or residual is kept for them, and the reader refuses them afterwards.
- **Finite-box sensitivity.** Walls at ±20.9 and ±40.9 bohr by the spectral route, for training and validation families only. Reported by drive and field as a share of the response.

Cost: minutes. Evidence: check outcome, reviewer scorecard, comparison of the repeat, count of wavefunction files (0).

### M3. Reader, tokens and scales

| | |
| --- | --- |
| Owner | `claude-data` |
| Files | `e3_data.py` (index verification, sealed loader, `tokens(n, j, v0, u)` returning X (101, 383), positions, Y (100, 255) and rates, scale fitting, `scales.json`), `test_e3_data.py` |
| Accept | First, middle and last rows right by hand. P = [n0, 0, v0] and T0 = [n0, 0, v0 + u0]. Z and delayed P share their first two rows. Slices are 0:128, 128:255 and 255:383. Planted one-row shifts fail. Scales come from training families only. Zero test archives opened |

### M4. Model, rollout, scores, baselines

| | |
| --- | --- |
| Owners | Lead (`e3_model.py`, `e3_rollout.py`, `e3_score.py`), `claude-model` (`e3_baselines.py`), `claude-numerics-model` (`e3_score_independent.py`, `review/e3_predictions.md`, frozen first) |
| Reuse | E002's capture-hook pattern and `score_independent` pattern, copied. No E002 import, because flat module names clash |

Tests, on synthetic data and the CPU:

- **Brief check 3.**
  - Parameter counts for widths 256, 512 and 768.
  - The untrained model copies both fields exactly.
  - The first nonzero gradient reaches the transformer body on the second update.
  - Exact rates reconstruct the solver fields to rounding.
  - A rate error in one field appears only in that field's loss.
- **Brief check 1.**
  - Row 0 cannot attend to row 1.
  - The marker separates two identical first rows.
  - The preparation output receives no gradient.
- **Brief check 2.**
  - Complete and truncated exact histories agree at every prefix.
  - Future densities, currents and potentials, perturbed one at a time, leave earlier forecasts unchanged.
  - Rollout output is identical when every solver observable after frame 0 is replaced.
  - `u` is read only through row 99.
- **Scores.**
  - Perfect and frozen trajectories score 0 and 1.
  - My R equals the reviewer's.
  - RoPE scores are unchanged by a common shift of positions.

### M5. Pre-run checks and training (at G3)

| | |
| --- | --- |
| Owner | Lead, reviewed by `claude-numerics-model` |
| Files | `e3_train.py`, `run_e003.py`, `e3_defaults.json`, `monitor/` (copied from E002 and extended), tests |
| Before | Synthetic case. Overfit one batch. A small training-only integration test. Exact resume. Identical weights with the monitor on and off. Profile, then discard |
| Commands | `run_e003.py --run-dir runs/E003/train/e003-lr<peak>-s42` for the sweep, then `e003-001-s42` to `-s46`, each detached with its log beside it |
| Evidence | `e3_defaults.json` and its hash in `STATE.md`, run records, learning curves |
| Cost | About 25 min of GPU |

### M6. Evaluation on validation

| | |
| --- | --- |
| Owner | `claude-eval` (`e3_eval.py`, tests), reading checkpoints only |
| Commands | `e3_eval.py --runs runs/E003/train/e003-001-s4* --split validation --out runs/E003/eval/e003-001` |

Evaluations:

- **Primary.** R_n and R_j by drive, class and family. Bootstrap intervals. Worst trajectories and every failure named.
- **Local predictions.** Model against copying, linear and quadratic extrapolation, both fields, on exact histories. Short prefixes fall back (copying at k = 0, linear at k = 1). Initial response, switches and free motion reported separately.
- **Field-change test.** At J for P (remove against keep) and D (add against withhold), with the references built from C and L delayed by A. Equality is checked at the branch point. Predicted against reference branch differences in n and j after 1, 4 and 8 steps.
- **Stability.** Decision 5, reported apart from the error from rest.
- **Physical diagnostics.** Number, negative mass, central current, left population, feasibility, and the continuity residual against the reference at h = 0.1.

### M7. Report and reproduction

- **Report.** `experiments/E003/report-e003-001/report.md` and `.pdf`. Page one gives the result, the numerical evidence and the strongest failure. Later pages give error distributions, representative failures, monitor views, learning curves for train and validation in both fields, and reproduction commands.
- **Reproduction.** `claude-repro-train` repeats the documented commands in a clean clone of the measurement commit.
- **Review.** `claude-numerics-model` reviews against its frozen predictions.
- **Test benchmark.** Only at G5.

### Follow-ups, each costed separately (at G4)

| Study | Owner | Design | GPU cost |
| --- | --- | --- | --- |
| F1 Memory | `claude-model-memory` | Windows of 1, 2 and 8 interval rows plus the preparation. Each target is evaluated as its own truncated sequence, so nothing earlier can reach it through deeper layers or a cache. A test perturbs row k − w and checks nothing changes. A feed-forward control reads [n_k, j_k, v_k] only. Same families, updates, seeds and scores | 12 to 32 ms per update, about 40 min for 3 windows plus the control × 5 seeds |
| F2 Interpretation | `claude-interp` | Ridge from the embedding and after each attention and feed-forward addition (nine points) at row k + 1, predicting j_{k+1} − j_k. Fitted on training families, scored on validation. Controls: raw input row, 8-row raw history, untrained network, zero, shuffled labels. Causal test: patch activations between the two branches of the field-change test, layer by layer | Minutes |
| F3 Time resolution | `claude-solver-h`, lead | Datasets `v2-h050-001` and `v2-h025-001` with the same wells, switch times and splits. 201 and 401 rows. Scales refitted per h. Errors compared at common physical times. A test confirms the references agree at common times. Retraining is not a convergence test | 7 and 14 ms per update, rollouts of 7.6 s at h = 0.025, about 1 h for 2 resolutions × 5 seeds |

## 6. Monitor

Copied from E002 into `experiments/E003/monitor/`, served on `127.0.0.1` only.

- **Diagram.** 101 × 383 rows, then 101 × 256 after the projection and after each block, then 100 × 255 rates and the skip path back to the physical fields.
- **Token image.** The three fields side by side, with time running down.
- **Exact history beside autonomous rollout.** One fixed training trajectory and one fixed validation trajectory. Each shows solver, model and signed-error maps for n and j, a line cut at a cursor that moves each second, and per-step error on a log axis with copying, linear and quadratic extrapolation drawn as reference lines.
- **Curves.** Train and validation exact-history losses for each field and phase. Train and validation rollout medians of R_n and R_j. The selection score. Learning rate and gradient norms.
- **Physics.** Number, negative mass and continuity residual against the reference.
- **Each epoch.** Field-change differences after 1, 4 and 8 steps.
- **Attention.** 101 × 101 maps for each block.

## 7. Layout and paths

```text
experiments/E003/
  brief.md                      copy of UPDATE.md, SHA-256, Jack's answers
  v2_protocol.md  v2_recipes.py  v2_drives.csv  v2_generate.py  v2_check.py  v2_index.py
  v2_independent.py  review/    reviewer's predictions, scorecards
  dataset-v2/index.json         hashes and metadata only, no arrays
  e3_data.py  e3_model.py  e3_rollout.py  e3_score.py  e3_baselines.py
  e3_train.py  run_e003.py  e3_defaults.json  e3_eval.py  e3_report.py
  monitor/  conftest.py  test_*.py
  report-e003-001/              report.md, report.pdf, figures, compact metrics
runs/E003/                      local only, ignored by git
  data/v2-h100-001  data/v2-h100-r01  data/v2-h050-001  data/v2-h025-001
  train/e003-lr*-s42  train/e003-001-s42 … -s46
  eval/e003-001
```

## 8. Verification of the whole chain

- `pytest experiments/E003` passes. The E001 and E002 suites, run separately, still pass at 1,592 and 257.
- Dataset: check PASS. Both fields agree with the independent route on all 1,200 trajectories. The clean-clone repeat agrees. Every planted fault fails. Zero wavefunction files. Test archives are touched only by the integrity check.
- Model: the counts and tests of M4, and my score equals the reviewer's.
- Training: one-batch overfit, exact resume, monitor neutrality, page checked by screenshot.
- Result: five seeds, the frozen verdict rule, both fields separately, the report reproduced in a clean clone.

## 9. First action after approval

Create `claude/e003` from `ed241d4`, commit the brief copy and the `STATE.md` update, then start wave A:

- `claude-solver` writes the recipe and drive table.
- `claude-numerics` freezes its predictions from the equations in its own worktree.

No trajectory is stored and nothing is trained before G2 and G3.
