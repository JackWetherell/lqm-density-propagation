# E002 | One-electron density propagation

**Experiment brief for Jack and Claude • E002b • Revision 1 • 17 December 2026**

Can a transformer propagate a one-electron density from rest for 640 steps in an unfamiliar potential, using only the prescribed fields and its own predictions after initialisation?

The first experiment uses the existing one-electron data. Start with all 168 training families. Defer the static E002a experiment and two-electron generation. Jack controls execution, publication and merges.

## 1. The eight decisions

| Decision | Agreed design |
| --- | --- |
| 01   Input D | Each token contains δn, v₀, u, x, relative time, Δx and Δt. |
| 02   Output B | Predict δn = n − n₀ at all eight horizons. Feed back the first forecast. |
| 03   Physics C | Measure physical errors without adding physical penalties, clipping densities or renormalising them. |
| 04   Consistency | Train two linked calls and compare predictions for the seven times they share. |
| 05   Architecture | Four transformer blocks, width 256, eight heads, MLP width 1,024. |
| 06   Training B | Generalise from the start. Balance families and drives, reduce repeats and include starts and switches. |
| 07   Selection C | Choose the checkpoint by autonomous validation at 1, 4, 8, 16 and 32 a.u. with equal weight. |
| 08   Interpretation C | Save checkpoints and make periodic measurements on fixed development examples, starting before any update. |

## Data available to the model

Dataset v1, run `v1-1e-001`, has 240 potential families and seven drives per family. Use the original split and trajectory identifiers. Keep the 36 test families sealed throughout E002 development.

| Partition | Families | Trajectories | Permitted use |
| --- | --- | --- | --- |
| Training | 168 | 1,176 | Optimisation, scales and probe fitting |
| Validation | 36 | 252 | Selection and held-out measurements |
| Test | 36 | 252 | Verify index metadata only. Open no archives. |

**Scope of agreement.** The eight decisions are fixed. The numerical settings, sampler, drive conditioning and probe design below are proposed defaults. Record their final values before the first measured run. Earlier diagrams add an increment to the current density. Output B replaces that convention.

---

## 2. From a trajectory to a prediction

Define y[j] = n[j] − n₀, where n₀ is the original ground-state density for this trajectory. A window starting halfway through a run still uses the same n₀. Keep n₀ outside the network for preprocessing, reconstruction and evaluation.

### What a token contains

Use the central 128 of 408 stored points, columns 140 through 267 in zero-based indexing. Divide each frame into 16 adjacent patches of eight points. Order tokens by time, oldest first, then by increasing position.

| Field | Values | Meaning |
| --- | --- | --- |
| y[j] | 8 | Induced density in the patch at frame j |
| v₀ | 8 | Static external potential |
| u[j] | 8 | Prescribed perturbation acting from j to j+1 |
| x, τ | 2 | Patch centre and relative time τ = (j − k) Δt |
| Δx, Δt | 2 | 0.2 bohr and 0.05 a.u. on every example |

These 28 values form one token. No separate n₀, absolute density, current, electron count, spin, drive label, family ID or absolute time enters the model. Constant Δx and Δt provide no evidence of generalisation to new resolutions.

### Encoder and output

Embed 128 tokens with a shared 28 → 256 projection. Use four pre-LayerNorm blocks with bidirectional self-attention across history, eight heads of width 32, residual connections and a 256 → 1,024 → 256 GELU network. No learned position table. Use linear biases and final LayerNorm. This gives 3,169,032 parameters including the shared 256 → 8 readout, before drive conditioning.

The oldest row of 16 contextualised tokens supplies horizon 1, through to the newest row for horizon 8. Reassemble each row into 128 predicted response values. The physical density is n₀ + ŷ. Adding n[k] instead would count the current response twice.

### How a forecast sees the drive

The shared encoder sees u only through row k. Horizon h can additionally use u[k+1] through u[k+h−1]. Apply the mask before any operation that mixes those future rows. Never mix horizons after conditioning. A change to u[k+4] must leave outputs 1 to 4 unchanged.

**Proposed implementation.** For each h, keep its allowed prefix in the seven later 128-point rows and zero the rest. Flatten it, then use one shared bias-free 896 → 32 → 512 GELU network, with GELU between the maps. Split into scale g and offset b. Apply (1 + g) × z + b to every token z of that row before final LayerNorm and readout. This adds 45,056 parameters for 3,214,088 total. Verify the count in code.

---

## 3. Two calls, seven shared times

Use 641 density frames and 640 interval drives. At k = 0 the history has seven copies of the ground state with zero perturbation and one copy with u[0]. In response coordinates all eight density rows are zero. Retain v₀, position and relative time even on padded rows.

### Worked example at a reversal

Suppose the second pulse starts at interval q = 120. Give a tilt T and its reversal partner B identical histories ending at k = 119. Both must predict the same density at frame 120. Only B reverses during interval 120, so the two forecasts can first differ at frame 121.

| Target frame | 120 | 121 | 122 | 123 | 124 | 125 | 126 | 127 | 128 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Call A | A1 | A2 | A3 | A4 | A5 | A6 | A7 | A8 | — |
| Call B | input | B1 | B2 | B3 | B4 | B5 | B6 | B7 | B8 |

For example, A2 and B1 both estimate the response at frame 121. A2 predicts it two steps ahead. B1 predicts it one step ahead after taking A1 as input. Compare them directly, then repeat for the other six shared frames.

**Call A.** Use the eight solver responses ending at k. Forecast y[k+1] through y[k+8]. Drop the oldest history frame and append A1 paired with u[k+1].

**Call B.** Recompute the relative times. Run the same weights again using the updated history and the shifted drive schedule. Forecast y[k+2] through y[k+9]. Keep the gradient path through A1. No solver response after k may enter either call as an input.

### Training loss

Use one fixed training-only root mean square (RMS) scale for y, shared across positions, both calls and all horizons. In scaled units, every spatial point and forecast step receives equal weight. MSE averages squared errors across the indicated elements of each pair. Apply the sampling weights on page 4 when averaging over pairs.

```
fit     = 0.5 × (MSE(A, y[k+1 … k+8]) + MSE(B, y[k+2 … k+9]))
overlap = MSE(A2 … A8, B1 … B7)
loss    = fit + λ × overlap
```

**Proposed comparison.** Start with λ = 0.1. Use λ = 0 for the matched control with both calls, identical starts, initial weights, supervision and gradient path. This isolates the value of consistency. Treat the one-step baseline and λ = 1 as later comparisons.

### Boundaries and inference

One call admits k = 0…632. A training pair admits k = 0…631, or 632 starts per trajectory. The last pair targets frame 640 using drive rows through 639. Reject incomplete training windows. In a free rollout advance one step at a time for 640 calls. Near the end, mask out unavailable future intervals and outputs. Score consistency only where both forecasts exist.

---

## 4. Training on all three well classes

Sample single wells and both classes of double wells equally. Keep all seven drives, including the local bump (L) and well deepening (W). A long trajectory supplies many correlated windows. Use families as the statistical units when describing generalisation.

### Proposed sampling schedule

There are 743,232 eligible paired starts in training. Define an epoch as a balanced sample from these starts. Shuffle the resulting pairs across families with a seeded generator. Record the sampled indices or a reproducible digest and the actual counts.

| Per training family | Pairs | Selection |
| --- | --- | --- |
| Each driven trajectory | 128 | 4 at rest, 12 with a padded history, 16 approaching a switch and 96 general starts |
| Undriven Z | 16 | Include k = 0 and sample the remaining starts. Monitor drift separately. |
| Total per family | 784 | Six driven trajectories and one undriven trajectory |
| Total per epoch | 131,712 | 168 families × 784 pairs, or 1,029 batches of 128 |

Draw with replacement. For the four groups use k = 0, k = 1…6, starts k ≥ 7 with a switch s satisfying k < s ≤ k+8, and all k ≥ 7 respectively. Define a switch by u[s] ≠ u[s−1]. General starts may also contain switches. Give a reversal (B) example half weight in both loss terms when k+9 ≤ q and it duplicates its tilt (T) partner. Divide the weighted sum by the sum of pair weights. Log actual repeat rates. Retain both signs.

### Proposed optimiser settings

| Setting | First run |
| --- | --- |
| Optimiser | AdamW, β = (0.9, 0.999), weight decay 0.01 on weight matrices only |
| Learning rate | Linear warm-up for 5% of planned updates to 0.0003, then cosine decay to zero |
| Batch and precision | Effective batch 128 pairs, FP32, seed 42, dropout 0, gradient norm clipped at 1.0 |
| Duration | Up to 50 epochs. Validate after each. Stop after 8 consecutive checks without improvement. |

Fit response and drive scales on the training crop only. Compute separate RMS values over all original training rows before sampling. Divide without centring so zero stays zero. Scale v₀ by its RMS over training families. Use atomic units for the four coordinates and spacings. Store scales in each checkpoint and use them unchanged at inference.

**Before a long run.** Profile a representative batch and validation rollout on Holly’s RTX 4090. Record memory, throughput and projected runtime. If needed, accumulate gradients across smaller batches. Preserve the effective batch and schedule. Discard profiling updates and reset the seed. There is no single-family training stage.

---

## 5. What decides which model wins?

Start every validation trajectory from rest. Supply the prescribed potential and feed back only the first predicted response. Use the central 128 points in physical units throughout. The model receives no exact density after the start.

### The selection score

For one electron, D(a, b) = (Δx / 2) × Σᵢ |aᵢ − bᵢ| on the crop. Do not renormalise either array. For each driven trajectory and horizon H, average over frames 1 to H/Δt, including the endpoint. Compare the model’s error with the magnitude of the true response.

```
E(H) = mean D(predicted density, solver density)
S(H) = mean D(solver density, initial density)
R(H) = E(H) / S(H)
```

Freeze the E001 numerical floor before fitting. Check a fixed validation subset spanning all three well classes against the independent solver. Take the largest of 10⁻¹², development-only same-grid disagreement and undriven drift. Use R only when S exceeds ten times that floor. Score Z and unresolved cases in absolute units and report counts. A frozen prediction scores R = 1 on resolved cases.

| Time H in a.u. | 1 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- |
| Last frame | 20 | 80 | 160 | 320 | 640 |
| Provisional R goal | < 0.05 | < 0.10 | < 0.15 | < 0.20 | < 0.25 |

At each horizon, average R across resolved drives within each family. Take the median of those means across validation families. Select the checkpoint with the lowest arithmetic mean of the five horizon medians. Keep the earlier checkpoint on a tie. Report missing families. Never silently drop divergent predictions or a whole horizon. A non-finite rollout invalidates that checkpoint.

### What else to report

- Give the median, spread and worst family by well class. Show all five scores, even when their average improves. The goals above are aspirations.
- Include every drive through 32 a.u. for the primary finite-box task. Also report L and W through 20 a.u. and separately afterwards. Late reflections limit conclusions about an isolated system.
- Separately score unpadded exact histories. For driven windows the E001 validation medians at step 8 were approximately 0.0038 for copy and 0.0010 for linear extrapolation. From rest both stay at n₀.
- Track minimum density, integrated negative mass, error in the electron population inside the crop, undriven drift, reflection, phase and first and second moments. Compare like spatial regions. Charge may cross the crop boundary.
- Record the mean D between the seven overlapping forecasts at each valid pair. Test whether it anticipates rollout errors. A stationary predictor agrees perfectly with itself.

---

## 6. What does each layer learn?

Save the randomly initialised network. Repeat a lightweight measurement during training so the same physical question can be asked of the same inputs as learning progresses. Keep the diagnostic separate from model selection.

### Proposed first measurement

**Can a single patch reveal the direction and magnitude of the current?** Read the newest history token of each patch at nine points in the network. Repeat on the oldest row, which supplies the forecast used in rollout. Use the input embedding and the residual stream after attention and after the MLP in each of the four blocks.

Use exact histories for this comparison. Fit a separate linear ridge regression at each measurement point to predict the seven internal link currents of that patch at frame k. Use the stored instantaneous `j_link` only as a probe label. Verify it against the independent solver on a development sample. Score current across the right patch boundary separately, excluding the outer crop edge.

| Item | Proposed protocol |
| --- | --- |
| Families | First 12 training and first 4 validation IDs in sorted order per class. Save this list before fitting. |
| Examples | All six driven cases, k = 8, 24, …, 632. Same histories and patches for every checkpoint. |
| Timing | Epoch 0, every fifth epoch, best and final. Save a resumable latest checkpoint after each epoch. |
| Controls | Same ridge model on raw local token features and on all eight local history frames. Include random weights and shuffled training labels. |
| Readout | Standardise features and fit ridge coefficients on training families only. Use a fixed ridge penalty of 0.001 on squared weights with a mean squared error objective and a free intercept. Report held-out R² and RMSE by layer and class. |

Share probe weights across patch locations within a layer and time row. Report R² on the same validation rows at every checkpoint, allowing negative values. Mark zero-variance scores undefined. Estimate uncertainty by resampling families. Check the well region separately so quiet tails cannot dominate the conclusion.

**Interpretation.** Higher R² shows that a chosen readout can recover more current from that representation. It does not establish that the network uses the current to predict the density. A later intervention can test that stronger claim.

### What to retain

Provide optional access to attention weights, head outputs, residuals, MLP activations, final projections and gradient summaries. Log layerwise gradient norms before clipping. Capture detailed tensors only on a small fixed sample. Verify that enabling hooks leaves predictions unchanged to numerical precision.

Keep initial, periodic, best and final weights locally with the configuration, optimiser, schedule, normalisation, sampler, random states, split identifiers and source revision needed to resume or replay. Defer more expensive probes, including density gradients and quantum potential, until the current diagnostic is reliable.

---

## 7. Handoff to Claude

Work from the current main branch of `JackWetherell/lqm-density-propagation`. Use a dedicated E002 branch, the project virtual environment and the existing coordination workflow. Record this plan and the selected defaults before measuring. Keep E001 archives, splits and historical evidence unchanged.

### Checks before fitting

1. Verify the E001 index and family-table checksum against the pinned protocol. Assert 168 training, 36 validation and 36 test families with no overlap. Restrict all fitting, scaling, plotting and probe code to the allowed partitions. Use synthetic data for access tests.
2. Check the outstanding items from PR 13. Guard the standalone plotter against test reads and skip optional after-reversal calculations for sealed families. Validate supplemental moments against the correct run, count and tolerance before drawing a readiness conclusion.
3. Check token order, scaling, stationary padding, first and last valid pairs, and physical reconstruction. A zero response must reconstruct n₀ even at a late window. A frozen predictor must give zero overlap loss and R = 1 on resolved driven trajectories.
4. Change future solver densities and verify that neither call reads them as inputs. Perturb u[k+4] and verify invariance of forecasts 1…4. Check paired T and B examples at k = q−1. Equal first predictions are required. Verify that later forecasts can access the reversal.
5. Verify gradients from the second fit term reach A1 with λ = 0. Test horizon alignment, the seven overlaps, invalid final slices, resuming a checkpoint and an independently calculated selection score. Compare the measured parameter count with the configured model.

### Run order and lab report

On Jack’s go-ahead, run the eight-output model with consistency first. Keep λ = 0 as the matched comparison. Use the same initial weights, sampler and planned budget for both. Compare at matched update counts as well as at each model’s selected checkpoint. Do not draw a conclusion about consistency from a single run.

Produce a Markdown and PDF lab report. Put the result, strongest failure, compute cost and recommendation on page one. Include matched solver and model heatmaps with common scales, signed errors, moments, rollout scores, consistency, learning curves and the current probe by layer and epoch. Label train and validation clearly. Report failed or unstable runs.

Save the selected defaults alongside the results. List any deviations from this brief and their effect on the comparison. Keep data and checkpoints local. Never store wavefunctions. Return the run ID, commit, configuration, test results and report for review. The sealed benchmark, two-electron generation and any change to the scientific question require a separate decision.

### Project references

- [Dataset protocol](https://github.com/JackWetherell/lqm-density-propagation/blob/7ab64bdcde1edceb80ae8db462eaf5c0abfb6f38/experiments/E001/v1_protocol.md) · [One-electron lab report](https://github.com/JackWetherell/lqm-density-propagation/blob/7ab64bdcde1edceb80ae8db462eaf5c0abfb6f38/experiments/E001/report-v1-1e/report.md) · [PR 13 review](https://github.com/JackWetherell/lqm-density-propagation/pull/13#pullrequestreview-6386969242)
- [Architecture guide](https://github.com/JackWetherell/lqm-density-propagation/blob/7ab64bdcde1edceb80ae8db462eaf5c0abfb6f38/vizualisation/LQM-Architecture.pdf) · [Project proposal](https://github.com/JackWetherell/lqm-density-propagation/blob/7ab64bdcde1edceb80ae8db462eaf5c0abfb6f38/Project-Proposal.pdf) · Baseline revision `7ab64bd`
