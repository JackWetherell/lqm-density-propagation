# E005 | Physical interpretation of the single-block propagator

**Question.** Do the leading principal components of the learned embedding make changes in density and current easier to estimate than those of the corresponding initial embedding? How do the subsequent attention and MLP updates alter the representation, and which earlier intervals contribute to those changes?

**Scope.** Analyse the frozen E004 one-electron models after E004 review. The [proposal](E005-Proposal.pdf) gives the physical rationale and [architecture guide](E005-Architecture.pdf) locates the measurements. The [real-space atlas](LQM-Real-Space-PCA.pdf) describes an independent reconstruction of the training **inputs before embedding**. No trained E005 result exists at this stage.

## 1. Preserve the experiment

Start on Holly from the reviewed E004 revision in a fresh `claude/e005-representation` branch. Read the [state](../../STATE.md), [E004 brief](../E004/brief.md), its run record, report and review. Use the project `.venv`. Record the base commit and brief hash. Commit a concise `experiments/E005/plan.md` with source hashes, file paths, commands, resource estimate and numerical tolerances before measurement. Keep E004 operationally independent of E005.

- Read the original one-block E004 checkpoints for seeds 42–46. Verify 954,367 parameters, configuration, run identity, epoch, selection record and checkpoint hashes. Compare each selected checkpoint with its **own original state before the first update**. Repeat trained measurements with final weights separately. An identical selected and final epoch needs only one extraction with both labels.
- Use the original sealed Dataset v2 reader, [index](../E003/dataset-v2/index.json), [scales](../E003/dataset-v2/scales.json) and ordering. Log zero test archives opened. No new solver runs, training, hyperparameter selection, altered checkpoints or autonomous data generation. Fitting PCA and diagnostic linear regressions on the training split is part of E005.
- Keep earlier directories and monitors read-only, including caches. Write new code, tests, compact figures, reports and review under `experiments/E005/`. Use fresh local IDs under `runs/E005/` for arrays, detailed results, logs and failed attempts. Never commit trajectories, checkpoints, individual activations or wavefunctions.
- If a checkpoint is missing, identify the failed comparison, preserve all available results and mark the five-seed endpoint incomplete. Never replace a missing initial state with another initialisation or select another epoch. A weak E004 result remains scientifically useful.

## 2. Extract five matched representations

An interval row is $F_k=(n_k,j_k,v_k^{\mathrm{stat}}+u_k)$, with 128 sites, 127 interior links and 128 total potentials. The drive acts over $[t_k,t_{k+1})$ with $h=0.1$ a.u. Use exact solver prefixes throughout. Include the preparation in the causal sequence at row 0. Fit and score **only** the 100 interval rows $i=k+1$, $k=0,\ldots,99$. Sample 100 is the last target. Keep the two rotary positions at the start equal to zero.

| Symbol | Stage | Width | Source |
| --- | --- | ---: | --- |
| $X$ | Scaled physical input | 383 | Divide the three fields by the original field RMS values, before any learned transform |
| $E^0$ | Initial embedding | 256 | Initial `embed` for each seed |
| $E$ | Trained embedding | 256 | Selected `embed` |
| $A$ | Residual after attention | 256 | `block0.after_attention` |
| $M$ | Residual after MLP | 256 | `block0.after_mlp` before the final LayerNorm |

Use [the model capture interface](../E003/e3_model.py) in evaluation mode. Retain full precision for the raw training input reference where available. For hidden states, preserve the actual model forward precision and convert to float64 for statistics. Compare captured and ordinary forward passes, including the normalisation and rate readout. Verify causal prefix equality with tolerances appropriate to the kernels. Record the maximum discrepancy.

Bind every row to split, family, drive and interval. Join by these keys. Check 168 × 5 × 100 = **84,000 training rows** and 36 × 5 × 100 = **18,000 validation rows** with no duplicates or misaligned targets. Use all five drives including Z. Give rows equal weight. Process one seed and stage at a time if needed. Capture 256-vector attention contributions only for the panel in section 6.

## 3. Training basis and physical patterns

For each stage and seed separately, centre the training matrix $H$ columnwise. The common input stage is fitted once. Keep the model's hidden units at their native scale. Do not mix representations or restandardise hidden coordinates. Use a float64 thin SVD or QR followed by SVD. Compute

$$
H_c=U\Sigma P^\top,\qquad \lambda_a=\Sigma_{aa}^2/(N-1),\qquad
Z=H_cP\Lambda^{-1/2}.
$$

Use positive singular values above $\sigma_1\max(N,d)\epsilon_{64}$ for an $N\times d$ matrix. Record the singular spectrum, the threshold, original arithmetic precision, cumulative shares and counts at 90, 95, 99 and 99.9%. The numerical rank of activations computed in float32 may include rounding. Report a sensitivity check on the retained subspaces and avoid interpreting the numerical tail as physical structure. Record the gap at the rank-eight boundary. If the required rank is unavailable, mark that comparison unavailable. Use training means, signs, axes and score scales unchanged on validation.

In unscaled physical units compute the signed maps and rank-$r$ reconstruction

$$
D=(F-\bar F)^\top Z/(N-1),\qquad
\widehat F^{(r)}=\bar F+Z_{:r}D_{:r}^\top .
$$

One column of $D$ is the fitted deviation associated with a positive one-standard-deviation change of the score. Split it into $\delta n$, $\delta j$ and $\delta v$. Plot current on link midpoints. Also show the mean and mean plus or minus one pattern. A mean plus one pattern need not be a physical solution. Test the raw identity $d_a=\sqrt{\lambda_a}\operatorname{diag}(\sigma)p_a$ and exact reconstruction to the discarded singular-value tolerance at full resolved input rank. Hidden maps use the paired fields, with no inversion of the embedding.

Report validation reconstruction RMSE separately for $n,j,v$ in physical units and relative to the error of the training mean. Show rank curves for 1, 2, 4, 8, 16, 32 and 64. Keep undefined ratios explicit. Export a local browsable set of maps for every resolved component at each stage and seed. Include scales, sign convention, training share, checkpoint identity and a warning for unresolved or fragile directions. In the report include the first eight for seed 42 and show how stable they are over the other seeds.

### Input reference and interpretation

The [atlas](LQM-Real-Space-PCA.pdf) used separate double-precision spectral propagation from the committed v1 family and v2 drive tables and the E003 scales at `493ccc9`. For its 84,000 training interval rows, PC1 and PC3 account for about 51.37% and 9.35% of scaled variance. Eight components retain 97.58%. Its 276 resolved directions are specific to that numerical reconstruction. Use the archived inputs as the experimental source of truth. Compare the leading spectrum and maps, investigate material discrepancies and retain them. The tail and signs are not acceptance targets.

For readable labels, compute signed training Pearson correlations with the centroid, raw second position moment, left population, integrated link current, centre-link current, least-squares spatial slope of total potential, and the instantaneous derivative of the second moment from lattice continuity. Use the whole grid, $\Delta x=0.2$, $x<0$ on the left and zero wall currents. For the leading eight orient the largest absolute finite correlation positively in that order on ties. Otherwise make the largest-magnitude loading positive, taking the first index on ties. Fix each sign before validation. Report the full correlation table, including weak and undefined associations. Use physical names only if supported on validation.

Separate the score $z_{fdk}$ for family $f$, drive $d$ and interval $k$ into its family mean, the trajectory mean minus the family mean, and the deviation from its trajectory mean. Report shares of the centred sum of squares. Recompute correlations after subtracting trajectory means from both quantities to test associations with motion. This within-trajectory calculation describes variation after observation and must never feed a forecast. Plot the potential map as the sum of the static and drive covariances. At fixed geometry the static component cannot change with time.

Across seeds or stages, compare the leading score subspaces on the **same ordered training rows** by singular values of $Z_1^\top Z_2/(N-1)$ at common rank. Also compare validation reconstruction. A sign reversal or rotation of near-degenerate axes need not change a physical subspace. Never subtract coordinates from separately fitted bases and call the result an attention update.

## 4. Primary comparison at fixed rank

**Freeze rank eight before evaluating the trained models.** The input illustration motivates this choice. Estimate both next-interval rates using the [E003 target routine](../E003/e3_model.py) and its original $s_n,s_j$. Input RMS scales and rate scales have different meanings. For $q=n,j$,

$$
Y_{q,k}=(q_{k+1}-q_k)/(h s_q),\qquad
B_r=Z_{\mathrm{train},:r}^{\top}(Y_{\mathrm{train}}-\bar Y)/(N-1),\qquad
\widehat Y=\bar Y+Z_{:r}B_r .
$$

Fit the 255 outputs jointly by this closed-form regression with a training intercept. Check against ordinary least squares. The regression is an external measurement. Do not use the learned output layer as a linear probe or feed predicted values back into the prefixes.

For each validation family $f$, seed $s$, stage $H$ and rank $r$, compute $L_{f,s}(H,r)$ by taking the mean squared rate error over sites for density and over links for current, averaging those two errors equally, then averaging all 100 intervals and five drives. Form the paired statistic

$$
\Delta_8=\mathrm{median}_f\left[\frac{1}{5}\sum_{s=42}^{46}
\left(L_{f,s}(E,8)-L_{f,s}(E^0,8)\right)\right].
$$

Report the two errors and their paired difference. Resample whole validation families with replacement within well class (12 per class) using a NumPy PCG64 generator seeded with 20261220, 10,000 repetitions. Keep matched indices for both arms and all seeds. Recompute the statistic and use the 2.5 and 97.5 percentiles. Report individual seeds and fields. This interval describes family variability conditional on the fitted models. Validation informed E004 checkpoint selection.

A negative value favours the trained embedding. An interval spanning zero leaves the direction uncertain. Neither a low error nor increased variance concentration proves that the full network uses the recovered coordinates.

## 5. Secondary outcomes and controls

- Compare all five stages at ranks 1, 2, 4, 8, 16, 32 and 64. Show $A-E$ and $M-A$ **error differences** at the same rank. Repeat with final checkpoints and retain the original initial controls. Report training and validation curves, the zero-rate and training-mean predictions, and the unmodified E004 network's direct one-step error in the same units.
- Preserve separate well classes, Z, driven cases, E004 switch phases and the weak-response example. A good mean can conceal a poor response at a switch. Show the worst family and separate errors for density and current. Distinguish rate recovery from reconstruction of the input state.
- Jointly permute the rows of the already extracted features, fields and targets. The spectra and fitted predictions must be invariant after undoing the permutation, up to sign or rotation. Separately permute the training targets as a negative control for the regression. Keep the validation labels fixed. Use a recorded seed. Neither check involves shuffling time inside the causal model.

## 6. Signed attention contributions

Use E004's selected-checkpoint validation panel, V1S021, V1D037 and V1A029 under C, P, L and D for every seed. Show V1A065 L separately as a previously identified failure. Use V1D001 P at $k=45$ only as the labelled training example at final epoch. For the same rows, display E004 B and C where available and identify any missing comparison.

Use [contribution_vectors](../E003/e3_inspect.py) on the frozen single block. With column-vector notation and attention output bias $b_O$,

$$
c_{ir}=\sum_{h=1}^4\alpha_{ir}^{(h)}W_O^{(h)}v_r^{(h)},\qquad
A_i-E_i=b_O+\sum_{r=0}^i c_{ir}.
$$

Each 64-vector includes the value bias. Each output slice maps 64 to 256. Project each 256-vector onto the **same trained embedding axis** for this seed and checkpoint. For components 1–8 plot $m_{ira}=p_a^\top c_{ir}/\sqrt{\lambda_a}$ with a signed colour scale. Add $p_a^\top b_O/\sqrt{\lambda_a}$ once per query. No mean subtraction on individual messages. Check the sum against $p_a^\top(A_i-E_i)/\sqrt{\lambda_a}$ at every query.

Separate preparation, self and past intervals. Plot lag $(i-r)h$ only for interval sources $r>0$, using $h=0.1$ a.u. Report signed sums and sums of magnitudes so cancellation is visible. Provide the corresponding $101\times101$ source maps with preparation distinguished and future entries masked. State which rows have forecasts. Norm B, derivative C and a signed message answer different questions. None alone establishes necessary physical memory.

## 7. Checks and handoff

1. Verify checkpoint identity, hashes before and after, input order, sample counts, exclusions, causality, capture equality and model dimensions. Check site versus link coordinates, scale recovery and alignment at drive switches and the last interval.
2. On constructed fixtures check centring, unit covariance, truncation, sign reversal, a repeated eigenvalue, constant features, the family variance decomposition, static plus drive covariance, a known linear target, and cancellation of two opposite messages with nonzero output bias. Distinguish missing values from zero. Verify end-to-end restoration of validation row order.
3. Have an independent reviewer reproduce the rank-eight result for one seed, check a signed contribution against a separate calculation and repeat a small extraction from a clean checkout. Use the same source checkpoint. Include a run manifest, resource use, tolerances, residuals, failures and a command for a repeat.
4. Return `report.pdf` and `report.md` from the same measured tables. Start with a one-page laboratory readout giving the question, paired result and interval, strongest counterexample, limitations and next decision. Provide a concise physical interpretation, full local map locations and a compact evidence index. Record zero test access and any unavailable comparisons. Update the state and index for review.
5. Stop for Jack's review before pushing or merging. Training with shorter contexts, interventions, interacting systems and time-step refinement require separate designs.
