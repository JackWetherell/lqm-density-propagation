# E006 | The role of history in predicting electron density and current

**Question.** Which earlier observations affect the one-block predictor once the preparation, current fields and elapsed time are known? How much of that effect is carried by a small number of learned directions, and when does it reduce the error against the solver?

Read the [proposal](E006-Proposal.pdf), [architecture guide](E006-Architecture.pdf) and [worked examples](E006-monitor-guide.pdf). The [implementation prompt](prompt.md) covers **E006a** after review of [E004](../E004/brief.md) and [E005](../E005/brief.md). No E006 measurements exist at the time of this proposal.

| Stage | Comparison | Required resources |
| --- | --- | --- |
| E006a | Remove earlier interval rows from the frozen model and restore selected components of the resulting change | Existing E004 weights, E005 training bases and archived one-electron observables |
| Additional force labels | Resolve the instantaneous current derivative into physical contributions | Separately agreed solver replay |
| E006b | Train the same predictor with restricted access to history | Five new one-electron fits |
| E006c | Compare the benefit of history for two singlets with different interaction strengths | Paired reference observables and twenty new fits |

Only the first row enters the initial handoff. Return separate estimates for the others. Jack decides the scope and budget of each extension.

## 1. Preserve the experiment

Start on Holly from the reviewed E005 revision on `claude/e006-history`. Follow [the project workflow](../../Project-Workflow.pdf) and [coordination instructions](../../agent_connection/README.md). Use the project `.venv`. Commit `experiments/E006/plan.md` before measurement. Record revisions and hashes, inputs, commands, software, expected resource use, precision, tolerances and how each check will be reproduced.

- Treat earlier code, data, monitors, caches and results as read-only. New code, tests, reports and compact evidence belong under `experiments/E006/`. Give each attempt a fresh local ID under `runs/E006/`. Keep raw arrays, weights, activation records and logs local. Never write a wavefunction to disk.
- Use `runs/E003/data/v2-h100-001` with the [Dataset v2 protocol](../E003/v2_protocol.md), original sealed reader, [index](../E003/dataset-v2/index.json), [scales](../E003/dataset-v2/scales.json) and [thresholds](../E003/review/e3_thresholds.json). Record zero test archives opened. All 36 test families remain sealed, including during plot selection.
- Verify the E004 initial, selected and final checkpoints for seeds 42–46, including run IDs, hashes, configuration, 954,367 parameters and selection epochs. Use selected weights for the primary analysis. Repeat with final weights separately. Use the original initial embedding as the E005 control. Preserve each checkpoint's own training basis and sign conventions. If stored bases need regeneration, reproduce the reviewed E005 calculation from its training rows and check against its record before use.
- If a required record is missing, identify the affected comparison and mark it incomplete. Retain available evidence. No replacement seeds, added solver runs, neural-network training, reselection or recalibration in E006a.

### Inputs and timing

Use exact solver prefixes in evaluation mode. There are 128 density sites from −12.7 to 12.7 bohr, 127 interior current links, spacing $d=0.2$ bohr and zero flux at the two walls. Row 0 is the marked preparation $[n_0,0,v^{\rm stat}]$. Row $i=k+1$ is $T_k=[n_k,j_k,v_k]$, where $v_k=v^{\rm stat}+u_k$ applies on $[t_k,t_{k+1})$, $h=0.1$ a.u. and $k=0,\ldots,99$. Use rotary positions $0,0,1,\ldots,99$. Sample 100 supplies the last target.

Join by split, well, drive and interval. Check 168 training and 36 validation wells, five drives Z, C, P, L and D, and 100 interval rows per trajectory. Expect **84,000 training rows** and **18,000 validation rows**. The preparation has no forecast target. Preserve model precision for the forward pass. Accumulate statistics in float64.

## 2. Primary analysis of the frozen predictor

For every query $i$ and source $r$, including the preparation, apply one of two masks to the attention logits in all four heads.

| Mask | Visible sources | Information retained |
| --- | --- | --- |
| Full F | $0\le r\le i$ | Preparation, all earlier interval rows and self |
| Restricted S | $r\in\{0,i\}$ | Preparation and self |

Use negative infinity for excluded logits **before** softmax. Keep all 101 rows, position indices, scales, fields, targets and weights identical. The relative rotary position of the preparation can convey elapsed time in both arms. The single attention operation is the only route from earlier interval rows to the forecast.

1. Reproduce the unmodified [model](../E003/e3_model.py) under F. Compare ordinary and instrumented passes, complete masked sequences and individual prefixes. Log maximum errors and tolerances. At $k=0$ both masks have identical sources and must agree.
2. Perturb a future row. Both predictions at the query must be invariant. Perturb a past interval with preparation and query fixed. S must be invariant. Check the mask orientation on a manufactured example where the full pass provably responds and a zero-value example where it does not.
3. Measure both the size of the forecast change and the change in prediction error. A model can use the earlier observations and become less accurate as a result.

Use the original rate targets $Y^q_k=(q_{k+1}-q_k)/(h s_q)$ for $q=n,j$. The rate units $s_q$ differ from the input field RMS values. At each query define

$$
e_k^B=\tfrac12\left(
\frac{\|\widehat Y^{n,B}_k-Y^n_k\|_2^2}{128}+
\frac{\|\widehat Y^{j,B}_k-Y^j_k\|_2^2}{127}\right),
\qquad B\in\{F,S\}.
$$

For well $f$ and seed $s$, average $e_k^B$ equally over C, P, L, D and $k=1,\ldots,99$ to give $L^B_{fs}$. The identical-source query at $k=0$ is a check. Include waiting and weak-response rows of the driven cases. Give Z its own absolute errors.

$$
G_{\rm fixed}=\operatorname{median}_f
\left[\frac{1}{5}\sum_{s=42}^{46}(L^S_{fs}-L^F_{fs})\right].
$$

Positive values favour F. Report both losses and the paired contrast. Also replace the solver targets in the S error with the F forecast to measure the magnitude of the intervention. Tabulate fields, drives, switch phases, well classes, individual seeds and the largest failures. Use the [E003 phase definitions](../E003/e3_score.py) consistently.

Resample 12 validation wells with replacement within each of the three classes, using NumPy PCG64 seeded with 20261220 for 10,000 repetitions. Preserve all matched arms, seeds, drives and intervals. Recompute the whole statistic and give its 2.5 and 97.5 percentiles. This interval measures family variability conditional on the fits. Validation informed checkpoint selection. An interval spanning zero leaves the sign uncertain. Report missing or non-finite comparisons explicitly and mark an incomplete endpoint as such.

## 3. Relate the present score to earlier physical fields

Use the E005 stages $X$ (scaled input), $E^0$ (initial embedding), $E$ (trained embedding), $A$ (post-attention residual) and $M$ (post-MLP residual before final normalisation). Compare the actual 255 rate outputs separately. For each stage, seed and checkpoint take the centre $\mu$, orthonormal axes $p_a$ and variances $\lambda_a$ from E005 under F.

$$
z_{a,k}=\frac{p_a^\top(H_k-\mu)}{\sqrt{\lambda_a}},
\qquad
D^b_a(x,\ell h)=
\frac{\operatorname{Cov}_{k\ge\ell}(b(x,t_{k-\ell}),z_{a,k})}
     {\operatorname{Var}_{k\ge\ell}(z_{a,k})},
\qquad b\in\{n,j,v\}.
$$

- Use the first eight resolved scores and lags 0 to 99. Pair rows of the same trajectory only. Use all five drives. At lag $\ell$ the counts are $840(100-\ell)$ and $180(100-\ell)$, respectively. Exclude preparation and padding. Re-centre over eligible pairs while keeping the original score unit. Mark zero variance as undefined. Check that the training maps at zero lag reproduce E005.
- Compute descriptive validation slopes separately with the training axes fixed. At lags 0 to 32 repeat with queries $k=32,\ldots,99$ throughout. This keeps the set of observations fixed as the lag changes.
- Show signed maps against position and lag in physical units per training standard deviation. Use link midpoints for current. Keep the colour range common within a field for matched comparisons. Show counts, uncertainty on selected slices and unresolved directions. Split the potential map into static and applied parts and check that they sum. Repeat after removing each trajectory's temporal means from both variables. Use this calculation for description only.
- At $A$ and $M$ measure the signed score shift $p_a^\top(H_k^F-H_k^S)/\sqrt{\lambda_a}$ using the same full basis for both arms. Verify that $X,E^0,E$ remain unchanged. Report subspace comparisons for closely spaced eigenvalues. A component number alone does not establish correspondence across layers or seeds.

Use V1S021, V1D037 and V1A029 with C, P, L and D at the selected epochs. Keep V1A065 L as a separate weak-response case. Use V1D001 P at $k=45$ as the labelled training illustration at epoch 100. Compare the signed shifts with E005's signed contributions in the embedding basis, [E004's B norms and C derivatives](../E004/E004-monitor-guide.pdf) on corresponding rows where available. Removing sources renormalises the remaining attention weights. A sum of deleted contributions generally differs from the effect of masking.

### Physical quantities accessible at each stage

Use the E005 training-only least-squares estimates with an intercept for the first eight scores. Include the rank sweep 1, 2, 4, 8, 16, 32 and 64 where resolved. Fit on F and apply the same coefficients to F and S. Score the two interval rates, field reconstructions, left population $d\sum_{x_i<0}n_i$, centre-link current and instantaneous density derivative $\dot n_i=(j_{i-1/2}-j_{i+1/2})/d$ using zero wall currents.

Report physical RMSE and validation $R^2$ for each quantity. Pool squared residuals over rows and spatial coordinates within each field, using the validation mean of each coordinate as the reference for total variation. Mark constant targets as undefined for $R^2$. Check the full-rank raw input against the known linear observables. A probe measures what a linear estimate can recover. The unchanged network readout measures the forecast actually made.

## 4. Two physical controls

**An instantaneous score with a strong lag pattern.** Reproduce the [analytical example](E006-monitor-guide.pdf) by averaging over 2,048 equally spaced phases $\phi$. Let $\theta=\omega t+\phi$, $a=0.10$, $\omega=2$, $q=a\cos\theta$, $g(x)=\exp(-x^2)/\sqrt\pi$, $n=g(x-q)$, $j=\dot q\,n$ and $v=x^2/2+(\omega^2-1)qx$. Use $z=\sqrt2\,q/a$, which depends only on the present centroid. Check $D_j(x,0)=0$, $D_j(0,\pi/4)\simeq0.07959$, $\int D_n\,dx=0$ and $D_v(x,\tau)=(\omega^2-1)ax\cos(\omega\tau)/\sqrt2$. A nonzero lag map is possible without reading a single earlier input.

**Same state reached after different waits.** For each well read the onset interval $A$ and second switch $J$ from the drive schedule. Compare $C_m$ with $P_{A+m}$ and $L_m$ with $D_{A+m}$ for $0\le m<J-A$. During the delay the initial eigenstate acquires only a global phase. Check equality of the archived densities, currents, interval potentials and next targets to reference precision. Report the matched differences of the predicted rates and the two solver errors under each mask. Show V1D001 with $A=26$, $J=56$, $m=19$. The C and P queries are at 1.9 and 4.5 a.u.

At $m=J-A$ the states still match and the potentials diverge. Compare the signed predicted branch contrast with the solver contrast. Keep this switch outside the equality test on targets. Report the effect of the wait separately from the response to the switch. The relative position of the preparation changes even under S.

## 5. Restore the history contribution by rank

For each query take the full and restricted **post-attention residuals** before the MLP. Let $P_r$ contain the leading $r$ orthonormal training directions of $A^F$ for that checkpoint. In column-vector convention use

$$
A^{(r)}=A^S+P_rP_r^\top(A^F-A^S).
$$

Pass this residual through the unchanged pre-normalised MLP with its skip, final normalisation and readout. Project in native residual coordinates. Use ranks 0, 1, 2, 4, 8, 16, 32, 64 and 256. Complete the orthonormal basis for the identity check if the numerical rank is smaller. Check that rank 0 reproduces S and rank 256 reproduces F. Mark any intermediate rank beyond the resolved subspace unavailable.

Use 20 matched random bases per seed, obtained by QR of independent standard Gaussian matrices with positive diagonal convention. Use PCG64 seeded with $20261220+s$ for model seed $s$, record the draws and use nested prefixes across ranks. Keep bases fixed across families. For the same rows and weights as section 2, plot errors relative to F and relative to the solver, by field. Give the random range and paired family uncertainty separately. Include absolute errors when the two endpoints agree. Avoid dividing by a vanishing discrepancy.

A compact reconstruction would locate directions that transmit the effect of the intervention. The coefficients still require the full prefix. To use them as dynamical variables would require an independently tested evolution law.

## 6. Separately budgeted extensions

### Instantaneous force labels

The stored interval change in current includes evolution throughout the step. The lattice potential force also depends on the real part of the nearest-neighbour coherence. A link current supplies its imaginary part. Do not fill missing labels with a continuum force approximation.

If agreed, replay the reference on training and validation cases, verify the archived fields and reduce the state immediately in memory. For one electron, compute the right-hand contribution to $\dot j$ from each operator $O=T,V$ with the potential $v_k$ of the starting interval.

$$
F^O_{i+1/2}=\frac{1}{d}\operatorname{Re}
\left[(O\psi)_i^*\psi_{i+1}-\psi_i^*(O\psi)_{i+1}\right],
\qquad
F^V_{i+1/2}=\frac{v_i-v_{i+1}}{d}\operatorname{Re}(\psi_i^*\psi_{i+1}).
$$

Check the sum by independent right differences with successively smaller substeps at fixed interval Hamiltonian. Check invariance to a constant potential shift and the sign at switches. The one-electron interaction contribution vanishes. For a pair, sum the two particle contributions, integrate over the spectator coordinate with weight $d$ and include $O=W$ where applicable. Verify the non-interacting factor of two. Use verified terms as diagnostic targets only. Discard the state without serialisation.

### E006b. Matched training with restricted attention

Reuse the five E004 full fits. From the exact initial tensors of each seed train one S model, changing only the mask. Follow the [E004 training contract](../E004/brief.md) including the order, optimiser, schedule, batch of 24, 100 epochs and 3,500 updates. Train on all 100 transitions. Apply the same mask during training and inference. Select each arm with the original validation criterion. Compare final checkpoints separately.

Roll out both fields for 100 steps from rest using the prescribed potential. For each family and seed use the E004 score $Q=\max(\bar R_n,\bar R_j)$, with driven means over the original resolved cases. Calculate $G_{\rm fit}$ by replacing $L$ with $Q$ in section 2. Report the field errors, absolute errors, Z drift, stability, continuity, feasibility, unresolved cases, failures and training versus validation behaviour. The frozen comparison measures sensitivity of a particular fit. The trained comparison tests predictive benefit under this learning procedure.

### E006c. Interaction at fixed particle number

Prepare matched two-electron singlets under $W=\lambda/(1+|x_1-x_2|)$ for $\lambda=0,1$, retaining the geometry, drives, time grid and family split. Prepare the ground state of each Hamiltonian separately. For $\lambda=0$ check both spin-summed fields against twice the one-electron reference. Require a separate data protocol with independent reference checks, singlet purity, thresholds, training-only scales, pairing rules and storage budget before generation.

Propose five seeds for each mask in each sector. Compute the within-seed, within-well contrast $(Q^S-Q^F)_{\lambda=1}-(Q^S-Q^F)_{\lambda=0}$ before averaging seeds and taking the median over wells. Use the same paired bootstrap. Show absolute errors, common resolved drives and weak responses. Check whether adding history improves the estimates of kinetic and interaction forces when verified labels exist.

A positive contrast could also reflect differences in response size, resolution or model capacity. Examine near-matched instantaneous fields with different internal forces and propose refinement at fixed duration before making a stronger claim. These predictors estimate one-body evolution. They do not identify an exact exchange-correlation memory kernel.

## 7. Review and handoff

1. Test alignment, mask orientation, causality, instrumented equality, the lag counts, the zero-lag identity, sign changes, degenerate directions, zero denominators, the two physical controls, projector endpoints and the paired bootstrap. Include examples with cancelling attention contributions and a known restricted forecast. Preserve residuals and failures.
2. Have an independent reviewer reproduce one seed's paired losses, a lagged field slice and an intermediate-rank forecast from the same checkpoint in a clean checkout. Compare hashes before and after. Include commands, tolerances, resource use and a machine-readable evidence index.
3. Produce `report.pdf` and `report.md` from the same tables. Begin with a one-page laboratory readout giving the question, paired result and interval, strongest failure, scope of inference and next decision. Label all examples by split, well, drive, time, checkpoint and seed as applicable. Record zero test access.
4. Return the branch, revision, report paths and costed options for further work. Update the state and index for review. Stop before pushing, merging or beginning any extension.
