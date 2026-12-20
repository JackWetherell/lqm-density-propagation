# E004 | One transformer block for density and current propagation

**Research question.** How does removing three of the four transformer blocks affect autonomous propagation at fixed training settings? At each depth, which input fields, positions and earlier times influence a one-step forecast?

**Status.** Protocol for implementation and execution on Holly. The comparator is [E003](../E003/report-e003-001/report.md) at [493ccc9](https://github.com/JackWetherell/lqm-density-propagation/tree/493ccc90fcf46e6bfab5d0cc0d4e8b027019f560). The measured E003 validation medians were $R_n=0.111$ and $R_j=0.143$. E004 has no results yet. Jack owns scientific acceptance, changes of scope and publication.

## 1. Preserve the comparison

Start from the merged brief on a fresh `claude/e004-single-block` branch. Read the project instructions, [state](../../STATE.md), [E003 plan](../E003/plan.md), [report](../E003/report-e003-001/report.md) and [monitor guide](../../vizualisation/E003-monitor-guide.pdf). Use the project `.venv`. Record the base SHA and this brief's hash. Commit a short `experiments/E004/plan.md` with paths, test commands, cost and diagnostic tolerances before measuring. Proceed through checks, training and analysis within this brief.

- Keep all new launchers, tests, monitor changes, documentation, review and compact evidence under `experiments/E004/`. Give each local job a fresh ID under `runs/E004/`. Keep failed attempts, checkpoints and logs there. Never write to an E003 path, including monitor caches.
- Treat `experiments/E003/`, `runs/E003/` and the original monitor as read-only. Import the existing model, data, optimiser, evaluator and scoring functions where possible. A small E004 launcher can construct `Settings(model=Config(blocks=1), ...)` explicitly. The E003 CLI has no depth flag and records E003 paths. Check identifiers, paths, config and hashes in every new run record, checkpoint and report.
- Reuse `runs/E003/data/v2-h100-001`, the [index](../E003/dataset-v2/index.json), [scales](../E003/dataset-v2/scales.json), [thresholds](../E003/review/e3_thresholds.json) and the original sealed reader. Verify their provenance and the source tables. Leave the 36 test families sealed throughout, including plots and monitor examples. Record zero test archives opened. No new simulation, wavefunction storage or refitting of scales.
- Limit training to the five matched one-block fits below, plus disposable checks and a short reproduction check. Use the existing E003 records and checkpoints for comparison. If a comparator is unavailable, report exactly which comparison is missing, retain the other work and ask before retraining E003 or expanding the budget.

## 2. Training contract

The sole change to the predictor is `Config.blocks: 4 → 1`. The change in parameter count is a consequence of depth. This is a fixed-width, fixed-update comparison. The diagnostic extension runs separately from optimisation.

| Quantity | E004 setting |
| --- | --- |
| System | Dataset v2, 1 electron, 128 sites at 0.2 bohr, 127 links, walls at ±12.9 bohr. Drives Z, C, P, L, D. Sampling interval 0.1 a.u., 100 steps to 10 a.u. |
| Data | 168 training families (840 trajectories), 36 validation families (180). Full trajectories in the same order and split as E003. Preserve `epoch_order` for each seed. |
| Input | Marked preparation $[n_0,0,v^{\rm stat}]$ followed by $T_k=[n_k,j_k,v^{\rm stat}+u_k]$, $k=0,\ldots,99$. The drive covers $[t_k,t_{k+1})$. Scale each field by its E003 training RMS. |
| Network | Independent affine input 383 → 256, one pre-LayerNorm block with four 64-wide causal heads and rotary query/key positions $(0,0,1,\ldots,99)$, both residuals, GELU MLP 256 → 1,024 → 256, final LayerNorm, independent zero-initialised affine readout 256 → 255. Exactly **954,367** trainable coefficients. |
| Targets | All 100 next-step rates on exact solver prefixes. For $q=n,j$, target $(q_{k+1}-q_k)/(h s_q)$. Give each field half the loss, averaging each squared error over its own components. Exclude the preparation. |
| Optimisation | Seeds **42, 43, 44, 45, 46** from fresh initialisation. Fix the E003 selected peak learning rate at $10^{-3}$ for all five. AdamW $(0.9,0.999)$, matrix decay 0.01, gradient norm clip 1, dropout 0. Use the same deterministic settings, float32 model, TF32 off and float64 physical updates. |
| Schedule | Batch 24 complete trajectories, 35 updates per epoch, 100 epochs, 3,500 updates per seed. Linear warm-up for 175 updates, then cosine decay to 10% of peak. Preserve E003 handling of non-finite loss. |
| Inference | Starting with the preparation and $T_0$, compute $\widehat q_{k+1}=\widehat q_k+h s_q z_k^q$ from the last visible row. Append predicted $n,j$ and prescribed $v_{k+1}$ only if $k<99$. Keep the full causal prefix. |

Do not tie the input and output matrices, inject noise, add features, restrict history, impose conservation, train on self-generated data, retune hyperparameters or extend the schedule. The E003 peak was selected on validation using seed 42. State this asymmetry when interpreting the comparison. Identical seeds fix data order but need not align all initial tensors across depths.

## 3. Matched evaluation

1. Reuse [E003 scoring](../E003/e3_score.py) and [evaluation](../E003/e3_eval.py), including thresholds, non-finite handling and phase definitions. Record exact-history losses, validation rollouts and P/D branch tests every epoch. Record training rollouts every five epochs and regular checkpoints every ten. Save initial, best and final states distinctly. Epoch 0 is ineligible. Earliest minimum wins.
2. For each seed select the minimum over epochs 1 to 100 of $\mathrm{median}_{f}\max(\bar R_{n,f},\bar R_{j,f})$ on the 36 validation families. $\bar R$ averages resolved driven cases within a family. $R_q$ is total absolute error across steps 1 to 100 and space divided by the reference departure from rest on the same grid and steps. Report Z drift and unresolved cases separately. Preserve the original frozen-state verdict rule.
3. Compare **best with best** for matching seeds, families and drives. Report final with final separately. For each field average each family's driven mean over the five seeds, then take the median over families. Report both medians and their difference (E004 minus E003, negative favours E004). Recompute the difference on each of 10,000 paired resamples of whole families within well class using the same indices for both depths, seed 20261219. Give 95% percentile intervals and separate seed results. Report failures explicitly. Do not infer equivalence from an interval crossing zero.
4. Retain the E003 baseline comparisons, per-phase one-step errors, P/D branch contrasts after 1, 4 and 8 steps, stability under perturbation, bulk and tail continuity, particle number, negative mass, feasibility, central flux and left population. Include learning curves, time, peak VRAM, worst cases and the known weak-response case V1A065 L. Keep the non-finite cases in the accounting. Report any change in behaviour or cost without changing the scoring rules.

## 4. Resolve the sensitivity matrix in space and time

Read [the original implementation](../E003/e3_inspect.py) and the [worked example](E004-monitor-guide.pdf). Keep its B view, its C matrix and its scaling. A single block still reads the entire prefix. Evaluate the frozen model in evaluation mode on **exact histories**. Differentiate the predicted dimensionless rates before the external state addition. All derivatives hold other inputs fixed.

Let $i=k+1$ be the forecast row for interval $k$, and $r$ an input row. Rows $r>0$ represent $T_{r-1}$. Let $a$ denote an output field in $\{n,j\}$, $b$ an input field in $\{n,j,v\}$, and $p,q$ their spatial indices. With $\widetilde X^b=X^b/\sigma_b$ define

$$
J^{a\leftarrow b}_{irpq}=\frac{\partial z^a_{i,p}}{\partial \widetilde X^b_{r,q}},
\qquad D_i=\sum_{r=0}^{i}\sum_{a,b,p,q}|J^{a\leftarrow b}_{irpq}|^2 .
$$

The six field pairs partition each $255\times383$ Jacobian block. Retain both signed values for selected slices and squared magnitudes for aggregation. Use one denominator across all six pairs and all visible rows.

$$
C^{a\leftarrow b}_{ir}=\frac{\sum_{p,q}|J^{a\leftarrow b}_{irpq}|^2}{D_i},
\qquad C_{ir}=\sum_{a,b} C^{a\leftarrow b}_{ir}.
$$

- The resulting $101\times101$ matrix must agree with `e3_inspect.sensitivity` on identical inputs and weights. Keep the zero forecast row 0 and zero future triangle. Column 0 is a possible source. Include it in $D_i$ and display it separately as preparation. If $D_i=0$, keep zero arrays and label the row as having no local sensitivity. Detect non-finite gradients separately.
- For $r\ge1$ the lag is $\ell=i-r$ and the physical delay is $\ell h$. The present is lag 0. Use $x_p=(p-63.5)0.2$ bohr for density and potential, and $x_p=(p-63)0.2$ bohr for current. For exact binning use integer coordinates $2p-127$ on sites and $2p-126$ on links, in units of 0.1 bohr.
- For each forecast form a joint map $M_i^{a\leftarrow b}(\ell,d)$ by summing $|J|^2/D_i$ over pairs with $d=|x_p^a-x_q^b|$ at row $r=i-\ell$. Sum over distance to recover the corresponding field-pair C entry. The complete map plus preparation sums to one for nonzero rows. Record $D_i$, raw bin counts and the mean per available spatial pair alongside total share. Mask unsupported bins. A bin with many pairs can have high mass even under uniform sensitivity.
- Keep the original scaled units for C. If a signed derivative is shown in physical rate units multiply by $s_a/\sigma_b$ and label units. A physical increment has an additional factor $h$. Neither belongs in the normalised C totals.

## 5. Monitor and figures

Extend the live monitor under E004. Compute the expensive gradients outside the training loop with the existing chunked backward pass. Reduce squared gradients in float64 while each chunk is available. Store compact summaries and retrieve signed slices on demand or from a bounded cache. Avoid saving the full trajectory Jacobian. Keep the monitor usable while training and before sensitivity files exist.

| View | Required display |
| --- | --- |
| Time | Original C with forecast row vertically and source row horizontally. Select a forecast and show its lag profile in a.u., preparation separately, present, previous four and earlier shares. |
| Space | At a selected forecast, source and field pair, plot signed $J$ against input position horizontally and output position vertically. Use a diverging scale centred on zero, with site/link coordinates. Allow squared share and label the denominator. |
| Joint dependence | Show time lag horizontally and absolute separation in bohr vertically. Provide the total and all six input → output pairs. Show distance and lag marginals and toggle total share versus per-pair mean. Provide a fixed output position slice, input position against lag, to inspect the two sides of a well. |
| Comparison | Show matched E003 and E004 maps and a signed difference on common axes and scales. Display case, split, seed, checkpoint type, epoch, query time and drive switches. Distinguish unavailable rows from zero. Never silently substitute a nearby checkpoint or a different example. |

Keep the existing pool and separate autonomous rollout view. Use the same exact solver inputs for both depths. For the paired sensitivity figures use each seed's selected checkpoint and a fixed panel of validation families V1S021, V1D037 and V1A029 under C, P, L and D. Show V1A065 L separately as an E003 failure case. Use V1D001 P, $k=45$, as a labelled training demonstration matching the E003 guide's input. Its displayed weights were at epoch 100. Compare that snapshot only with epoch 100.

Display the full time course for the panel, including onsets, the second switch on P/D, and late evolution. For static report slices use the current source and lags 1, 4 and 8 where available. Mark the switch row using the **interval** index. Keep lags without support out of averages, give contributing counts and show variability across seeds. The fixed panel illustrates mechanisms. Performance estimates use all validation families.

## 6. Verification and handoff

- Check the parameter count and one-block trace, prefix equality, independence of future inputs, exact resumption, a one-batch overfit, the copy prediction and zero Jacobian at initialisation. Confirm monitor on/off equality, unchanged gradients and random state. Verify held-out sealing and refuse output paths inside E003.
- Compare the new reductions against the original C and a direct small Jacobian. Check field slices, all marginals, signs, time offsets, half-grid distances, counts, preparation and zero rows. Use the analytical fixture in the guide and a uniform fixture. Check selected signed entries by centred finite differences in scaled coordinates with a step-size sweep. Record tolerances and results. A deliberate row shift or half-site error must fail.
- Test monitor controls and render actual pages at one and four blocks. Save labelled screenshots and figures. Have an independent reviewer check the paired statistics and the Jacobian reduction. Reproduce a short seeded run in a clean checkout and verify a saved checkpoint's evaluation.
- Commit a laboratory report in both Markdown and PDF under `experiments/E004/report-e004-001/`. Open with the paired results, uncertainty, cost and strongest failure. Include compact machine-readable evidence, hashes, commands, test log, figures and an illustrated guide to the implemented controls. Keep the design example separate from measured panels. Update the state record. Keep large arrays, data, logs and weights local.
- Return the branch and commit, report paths, commands to launch the monitor, checks, limitations and any deviations. Stop for Jack's review before publication or merge. Leave the test benchmark sealed.

**Interpretation.** A large entry identifies local sensitivity of a trained one-step predictor under a specified scaling. Independent changes to one row can violate physical constraints. Spatial mixing occurs in several projections. The six maps alone cannot establish which head is responsible, whether a shorter history would suffice, or the physical memory kernel of TDDFT. Those questions need distinct controls.
