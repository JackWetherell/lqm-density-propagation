# Interpretation for the report of the E001 box study

Written by the lead developer. Each `## key` below is one passage of the report. Measured values
are quoted by name in braces and filled in by box_report.py from the measurement, so no number
here can differ from the tables. Statements of interpretation say so.

## aim_and_method
**Aim.** Decide how large the simulation box must be, and how long a trajectory can run, before the hard walls change the stored density. Jack asked for this on 14 December 2026, before any decision to freeze Dataset v1. The protocol was fixed and committed before any new trajectory was generated.

**Systems.** The three sentinels of the pilot, S3 (single well), D3 (symmetric double well) and A3 (asymmetric double well), with one and with two electrons. Each runs undriven (Z) and under B+, a tilt of 0.05 hartree per bohr for 1 a.u., then the same tilt reversed from 6 to 7 a.u. Spacing 0.2 bohr, time step 0.05 a.u., 640 intervals, 32 a.u. Hartree atomic units throughout.

| Box | Interior points | Walls (bohr) | Role | Source |
| --- | --- | --- | --- | --- |
| nom | 128 | ±12.9 | candidate | reused from the pilot |
| wide | 168 | ±16.9 | candidate | reused from the pilot |
| g208 | 208 | ±20.9 | candidate | new |
| g408 | 408 | ±40.9 | reference only | new |
| g808 | 808 | ±80.9 | certifies the reference only | new |

**Comparison.** The grids are nested, so a smaller box is compared with a larger one on the larger grid after extension with zeros. Nothing is renormalised or interpolated. For N electrons D(a, b) = dx Σ |a − b| / (2N), as in the brief. A first crossing is the first stored frame at which D exceeds a level, to one frame, 0.05 a.u.

**Reference and certifier.** The ±40.9 bohr box stands in for an unbounded domain only while nothing that came back from its own walls has changed the density inside a candidate. That is measured against the ±80.9 bohr box. For a candidate, the difference between its distance to the reference and its distance to the certifier is at most twice the distance between those two inside the candidate's walls. The reference is certified for a candidate at a level of D while that bound is at most a tenth of the level. The certifier's own walls cannot be felt inside a candidate before {certifier_felt_g208} a.u. (±20.9) to {certifier_felt_nom} a.u. (±12.9), at the lattice's largest speed of 5 bohr per a.u. After that a bound on the certifier itself is added, from the mass found far out in it at 15 a.u.

**How the protocol changed.** Revision 1 certified the reference from the inward part of its stored flux. The independent reviewer, deriving its predictions before any code or result existed, showed that this cannot work: the stored flux is a net current, and a returning wave under a stronger outgoing one never shows as inward. Revisions 2 and 3 replaced it with the measured certificate above. Both were made before any official run. The reviewer also showed that the two exact relations in the check hold for any arrays, so they test the comparison code and not the trajectories.

**Adequacy rule,** chosen by Jack before the measurement. A candidate box is adequate up to the first time its density departs from the certified reference by D = 10⁻⁴, the earliest over the six systems. The 10⁻⁶ crossing is reported beside it.

**No wavefunction on disk.** Every state was held in RAM, reduced to densities and diagnostics, and discarded. The storage audit of the run found no state file.

## commands
Run from the project root with the project environment, one BLAS thread:

| Step | Command |
| --- | --- |
| Tests | python -m pytest -q experiments/E001 agent_connection |
| Generate | python experiments/E001/run.py --stage box --run-dir runs/E001/box-001 --pilot runs/E001/pilot-001 |
| Check | python experiments/E001/check.py --stage box --run-dir runs/E001/box-001 --pilot runs/E001/pilot-001 |
| Report | python experiments/E001/box_report.py --box runs/E001/box-001 --pilot runs/E001/pilot-001 --out runs/E001/box-001/readout |

Machine-readable results are beside this report: metrics.json, residuals_summary.csv, manifest_compact.json and test_log.txt. The full residual table stays with the run, and its SHA-256 is in residuals.sha256. Raw trajectories stay local, outside Git.

## pipeline
Jack and Athena propose eight requirements for training. Two workers checked today's code against them: `claude-data` the window, split and manifest code, and `claude-model` the rollout, metric and baseline code. `claude-model` wrote the rollout and metric code in E001a, so its part is a gap analysis and not an independent review. Nothing was changed. The table says what exists and what is missing.

| Requirement | Today | What exists | What is missing |
| --- | --- | --- | --- |
| 1. Eight history frames in | Full | `windows.window(history=8)`, tested row by row against the brief's contract | Nothing |
| 2. Eight future frames at once | Partly | `windows.target` returns one horizon per call. The start counts are right: {starts_32} starts per trajectory | Targets stacked with a mask for the end of a trajectory. The later drive rows that horizons 2 to 8 may read. A scale for the predicted changes |
| 3. Advance by one predicted frame | Partly | `rollout.rollout` rebuilds every window from its own frames through the shared builder | The rollout refuses a prediction of shape (8, G). It needs a second function that commits the first row and keeps the other seven |
| 4. Paired passes with a consistency loss | Partly | The builder already gives the second window when it is handed the frames up to k and one predicted row. {pairs_32} starts per trajectory have the nine frames a pair needs | A pair builder that cannot be handed the true frame k + 1 by mistake. The consistency score in `metrics`. A NumPy window carries no gradient, so in training the model side must put the prediction in |
| 5. Stationary ground-state starts | Full | Padding with the initial density and zero drive, tested, with a count of padded rows | Nothing |
| 6. Overlapping windows at stride one | Partly | `windows.valid_intervals` is a stride-one range for one trajectory | Nothing lists windows across trajectories or samples them by family, then drive, then start |
| 7. Split by family before windows | Partly | `families.group_key`, `assign_splits` and `leak_report`, and scaling statistics that never read held-out arrays | No saved split file. Nothing stops windows being made before the split is saved. The leak check passes silently over two copies of a potential on different grids |
| 8. Autonomous rollouts as the main test | Partly | A cold rollout from the initial density through the shared builder, with scores from rest | An eight-frame rollout. Scores by forecast horizon. Number drift and negative density frame by frame |

The smallest set of changes, with the interface each worker proposed. None is implemented.

| Change | Where | What it does |
| --- | --- | --- |
| `targets(n, k, horizons=8)` | `windows.py` | The eight (or nine) target frames with a boolean mask, in place of eight calls |
| `drive_ahead(u, k, horizons=8)` | `windows.py` | Drive rows k to k + 7. Horizon h may read the first h. It takes no density, so it cannot leak one, and `window` keeps its guarantee |
| `pair(n, u, k)` | `windows.py` | Both windows of a pair, the second built from the frames up to k and one empty row for the prediction |
| `fit_derived_scaling(...)` | `windows.py` | Scales for the change at each horizon, for the response, and for the potential plus drive |
| `save_assignment`, `window_index`, `sample` | new `index.py` | A saved split, a list of (trajectory, start) by split that refuses to run without it, and the sampler |
| A production role and a dataset manifest | `manifest.py` | Dataset ID, source hashes, split hash and seed, history, targets, stride and scaling |
| Leak check across nested grids | `families.py` | Finds a pilot family regenerated on a wider grid, and fails when pairs stay uncompared |
| `rollout_horizons`, `exact_history_horizons` | `rollout.py` | Predictors that return eight frames, advancing by one, with the mask |
| `consistency`, `frame_distances`, `horizon_scores`, `frame_diagnostics` | `metrics.py` | The guide's C and E, scores by forecast horizon, and number and sign of the density frame by frame |
| `copy_horizons`, `linear_horizons` | `baselines.py` | The two simple baselines as eight-frame predictors |

Three points bear on the design. Only {design_driven_share} of the pilot's examples have a driven row in their input window, so almost all training is on free evolution after a pulse. The size of the target change grows almost in proportion to the horizon, by a factor of {design_change_ratio_2e} from the first to the eighth with two electrons, so an unscaled squared error would weight the eighth {design_weight_ratio_2e} times the first. Both were first seen by `claude-data` and are recomputed here on all 168 trajectories. And `claude-model` found in a scratch prototype, which this report does not rerun, that copying and linear extrapolation agree with themselves exactly in a free rollout, so the consistency score cannot rank them.

Questions the next brief has to settle, since the code cannot: whether the window contract of brief §6 or page 8 of the guide governs the later drive rows; whether late starts are dropped or late horizons masked; one scale per horizon or one for all; whether mirror images count as data, as augmentation or as tests; and the denominator of a score by forecast horizon.

## model_budget
Measured by `claude-model` as plain arithmetic from pages 1 to 3 and 7 of the architecture guide, with no framework installed. With a bias on every linear map, layer norms before attention and before the MLP, and no learned position table, the encoder has {budget_parameters} parameters for inputs B and C and {budget_parameters_input_a} for input A. The count does not depend on the box, because position enters as an input feature.

With patches of eight points the number of tokens in an eight-frame window equals the number of grid points. A forward pass costs {budget_cost_168} times as much at 168 points and {budget_cost_208} times at 208 as at 128, less than the square of the token ratio, because the terms linear in the tokens dominate: the part that grows with the square is {budget_quadratic_share_128} of the work at 128 points and {budget_quadratic_share_208} at 208. The attention maps grow by {budget_maps_168} and {budget_maps_208}. A paired pass costs {budget_pair_factor} times a single one in arithmetic and in stored activations, since the loss goes back through the first prediction. The memory figures are counts of stored values, not measurements.

A larger box need not mean more tokens. On 208 points, patches of thirteen give sixteen per frame and 128 tokens again, at the price of patches 2.6 bohr wide. The last table lists the patch sizes that divide each grid.

## dataset
The pilot's 168 nominal trajectories are the only sample of the proposed dataset that exists, so both measures below are made on them. Twelve hand-picked families give a median and a range per class. They are not a sample of the 240 families of Dataset v1, whose sampling law the brief leaves open. What follows from symmetry or from the drive table carries over. What depends on the wells chosen does not.

## repeats
Counted by `claude-data` from the stored arrays, through the same window builder that training will use. Two examples count as the same when every one of their sixteen density frames agrees to D ≤ {repeats_tolerance} and their eight input drive rows are equal. The counts are the same for any tolerance from 10⁻¹² to 3 × 10⁻⁶, and they equal a prediction the worker wrote from the drive table before the code existed.

Of {repeats_examples} examples with eight targets, {repeats_share} repeat another one. {repeats_within_share} come from undriven trajectories, which repeat a single example {starts_32} times. {repeats_shared_share} are the past that a B drive shares with its T drive. These two kinds are identical inputs. A further {repeats_mirror_share} are mirror images, on potentials that are symmetric about the centre of the grid: a different input, and a repeat only for a model trained with reflections. The full pair with nine targets gives the same shares.

## diversity
Measured by `claude-model` on the induced response, the density minus its initial value, of the 144 driven trajectories.

**Within a trajectory.** Consecutive examples are nearly parallel, with a median cosine of {diversity_cosine_1e}. By the participation ratio of their Gram matrix, the {diversity_starts_2e} starts of one trajectory are worth {diversity_n_effective_1e} independent examples at the median with one electron and {diversity_n_effective_2e} with two, and never more than {diversity_n_effective_max_2e}. Counted instead as directions holding 99.99% of the weight, one trajectory spans {diversity_dims_trajectory_1e} and {diversity_dims_trajectory_2e}.

**Across families.** All twelve families together span {diversity_dims_all_1e} directions with one electron and {diversity_dims_all_2e} with two, out of 2,048. If each family brought its own, the totals would be {diversity_dims_sum_1e} and {diversity_dims_sum_2e}. A held-out family lies almost wholly inside the span of the others: at most {diversity_outside_r8_max_2e} of its response is outside their eight leading spatial modes with two electrons. A shared span does not mean a shared map from past to future. Two families can use the same shapes at different frequencies, and that is what a model has to learn.

**Linearity.** The part of a tilt response that is not odd in the sign of the tilt is {diversity_tilt_even_min_2e} to {diversity_tilt_even_max_2e} with two electrons. After its second pulse, a B trajectory is given by the superposition of its T trajectory and a delayed copy to within {diversity_superposition_min_2e} to {diversity_superposition_max_2e}. So the data are close to linear response, and B+ and B− add little that T+ and T− do not hold. On the {diversity_mirror_families_2e} families that are symmetric about the grid centre ({diversity_mirror_family_names_2e}), T− and B− are exact mirror images of T+ and B+.

**One electron against two.** The two-electron response per electron is not a copy of the one-electron one. For the symmetric double wells the two are nearly orthogonal in space and time, with a median cosine of {diversity_electron_cosine_symmetric}.

## overfitting
Interpretation, by the lead from the two workers' numbers. No model has been trained, so none of this is a statement about forecast error.

**How much independent data there is.** The training part of Dataset v1 has {budget_training_starts_128} starts, which looks like half a start per parameter. The count that matters is far smaller. The brief already says families are the independent unit: 168 training families against {budget_parameters} parameters is {budget_parameters_per_family_128} parameters per family. {repeats_share} of the starts repeat another, a trajectory is worth {diversity_n_effective_2e} independent examples at the median, and new families mostly recombine shapes the others already hold. A model of this size can store 168 families outright. Whether it generalises then rests on how smoothly the dynamics change from one potential to the next and how densely the sampling law covers them, and neither is known yet.

**What the dataset can and cannot test.** As proposed, it can test new potentials inside the sampling law. It cannot test new drive shapes, since the same three profiles and the same rectangular timing are in every split. It cannot test new amplitudes, since each family has one. It cannot test a later onset, since every drive starts at interval 0, nor a longer time than it was trained on.

**Changes that are cheap and lower the risk,** in the order `claude-model` ranks them. Trajectories cost seconds, so each of these is minutes to an hour of compute.

| Change | Why |
| --- | --- |
| Keep T− and B− for validation and test only, and spend their share of training on more families | They are two of seven trajectories and are mirror images or near linear copies of T+ and B+ |
| Randomise the drive per trajectory: amplitude, pulse length, onset and profile. Hold one profile and one amplitude range out | The only way the benchmark can say anything about drives |
| An amplitude ladder on a subset of families | Tests amplitude transfer and reaches the regime where B no longer follows from T |
| A small test set outside the sampling law, and a few longer runs | Shows where generalisation stops |
| Sample starts at a stride of four to eight | Consecutive starts are nearly parallel, so little is lost per epoch |
| Train a smaller matched model beside the first | The proposal already asks that the simpler model be kept where it does as well |

Three further points for the training design. Undriven trajectories give {repeats_within_share} of all starts and each holds one example, so they need a weight. The targets need a scale per horizon. And asymmetric double wells have six parameters against three for the other classes, so 56 training families sample them about half as densely per axis. `claude-model` expects that class to generalise worst.
