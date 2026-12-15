# Interpretation for the report of the E001 box study

Written by the lead developer. Each `## key` below is one passage of the report. Measured values
are quoted by name in braces and filled in by box_report.py from the measurement, so no number
here can differ from the tables. Statements of interpretation say so.

## revision
This is revision 2 of the readout of `box-001` and `check-001`. No trajectory was generated or changed, the run was not checked again, and protocol Revision 3 stands as recorded. Revision 1 is kept unchanged in `experiments/E001/report-box/`. Athena reviewed it on pull request 10 and recommended changes. Her six findings are all in the code that reads the evidence. None is in the measurement. Each is fixed here and pinned by regression tests.

| Finding | What revision 1 did | What revision 2 does |
| --- | --- | --- |
| 1. The first failing sample was counted as usable | It gave the time of the first sample above the level as the adequate duration: {first_above_rule_nom_au}, {first_above_rule_wide_au} and {first_above_rule_g208_au} a.u. at D = 10⁻⁴. Intervals, starts and costs followed from it | The last sample inside the level, the first sample above it and the first sample not certified are kept apart. Durations, intervals, starts and costs come from the last sample inside: {adequate_rule_nom_au}, {adequate_rule_wide_au} and {adequate_rule_g208_au} a.u. The same holds at a lapse of the certificate |
| 2. A table with frames missing still read as a whole-run result | It took whatever rows a series had | The table must have the row counts its check recorded, and each series must hold frames 0 to 640 once each, at the right times, with finite values. Otherwise the candidate has no adequacy. A check made from this revision on also records the SHA-256 of its table |
| 3. The pilot given to the report was not tied to the pilot the check accepted | It decided the verdict before looking at the pilot directory | Run ID, manifest and check must equal those the box check recorded, and the pilot must still be a current PASS, before anything is read from it. Otherwise what depends on it is NOT RUN and READY is withheld |
| 4. A run compared with itself counted as a reproduction | It accepted any comparison whose two counts agreed | The comparison command refuses one directory given twice. The report requires another run ID, another manifest and all {planned_trajectories} planned trajectories |
| 5. A comparison of finite boxes was worded as a bound on wall effects | It quoted the certificate bound as the largest wall effect in a stored window | Section 4 separates what is measured from what is estimated, gives the measured distance between the ±40.9 and ±80.9 bohr runs on the central 128 points, and shows the ±{sensitivity_radius} bohr probe as a sensitivity test |
| 6. The listed command did not reproduce the verdict | Its report command left out the reproduction arguments | The commands below include the comparisons, and the report prints the command it was made with |

The central result is unchanged: no candidate box supports 32 a.u. at D = 10⁻⁴. Every adequate duration is one sample, 0.05 a.u., shorter than revision 1 said, and the counts that follow from it change with it.

Two changes go beyond the six findings, and both are the lead's judgement. The recommendation now prefers storing the whole ±40.9 bohr grid to storing its central 128 points. Athena's review notes that a stored crop needs the edge flux and a number check on the full grid, and a stored full grid has both already, so the storage contract need not change. And one concern is added, on pulse edges and a coarser model time step, raised by a configuration Jack passed to the lead on 15 December 2026.

The independent reviewer's scorecard is of the run, the check and revision 1's reader. {readout_review}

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

**Comparison.** The grids are nested, so a smaller box is compared with a larger one on the larger grid after extension with zeros. Nothing is renormalised or interpolated. For N electrons D(a, b) = dx Σ |a − b| / (2N), as in the brief. A level is exceeded at a first stored sample. The sample before it is the last one inside the level, and the crossing itself lies between the two, 0.05 a.u. apart.

**Reference and certifier.** No finite box is an unbounded domain, and nothing here measures the error of a box against one. What is measured is agreement between finite boxes: each candidate against the ±40.9 bohr reference and against the ±80.9 bohr certifier, and those two against each other inside each candidate's walls. For a candidate, the difference between its distance to the reference and its distance to the certifier is at most twice the distance between those two inside the candidate's walls, plus a number slack. That holds for any arrays. The protocol calls the reference certified for a candidate at a level of D while that bound is at most a tenth of the level, which tests the reference against a box twice its size. Whether the certifier is itself free of its own walls is an estimate and is labelled so wherever it is used: at the lattice's largest group velocity of 5 bohr per a.u., the bulk of what its walls reflect arrives inside a candidate no earlier than {certifier_felt_g208} a.u. (±20.9) to {certifier_felt_nom} a.u. (±12.9). From then on the protocol adds an allowance from the mass found far out in the certifier at 15 a.u.

**How the protocol changed.** Revision 1 certified the reference from the inward part of its stored flux. The independent reviewer, deriving its predictions before any code or result existed, showed that this cannot work: the stored flux is a net current, and a returning wave under a stronger outgoing one never shows as inward. Revisions 2 and 3 replaced it with the measured certificate above. Both were made before any official run. The reviewer also showed that the two exact relations in the check hold for any arrays, so they test the comparison code and not the trajectories.

**Adequacy rule,** chosen by Jack before the measurement. A candidate box is adequate while its density stays within D = 10⁻⁴ of the certified reference for all six systems. Its adequate duration ends at the last stored sample inside the level. The first sample above the level is reported beside it and is not part of the duration. The 10⁻⁶ level is reported the same way.

**No wavefunction on disk.** Every state was held in RAM, reduced to densities and diagnostics, and discarded. The storage audit of the run found no state file.

## commands
Run from the project root with the project environment, one BLAS thread. The first three steps made the evidence at revision `45ba4d9`. The last two read it and were run at the report's own revision, into new directories.

| Step | Command |
| --- | --- |
| Tests | python -m pytest -q experiments/E001 agent_connection |
| Generate | python experiments/E001/run.py --stage box --run-dir runs/E001/box-001 --pilot runs/E001/pilot-001 |
| Check | python experiments/E001/check.py --stage box --run-dir runs/E001/box-001 --pilot runs/E001/pilot-001 |
| Reproduce, in a clean clone of `45ba4d9` | python experiments/E001/run.py --stage a --run-dir runs/E001/cal-r03, then --stage b --run-dir runs/E001/pilot-r02 --calibration runs/E001/cal-r03 --families S3,D3,A3, then --stage box --run-dir runs/E001/box-r01 --pilot runs/E001/pilot-r02, each followed by check.py with the same arguments |
| Compare | python experiments/E001/compare_runs.py runs/E001/box-001 runs/E001/box-r01 --out runs/E001/box-r01-compare-2, and likewise cal-001 with cal-r03 and pilot-001 with pilot-r02 |
| Report | python experiments/E001/box_report.py --box runs/E001/box-001 --pilot runs/E001/pilot-001 --reproduction runs/E001/box-r01-compare-2 --reproduction runs/E001/cal-r03-compare-2 --reproduction runs/E001/pilot-r02-compare-2 --out runs/E001/box-001/readout-r2b |

Without a --reproduction argument the report has no reproduction in evidence and its verdict is BLOCKED. Only the comparison of `box-r01` counts towards the verdict. The other two are shown beside it.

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

## finding
No candidate box is adequate for the full 32 a.u. under the rule. Walls at ±12.9, ±16.9 and ±20.9 bohr stay within D = 10⁻⁴ of the reference through {adequate_rule_nom_au}, {adequate_rule_wide_au} and {adequate_rule_g208_au} a.u., so each further 4 bohr of wall distance buys {gain_rule} a.u. The ±40.9 bohr reference stays within {max_d_g408_g808} of the ±80.9 bohr box for the whole run. This covers three systems under B+. L and W put more density at the walls and were not run.

## recommendation
Lead's judgement, for Jack to decide: simulate and store with walls at ±40.9 bohr, all 408 points, and cut the model's points out when windows are made. That keeps 32 a.u., 128 tokens and the storage contract. On the central 128 points the ±40.9 and ±80.9 bohr runs agree to D = {agreement_nom} under B+, a measured agreement of two finite boxes and not a bound. About {hours_wide_simulation} h in one process and {gib_wide_simulation_whole} GiB. If the box must stay closed: ±20.9 bohr through {adequate_rule_g208_au} a.u. Main uncertainty: L and W. Next step: L and W on the two largest boxes, {lw_trajectories} trajectories. Next owner: Jack, with Athena.

## dataset_readout
Two of the eight training requirements are fully supported today and six partly. Changes are listed, none implemented. In the pilot, {repeats_share} of examples repeat another, a trajectory is worth {diversity_n_effective_2e} independent examples at the median, and twelve families span {diversity_dims_all_2e} directions. The model has {budget_parameters} parameters at any box size. A forward pass costs {budget_cost_168} times as much at 168 tokens and {budget_cost_208} times at 208.

## validation
Every new trajectory was held to the limits of the brief, on its own grid, with its own undriven control. The reused pilot trajectories were accepted only while the pilot's latest check is a current PASS and each archive matches the pilot's manifest. The two exact relations in the table (`box.triangle` and `box.mass_bound`) hold for any arrays, so they guard the comparison code and say nothing about the trajectories.

The independent route was written by `claude-numerics` from the equations, before any result existed, and frozen in four commits that are merged without squashing. It was recomputed by the checker for 57 cases on all five grids, the reused pilot grids included. Those pilot trajectories of the sentinels had not been compared with an independent density before.

**What the independent review changed and what it left open.** The reviewer's findings before the run are in the protocol's own change lists. After the run it recomputed every distance, crossing, certificate bound and lapse from the stored archives with its own code and found them equal frame for frame. It found two defects in the report code, both fixed before this report was generated and both pinned by a test: the bracket of a crossing time was taken from one system instead of the earliest over the six, and a departure in the very frame the certificate lapses was reported as certified. Two further findings are reported here and not acted on, because acting on them would change the protocol or the reviewed checker after the measurement. First, the condition the protocol gives for its probe at 15 a.u. covers a wave emitted when the pulse starts and not one emitted when it ends. Using the lattice's speed limit alone, the probe should read the mass beyond ±{sensitivity_radius} bohr. The reviewer computed what that does, and section 4 of this revision computes it again from the stored densities: {sensitivity_lapses}, and {sensitivity_adequacy}. Second, when a pair cannot be measured the checker lists the measurement `box.distance` among the failed mandatory checks. It fails safe and does not occur in this run.

The reviewer also tested, on this run, the certificate that Revision 1 had proposed. In four of the six systems the inward part of the reference's stored flux through ±20.9 bohr integrates to less than 10⁻²⁶ electrons over the whole run, while twice the measured distance between the reference and the certifier inside reaches 1.3 × 10⁻⁵ to 3.1 × 10⁻⁵. The flux certificate would have certified the reference throughout.

One known error in the merged pilot checker, found by `claude-solver` and by the reviewer independently: its diagnostic for the mass outside the nominal box leaves out the two sites at exactly ±12.9 bohr, so the pilot report's largest value of 8.7 × 10⁻⁵ electrons should read {outside_mass_nom_wide}. It decided nothing there. The merged code is unchanged, and this study counts those sites by index.

## differences
The three pairs Jack asked for, under B+. Each row gives the range of first crossings over the six systems, then the worst case.

All six systems cross both levels in every pair, so no pair of candidates agrees to 10⁻⁴ for the whole run. The first departure of any size, measured as a growth of 10⁻¹⁰ from frame 0, is at {departure_nom_wide} for the smallest box, long before either level. The largest distance between candidates is {max_d_nom_g208}, between ±12.9 and ±20.9 bohr ({max_d_nom_g208_where}). Integrated over the run, the induced-response ratio of brief §4 is {ratio_nom_wide} at most between ±12.9 and ±16.9 bohr, well inside the brief's proposed 0.10. The two measures answer different questions: the ratio averages over the whole run, most of which is before the walls are felt, and the distance is taken frame by frame.

The undriven runs agree between all boxes to round-off at every frame, so the boxes share one ground state and every difference above is made by the drive.

## reference
Each candidate against the ±40.9 bohr reference, and each of the four against the ±80.9 bohr certifier. Three kinds of statement are kept apart below: what was observed directly, what was measured between the two largest boxes, and what is estimated about the certifier.

**Observed directly.** The first sample above each level is the same frame against the reference and against the certifier, for all three candidates. The reference itself first differs from the certifier by more than 10⁻⁶ at {first_strict_g408_g808} and never by 10⁻⁴ (largest D {max_d_g408_g808}, over all 408 points).

The adequate durations lie on a straight line in the wall distance: {gain_rule} a.u. per 4 bohr at 10⁻⁴ and {gain_strict} a.u. at 10⁻⁶, which are speeds of {speed_rule} and {speed_strict} bohr per a.u. Extended along that line, walls near ±{wall_for_whole_run_rule} bohr would be needed for 32 a.u. at 10⁻⁴. That figure is an extrapolation and an estimate. It agrees with the one box measured beyond it: ±40.9 bohr does stay inside 10⁻⁴ of the ±80.9 bohr box for the whole run.

**The certificate.** By the protocol's rule the reference is certified for the largest candidate at the 10⁻⁴ level {certified_rule_g208}, and at the 10⁻⁶ level {certified_strict_g208}. Every adequate duration in the table at the end of this section ends inside that span, and before the earliest time the estimate below gives for the certifier's walls.

## agreement
Read by the report from the stored densities of the two runs under B+, on the points a model would be given. This is the measured agreement of two finite boxes. It is not a bound on the error of either against an unbounded domain.

On the central 128 points the ±40.9 and ±80.9 bohr runs differ by D = {agreement_nom} at most over the whole run ({agreement_nom_where}). They first differ by more than 10⁻⁶ {agreement_nom_first_strict}, and by more than 10⁻⁴ {agreement_nom_first_rule}. Twice these distances plus the number slack reproduce the series the check stored to {agreement_table_difference}, so the archives and the table say the same thing.

## sensitivity
The protocol's allowance for the certifier reads the mass beyond ±60.9 bohr at 15 a.u., a radius that assumes emission when the pulse starts. From the lattice's speed limit alone the radius is ±{sensitivity_radius} bohr. The report reads the mass beyond it from the stored densities, {sensitivity_probe_mass} electrons at most, which makes the allowance {sensitivity_probe_bound} in place of {certifier_probe_bound}, and applies the certificate and the rule again. Result: {sensitivity_lapses}, and {sensitivity_adequacy}. The protocol's result stands as recorded. This table is a sensitivity test of it. So is the margin of one tenth: it compares finite boxes and proves nothing about an unbounded one.

## reflection
What leaves, and what it does on return. All measured in the ±80.9 bohr run.

The pulses shake off a small part of the density. By the end of the run up to {escaped_nom} electrons have passed ±12.9 bohr ({escaped_nom_system}), {escaped_wide} have passed ±16.9 and {escaped_g208} have passed ±20.9. In a box with a wall there, that mass comes back. Figure 4 shows it: the difference between a candidate and the largest box starts at the candidate's walls and moves inward. Figure 6 shows the size: D is far above the escaped mass and follows its square root. That is what interference between the returning wave and the bound density gives, since the density then changes by an amplitude and not by a probability. This reading is the lead's interpretation, and the reviewer derived the same law before the run.

`claude-solver` found a second, smaller effect in a separate test held in RAM, which this report does not rerun: the reversed pulse also acts on electrons that have already left a small box, and that moved the density inside by D of about 5 × 10⁻⁶ by 32 a.u. It is below the rule's level and above 10⁻⁶.

B+ is not the most demanding drive. Over the twelve pilot families, the largest population next to the nominal walls is {edge_ratio_L_2e} times larger under L than under B+ with two electrons, and {edge_ratio_L_1e} times with one. W is second. If D follows the square root of that population, L would cross each level sooner than B+ did. This study did not run L or W, so the adequate durations here are upper limits for them.

## cost
Measured wall time and archive size per trajectory, one process and one thread. The two reused boxes are from the pilot's run record and the new ones from this run, which took {run_minutes} minutes with a peak of {run_peak_gib} GiB. The certifier box dominates both. It is needed once, for this study, and not for production.

A larger box costs more per trajectory and more tokens, and a shorter run costs less of both. Counted to the last sample inside the rule, each candidate gives: ±12.9 bohr, {intervals_nom_adequate} intervals and {starts_nom_adequate} training starts per trajectory; ±16.9 bohr, {intervals_wide_adequate} and {starts_wide_adequate}; ±20.9 bohr, {intervals_g208_adequate} and {starts_g208_adequate}. Counted to that sample, Dataset v1 would take {hours_nom_adequate} h and {gib_nom_adequate} GiB at ±12.9 bohr, {hours_wide_adequate} h and {gib_wide_adequate} GiB at ±16.9 bohr, and {hours_g208_adequate} h and {gib_g208_adequate} GiB at ±20.9 bohr, in one process. The pilot's B drives start their second pulse as late as interval 240, which the first of these cannot hold at all.

Simulating at ±40.9 bohr costs {wall_2e_reference} s per two-electron trajectory, so Dataset v1 would take about {hours_wide_simulation} h in one process. Revision 1 said that several processes in parallel would divide that time. A timing test by the lead on 15 December, held in RAM and outside the checked evidence, found that they do not on this machine: two concurrent two-electron trajectories at 408 points gave 1.2 times the throughput of one, and four gave 0.9 times. Each trajectory took 44 s alone, 72 s beside one other and 197 s beside three others. The propagation at this size is limited by memory traffic and not by the number of cores. `claude-solver` measured a peak of 1.8 GiB for one of them. Stored whole it is {gib_wide_simulation_whole} GiB, and stored as the central 128 points {gib_wide_simulation_central} GiB. Stored whole, one set of trajectories serves a model on 128, 168, 208 or all 408 points. On all 408 an eight-frame window is {tokens_reference} tokens and a forward pass costs {budget_cost_reference} times one on 128, by the same arithmetic as section 8.

## discussion
**Measured.** The crossing times, maxima, escaped masses and costs above, for three systems, two sectors and one driven case. The certificate of the reference, against a box twice its size. The agreement with an independent route on every grid.

**Interpretation.** That the departures are reflections interfering with the bound density. That the straight line in wall distance continues beyond ±20.9 bohr, which one measured point supports. That L and W would depart sooner.

**Numerical limits.** Every comparison here is between finite boxes. The certificate compares the reference with the ±80.9 bohr box, and nothing compares that box with a larger one. By the group-velocity estimate the bulk of what its walls reflect reaches a candidate no earlier than {certifier_felt_g208} a.u., and every adequate duration in this report ends before then. The estimate is not a strict limit, since the lattice propagator has a small tail ahead of the front. After that time the protocol adds an allowance of {certifier_probe_bound}, from {certifier_probe_mass} electrons found beyond ±60.9 bohr at 15 a.u. The allowance is exact for one electron and leaves out a term for two, and its radius is not cautious enough. Section 4 shows what the cautious radius changes. A crossing is located to one sample: the last one inside the level and the first one above it are 0.05 a.u. apart.

**What this is not.** Three hand-picked systems are not the 240 families of Dataset v1. A deeper or wider well, or a stronger tilt, would shed more or less. Nothing here is evidence about a trained model.

**The strongest counterexample to the recommendation.** The recommendation rests on ±40.9 bohr agreeing with ±80.9 bohr, and that was measured for B+ only. If L sheds several times more, their distance, {max_d_g408_g808} under B+ over all 408 points, could approach 10⁻⁴ late in the run.

## concerns
| Concern | Why it matters | Smallest step |
| --- | --- | --- |
| L and W were not run | They put {edge_ratio_L_2e} times (two electrons) the population at the walls that B+ does | Repeat this study's driven case with L and W on the ±40.9 and ±80.9 bohr boxes: {lw_trajectories} new trajectories, about {lw_minutes} minutes. The pilot already holds L and W on the two smallest boxes |
| Generation at ±40.9 bohr does not fit one night on this machine | About {hours_wide_simulation} h in one process, and more processes do not divide it (section 6) | Plan for 15 to 18 h with two processes, or shorten the run, or accept a smaller box with a shorter adequate duration. A faster propagator would be a new solver and would need its own validation |
| The sampling law for the 240 families is not fixed | Nothing can be generated, and deeper wells or stronger tilts change how much escapes | Athena fixes ranges for depths, widths, centres and tilts, and the worst corner is added to the box test |
| The pulses switch on and off within one interval | A sudden switch is what sheds the fast tail. A smooth envelope might shed far less and make a smaller box adequate | One sentinel with a ramped pulse, as a separate small test. Not measured here |
| A model on part of a larger box sees an open system | Number is not conserved inside its points, and the first moment and the left population are whole-box quantities | Store all 408 points, so the number check and the flux at any edge are on file and the schema is unchanged. Cut the points out when windows are made, and state the scores on the points the model sees |
| Pulse edges and a coarser model time step | A model stepping 0.10 or 0.20 a.u. reads every second or fourth frame. Three pilot families (S2, D2, A2) use a pulse of 10 intervals, which ends inside a step of 0.20 a.u. | Put every switch time of Dataset v1 on a multiple of four intervals, or say how a drive that changes inside a model step is given to the model. To be settled with the sampling law, before generation |
| The training code does not exist yet for eight frames | Six of the eight requirements are only partly supported | The changes of section 7, before any training |
| The dataset tests new potentials only | Drive shape, amplitude, onset and length are the same in every split | Decide what else is held out before generating |
| The probe radius of the certificate is too generous after 25.6 a.u. | It assumes emission at the start of the pulse only. Section 4 shows that the cautious radius changes no adequate duration | Athena asks that it be kept as a sensitivity test, which this revision does. A later protocol revision could adopt the cautious radius |
| Evidence rule gaps left from the pilot review | A run record edited after a pass, or a file added, is not noticed until the next check | Unchanged since revision 2 of the pilot report. For Athena to rule on |

## conclusion
In the nominal box the hard walls first move the density by more than 10⁻⁶ at {first_above_strict_nom_au} a.u. and by more than 10⁻⁴ at {first_above_rule_nom_au} a.u., so it is adequate through {adequate_strict_nom_au} and {adequate_rule_nom_au} a.u. A box of ±20.9 bohr only moves the second to {adequate_rule_g208_au} a.u. Under the rule Jack chose, none of the three candidates supports a 32 a.u. trajectory.

One recommendation: before freezing Dataset v1, run L and W through the same test on the two largest boxes, and choose between two designs. The first keeps a closed box and shortens the trajectory to what that box supports. The second simulates in a box of ±40.9 bohr, stores all 408 points and gives the model the central 128, or more. It keeps the duration, the token count and the storage contract, and the model then sees an open system from which up to {escaped_nom} electrons leave. The lead prefers the second. Its cost is about {hours_wide_simulation} h of compute in one process and {gib_wide_simulation_whole} GiB, and its risk is the untested L drive.

