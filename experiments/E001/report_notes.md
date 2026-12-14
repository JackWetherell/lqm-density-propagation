# Interpretation for the E001 lab report

The report generator inserts each section below under its heading. A section may quote a measured value only by name, in braces, and the generator refuses a name it did not measure. Sections not yet written appear in the report as NOT WRITTEN.

## finding

The iDEA adapter reproduces an independently written solution to D = {cal_independent_reference_value}, and all {pilot_stored} pilot trajectories pass every mandatory check, with {resolved_total} driven trajectories resolved. One step ahead, linear extrapolation misses by only {linear_R_low} to {linear_R_high} of the response, so the forecasting difficulty lies in the free rollout.

## recommendation

Decision requested from Jack: freeze Dataset v1 on the nominal box now, or settle the box first. I recommend settling the box first with one small study. Main uncertainty: the nominal box departs from the wider box above D = 10⁻⁶ from t = {box_departure_d6_earliest} a.u. and by up to {largest_box_d} later, inside the proposed criterion but ten orders above the calibration agreement. Next owner: Jack, then Athena for Revision 2.

## calibration

Reading. Every mandatory check of section 3 passes on {cal_stored} trajectories. The largest distance to the independent route is {cal_independent_reference}, and to its second route {cal_independent_cross_check}, both seven orders of magnitude inside the limit. This establishes that two separately written codes solve the same finite-grid problem. It says nothing about how well that grid, box and time step represent the physics, which the pilot's resolution study addresses.

Physical diagnostics, recorded and not judged. In the worst case the first driven step of the first moment is {cal_diagnostic_first_step_ratio_value} of the lattice double-commutator prediction, and the first moment moves against the tilt on every active frame. The work-energy relation on each constant-tilt segment holds to {cal_diagnostic_work_energy_value} Ha. The first moment shows every pulse edge at the predicted frame.

Controls. {cal_faults_caught} planted faults are rejected and none is serialised. The independent outputs that the checker recomputes reproduce the reviewer's frozen hashes in {cal_frozen_match} files.

What the checks cannot see. On a scratch copy the reviewer reversed the sign of the stored flux, and no mandatory check failed, because the brief sets no limit on the flux or on the other stored diagnostics. For this run the gap is covered by direct comparison: those fields agree with the reviewer's own reduction to {cal_diagnostic_X2_value} or better, the largest difference being in the second moment, in bohr².

## pilot_physics

Sample. All twelve families were admitted in both sectors. The smallest excitation gap is {extreme_gap_ha}, the smallest singlet-triplet gap {extreme_singlet_triplet_gap_ha}, and the largest exchange asymmetry {extreme_exchange_asymmetry}, against limits of 10⁻⁴ Ha for the gap and 10⁻¹⁰ for the asymmetry.

Invariants. Undriven runs stay at their initial density to D = {pilot_stationarity_value}. On the symmetric potentials the positive tilt equals the reversed negative tilt to D = {pilot_reflection_value}. Each reversal drive is identical to its tilt through frame q, where the largest D is {pilot_branch_density_through_q_value}, and separates afterwards by up to D = {pilot_branch_separation_after_q_value}.

Time step. Halving the time step changes nothing: D is at most {pilot_resolution_hdt_value}. The drive is piecewise constant and each interval is propagated exactly, so this tests the indexing of the drive and not a discretisation error.

Box. Against the wider box the induced-response ratio is at most {worst_box_ratio}, inside the proposed {readiness_ratio}. The distance at each frame says more than the ratio does (Figure 5). The two runs agree to round-off at first. They differ by more than 10⁻⁶ from t = {box_departure_d6_earliest} to {box_departure_d6_latest} a.u., depending on the sentinel, by more than 10⁻⁴ from t = {box_departure_d4_earliest} to {box_departure_d4_latest} a.u., and by up to {largest_box_d} late in the run. Over the same time the density at the outermost points of the nominal grid grows from at most {largest_initial_end_density} bohr⁻¹ to {largest_end_density} bohr⁻¹, and at most {largest_mass_outside} of an electron sits beyond the nominal walls in the wider run.

Grid. Against the finer grid the ratio is at most {worst_grid_ratio} and the distance reaches {largest_grid_d}. Part of it is there at t = 0, where the two grids give slightly different ground-state densities.

Interpretation, not measurement. The box effect is much larger than the escaped mass. I think the reflected tail interferes with the bulk density, so the error in the density scales with the tail's amplitude and not with its probability. The wider box has end-point densities of the same size as the nominal one, so it is not converged either. The comparison measures sensitivity to the wall position and does not bound the error.

Matched sectors, read from Figure 3 and not from a table. The one- and two-electron responses to the same tilt differ in size and in frequency, and not in the same direction for every family. In the symmetric double well D3 the two-electron response per electron is weaker and faster. In the asymmetric A3 it is stronger.

## strongest_counterexample

Strongest counterexample to the recommendation. I recommend settling the box before freezing. Against that: every condition of the proposed readiness rule is met, most with a wide margin. {resolved_total} driven trajectories are resolved where the rule needs 20 of 24 in each class and sector, and the box and grid ratios are at most {worst_box_ratio} and {worst_grid_ratio} against {readiness_ratio}. The brief defines a closed box with walls, so a density that reflects from them is the right answer to the stated problem and not an error. And Dataset v1 takes about {dataset_v1_hours} hours to regenerate, so freezing now and changing the box later would cost little compute. The case for waiting rests on the sealed test split, which should not be regenerated once sealed, and on what the benchmark is meant to stand for.

## discussion

Measured. Agreement of the adapter with an independent route on one anchor, at D = {cal_independent_reference_value}. Twelve development families in two sectors, {pilot_stored} trajectories with the resolution study, every mandatory check passed, no family quarantined, {pilot_state_files} files that hold or could hold a state. Clean-clone reproductions that agree to D = {repro_cal_r01_d} for the calibration and {repro_pilot_r01_d} for three pilot families, with identical control verdicts. Response sizes, baseline errors, and sensitivities to the box, the grid and the time step.

Interpreted. Why the box effect exceeds the escaped mass. What the comparison of sectors in Figure 3 means. Whether a closed box is the right target.

Numerical limits. On a fixed grid the trajectories are exact to about 10⁻¹³ in D. Against a finer grid or a wider box they move by about 10⁻³ late in the run. A model trained on these data learns the closed nominal box, reflections included. That is a property of the data and not of any model.

Forecast difficulty. From exact histories, one step ahead, copying misses by {copy_R_low} to {copy_R_high} of the response and linear extrapolation by {linear_R_low} to {linear_R_high}, as class medians, with {linear_R_worst_family} for the worst family. At a time step of 0.05 a.u. the next frame is almost fixed by the last two. Both baselines ignore the drive, and from rest both stay at the initial density, which gives R = 1 by construction and is one comparator, not two. A one-step score from exact history therefore says little, and E002 should be judged on rollouts. No learned or drive-aware baseline exists yet. It needs approval of training and of dependencies.

Not benchmark evidence. All twelve families are development cases. The dry partition exercises the split and leak code and is not a test of generalisation. Nothing here estimates accuracy on unseen systems.

Limits of the evidence. First, no mandatory check reads the flux, the energy split, the pair probability or the stored moments, so those could be wrong in a later run without failing it. Second, the reviewer runs on the same underlying model as the implementers. Its independence is in what it was told and in the route it took, and Athena's review supplies the second author. Third, iDEA's eigensolver cannot be seeded, so a repeat agrees numerically and {repro_cal_r01_identical} of {repro_cal_r01_n} calibration archives are bitwise identical. Fourth, the storage audit opens every array container but cannot see inside a PDF, a PNG or a log. Fifth, a restart seeded with solver frames is not scored, because the brief gives no formula and a horizon measured from t = 0 would count the seed frames as zero error. Sixth, the rule for which check counts as a run's evidence watches the manifest and the archives only. The reviewer showed that a run record edited after a pass, or a stray file added after one, leaves the pass accepted until the next check, which would fail. And nothing reads the flags that record whether the tree was clean when a run or a check was made. Both flags are clean for the runs and checks shown here.

One risk for Dataset v1, found outside this pilot. iDEA diagonalises a matrix that holds both exchange parities, and the solver worker found on a test box that it returns a mixture of singlet and triplet when the gap between them closes, as it does for well-separated wells. Only the exchange check catches it. The pilot's smallest singlet-triplet gap is {extreme_singlet_triplet_gap_ha} and its states are clean, but a sampling law that allows distant wells will produce quarantines. The test-box numbers are the worker's and were not rerun here.

## conclusion

Recommendation. Settle the box, then freeze. The smallest next experiment repeats the three sentinels under B+ in both sectors with walls at ±16.9 and ±20.9 bohr and tabulates when each pair of boxes first differs by 10⁻⁶ and by 10⁻⁴. I estimate a few minutes of compute on one core. With that table Jack can choose among three options: keep the closed nominal box and say that reflections are part of the target, widen the box, or shorten the horizon to the time the walls stay out of it.

The same revision of the brief should give the unread diagnostics a check that can fail. The reviewer suggests a limit or a continuity check on the flux, the stored first moment against the density, and limits on the energy split and the pair probability.

Cost of Dataset v1 as proposed: about {dataset_v1_hours} hours on one core and {dataset_v1_gib} GiB, estimated from the pilot's means of {seconds_per_trajectory_1e} s and {seconds_per_trajectory_2e} s per one- and two-electron trajectory. The pilot itself took {pilot_wall_s} s and peaked at {pilot_peak_mib} MiB.

Risk of freezing now: a sealed test split whose late-time targets depend on the wall position at the 10⁻³ level. Risk of waiting: a short delay. The decision is Jack's.

## revision

This is the second revision of the report. Athena reviewed the first on pull request #6 and found eight ways in which the code could have passed evidence that was incomplete, stale or failed. None concerned a measured value. Each was reproduced at the reviewed commit, fixed and given a regression test. The measured runs were not rerun and not changed. Each was checked again by the corrected checker under a new check ID, and each reproduction was compared again. The first checks, the first comparisons and the first report are kept beside these.

What the corrected code now refuses. A family quarantined for a reason that leaves every admission number inside its limit can no longer give a pass with no trajectories: the rejection itself fails a check. Each resolution variant is checked on its own grid, with its own undriven run and its own admission. A check that crashes no longer leaves an older pass in force: the latest attempt is the evidence, and an attempt without an outcome withdraws it. A reproduction must hold every trajectory its stage and family filter plan. A resumed run must be the same run at the same source revision. The readiness rule needs one reproduction of each stage, made against the run and check shown and at the run's own revision. It needs a review of this calibration and this check that recommends a pass. And it needs all six sentinel and sector pairs.

Effect on the evidence. Both rechecks give {cal_verdict} for the calibration and {pilot_verdict} for the pilot, with the same worst values as before in every check that existed. The pilot's check now also holds the undriven run of every resolution variant to its own initial density, and the largest D over all undriven runs is {pilot_stationarity_value}. The reviewer reviewed the corrected check again, in a second scorecard. One correction to the first report: it said every reproduction ran at the commit of its recorded run. The second calibration reproduction ran one commit later, with identical code under experiments/E001 outside review. The table under "Reproducibility and storage" now gives each revision, and that reproduction is shown but does not count towards the rule.

## aim_and_method

Aim. E001 asks whether the project can generate density trajectories that are reproducible and numerically resolved, across one-dimensional potentials, and how hard those trajectories are to forecast from a ground-state start. It supplies trajectories and simple baselines. It trains nothing.

Hypotheses. First, the iDEA adapter reproduces an independently written solution of the same finite-grid problem to within D = 10⁻⁶ at every frame. Second, the pilot's drives produce responses that stand clear of the numerical floor. Third, the nominal grid, box and time step resolve those responses, judged by repeating three sentinel families with a wider box, a finer grid and half the time step.

Equations. Hartree atomic units throughout. For N electrons the Hamiltonian on interval k is the sum over electrons of T + v₀(x) + u[k](x), plus 1 / (1 + |x₁ − x₂|) for two electrons. T is the three-point lattice operator, 1/dx² on the diagonal and −1/(2 dx²) beside it, with the wavefunction zero one spacing beyond each end of the grid. The static potential is v₀(x) = −Σ A exp(−(x − c)² / (2 w²)). The drive u[k] is constant on the interval from t[k] to t[k+1], and the state starts in the ground state of the undriven Hamiltonian. The distance between two densities is D(a, b) = dx Σ |a − b| / (2N).

Grids. The nominal grid has 128 interior points at dx = 0.2 bohr with walls at ±12.9 bohr, and 640 intervals of 0.05 a.u., ending at 32 a.u. The calibration also uses a reduced grid of 32 points between the same walls. The resolution study uses a wider box (168 points, walls at ±16.9 bohr), a finer grid (257 points at dx = 0.1 bohr) and half the time step (1,280 intervals, each drive row repeated).

Solver. Both sectors run through iDEA-latest 1.1.0, `iDEA.methods.interacting`, with `stencil=3`: `electrons="u"` for one electron and `"ud"` for two. iDEA steps from frame j−1 to frame j with row j of its perturbation array and never reads row 0, so interval k of the drive goes in row k+1. The density is computed directly from the state, summing both marginals for two electrons, and nothing is renormalised. Every state stays in RAM. Each trajectory is reduced to the density and a few diagnostics, then written through a writer that refuses any field outside the file contract.

Admission. A ground state is admitted when its eigenpair residual is at most 10⁻⁹ Ha on a Euclidean-unit vector, its norm error at most 10⁻¹⁰, no entry is below −10⁻¹⁰ once the global sign is fixed at the largest entry, and, for two electrons, the exchange asymmetry is at most 10⁻¹⁰. The lowest two energies are found again without iDEA's eigensolver or Hamiltonian: a tridiagonal solve for one electron, and the exchange-symmetric subspace for two, which gives the singlet gap. A gap below 10⁻⁴ Ha, or an iDEA energy more than 10⁻⁹ Ha from the independent lowest energy, fails admission. A family that fails in either sector on the nominal grid is withheld whole and its ID kept.

Independent route. The reviewer wrote the reference from the brief alone, in a separate worktree that held no implementation, and froze its predictions and then the hashes of its outputs in two commits before the adapter existed there. One electron: a tridiagonal spectral solve. Two electrons: a Kronecker sum assembled by hand, a ground state by inverse iteration, and a Chebyshev expansion of each interval's exponential. On the reduced grid a second route, dense spectral on the exchange-symmetric subspace, checks the first. No route uses `eigsh` or `expm_multiply`, the two kernels iDEA relies on. What the routes still share with iDEA is NumPy, the sparse matrix-vector product of SciPy, the OpenBLAS build and IEEE arithmetic.

Checker. The checker reads the stored archives only. It restates what each case should contain from the brief: grids as literals, and the pilot table parsed from the brief's own csv block. It never takes an expected array from the module that generated the run. Every check produces one residual row per case and frame, and the verdict, the worst case and the first failure are derived from those rows.

## commands

Run from the repository root with one BLAS thread. The official runs used these commands with the run IDs shown on page 1.

    export OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1
    PY=.venv/bin/python; E=experiments/E001; A=runs/E001/cal-001; B=runs/E001/pilot-001
    "$PY" -m pytest -q "$E" agent_connection
    "$PY" "$E/run.py" --stage a --run-dir "$A"
    "$PY" "$E/check.py" --stage a --run-dir "$A"
    "$PY" "$E/run.py" --stage b --run-dir "$B" --calibration "$A"
    "$PY" "$E/check.py" --stage b --run-dir "$B" --calibration "$A"
    "$PY" "$E/report.py" --calibration "$A" --pilot "$B" --out "$B/readout"

The report command also took one `--reproduction DIR` for each comparison listed under "Reproducibility and storage". A reproduction from a clean clone repeats the run and check commands with fresh run IDs, adding `--families S1,D1,A1` for the pilot, and then compares with `"$PY" "$E/compare_runs.py" RECORDED REPRODUCTION --out DIR`.

The calibration and the pilot ran at different commits because the reviewer's scorecard and the workers' notebooks were committed between them. `git diff` between the two commits is empty for every file under `experiments/E001/` outside `review/`, so both stages ran the same code. The report was generated at a later commit, which changes report code only.
