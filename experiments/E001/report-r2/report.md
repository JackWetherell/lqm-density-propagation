# E001 · Ground-truth electron density trajectories · Experimental readout

Brief Revision 1, SHA-256 c6423f6f1797. Report generated 2026-12-14 07:03 UTC at report code b4edc9c. Calibration: cal-001 at code c5ddd86, check-002 PASS by the checker at 5214836. Pilot: pilot-001 at code a2b5bce, check-002 PASS by the checker at 5214836. Author: Claude Code, lead developer. Independent reviewer: claude-numerics, independent numerical reviewer.

## Verdict: READY FOR REVIEW

Reason: every condition of the proposed readiness rule is met. Jack makes the scientific decision.

| Readout row | Measured |
| --- | --- |
| Question | Can we generate reproducible, numerically resolved density responses across unseen one-dimensional potentials, and how hard are they to forecast from a ground-state start? |
| Finding | The iDEA adapter reproduces an independently written solution to D = 2.54 × 10⁻¹³, and all 204 of 204 pilot trajectories pass every mandatory check, with 144 of 144 driven trajectories resolved. One step ahead, linear extrapolation misses by only 0.0014 to 0.0027 of the response, so the forecasting difficulty lies in the free rollout. This pilot can establish that the implementation agrees with an independent route, how well twelve development families are resolved, and how hard drive-blind baselines find them. It cannot establish accuracy on unseen systems or any learned predictability: no model has been trained. |
| Completed sample | One electron: 12 of 12 families accepted, 0 quarantined; 84 of 84 trajectories stored. Two electrons: 12 of 12 families accepted, 0 quarantined; 84 of 84 trajectories stored. |
| Numerical reliability | Worst D against the independent route 2.5 × 10⁻¹³ at CAL.2e.red.T-, t = 11.20 a.u., limit 10⁻⁶. Largest particle-number error 1.2 × 10⁻¹¹ at S3.2e.fine.B+, t = 32.00 a.u., limit 10⁻⁸. Smallest density 2.3 × 10⁻²⁸ bohr⁻¹ at A3.1e.wide.B+, t = 2.45 a.u., limit −10⁻¹² bohr⁻¹. Largest induced-response discrepancy against the wider box 0.027 (S3.2e) and the finer grid 0.028 (S3.1e), proposed limit 0.1. Half time step: D 1.4 × 10⁻¹³ at A3.2e.hdt.Z, t = 32.00 a.u., limit 10⁻⁶. |
| Physical signal | One electron: resolved at 32 a.u. single 24/24, symmetric 24/24, asymmetric 24/24; median S by class 1.1 × 10⁻², 2.5 × 10⁻², 1.1 × 10⁻²; weakest driven case A4 L with S = 1.1 × 10⁻³. Two electrons: resolved at 32 a.u. single 24/24, symmetric 24/24, asymmetric 24/24; median S by class 9.9 × 10⁻³, 9.4 × 10⁻³, 1.1 × 10⁻²; weakest driven case A2 W with S = 1.3 × 10⁻³. |
| Forecast difficulty | One electron, median over classes at 32 a.u.: copy R = 0.0360, linear R = 0.0019, free rollout from rest R = 1.0000. Two electrons, median over classes at 32 a.u.: copy R = 0.0349, linear R = 0.0017, free rollout from rest R = 1.0000. Copy and linear use exact histories one step ahead. From rest both stay at the initial density, so they are one comparator with R = 1 by construction. |
| Resources | Calibration: wall 23 s, CPU 23 s, peak RAM 308 MiB, 18.6 MiB on disk, 0 wavefunction files written. Pilot: wall 636 s, CPU 634 s, peak RAM 808 MiB, 443.7 MiB on disk, 0 wavefunction files written. Estimate for Dataset v1 (3,360 trajectories, one process): 2.0 h and 6.28 GiB. |
| Failures | No mandatory check failed in the runs shown. |
| Recommendation | Decision requested from Jack: freeze Dataset v1 on the nominal box now, or settle the box first. I recommend settling the box first with one small study. Main uncertainty: the nominal box departs from the wider box above D = 10⁻⁶ from t = 6.35 a.u. and by up to 2.6 × 10⁻³ later, inside the proposed criterion but ten orders above the calibration agreement. Next owner: Jack, then Athena for Revision 2. |

![Figure 1. A3.2e.nom.B+, chosen by rule: the two-electron reversal drive (B+) with the largest response size S over 32 a.u. Top: density change from the initial density. Bottom: first moment of the driven run and of its undriven counterpart. Vertical rules mark the four drive switch times. Positions beyond ±8 bohr are not drawn.](figures/headline.png)

*Figure 1. A3.2e.nom.B+, chosen by rule: the two-electron reversal drive (B+) with the largest response size S over 32 a.u. Top: density change from the initial density. Bottom: first moment of the driven run and of its undriven counterpart. Vertical rules mark the four drive switch times. Positions beyond ±8 bohr are not drawn.*

## Revision note

This is the second revision of the report. Athena reviewed the first on pull request #6 and found eight ways in which the code could have passed evidence that was incomplete, stale or failed. None concerned a measured value. Each was reproduced at the reviewed commit, fixed and given a regression test. The measured runs were not rerun and not changed. Each was checked again by the corrected checker under a new check ID, and each reproduction was compared again. The first checks, the first comparisons and the first report are kept beside these.

What the corrected code now refuses. A family quarantined for a reason that leaves every admission number inside its limit can no longer give a pass with no trajectories: the rejection itself fails a check. Each resolution variant is checked on its own grid, with its own undriven run and its own admission. A check that crashes no longer leaves an older pass in force: the latest attempt is the evidence, and an attempt without an outcome withdraws it. A reproduction must hold every trajectory its stage and family filter plan. A resumed run must be the same run at the same source revision. The readiness rule needs one reproduction of each stage, made against the run and check shown and at the run's own revision. It needs a review of this calibration and this check that recommends a pass. And it needs all six sentinel and sector pairs.

Effect on the evidence. Both rechecks give PASS for the calibration and PASS for the pilot, with the same worst values as before in every check that existed. The pilot's check now also holds the undriven run of every resolution variant to its own initial density, and the largest D over all undriven runs is 3.04 × 10⁻¹². The reviewer reviewed the corrected check again, in a second scorecard. One correction to the first report: it said every reproduction ran at the commit of its recorded run. The second calibration reproduction ran one commit later, with identical code under experiments/E001 outside review. The table under "Reproducibility and storage" now gives each revision, and that reproduction is shown but does not count towards the rule.

## 1. Aim and method

Aim. E001 asks whether the project can generate density trajectories that are reproducible and numerically resolved, across one-dimensional potentials, and how hard those trajectories are to forecast from a ground-state start. It supplies trajectories and simple baselines. It trains nothing.

Hypotheses. First, the iDEA adapter reproduces an independently written solution of the same finite-grid problem to within D = 10⁻⁶ at every frame. Second, the pilot's drives produce responses that stand clear of the numerical floor. Third, the nominal grid, box and time step resolve those responses, judged by repeating three sentinel families with a wider box, a finer grid and half the time step.

Equations. Hartree atomic units throughout. For N electrons the Hamiltonian on interval k is the sum over electrons of T + v₀(x) + u[k](x), plus 1 / (1 + |x₁ − x₂|) for two electrons. T is the three-point lattice operator, 1/dx² on the diagonal and −1/(2 dx²) beside it, with the wavefunction zero one spacing beyond each end of the grid. The static potential is v₀(x) = −Σ A exp(−(x − c)² / (2 w²)). The drive u[k] is constant on the interval from t[k] to t[k+1], and the state starts in the ground state of the undriven Hamiltonian. The distance between two densities is D(a, b) = dx Σ |a − b| / (2N).

Grids. The nominal grid has 128 interior points at dx = 0.2 bohr with walls at ±12.9 bohr, and 640 intervals of 0.05 a.u., ending at 32 a.u. The calibration also uses a reduced grid of 32 points between the same walls. The resolution study uses a wider box (168 points, walls at ±16.9 bohr), a finer grid (257 points at dx = 0.1 bohr) and half the time step (1,280 intervals, each drive row repeated).

Solver. Both sectors run through iDEA-latest 1.1.0, `iDEA.methods.interacting`, with `stencil=3`: `electrons="u"` for one electron and `"ud"` for two. iDEA steps from frame j−1 to frame j with row j of its perturbation array and never reads row 0, so interval k of the drive goes in row k+1. The density is computed directly from the state, summing both marginals for two electrons, and nothing is renormalised. Every state stays in RAM. Each trajectory is reduced to the density and a few diagnostics, then written through a writer that refuses any field outside the file contract.

Admission. A ground state is admitted when its eigenpair residual is at most 10⁻⁹ Ha on a Euclidean-unit vector, its norm error at most 10⁻¹⁰, no entry is below −10⁻¹⁰ once the global sign is fixed at the largest entry, and, for two electrons, the exchange asymmetry is at most 10⁻¹⁰. The lowest two energies are found again without iDEA's eigensolver or Hamiltonian: a tridiagonal solve for one electron, and the exchange-symmetric subspace for two, which gives the singlet gap. A gap below 10⁻⁴ Ha, or an iDEA energy more than 10⁻⁹ Ha from the independent lowest energy, fails admission. A family that fails in either sector on the nominal grid is withheld whole and its ID kept.

Independent route. The reviewer wrote the reference from the brief alone, in a separate worktree that held no implementation, and froze its predictions and then the hashes of its outputs in two commits before the adapter existed there. One electron: a tridiagonal spectral solve. Two electrons: a Kronecker sum assembled by hand, a ground state by inverse iteration, and a Chebyshev expansion of each interval's exponential. On the reduced grid a second route, dense spectral on the exchange-symmetric subspace, checks the first. No route uses `eigsh` or `expm_multiply`, the two kernels iDEA relies on. What the routes still share with iDEA is NumPy, the sparse matrix-vector product of SciPy, the OpenBLAS build and IEEE arithmetic.

Checker. The checker reads the stored archives only. It restates what each case should contain from the brief: grids as literals, and the pilot table parsed from the brief's own csv block. It never takes an expected array from the module that generated the run. Every check produces one residual row per case and frame, and the verdict, the worst case and the first failure are derived from those rows.

## 2. Calibration

Run cal-001, check-002, verdict PASS. Each row gives the worst value over every case and frame of the check, derived from the residual table.

| Check | Quantity | Worst measured | Limit | Status | Worst case |
| --- | --- | --- | --- | --- | --- |
| storage.state_files | files that hold or could hold a state (files) | 0 | ≤ 0 | PASS | run |
| storage.problems | storage audit problems (problems) | 0 | ≤ 0 | PASS | run |
| storage.manifest | manifest problems (problems) | 0 | ≤ 0 | PASS | run |
| admission.residual_ha | eigenpair residual (hartree) | 5.41 × 10⁻¹⁴ | ≤ 10⁻⁹ | PASS | CAL.2e.k40 |
| admission.norm_error | abs(state norm - 1) (1) | 2.22 × 10⁻¹⁶ | ≤ 10⁻¹⁰ | PASS | CAL.1e.nom |
| admission.min_signed_amplitude | smallest signed amplitude (a.u.) | -5.43 × 10⁻¹⁷ | ≥ −10⁻¹⁰ | PASS | CAL.2e.nom |
| admission.max_imaginary_amplitude | largest imaginary amplitude (a.u.) | 0 | ≤ 10⁻¹⁰ | PASS | CAL.1e.nom |
| admission.gap_ha | excitation gap (hartree) | 0.26 | ≥ 10⁻⁴ | PASS | CAL.1e.red |
| admission.energy_error_ha | abs(iDEA energy - independent lowest energy) (hartree) | 2.26 × 10⁻¹⁴ | ≤ 10⁻⁹ | PASS | CAL.2e.k40 |
| admission.admitted | ground state admitted (1 = yes) | 1 | ≥ 1 | PASS | CAL.1e.nom |
| output.number | abs(particle number - N) (1) | 3.07 × 10⁻¹³ | ≤ 10⁻⁸ | PASS | CAL.2e.nom.T+, t = 32.00 a.u. |
| output.norm | abs(norm2 - 1) (1) | 1.54 × 10⁻¹³ | ≤ 10⁻⁸ | PASS | CAL.2e.nom.T+, t = 32.00 a.u. |
| output.min_density | min density (bohr^-1) | 8.33 × 10⁻²⁰ | ≥ −10⁻¹² | PASS | CAL.1e.nom.T-, t = 2.30 a.u. |
| independent.reference.inputs | inputs that differ from the independent route (arrays) | 0 | ≤ 0 | PASS | CAL.1e.nom.Z |
| independent.reference | D (1) | 2.54 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | CAL.2e.red.T-, t = 11.20 a.u. |
| independent.cross_check.inputs | inputs that differ from the independent route (arrays) | 0 | ≤ 0 | PASS | CAL.1e.nom.Z |
| independent.cross_check | D (1) | 2.39 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | CAL.1e.nom.Z, t = 32.00 a.u. |
| timing.active_intervals | nonzero drive rows where none belong (rows) | 0 | ≤ 0 | PASS | CAL.1e.nom.Z |
| diagnostic.j_link | max abs(j_link - independent route) (a.u.^-1) | 1.53 × 10⁻¹³ | none | INFO | CAL.2e.red.T+, t = 31.15 a.u. |
| diagnostic.X2 | max abs(X2 - independent route) (bohr^2) | 2.12 × 10⁻¹² | none | INFO | CAL.2e.red.Z, t = 22.60 a.u. |
| diagnostic.N_left | max abs(N_left - independent route) (1) | 1.56 × 10⁻¹³ | none | INFO | CAL.2e.red.T+, t = 10.75 a.u. |
| diagnostic.E_kin | max abs(E_kin - independent route) (hartree) | 2.71 × 10⁻¹³ | none | INFO | CAL.2e.red.Z, t = 22.65 a.u. |
| diagnostic.E_int | max abs(E_int - independent route) (hartree) | 2.69 × 10⁻¹³ | none | INFO | CAL.2e.red.Z, t = 28.35 a.u. |
| timing.first_active | abs(first nonzero interval - brief) (intervals) | 0 | ≤ 0 | PASS | CAL.1e.nom.T+ |
| timing.last_active | abs(last nonzero interval - brief) (intervals) | 0 | ≤ 0 | PASS | CAL.1e.nom.T+ |
| timing.switch_departure | abs(first frame that leaves the initial first moment - brief) (frames) | 0 | ≤ 0 | PASS | CAL.1e.nom.T+ |
| timing.switch_on | abs(frame of the switch-on jump in acceleration - brief) (frames) | 0 | ≤ 0 | PASS | CAL.1e.nom.T+ |
| timing.switch_off | abs(frame of the switch-off jump in acceleration - brief) (frames) | 0 | ≤ 0 | PASS | CAL.1e.nom.T+ |
| diagnostic.response_sign | first moment moves against the tilt (1 = yes) | 1 | none | INFO | CAL.1e.nom.T+ |
| diagnostic.first_step_ratio | first driven step over the lattice double-commutator prediction (1) | 0.9999 | none | INFO | CAL.1e.red.T- |
| diagnostic.work_energy | largest work-energy residual (hartree) | 4.42 × 10⁻¹³ | none | INFO | CAL.2e.nom.T- |
| stationarity | D (1) | 7.46 × 10⁻¹⁴ | ≤ 10⁻⁶ | PASS | CAL.2e.nom.Z, t = 32.00 a.u. |
| reflection | D (1) | 3.04 × 10⁻¹⁴ | ≤ 10⁻⁶ | PASS | CAL.1e.nom.T+, t = 0.00 a.u. |
| uniform_potential | D (1) | 3.75 × 10⁻¹⁵ | ≤ 10⁻⁶ | PASS | CAL.1e.nom.T+U, t = 31.85 a.u. |
| diagnostic.ground_energy | abs(iDEA ground energy - independent route) (hartree) | 1.33 × 10⁻¹⁴ | none | INFO | CAL.2e.nom |
| diagnostic.gap | abs(adapter gap - independent route) (hartree) | 4.44 × 10⁻¹⁶ | none | INFO | CAL.2e.nom |
| admission.exchange_asymmetry | exchange asymmetry (a.u.) | 9.16 × 10⁻¹⁵ | ≤ 10⁻¹⁰ | PASS | CAL.2e.k40 |
| diagnostic.P_same | max abs(P_same - independent route) (1) | 6.06 × 10⁻¹³ | none | INFO | CAL.2e.red.Z, t = 28.35 a.u. |
| fault.swapped_signs | mandatory checks that reject the planted fault (checks) | 3 | ≥ 1 | PASS | CAL.1e |
| fault.frozen_density | mandatory checks that reject the planted fault (checks) | 1 | ≥ 1 | PASS | CAL.1e |
| fault.shift_late_nominal | mandatory checks that reject the planted fault (checks) | 4 | ≥ 1 | PASS | CAL.1e |
| fault.shift_early_diagnostic | mandatory checks that reject the planted fault (checks) | 4 | ≥ 1 | PASS | CAL.1e |
| fault.shift_late_diagnostic | mandatory checks that reject the planted fault (checks) | 4 | ≥ 1 | PASS | CAL.1e |
| fault.norm_loss | mandatory checks that reject the planted fault (checks) | 3 | ≥ 1 | PASS | CAL.1e |
| fault.state_field_at_writer | mandatory checks that reject the planted fault (checks) | 1 | ≥ 1 | PASS | CAL.1e |
| provenance.revisions | distinct source revisions among sessions and manifest (revisions) | 1 | ≤ 10⁰ | PASS | run |
| coverage.missing | planned trajectories not stored (trajectories) | 0 | ≤ 0 | PASS | run |
| coverage.unexpected | stored trajectories the stage does not plan (trajectories) | 0 | ≤ 0 | PASS | run |
| storage.unreadable | archives that cannot be read (files) | 0 | ≤ 0 | PASS | run |

INFO rows are recorded diagnostics with no limit. Advisory rows have a proposed limit that informs the decision and does not fail the check.

### Planted faults

| Fault | Sector | Filed as | Rejected by | Caught | Serialised |
| --- | --- | --- | --- | --- | --- |
| swapped_signs | 1e | CAL.1e.nom.T- | independent.reference, timing.switch_on, timing.switch_off | yes | no |
| frozen_density | 1e | CAL.1e.nom.T+ | independent.reference | yes | no |
| shift_late_nominal | 1e | CAL.1e.nom.T+ | independent.reference, timing.switch_departure, timing.switch_on, timing.switch_off | yes | no |
| shift_early_diagnostic | 1e | CAL.1e.k40.D+ | independent.reference, timing.switch_departure, timing.switch_on, timing.switch_off | yes | no |
| shift_late_diagnostic | 1e | CAL.1e.k40.D+ | independent.reference, timing.switch_departure, timing.switch_on, timing.switch_off | yes | no |
| norm_loss | 1e | CAL.1e.k40.D+ | output.number, output.norm, independent.reference | yes | no |
| state_field_at_writer | 1e | CAL.1e.k40.D+ | writer.check_payload | yes | no |
| swapped_signs | 2e | CAL.2e.nom.T- | independent.reference, timing.switch_on, timing.switch_off | yes | no |
| frozen_density | 2e | CAL.2e.nom.T+ | independent.reference | yes | no |
| shift_late_nominal | 2e | CAL.2e.nom.T+ | independent.reference, timing.switch_departure, timing.switch_on, timing.switch_off | yes | no |
| shift_early_diagnostic | 2e | CAL.2e.k40.D+ | independent.reference, timing.switch_departure, timing.switch_on, timing.switch_off | yes | no |
| shift_late_diagnostic | 2e | CAL.2e.k40.D+ | independent.reference, timing.switch_departure, timing.switch_on, timing.switch_off | yes | no |
| norm_loss | 2e | CAL.2e.k40.D+ | output.number, output.norm, independent.reference | yes | no |
| state_field_at_writer | 2e | CAL.2e.k40.D+ | writer.check_payload | yes | no |

Independent outputs recomputed by the checker against the hashes the reviewer froze before seeing the implementation: 27 of 27 files reproduce the frozen hashes bit for bit.

### Independent review

Scorecard scorecard-check-002.json. Reviewer claude-numerics, on run cal-001, check-002, measured at code c5ddd86 and checked by the checker at 5214836. Recommendation: pass (a recommendation: the decision is Jack's). Predictions frozen before any implementation existed: 89 held, 5 missed, 8 not testable.

The scorecard records blind as yes and lists 10 disclosures beside it. The first, in the reviewer's words: This is a second look at a run I had already seen. The value true for blind refers to the predictions and the independent outputs, which were frozen in part 1 before any result existed and are carried over unchanged. The review of check-002 itself is not blind in the way part 1 was.

The reviewer's own corruptions, each planted on a scratch copy of the run, with the expected failing checks written down and hashed before the first check ran. Every rewritten archive also fails storage.manifest, which is left out of the table.

| Corruption | Mandatory checks that failed | As predicted |
| --- | --- | --- |
| control_unmodified | none | yes |
| j_link_sign_reversed | none | yes |
| norm_loss_0.7e-8_all_fields | output.number | yes |
| norm_loss_1.2e-8_all_fields | output.norm, output.number | yes |
| norm_loss_0.4e-8_all_fields | none | yes |
| hidden_norm_loss_norm2_only_1.2e-8 | output.norm | yes |
| density_one_frame_late_n_only | independent.reference | yes |
| first_moment_one_frame_late_X_only | timing.switch_departure, timing.switch_off, timing.switch_on | yes |
| density_change_D_1.2e-6 | independent.reference | yes |
| density_change_D_0.8e-6 | none | yes |
| v0_offset_1e-9 | independent.reference.inputs | yes |
| stored_drive_one_row_late | independent.reference.inputs, timing.first_active, timing.last_active | yes |
| stray_array_file | storage.problems, storage.state_files | yes |
| removed_archive | coverage.missing, independent.reference, output.number, reflection | yes |
| diagnostics_tampered | none | yes |
| frozen_all_fields | independent.reference, timing.switch_departure, timing.switch_off, timing.switch_on | yes |
| truncated_archive | independent.reference, output.number, stationarity, storage.problems, storage.state_files, storage.unreadable | yes |
| admission_admitted_false | admission.admitted | yes |
| admission_admitted_removed | admission.admitted | yes |
| second_session_other_revision | provenance.revisions | yes |
| archive_without_n | checker.error | yes |

The reviewer's direct tests of the rule for which check counts as a run's evidence, and of the guard on resuming a run. "Accepted" means the rule let the case through, which for some cases is the gap the reviewer was showing.

| Case | Refused by | As predicted |
| --- | --- | --- |
| E1_baseline_copy_with_checks | accepted | yes |
| E2_empty_check_003 | evidence.accepted_check | yes |
| E3_archive_changed_after_pass | evidence.accepted_check | yes |
| E4_archive_truncated_after_pass | evidence.accepted_check | yes |
| E5_copied_outcome_in_check_003 | evidence.accepted_check | yes |
| E6_empty_check_10 | evidence.accepted_check | yes |
| E7_run_json_edited_after_pass | accepted | yes |
| E8_stray_file_after_pass | accepted | yes |
| E9_passed_calibration_baseline | accepted | yes |
| E10_passed_calibration_empty_check_003 | run.passed_calibration | yes |
| R1_resume_same_session_parameters | accepted | yes |
| R2_resume_other_revision | run.resumable_record | yes |
| R3_resume_archive_changed | run.resumable_record | yes |
| R4_resume_archive_missing | run.resumable_record | yes |

### Gaps the reviewer found in the checks

In the reviewer's own words, where "my route" is its independent route:

• A reversed flux (reversed time direction or a conjugated state) passes every mandatory check. Only the unlimited row diagnostic.j_link shows it.

• E_kin, E_int, P_same, X2 and N_left are compared with my route without a limit, so a wrong value cannot fail the check. The work-energy relation sees only E_kin + E_int.

• The stored first moment X is not compared with my route and not recomputed from n by any block. A scaled X passes. A consistency value is recorded for tilt cases only.

• In stage a the stored x, t, v0 and u are held only to my own builder (and the pulse intervals to literals). check.py's restatement of the brief's arrays is used in stage b only.

• A mismatch between the recomputed independent outputs and my frozen hashes would be recorded but would not fail the check. The hash list of my frozen diagnostics is not compared.

• Anything below 1e-6 in D passes by design. A planted change of 0.8e-6 passed.

• Conventions the candidate and my route both take from the brief (well shape, interaction form, units) cannot be tested by comparing them.

• All checks are same-grid. Spatial resolution and box size are left to the pilot. The driven density at the end samples reaches 3e-7 bohr^-1 on the nominal 2e grid.

• The candidate and both of my routes share NumPy, the OpenBLAS build and IEEE arithmetic. For two electrons the adapter's own admission eigensolve also shares ARPACK with iDEA.

• The evidence rule watches the manifest and the archives only. A run.json edited after a pass (I set admitted to false) and a stray array file added after a pass both leave the pass accepted, although a fresh check would fail on either.

• No row of the checker and no part of the evidence rule reads the dirty-tree flags: code_dirty of the run and checker_code_dirty of the check. Both are false for cal-001 and check-002.

Reading. Every mandatory check of section 3 passes on 16 of 16 trajectories. The largest distance to the independent route is 2.54 × 10⁻¹³ at CAL.2e.red.T-, t = 11.20 a.u., and to its second route 2.39 × 10⁻¹³ at CAL.1e.nom.Z, t = 32.00 a.u., both seven orders of magnitude inside the limit. This establishes that two separately written codes solve the same finite-grid problem. It says nothing about how well that grid, box and time step represent the physics, which the pilot's resolution study addresses.

Physical diagnostics, recorded and not judged. In the worst case the first driven step of the first moment is 0.9999 of the lattice double-commutator prediction, and the first moment moves against the tilt on every active frame. The work-energy relation on each constant-tilt segment holds to 4.42 × 10⁻¹³ Ha. The first moment shows every pulse edge at the predicted frame.

Controls. 14 of 14 planted faults are rejected and none is serialised. The independent outputs that the checker recomputes reproduce the reviewer's frozen hashes in 27 of 27 files.

What the checks cannot see. On a scratch copy the reviewer reversed the sign of the stored flux, and no mandatory check failed, because the brief sets no limit on the flux or on the other stored diagnostics. For this run the gap is covered by direct comparison: those fields agree with the reviewer's own reduction to 2.12 × 10⁻¹² or better, the largest difference being in the second moment, in bohr².

![Figure 2. Calibration on the anchor, nominal grid. Top: first moment for no drive and both tilts. Bottom: distance D between the iDEA trajectory and the independent route at every frame, logarithmic axis, against the limit of 10⁻⁶. The shaded band is the pulse, intervals 0 to 19. Frames where D is exactly zero are not drawn.](figures/calibration.png)

*Figure 2. Calibration on the anchor, nominal grid. Top: first moment for no drive and both tilts. Bottom: distance D between the iDEA trajectory and the independent route at every frame, logarithmic axis, against the limit of 10⁻⁶. The shaded band is the pulse, intervals 0 to 19. Frames where D is exactly zero are not drawn.*

## 3. Pilot physics

Run pilot-001, check-002, verdict PASS.

| Check | Quantity | Worst measured | Limit | Status | Worst case |
| --- | --- | --- | --- | --- | --- |
| storage.state_files | files that hold or could hold a state (files) | 0 | ≤ 0 | PASS | run |
| storage.problems | storage audit problems (problems) | 0 | ≤ 0 | PASS | run |
| storage.manifest | manifest problems (problems) | 0 | ≤ 0 | PASS | run |
| admission.residual_ha | eigenpair residual (hartree) | 3.15 × 10⁻¹³ | ≤ 10⁻⁹ | PASS | A3.2e.fine |
| admission.norm_error | abs(state norm - 1) (1) | 4.44 × 10⁻¹⁶ | ≤ 10⁻¹⁰ | PASS | D1.1e.nom |
| admission.min_signed_amplitude | smallest signed amplitude (a.u.) | -5.44 × 10⁻¹⁶ | ≥ −10⁻¹⁰ | PASS | A3.2e.fine |
| admission.max_imaginary_amplitude | largest imaginary amplitude (a.u.) | 0 | ≤ 10⁻¹⁰ | PASS | S1.1e.nom |
| admission.gap_ha | excitation gap (hartree) | 0.04901 | ≥ 10⁻⁴ | PASS | D4.1e.nom |
| admission.energy_error_ha | abs(iDEA energy - independent lowest energy) (hartree) | 4.00 × 10⁻¹⁴ | ≤ 10⁻⁹ | PASS | S3.2e.fine |
| admission.admitted | ground state admitted (1 = yes) | 1 | ≥ 1 | PASS | S1.1e.nom |
| admission.exchange_asymmetry | exchange asymmetry (a.u.) | 4.53 × 10⁻¹³ | ≤ 10⁻¹⁰ | PASS | D4.2e.nom |
| output.number | abs(particle number - N) (1) | 1.22 × 10⁻¹¹ | ≤ 10⁻⁸ | PASS | S3.2e.fine.B+, t = 32.00 a.u. |
| output.norm | abs(norm2 - 1) (1) | 6.09 × 10⁻¹² | ≤ 10⁻⁸ | PASS | S3.2e.fine.B+, t = 32.00 a.u. |
| output.min_density | min density (bohr^-1) | 2.26 × 10⁻²⁸ | ≥ −10⁻¹² | PASS | A3.1e.wide.B+, t = 2.45 a.u. |
| input.x | max abs(x - brief) (bohr) | 5.33 × 10⁻¹⁵ | ≤ 10⁻¹² | PASS | S3.1e.wide.Z |
| input.t | max abs(t - brief) (a.u.) | 0 | ≤ 10⁻¹² | PASS | S1.1e.nom.Z |
| input.v0 | max abs(v0 - brief) (hartree) | 2.33 × 10⁻¹⁵ | ≤ 10⁻¹² | PASS | D3.1e.wide.Z |
| input.u | max abs(u - brief) (hartree) | 3.33 × 10⁻¹⁶ | ≤ 10⁻¹² | PASS | S3.1e.wide.B+ |
| stationarity | D (1) | 3.04 × 10⁻¹² | ≤ 10⁻⁶ | PASS | S3.2e.fine.Z, t = 32.00 a.u. |
| reflection | D (1) | 1.24 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | D2.1e.nom.T+, t = 0.05 a.u. |
| branch.drive_before_q | max abs(u_B - u_T) before q (hartree) | 0 | ≤ 0 | PASS | S1.1e.nom.B+ |
| branch.drive_at_q | max abs(u_B - u_T) at q (hartree) | 0.254 | ≥ 10⁻¹² | PASS | S1.1e.nom.B+ |
| branch.density_through_q | D (1) | 0 | ≤ 10⁻⁶ | PASS | S1.1e.nom.B+, t = 0.00 a.u. |
| branch.separation_after_q | D (1) | 0.08472 | none | INFO | D4.1e.nom.B-, t = 32.00 a.u. |
| resolution.wide.raw | D (1) | 0.00257 | none | INFO | D3.1e.wide.B+, t = 26.60 a.u. |
| resolution.fine.raw | D (1) | 0.003619 | none | INFO | D3.1e.fine.B+, t = 30.80 a.u. |
| resolution.hdt | D (1) | 1.36 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | A3.2e.hdt.Z, t = 32.00 a.u. |
| resolution.wide.response_ratio | induced-response discrepancy (1) | 0.02725 | ≤ 10⁻¹ | PASS (advisory) | S3.2e.wide.B+ |
| resolution.fine.response_ratio | induced-response discrepancy (1) | 0.02785 | ≤ 10⁻¹ | PASS (advisory) | S3.1e.fine.B+ |
| dataset.leaks | overlaps and duplicates across the dry partition (findings) | 0 | ≤ 0 | PASS | run |
| dataset.near_duplicates | pairs for manual near-duplicate review (pairs) | 0 | none | INFO | run |
| dataset.window_count | abs(one-step windows - 640) (windows) | 0 | ≤ 0 | PASS | run |
| dataset.window_count_unpadded | abs(unpadded windows - 633) (windows) | 0 | ≤ 0 | PASS | run |
| prerequisite.calibration | calibration accepted as passed (1 = yes) | 1 | ≥ 1 | PASS | CAL |
| provenance.revisions | distinct source revisions among sessions and manifest (revisions) | 1 | ≤ 10⁰ | PASS | run |
| coverage.missing | planned trajectories not stored (trajectories) | 0 | ≤ 0 | PASS | run |
| coverage.unexpected | stored trajectories the stage does not plan (trajectories) | 0 | ≤ 0 | PASS | run |
| storage.unreadable | archives that cannot be read (files) | 0 | ≤ 0 | PASS | run |

INFO rows are recorded diagnostics with no limit. Advisory rows have a proposed limit that informs the decision and does not fail the check.

Sample. All twelve families were admitted in both sectors. The smallest excitation gap is 0.04901 Ha (D4.1e.nom), the smallest singlet-triplet gap 0.004974 Ha (D4.2e.nom), and the largest exchange asymmetry 4.53 × 10⁻¹³ (D4.2e.nom), against limits of 10⁻⁴ Ha for the gap and 10⁻¹⁰ for the asymmetry.

Invariants. Undriven runs stay at their initial density to D = 3.04 × 10⁻¹². On the symmetric potentials the positive tilt equals the reversed negative tilt to D = 1.24 × 10⁻¹³. Each reversal drive is identical to its tilt through frame q, where the largest D is 0, and separates afterwards by up to D = 0.08472.

Time step. Halving the time step changes nothing: D is at most 1.36 × 10⁻¹³. The drive is piecewise constant and each interval is propagated exactly, so this tests the indexing of the drive and not a discretisation error.

Box. Against the wider box the induced-response ratio is at most 0.027 for S3.2e, inside the proposed 0.1. The distance at each frame says more than the ratio does (Figure 5). The two runs agree to round-off at first. They differ by more than 10⁻⁶ from t = 6.35 to 8.60 a.u., depending on the sentinel, by more than 10⁻⁴ from t = 10.90 to 13.90 a.u., and by up to 2.6 × 10⁻³ late in the run. Over the same time the density at the outermost points of the nominal grid grows from at most 1.7 × 10⁻¹⁶ bohr⁻¹ to 1.2 × 10⁻⁶ bohr⁻¹, and at most 8.7 × 10⁻⁵ of an electron sits beyond the nominal walls in the wider run.

Grid. Against the finer grid the ratio is at most 0.028 for S3.1e and the distance reaches 3.6 × 10⁻³. Part of it is there at t = 0, where the two grids give slightly different ground-state densities.

Interpretation, not measurement. The box effect is much larger than the escaped mass. I think the reflected tail interferes with the bulk density, so the error in the density scales with the tail's amplitude and not with its probability. The wider box has end-point densities of the same size as the nominal one, so it is not converged either. The comparison measures sensitivity to the wall position and does not bound the error.

Matched sectors, read from Figure 3 and not from a table. The one- and two-electron responses to the same tilt differ in size and in frequency, and not in the same direction for every family. In the symmetric double well D3 the two-electron response per electron is weaker and faster. In the asymmetric A3 it is stronger.

![Figure 3. Matched one- and two-electron responses to the same tilt in the three sentinel families, one per class. Density change per electron from the initial density. The two panels of a row share one colour scale centred on zero. Positions beyond ±8 bohr are not drawn.](figures/matched.png)

*Figure 3. Matched one- and two-electron responses to the same tilt in the three sentinel families, one per class. Density change per electron from the initial density. The two panels of a row share one colour scale centred on zero. Positions beyond ±8 bohr are not drawn.*

![Figure 4. Family D3. Left: distance D between the reversal drive B+ and the tilt T+, which share their past until the marked time. Frames where D is exactly zero are not drawn. Right: change of the second moment per electron under the drive W, which deepens both wells. The first moment stays near zero for this symmetric system while the density breathes.](figures/branch.png)

*Figure 4. Family D3. Left: distance D between the reversal drive B+ and the tilt T+, which share their past until the marked time. Frames where D is exactly zero are not drawn. Right: change of the second moment per electron under the drive W, which deepens both wells. The first moment stays near zero for this symmetric system while the density breathes.*

![Figure 5. The worst convergence case, S3.2e under B+, chosen as the sentinel with the largest sum of box and grid response ratios. Distance D between the nominal run and each variant at every frame. The limit applies to the half time step only.](figures/resolution.png)

*Figure 5. The worst convergence case, S3.2e under B+, chosen as the sentinel with the largest sum of box and grid response ratios. Distance D between the nominal run and each variant at every frame. The limit applies to the half time step only.*

![Figure 6. Response size S over 32 a.u. for the six driven trajectories of every pilot family, one row per family and one dot per drive. A filled dot is resolved: above ten times the sector's numerical floor. A hollow dot is not. The resolved threshold is 1 × 10⁻¹¹ for one electron and 1 × 10⁻¹¹ for two electrons. Where that lies below the axis it is not drawn.](figures/signal.png)

*Figure 6. Response size S over 32 a.u. for the six driven trajectories of every pilot family, one row per family and one dot per drive. A filled dot is resolved: above ten times the sector's numerical floor. A hollow dot is not. The resolved threshold is 1 × 10⁻¹¹ for one electron and 1 × 10⁻¹¹ for two electrons. Where that lies below the axis it is not drawn.*

### Resolution study

| Sentinel | Wider box: ratio | Wider box: largest D | Finer grid: ratio | Finer grid: largest D | Mass beyond the nominal walls | End-point density, nominal: start, largest (bohr⁻¹) | Wider box: D first above 10⁻⁶, 10⁻⁴ (a.u.) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S3.1e | 0.0102 | 6.6 × 10⁻⁴ | 0.0278 | 1.8 × 10⁻³ | 3.3 × 10⁻⁶ | 3.6 × 10⁻¹⁹, 5.0 × 10⁻⁸ | 8.60, 13.90 |
| S3.2e | 0.0273 | 2.3 × 10⁻³ | 0.0264 | 1.7 × 10⁻³ | 6.0 × 10⁻⁵ | 1.7 × 10⁻¹⁶, 7.0 × 10⁻⁷ | 7.80, 12.45 |
| D3.1e | 0.0178 | 2.6 × 10⁻³ | 0.0259 | 3.6 × 10⁻³ | 1.0 × 10⁻⁵ | 2.8 × 10⁻¹⁹, 2.1 × 10⁻⁷ | 6.45, 11.85 |
| D3.2e | 0.0233 | 1.9 × 10⁻³ | 0.0267 | 2.4 × 10⁻³ | 7.3 × 10⁻⁵ | 1.1 × 10⁻¹⁷, 1.1 × 10⁻⁶ | 6.35, 10.90 |
| A3.1e | 0.0188 | 2.0 × 10⁻³ | 0.0191 | 3.2 × 10⁻³ | 7.6 × 10⁻⁶ | 3.5 × 10⁻¹⁹, 1.5 × 10⁻⁷ | 6.45, 11.20 |
| A3.2e | 0.0191 | 1.9 × 10⁻³ | 0.0123 | 2.2 × 10⁻³ | 8.7 × 10⁻⁵ | 1.9 × 10⁻¹⁷, 1.2 × 10⁻⁶ | 6.40, 11.00 |

Drive B+ in every row. A ratio is the summed absolute difference of the induced responses over the summed absolute nominal response, over space and time, against a proposed limit of 0.1. The largest D is taken over frames. The mass beyond the nominal walls is the largest population, over time, that the wider run holds outside ±12.9 bohr. These comparisons estimate sensitivity and are not an error bound.

## 4. Dataset audit and prediction

| Sector | Class | Driven stored | Resolved at 32 a.u. | Median S | Weakest case | Copy R | Linear R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1e | single | 24 of 24 | 24 (rule: 20) | 1.1 × 10⁻² | S2 W, 1.8 × 10⁻³ | 0.0500 | 0.0027 |
| 1e | symmetric | 24 of 24 | 24 (rule: 20) | 2.5 × 10⁻² | D2 W, 2.2 × 10⁻³ | 0.0228 | 0.0014 |
| 1e | asymmetric | 24 of 24 | 24 (rule: 20) | 1.1 × 10⁻² | A4 L, 1.1 × 10⁻³ | 0.0360 | 0.0019 |
| 2e | single | 24 of 24 | 24 (rule: 20) | 9.9 × 10⁻³ | S2 W, 1.5 × 10⁻³ | 0.0501 | 0.0025 |
| 2e | symmetric | 24 of 24 | 24 (rule: 20) | 9.4 × 10⁻³ | D2 W, 1.4 × 10⁻³ | 0.0349 | 0.0017 |
| 2e | asymmetric | 24 of 24 | 24 (rule: 20) | 1.1 × 10⁻² | A2 W, 1.3 × 10⁻³ | 0.0313 | 0.0015 |

R is the median over families of each family's median over its resolved driven trajectories, for one-step forecasts from exact histories averaged over 32 a.u. Families are the independent samples. Consecutive windows share history and are not counted as samples.

![Figure 7. Forecast error E, the mean distance to the true density over the horizon, for every driven pilot trajectory. Lines are medians and bands run from the smallest to the largest. Copy and linear extrapolation predict one step ahead from exact histories. The free rollout from rest receives only the initial density and the drive schedule, and both baselines then stay at the initial density.](figures/forecast.png)

*Figure 7. Forecast error E, the mean distance to the true density over the horizon, for every driven pilot trajectory. Lines are medians and bands run from the smallest to the largest. Copy and linear extrapolation predict one step ahead from exact histories. The free rollout from rest receives only the initial density and the drive schedule, and both baselines then stay at the initial density.*

### Missing and rejected cases

None. All 204 planned trajectories are stored and no family was quarantined.

### Dry partition and leak check

The partition is a software check on development families, not a benchmark split. Rows 1 and 2 of each class are train, row 3 validation and row 4 test. Identifier overlaps: 0. Duplicates at D ≤ 10⁻⁶: 0. Pairs for manual review up to D ≤ 10⁻³: 0. Initial densities are compared within a sector, directly and mirrored, and the smaller distance is kept.

| Sector | Partitions | Pairs | Smallest D | Closest pair |
| --- | --- | --- | --- | --- |
| 1e | train and validation | 18 | 5.63 × 10⁻² | D1 and D3 |
| 1e | train and test | 18 | 2.91 × 10⁻² | S1 and S4 |
| 1e | validation and test | 9 | 2.74 × 10⁻¹ | S3 and S4 |
| 2e | train and validation | 18 | 7.12 × 10⁻² | D1 and D3 |
| 2e | train and test | 18 | 3.10 × 10⁻² | S1 and S4 |
| 2e | validation and test | 9 | 2.54 × 10⁻¹ | S3 and S4 |

One nominal trajectory gives 640 one-step windows with a stationary start and 633 without it, for eight frames of history. Storage audit of the pilot directory: 223 files, 558.2 MiB, 204 trajectory archives that pass their audit, 0 files that hold or could hold a state.

### Reproducibility and storage

| Recorded run, at | Repeat, at | Compared of planned | Largest D | Bitwise identical | Verdict differences | State files | Result | Counts towards the rule |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cal-001, c5ddd86 | cal-r01, c5ddd86 | 16 of 16 | 2.31 × 10⁻¹⁴ | 0 | none | 0, 0 | PASS | yes, calibration |
| cal-001, c5ddd86 | cal-r02, a2b5bce | 16 of 16 | 1.58 × 10⁻¹⁴ | 0 | none | 0, 0 | PASS | no: the repeat ran at a2b5bce, the recorded run at c5ddd86 |
| pilot-001, a2b5bce | pilot-r01 (partial), a2b5bce | 42 of 42 | 1.70 × 10⁻¹⁴ | 0 | none | 0, 0 | PASS | yes, pilot |

Each repeat ran the brief's commands from a clean clone. The seven characters after a run are the source revision it was measured at. A repeat counts towards the rule only if it was measured at the recorded run's revision, covers what it planned and was compared against the check shown in this report. State files are given for the recorded run and then the repeat. Bitwise identity is not expected, because iDEA's eigensolver cannot be seeded.

Independent review: The run is unchanged, and the reviewer's own comparison, repeated on the same archives, gives the same numbers: every stored density agrees with the frozen independent route to 2.5e-13 in D or better, against a limit of 1e-6. Check-002 reproduces every one of the 99074 rows of check-001 and adds twenty rows in five new checks, all passing; the checker changes weaken nothing, the brief's limits are unchanged, and each new row was shown to fail when it should. All 21 corruptions planted on the fixed checker and all 14 direct tests of the evidence rule and the resume guard came out as written down beforehand. The reviewer recommends a pass, and notes that the evidence rule does not notice a run record edited, or a stray file added, after a pass.

### Proposed readiness rule

| Condition | Status | Note |
| --- | --- | --- |
| No state file and a clean storage audit in both runs | MET |  |
| A clean-clone reproduction of each stage agrees | MET | one reproduction of each stage agrees |
| Every mandatory check passes in both stages | MET |  |
| The independent review of this calibration recommends a pass | MET | the reviewer recommends: pass |
| The split and leak checks find nothing shared | MET |  |
| Box and grid response ratios at most 0.1, for every sentinel in both sectors | MET |  |
| At least 20 of 24 driven trajectories resolved in every class and sector | MET |  |

Strongest counterexample to the recommendation. I recommend settling the box before freezing. Against that: every condition of the proposed readiness rule is met, most with a wide margin. 144 of 144 driven trajectories are resolved where the rule needs 20 of 24 in each class and sector, and the box and grid ratios are at most 0.027 for S3.2e and 0.028 for S3.1e against 0.1. The brief defines a closed box with walls, so a density that reflects from them is the right answer to the stated problem and not an error. And Dataset v1 takes about 2.0 hours to regenerate, so freezing now and changing the box later would cost little compute. The case for waiting rests on the sealed test split, which should not be regenerated once sealed, and on what the benchmark is meant to stand for.

## 5. Discussion and conclusion

Measured. Agreement of the adapter with an independent route on one anchor, at D = 2.54 × 10⁻¹³. Twelve development families in two sectors, 204 of 204 trajectories with the resolution study, every mandatory check passed, no family quarantined, 0 files that hold or could hold a state. Clean-clone reproductions that agree to D = 2.3 × 10⁻¹⁴ for the calibration and 1.7 × 10⁻¹⁴ for three pilot families, with identical control verdicts. Response sizes, baseline errors, and sensitivities to the box, the grid and the time step.

Interpreted. Why the box effect exceeds the escaped mass. What the comparison of sectors in Figure 3 means. Whether a closed box is the right target.

Numerical limits. On a fixed grid the trajectories are exact to about 10⁻¹³ in D. Against a finer grid or a wider box they move by about 10⁻³ late in the run. A model trained on these data learns the closed nominal box, reflections included. That is a property of the data and not of any model.

Forecast difficulty. From exact histories, one step ahead, copying misses by 0.0228 to 0.0501 of the response and linear extrapolation by 0.0014 to 0.0027, as class medians, with 0.0044 for the worst family. At a time step of 0.05 a.u. the next frame is almost fixed by the last two. Both baselines ignore the drive, and from rest both stay at the initial density, which gives R = 1 by construction and is one comparator, not two. A one-step score from exact history therefore says little, and E002 should be judged on rollouts. No learned or drive-aware baseline exists yet. It needs approval of training and of dependencies.

Not benchmark evidence. All twelve families are development cases. The dry partition exercises the split and leak code and is not a test of generalisation. Nothing here estimates accuracy on unseen systems.

Limits of the evidence. First, no mandatory check reads the flux, the energy split, the pair probability or the stored moments, so those could be wrong in a later run without failing it. Second, the reviewer runs on the same underlying model as the implementers. Its independence is in what it was told and in the route it took, and Athena's review supplies the second author. Third, iDEA's eigensolver cannot be seeded, so a repeat agrees numerically and 0 of 16 calibration archives are bitwise identical. Fourth, the storage audit opens every array container but cannot see inside a PDF, a PNG or a log. Fifth, a restart seeded with solver frames is not scored, because the brief gives no formula and a horizon measured from t = 0 would count the seed frames as zero error. Sixth, the rule for which check counts as a run's evidence watches the manifest and the archives only. The reviewer showed that a run record edited after a pass, or a stray file added after one, leaves the pass accepted until the next check, which would fail. And nothing reads the flags that record whether the tree was clean when a run or a check was made. Both flags are clean for the runs and checks shown here.

One risk for Dataset v1, found outside this pilot. iDEA diagonalises a matrix that holds both exchange parities, and the solver worker found on a test box that it returns a mixture of singlet and triplet when the gap between them closes, as it does for well-separated wells. Only the exchange check catches it. The pilot's smallest singlet-triplet gap is 0.004974 Ha (D4.2e.nom) and its states are clean, but a sampling law that allows distant wells will produce quarantines. The test-box numbers are the worker's and were not rerun here.

Recommendation. Settle the box, then freeze. The smallest next experiment repeats the three sentinels under B+ in both sectors with walls at ±16.9 and ±20.9 bohr and tabulates when each pair of boxes first differs by 10⁻⁶ and by 10⁻⁴. I estimate a few minutes of compute on one core. With that table Jack can choose among three options: keep the closed nominal box and say that reflections are part of the target, widen the box, or shorten the horizon to the time the walls stay out of it.

The same revision of the brief should give the unread diagnostics a check that can fail. The reviewer suggests a limit or a continuity check on the flux, the stored first moment against the density, and limits on the energy split and the pair probability.

Cost of Dataset v1 as proposed: about 2.0 hours on one core and 6.28 GiB, estimated from the pilot's means of 0.38 s and 4.00 s per one- and two-electron trajectory. The pilot itself took 636 s and peaked at 808 MiB.

Risk of freezing now: a sealed test split whose late-time targets depend on the wall position at the 10⁻³ level. Risk of waiting: a short delay. The decision is Jack's.

## Appendix A. Every pilot family

| Trajectory | S (32 a.u.) | Resolved | Max D from n₀ | Copy E | Linear E | Copy R | Linear R |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1.1e.nom.B+ | 1.39 × 10⁻² | yes | 2.48 × 10⁻² | 2.93 × 10⁻⁴ | 1.43 × 10⁻⁵ | 0.0211 | 0.0010 |
| A1.1e.nom.B- | 1.41 × 10⁻² | yes | 2.63 × 10⁻² | 3.03 × 10⁻⁴ | 1.45 × 10⁻⁵ | 0.0214 | 0.0010 |
| A1.1e.nom.L | 4.76 × 10⁻³ | yes | 8.36 × 10⁻³ | 1.48 × 10⁻⁴ | 1.65 × 10⁻⁵ | 0.0311 | 0.0035 |
| A1.1e.nom.T+ | 9.48 × 10⁻³ | yes | 1.56 × 10⁻² | 2.32 × 10⁻⁴ | 1.15 × 10⁻⁵ | 0.0245 | 0.0012 |
| A1.1e.nom.T- | 9.57 × 10⁻³ | yes | 1.60 × 10⁻² | 2.33 × 10⁻⁴ | 1.15 × 10⁻⁵ | 0.0243 | 0.0012 |
| A1.1e.nom.W | 3.19 × 10⁻³ | yes | 7.62 × 10⁻³ | 2.32 × 10⁻⁴ | 2.62 × 10⁻⁵ | 0.0726 | 0.0082 |
| A1.1e.nom.Z | 1.62 × 10⁻¹⁴ | no | 3.20 × 10⁻¹⁴ | 1.65 × 10⁻¹⁵ | 2.85 × 10⁻¹⁵ | not quoted | not quoted |
| A1.2e.nom.B+ | 1.33 × 10⁻² | yes | 2.32 × 10⁻² | 2.55 × 10⁻⁴ | 1.19 × 10⁻⁵ | 0.0192 | 0.0009 |
| A1.2e.nom.B- | 1.33 × 10⁻² | yes | 2.27 × 10⁻² | 2.61 × 10⁻⁴ | 1.23 × 10⁻⁵ | 0.0197 | 0.0009 |
| A1.2e.nom.L | 7.07 × 10⁻³ | yes | 1.05 × 10⁻² | 2.57 × 10⁻⁴ | 3.45 × 10⁻⁵ | 0.0364 | 0.0049 |
| A1.2e.nom.T+ | 8.61 × 10⁻³ | yes | 1.36 × 10⁻² | 1.64 × 10⁻⁴ | 7.48 × 10⁻⁶ | 0.0190 | 0.0009 |
| A1.2e.nom.T- | 8.52 × 10⁻³ | yes | 1.36 × 10⁻² | 1.62 × 10⁻⁴ | 7.43 × 10⁻⁶ | 0.0190 | 0.0009 |
| A1.2e.nom.W | 2.34 × 10⁻³ | yes | 7.50 × 10⁻³ | 1.96 × 10⁻⁴ | 2.20 × 10⁻⁵ | 0.0838 | 0.0094 |
| A1.2e.nom.Z | 4.63 × 10⁻¹⁴ | no | 9.25 × 10⁻¹⁴ | 6.09 × 10⁻¹⁶ | 1.02 × 10⁻¹⁵ | not quoted | not quoted |
| A2.1e.nom.B+ | 7.45 × 10⁻³ | yes | 1.49 × 10⁻² | 3.04 × 10⁻⁴ | 1.90 × 10⁻⁵ | 0.0408 | 0.0026 |
| A2.1e.nom.B- | 7.80 × 10⁻³ | yes | 1.58 × 10⁻² | 3.06 × 10⁻⁴ | 1.88 × 10⁻⁵ | 0.0392 | 0.0024 |
| A2.1e.nom.L | 4.25 × 10⁻³ | yes | 7.56 × 10⁻³ | 3.32 × 10⁻⁴ | 6.36 × 10⁻⁵ | 0.0780 | 0.0150 |
| A2.1e.nom.T+ | 5.31 × 10⁻³ | yes | 9.21 × 10⁻³ | 2.16 × 10⁻⁴ | 1.28 × 10⁻⁵ | 0.0407 | 0.0024 |
| A2.1e.nom.T- | 5.31 × 10⁻³ | yes | 9.46 × 10⁻³ | 2.16 × 10⁻⁴ | 1.28 × 10⁻⁵ | 0.0406 | 0.0024 |
| A2.1e.nom.W | 1.86 × 10⁻³ | yes | 4.99 × 10⁻³ | 1.74 × 10⁻⁴ | 2.56 × 10⁻⁵ | 0.0935 | 0.0138 |
| A2.1e.nom.Z | 1.07 × 10⁻¹⁴ | no | 1.94 × 10⁻¹⁴ | 1.62 × 10⁻¹⁵ | 2.75 × 10⁻¹⁵ | not quoted | not quoted |
| A2.2e.nom.B+ | 6.03 × 10⁻³ | yes | 1.17 × 10⁻² | 2.05 × 10⁻⁴ | 1.13 × 10⁻⁵ | 0.0339 | 0.0019 |
| A2.2e.nom.B- | 5.80 × 10⁻³ | yes | 1.09 × 10⁻² | 1.98 × 10⁻⁴ | 1.10 × 10⁻⁵ | 0.0342 | 0.0019 |
| A2.2e.nom.L | 2.52 × 10⁻³ | yes | 4.09 × 10⁻³ | 1.92 × 10⁻⁴ | 3.54 × 10⁻⁵ | 0.0763 | 0.0141 |
| A2.2e.nom.T+ | 4.97 × 10⁻³ | yes | 7.91 × 10⁻³ | 2.07 × 10⁻⁴ | 1.12 × 10⁻⁵ | 0.0416 | 0.0023 |
| A2.2e.nom.T- | 4.99 × 10⁻³ | yes | 7.92 × 10⁻³ | 2.08 × 10⁻⁴ | 1.13 × 10⁻⁵ | 0.0417 | 0.0023 |
| A2.2e.nom.W | 1.31 × 10⁻³ | yes | 4.56 × 10⁻³ | 1.21 × 10⁻⁴ | 1.67 × 10⁻⁵ | 0.0924 | 0.0127 |
| A2.2e.nom.Z | 3.95 × 10⁻¹⁴ | no | 7.89 × 10⁻¹⁴ | 6.51 × 10⁻¹⁶ | 1.09 × 10⁻¹⁵ | not quoted | not quoted |
| A3.1e.nom.B+ | 2.83 × 10⁻² | yes | 5.12 × 10⁻² | 7.25 × 10⁻⁴ | 4.54 × 10⁻⁵ | 0.0256 | 0.0016 |
| A3.1e.nom.B- | 2.80 × 10⁻² | yes | 4.70 × 10⁻² | 7.36 × 10⁻⁴ | 4.60 × 10⁻⁵ | 0.0262 | 0.0016 |
| A3.1e.nom.L | 3.92 × 10⁻³ | yes | 7.42 × 10⁻³ | 1.39 × 10⁻⁴ | 1.40 × 10⁻⁵ | 0.0355 | 0.0036 |
| A3.1e.nom.T+ | 1.96 × 10⁻² | yes | 2.77 × 10⁻² | 6.12 × 10⁻⁴ | 3.48 × 10⁻⁵ | 0.0312 | 0.0018 |
| A3.1e.nom.T- | 1.97 × 10⁻² | yes | 2.68 × 10⁻² | 6.15 × 10⁻⁴ | 3.50 × 10⁻⁵ | 0.0312 | 0.0018 |
| A3.1e.nom.W | 3.54 × 10⁻³ | yes | 8.17 × 10⁻³ | 2.82 × 10⁻⁴ | 3.37 × 10⁻⁵ | 0.0799 | 0.0095 |
| A3.1e.nom.Z | 1.62 × 10⁻¹⁴ | no | 2.66 × 10⁻¹⁴ | 1.55 × 10⁻¹⁵ | 2.67 × 10⁻¹⁵ | not quoted | not quoted |
| A3.2e.nom.B+ | 2.96 × 10⁻² | yes | 5.35 × 10⁻² | 6.03 × 10⁻⁴ | 2.89 × 10⁻⁵ | 0.0203 | 0.0010 |
| A3.2e.nom.B- | 2.92 × 10⁻² | yes | 5.27 × 10⁻² | 6.26 × 10⁻⁴ | 3.11 × 10⁻⁵ | 0.0214 | 0.0011 |
| A3.2e.nom.L | 7.45 × 10⁻³ | yes | 1.10 × 10⁻² | 2.48 × 10⁻⁴ | 3.03 × 10⁻⁵ | 0.0333 | 0.0041 |
| A3.2e.nom.T+ | 2.24 × 10⁻² | yes | 3.61 × 10⁻² | 4.33 × 10⁻⁴ | 2.18 × 10⁻⁵ | 0.0193 | 0.0010 |
| A3.2e.nom.T- | 2.24 × 10⁻² | yes | 3.66 × 10⁻² | 4.31 × 10⁻⁴ | 2.15 × 10⁻⁵ | 0.0192 | 0.0010 |
| A3.2e.nom.W | 2.87 × 10⁻³ | yes | 8.18 × 10⁻³ | 2.34 × 10⁻⁴ | 2.97 × 10⁻⁵ | 0.0813 | 0.0103 |
| A3.2e.nom.Z | 6.55 × 10⁻¹⁴ | no | 1.30 × 10⁻¹³ | 6.08 × 10⁻¹⁶ | 9.46 × 10⁻¹⁶ | not quoted | not quoted |
| A4.1e.nom.B+ | 2.03 × 10⁻² | yes | 4.09 × 10⁻² | 8.16 × 10⁻⁴ | 3.82 × 10⁻⁵ | 0.0403 | 0.0019 |
| A4.1e.nom.B- | 2.02 × 10⁻² | yes | 4.25 × 10⁻² | 8.15 × 10⁻⁴ | 3.77 × 10⁻⁵ | 0.0403 | 0.0019 |
| A4.1e.nom.L | 1.12 × 10⁻³ | yes | 1.92 × 10⁻³ | 4.28 × 10⁻⁵ | 4.02 × 10⁻⁶ | 0.0381 | 0.0036 |
| A4.1e.nom.T+ | 1.30 × 10⁻² | yes | 2.52 × 10⁻² | 5.47 × 10⁻⁴ | 2.56 × 10⁻⁵ | 0.0420 | 0.0020 |
| A4.1e.nom.T- | 1.31 × 10⁻² | yes | 2.49 × 10⁻² | 5.49 × 10⁻⁴ | 2.58 × 10⁻⁵ | 0.0418 | 0.0020 |
| A4.1e.nom.W | 4.81 × 10⁻³ | yes | 1.02 × 10⁻² | 3.22 × 10⁻⁴ | 2.62 × 10⁻⁵ | 0.0669 | 0.0055 |
| A4.1e.nom.Z | 9.02 × 10⁻¹⁵ | no | 1.94 × 10⁻¹⁴ | 1.35 × 10⁻¹⁵ | 2.24 × 10⁻¹⁵ | not quoted | not quoted |
| A4.2e.nom.B+ | 1.94 × 10⁻² | yes | 3.81 × 10⁻² | 8.19 × 10⁻⁴ | 3.70 × 10⁻⁵ | 0.0422 | 0.0019 |
| A4.2e.nom.B- | 1.95 × 10⁻² | yes | 3.84 × 10⁻² | 8.03 × 10⁻⁴ | 3.69 × 10⁻⁵ | 0.0411 | 0.0019 |
| A4.2e.nom.L | 7.89 × 10⁻³ | yes | 1.33 × 10⁻² | 3.35 × 10⁻⁴ | 3.37 × 10⁻⁵ | 0.0425 | 0.0043 |
| A4.2e.nom.T+ | 1.35 × 10⁻² | yes | 2.17 × 10⁻² | 5.24 × 10⁻⁴ | 2.41 × 10⁻⁵ | 0.0389 | 0.0018 |
| A4.2e.nom.T- | 1.34 × 10⁻² | yes | 2.22 × 10⁻² | 5.21 × 10⁻⁴ | 2.40 × 10⁻⁵ | 0.0388 | 0.0018 |
| A4.2e.nom.W | 3.75 × 10⁻³ | yes | 1.04 × 10⁻² | 2.49 × 10⁻⁴ | 2.03 × 10⁻⁵ | 0.0664 | 0.0054 |
| A4.2e.nom.Z | 6.43 × 10⁻¹⁴ | no | 1.29 × 10⁻¹³ | 6.01 × 10⁻¹⁶ | 9.52 × 10⁻¹⁶ | not quoted | not quoted |
| D1.1e.nom.B+ | 1.96 × 10⁻² | yes | 3.42 × 10⁻² | 2.97 × 10⁻⁴ | 1.60 × 10⁻⁵ | 0.0152 | 0.0008 |
| D1.1e.nom.B- | 1.96 × 10⁻² | yes | 3.42 × 10⁻² | 2.97 × 10⁻⁴ | 1.60 × 10⁻⁵ | 0.0152 | 0.0008 |
| D1.1e.nom.L | 1.37 × 10⁻² | yes | 1.99 × 10⁻² | 3.71 × 10⁻⁴ | 4.49 × 10⁻⁵ | 0.0270 | 0.0033 |
| D1.1e.nom.T+ | 1.85 × 10⁻² | yes | 2.83 × 10⁻² | 2.08 × 10⁻⁴ | 1.08 × 10⁻⁵ | 0.0112 | 0.0006 |
| D1.1e.nom.T- | 1.85 × 10⁻² | yes | 2.83 × 10⁻² | 2.08 × 10⁻⁴ | 1.08 × 10⁻⁵ | 0.0112 | 0.0006 |
| D1.1e.nom.W | 2.48 × 10⁻³ | yes | 8.32 × 10⁻³ | 2.34 × 10⁻⁴ | 2.74 × 10⁻⁵ | 0.0941 | 0.0110 |
| D1.1e.nom.Z | 2.06 × 10⁻¹⁴ | no | 3.42 × 10⁻¹⁴ | 1.72 × 10⁻¹⁵ | 2.94 × 10⁻¹⁵ | not quoted | not quoted |
| D1.2e.nom.B+ | 1.09 × 10⁻² | yes | 1.82 × 10⁻² | 2.83 × 10⁻⁴ | 1.37 × 10⁻⁵ | 0.0261 | 0.0013 |
| D1.2e.nom.B- | 1.09 × 10⁻² | yes | 1.82 × 10⁻² | 2.83 × 10⁻⁴ | 1.37 × 10⁻⁵ | 0.0261 | 0.0013 |
| D1.2e.nom.L | 5.85 × 10⁻³ | yes | 8.10 × 10⁻³ | 2.92 × 10⁻⁴ | 3.81 × 10⁻⁵ | 0.0498 | 0.0065 |
| D1.2e.nom.T+ | 6.34 × 10⁻³ | yes | 9.52 × 10⁻³ | 1.75 × 10⁻⁴ | 8.61 × 10⁻⁶ | 0.0276 | 0.0014 |
| D1.2e.nom.T- | 6.34 × 10⁻³ | yes | 9.52 × 10⁻³ | 1.75 × 10⁻⁴ | 8.61 × 10⁻⁶ | 0.0276 | 0.0014 |
| D1.2e.nom.W | 2.29 × 10⁻³ | yes | 7.92 × 10⁻³ | 2.08 × 10⁻⁴ | 2.41 × 10⁻⁵ | 0.0910 | 0.0105 |
| D1.2e.nom.Z | 6.44 × 10⁻¹⁴ | no | 1.29 × 10⁻¹³ | 5.87 × 10⁻¹⁶ | 9.29 × 10⁻¹⁶ | not quoted | not quoted |
| D2.1e.nom.B+ | 1.30 × 10⁻² | yes | 2.42 × 10⁻² | 3.14 × 10⁻⁴ | 1.88 × 10⁻⁵ | 0.0241 | 0.0014 |
| D2.1e.nom.B- | 1.30 × 10⁻² | yes | 2.42 × 10⁻² | 3.14 × 10⁻⁴ | 1.88 × 10⁻⁵ | 0.0241 | 0.0014 |
| D2.1e.nom.L | 7.95 × 10⁻³ | yes | 1.10 × 10⁻² | 2.73 × 10⁻⁴ | 5.24 × 10⁻⁵ | 0.0343 | 0.0066 |
| D2.1e.nom.T+ | 2.26 × 10⁻² | yes | 3.17 × 10⁻² | 2.35 × 10⁻⁴ | 1.41 × 10⁻⁵ | 0.0104 | 0.0006 |
| D2.1e.nom.T- | 2.26 × 10⁻² | yes | 3.17 × 10⁻² | 2.35 × 10⁻⁴ | 1.41 × 10⁻⁵ | 0.0104 | 0.0006 |
| D2.1e.nom.W | 2.21 × 10⁻³ | yes | 5.09 × 10⁻³ | 1.82 × 10⁻⁴ | 2.27 × 10⁻⁵ | 0.0822 | 0.0103 |
| D2.1e.nom.Z | 4.36 × 10⁻¹⁴ | no | 1.05 × 10⁻¹³ | 1.82 × 10⁻¹⁵ | 3.09 × 10⁻¹⁵ | not quoted | not quoted |
| D2.2e.nom.B+ | 4.66 × 10⁻³ | yes | 8.95 × 10⁻³ | 1.97 × 10⁻⁴ | 1.15 × 10⁻⁵ | 0.0424 | 0.0025 |
| D2.2e.nom.B- | 4.66 × 10⁻³ | yes | 8.95 × 10⁻³ | 1.97 × 10⁻⁴ | 1.15 × 10⁻⁵ | 0.0424 | 0.0025 |
| D2.2e.nom.L | 2.49 × 10⁻³ | yes | 4.28 × 10⁻³ | 1.98 × 10⁻⁴ | 3.81 × 10⁻⁵ | 0.0796 | 0.0153 |
| D2.2e.nom.T+ | 4.53 × 10⁻³ | yes | 7.71 × 10⁻³ | 2.02 × 10⁻⁴ | 1.09 × 10⁻⁵ | 0.0445 | 0.0024 |
| D2.2e.nom.T- | 4.53 × 10⁻³ | yes | 7.71 × 10⁻³ | 2.02 × 10⁻⁴ | 1.09 × 10⁻⁵ | 0.0445 | 0.0024 |
| D2.2e.nom.W | 1.36 × 10⁻³ | yes | 4.58 × 10⁻³ | 1.30 × 10⁻⁴ | 1.75 × 10⁻⁵ | 0.0954 | 0.0129 |
| D2.2e.nom.Z | 5.94 × 10⁻¹⁴ | no | 1.19 × 10⁻¹³ | 5.85 × 10⁻¹⁶ | 9.53 × 10⁻¹⁶ | not quoted | not quoted |
| D3.1e.nom.B+ | 3.88 × 10⁻² | yes | 7.07 × 10⁻² | 8.93 × 10⁻⁴ | 5.98 × 10⁻⁵ | 0.0230 | 0.0015 |
| D3.1e.nom.B- | 3.88 × 10⁻² | yes | 7.07 × 10⁻² | 8.93 × 10⁻⁴ | 5.98 × 10⁻⁵ | 0.0230 | 0.0015 |
| D3.1e.nom.L | 1.37 × 10⁻² | yes | 2.04 × 10⁻² | 4.00 × 10⁻⁴ | 4.50 × 10⁻⁵ | 0.0291 | 0.0033 |
| D3.1e.nom.T+ | 4.20 × 10⁻² | yes | 6.62 × 10⁻² | 5.71 × 10⁻⁴ | 3.38 × 10⁻⁵ | 0.0136 | 0.0008 |
| D3.1e.nom.T- | 4.20 × 10⁻² | yes | 6.62 × 10⁻² | 5.71 × 10⁻⁴ | 3.38 × 10⁻⁵ | 0.0136 | 0.0008 |
| D3.1e.nom.W | 2.68 × 10⁻³ | yes | 9.06 × 10⁻³ | 2.77 × 10⁻⁴ | 3.59 × 10⁻⁵ | 0.1033 | 0.0134 |
| D3.1e.nom.Z | 1.67 × 10⁻¹⁴ | no | 3.40 × 10⁻¹⁴ | 1.57 × 10⁻¹⁵ | 2.69 × 10⁻¹⁵ | not quoted | not quoted |
| D3.2e.nom.B+ | 2.51 × 10⁻² | yes | 4.43 × 10⁻² | 6.43 × 10⁻⁴ | 3.11 × 10⁻⁵ | 0.0257 | 0.0012 |
| D3.2e.nom.B- | 2.51 × 10⁻² | yes | 4.43 × 10⁻² | 6.43 × 10⁻⁴ | 3.11 × 10⁻⁵ | 0.0257 | 0.0012 |
| D3.2e.nom.L | 6.46 × 10⁻³ | yes | 9.55 × 10⁻³ | 3.29 × 10⁻⁴ | 3.92 × 10⁻⁵ | 0.0509 | 0.0061 |
| D3.2e.nom.T+ | 1.58 × 10⁻² | yes | 2.47 × 10⁻² | 4.39 × 10⁻⁴ | 2.32 × 10⁻⁵ | 0.0278 | 0.0015 |
| D3.2e.nom.T- | 1.58 × 10⁻² | yes | 2.47 × 10⁻² | 4.39 × 10⁻⁴ | 2.32 × 10⁻⁵ | 0.0278 | 0.0015 |
| D3.2e.nom.W | 2.32 × 10⁻³ | yes | 8.65 × 10⁻³ | 2.49 × 10⁻⁴ | 3.18 × 10⁻⁵ | 0.1070 | 0.0137 |
| D3.2e.nom.Z | 7.70 × 10⁻¹⁴ | no | 1.54 × 10⁻¹³ | 5.90 × 10⁻¹⁶ | 8.90 × 10⁻¹⁶ | not quoted | not quoted |
| D4.1e.nom.B+ | 3.24 × 10⁻² | yes | 5.36 × 10⁻² | 8.20 × 10⁻⁴ | 4.13 × 10⁻⁵ | 0.0253 | 0.0013 |
| D4.1e.nom.B- | 3.24 × 10⁻² | yes | 5.36 × 10⁻² | 8.20 × 10⁻⁴ | 4.13 × 10⁻⁵ | 0.0253 | 0.0013 |
| D4.1e.nom.L | 2.67 × 10⁻² | yes | 4.05 × 10⁻² | 5.33 × 10⁻⁴ | 5.12 × 10⁻⁵ | 0.0200 | 0.0019 |
| D4.1e.nom.T+ | 6.08 × 10⁻² | yes | 9.93 × 10⁻² | 5.72 × 10⁻⁴ | 2.87 × 10⁻⁵ | 0.0094 | 0.0005 |
| D4.1e.nom.T- | 6.08 × 10⁻² | yes | 9.93 × 10⁻² | 5.72 × 10⁻⁴ | 2.87 × 10⁻⁵ | 0.0094 | 0.0005 |
| D4.1e.nom.W | 7.35 × 10⁻³ | yes | 1.28 × 10⁻² | 4.76 × 10⁻⁴ | 3.66 × 10⁻⁵ | 0.0648 | 0.0050 |
| D4.1e.nom.Z | 7.95 × 10⁻¹⁵ | no | 1.49 × 10⁻¹⁴ | 1.84 × 10⁻¹⁵ | 3.13 × 10⁻¹⁵ | not quoted | not quoted |
| D4.2e.nom.B+ | 2.00 × 10⁻² | yes | 4.01 × 10⁻² | 8.37 × 10⁻⁴ | 3.87 × 10⁻⁵ | 0.0419 | 0.0019 |
| D4.2e.nom.B- | 2.00 × 10⁻² | yes | 4.01 × 10⁻² | 8.37 × 10⁻⁴ | 3.87 × 10⁻⁵ | 0.0419 | 0.0019 |
| D4.2e.nom.L | 7.51 × 10⁻³ | yes | 1.21 × 10⁻² | 3.67 × 10⁻⁴ | 3.50 × 10⁻⁵ | 0.0489 | 0.0047 |
| D4.2e.nom.T+ | 1.25 × 10⁻² | yes | 2.18 × 10⁻² | 5.24 × 10⁻⁴ | 2.41 × 10⁻⁵ | 0.0418 | 0.0019 |
| D4.2e.nom.T- | 1.25 × 10⁻² | yes | 2.18 × 10⁻² | 5.24 × 10⁻⁴ | 2.41 × 10⁻⁵ | 0.0418 | 0.0019 |
| D4.2e.nom.W | 3.47 × 10⁻³ | yes | 1.01 × 10⁻² | 2.31 × 10⁻⁴ | 1.94 × 10⁻⁵ | 0.0666 | 0.0056 |
| D4.2e.nom.Z | 7.83 × 10⁻¹⁴ | no | 1.56 × 10⁻¹³ | 6.00 × 10⁻¹⁶ | 9.42 × 10⁻¹⁶ | not quoted | not quoted |
| S1.1e.nom.B+ | 9.84 × 10⁻³ | yes | 1.77 × 10⁻² | 5.17 × 10⁻⁴ | 2.94 × 10⁻⁵ | 0.0525 | 0.0030 |
| S1.1e.nom.B- | 9.84 × 10⁻³ | yes | 1.77 × 10⁻² | 5.17 × 10⁻⁴ | 2.94 × 10⁻⁵ | 0.0525 | 0.0030 |
| S1.1e.nom.L | 8.62 × 10⁻³ | yes | 1.45 × 10⁻² | 5.30 × 10⁻⁴ | 5.67 × 10⁻⁵ | 0.0615 | 0.0066 |
| S1.1e.nom.T+ | 6.19 × 10⁻³ | yes | 9.84 × 10⁻³ | 3.23 × 10⁻⁴ | 1.81 × 10⁻⁵ | 0.0522 | 0.0029 |
| S1.1e.nom.T- | 6.19 × 10⁻³ | yes | 9.84 × 10⁻³ | 3.23 × 10⁻⁴ | 1.81 × 10⁻⁵ | 0.0522 | 0.0029 |
| S1.1e.nom.W | 3.12 × 10⁻³ | yes | 8.55 × 10⁻³ | 2.80 × 10⁻⁴ | 2.85 × 10⁻⁵ | 0.0899 | 0.0091 |
| S1.1e.nom.Z | 1.33 × 10⁻¹⁵ | no | 2.57 × 10⁻¹⁵ | 1.17 × 10⁻¹⁵ | 1.97 × 10⁻¹⁵ | not quoted | not quoted |
| S1.2e.nom.B+ | 7.89 × 10⁻³ | yes | 1.46 × 10⁻² | 4.12 × 10⁻⁴ | 2.16 × 10⁻⁵ | 0.0522 | 0.0027 |
| S1.2e.nom.B- | 7.89 × 10⁻³ | yes | 1.46 × 10⁻² | 4.12 × 10⁻⁴ | 2.16 × 10⁻⁵ | 0.0522 | 0.0027 |
| S1.2e.nom.L | 6.75 × 10⁻³ | yes | 1.36 × 10⁻² | 4.44 × 10⁻⁴ | 5.50 × 10⁻⁵ | 0.0658 | 0.0082 |
| S1.2e.nom.T+ | 5.60 × 10⁻³ | yes | 9.26 × 10⁻³ | 2.87 × 10⁻⁴ | 1.50 × 10⁻⁵ | 0.0513 | 0.0027 |
| S1.2e.nom.T- | 5.60 × 10⁻³ | yes | 9.26 × 10⁻³ | 2.87 × 10⁻⁴ | 1.50 × 10⁻⁵ | 0.0513 | 0.0027 |
| S1.2e.nom.W | 2.44 × 10⁻³ | yes | 9.21 × 10⁻³ | 2.19 × 10⁻⁴ | 2.54 × 10⁻⁵ | 0.0900 | 0.0104 |
| S1.2e.nom.Z | 4.71 × 10⁻¹⁴ | no | 9.46 × 10⁻¹⁴ | 5.59 × 10⁻¹⁶ | 9.05 × 10⁻¹⁶ | not quoted | not quoted |
| S2.1e.nom.B+ | 8.00 × 10⁻³ | yes | 1.58 × 10⁻² | 5.26 × 10⁻⁴ | 3.54 × 10⁻⁵ | 0.0658 | 0.0044 |
| S2.1e.nom.B- | 8.00 × 10⁻³ | yes | 1.58 × 10⁻² | 5.26 × 10⁻⁴ | 3.54 × 10⁻⁵ | 0.0658 | 0.0044 |
| S2.1e.nom.L | 4.54 × 10⁻³ | yes | 7.65 × 10⁻³ | 3.62 × 10⁻⁴ | 5.84 × 10⁻⁵ | 0.0797 | 0.0129 |
| S2.1e.nom.T+ | 4.95 × 10⁻³ | yes | 7.95 × 10⁻³ | 3.25 × 10⁻⁴ | 2.18 × 10⁻⁵ | 0.0656 | 0.0044 |
| S2.1e.nom.T- | 4.95 × 10⁻³ | yes | 7.95 × 10⁻³ | 3.25 × 10⁻⁴ | 2.18 × 10⁻⁵ | 0.0656 | 0.0044 |
| S2.1e.nom.W | 1.80 × 10⁻³ | yes | 6.05 × 10⁻³ | 2.16 × 10⁻⁴ | 3.42 × 10⁻⁵ | 0.1199 | 0.0190 |
| S2.1e.nom.Z | 1.31 × 10⁻¹⁴ | no | 2.37 × 10⁻¹⁴ | 1.24 × 10⁻¹⁵ | 2.08 × 10⁻¹⁵ | not quoted | not quoted |
| S2.2e.nom.B+ | 7.01 × 10⁻³ | yes | 1.35 × 10⁻² | 4.28 × 10⁻⁴ | 2.87 × 10⁻⁵ | 0.0611 | 0.0041 |
| S2.2e.nom.B- | 7.01 × 10⁻³ | yes | 1.35 × 10⁻² | 4.29 × 10⁻⁴ | 2.87 × 10⁻⁵ | 0.0611 | 0.0041 |
| S2.2e.nom.L | 3.74 × 10⁻³ | yes | 7.49 × 10⁻³ | 3.25 × 10⁻⁴ | 5.75 × 10⁻⁵ | 0.0869 | 0.0154 |
| S2.2e.nom.T+ | 4.63 × 10⁻³ | yes | 7.49 × 10⁻³ | 2.86 × 10⁻⁴ | 1.88 × 10⁻⁵ | 0.0619 | 0.0041 |
| S2.2e.nom.T- | 4.63 × 10⁻³ | yes | 7.49 × 10⁻³ | 2.86 × 10⁻⁴ | 1.88 × 10⁻⁵ | 0.0619 | 0.0041 |
| S2.2e.nom.W | 1.55 × 10⁻³ | yes | 6.31 × 10⁻³ | 1.97 × 10⁻⁴ | 3.28 × 10⁻⁵ | 0.1272 | 0.0212 |
| S2.2e.nom.Z | 5.02 × 10⁻¹⁴ | no | 1.00 × 10⁻¹³ | 6.06 × 10⁻¹⁶ | 9.66 × 10⁻¹⁶ | not quoted | not quoted |
| S3.1e.nom.B+ | 1.76 × 10⁻² | yes | 2.83 × 10⁻² | 7.35 × 10⁻⁴ | 3.42 × 10⁻⁵ | 0.0418 | 0.0019 |
| S3.1e.nom.B- | 1.76 × 10⁻² | yes | 2.83 × 10⁻² | 7.35 × 10⁻⁴ | 3.43 × 10⁻⁵ | 0.0418 | 0.0019 |
| S3.1e.nom.L | 9.01 × 10⁻³ | yes | 1.46 × 10⁻² | 5.11 × 10⁻⁴ | 5.60 × 10⁻⁵ | 0.0567 | 0.0062 |
| S3.1e.nom.T+ | 1.76 × 10⁻² | yes | 2.79 × 10⁻² | 7.51 × 10⁻⁴ | 3.53 × 10⁻⁵ | 0.0426 | 0.0020 |
| S3.1e.nom.T- | 1.76 × 10⁻² | yes | 2.79 × 10⁻² | 7.50 × 10⁻⁴ | 3.54 × 10⁻⁵ | 0.0426 | 0.0020 |
| S3.1e.nom.W | 3.67 × 10⁻³ | yes | 7.48 × 10⁻³ | 2.80 × 10⁻⁴ | 2.32 × 10⁻⁵ | 0.0764 | 0.0063 |
| S3.1e.nom.Z | 5.03 × 10⁻¹⁵ | no | 9.00 × 10⁻¹⁵ | 1.31 × 10⁻¹⁵ | 2.27 × 10⁻¹⁵ | not quoted | not quoted |
| S3.2e.nom.B+ | 1.88 × 10⁻² | yes | 3.22 × 10⁻² | 7.62 × 10⁻⁴ | 3.35 × 10⁻⁵ | 0.0405 | 0.0018 |
| S3.2e.nom.B- | 1.88 × 10⁻² | yes | 3.22 × 10⁻² | 7.61 × 10⁻⁴ | 3.35 × 10⁻⁵ | 0.0404 | 0.0018 |
| S3.2e.nom.L | 6.84 × 10⁻³ | yes | 1.42 × 10⁻² | 4.26 × 10⁻⁴ | 5.41 × 10⁻⁵ | 0.0623 | 0.0079 |
| S3.2e.nom.T+ | 1.58 × 10⁻² | yes | 2.58 × 10⁻² | 6.71 × 10⁻⁴ | 2.91 × 10⁻⁵ | 0.0424 | 0.0018 |
| S3.2e.nom.T- | 1.58 × 10⁻² | yes | 2.57 × 10⁻² | 6.71 × 10⁻⁴ | 2.91 × 10⁻⁵ | 0.0424 | 0.0018 |
| S3.2e.nom.W | 3.14 × 10⁻³ | yes | 8.09 × 10⁻³ | 2.16 × 10⁻⁴ | 1.79 × 10⁻⁵ | 0.0690 | 0.0057 |
| S3.2e.nom.Z | 6.06 × 10⁻¹⁴ | no | 1.21 × 10⁻¹³ | 6.20 × 10⁻¹⁶ | 1.02 × 10⁻¹⁵ | not quoted | not quoted |
| S4.1e.nom.B+ | 2.45 × 10⁻² | yes | 4.65 × 10⁻² | 1.16 × 10⁻³ | 5.78 × 10⁻⁵ | 0.0475 | 0.0024 |
| S4.1e.nom.B- | 2.45 × 10⁻² | yes | 4.65 × 10⁻² | 1.16 × 10⁻³ | 5.78 × 10⁻⁵ | 0.0475 | 0.0024 |
| S4.1e.nom.L | 1.60 × 10⁻² | yes | 2.58 × 10⁻² | 8.83 × 10⁻⁴ | 7.01 × 10⁻⁵ | 0.0550 | 0.0044 |
| S4.1e.nom.T+ | 1.48 × 10⁻² | yes | 2.36 × 10⁻² | 7.01 × 10⁻⁴ | 3.51 × 10⁻⁵ | 0.0475 | 0.0024 |
| S4.1e.nom.T- | 1.48 × 10⁻² | yes | 2.36 × 10⁻² | 7.01 × 10⁻⁴ | 3.51 × 10⁻⁵ | 0.0475 | 0.0024 |
| S4.1e.nom.W | 5.68 × 10⁻³ | yes | 9.72 × 10⁻³ | 4.91 × 10⁻⁴ | 4.27 × 10⁻⁵ | 0.0863 | 0.0075 |
| S4.1e.nom.Z | 2.00 × 10⁻¹⁴ | no | 4.03 × 10⁻¹⁴ | 1.27 × 10⁻¹⁵ | 2.11 × 10⁻¹⁵ | not quoted | not quoted |
| S4.2e.nom.B+ | 2.29 × 10⁻² | yes | 4.43 × 10⁻² | 1.10 × 10⁻³ | 5.14 × 10⁻⁵ | 0.0480 | 0.0023 |
| S4.2e.nom.B- | 2.29 × 10⁻² | yes | 4.43 × 10⁻² | 1.10 × 10⁻³ | 5.14 × 10⁻⁵ | 0.0480 | 0.0023 |
| S4.2e.nom.L | 1.34 × 10⁻² | yes | 2.17 × 10⁻² | 7.53 × 10⁻⁴ | 6.26 × 10⁻⁵ | 0.0561 | 0.0047 |
| S4.2e.nom.T+ | 1.37 × 10⁻² | yes | 2.23 × 10⁻² | 6.54 × 10⁻⁴ | 3.09 × 10⁻⁵ | 0.0478 | 0.0023 |
| S4.2e.nom.T- | 1.37 × 10⁻² | yes | 2.23 × 10⁻² | 6.54 × 10⁻⁴ | 3.09 × 10⁻⁵ | 0.0478 | 0.0023 |
| S4.2e.nom.W | 6.57 × 10⁻³ | yes | 1.15 × 10⁻² | 5.04 × 10⁻⁴ | 3.94 × 10⁻⁵ | 0.0766 | 0.0060 |
| S4.2e.nom.Z | 6.20 × 10⁻¹⁴ | no | 1.24 × 10⁻¹³ | 6.23 × 10⁻¹⁶ | 1.01 × 10⁻¹⁵ | not quoted | not quoted |

## Appendix B. Commands, hashes and tables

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

Brief SHA-256 c6423f6f17973c915ec850af63e4773f7b006e666056a907f30a3af57d620fca. Calibration cal-001: code c5ddd86d8c2020197ddadd37cd046e6860e16153, manifest SHA-256 011a8981e8def2d5d2ad0afcb23678541bd8f1cf924a833ddc0b1ce16d8ad908. Pilot pilot-001: code a2b5bce4365cd783e11b5633f18e420eb97b4fba, manifest SHA-256 223a70594c50d38fefa04de963d8f941bacf9cb3d522097c1c92562844dfc313. Machine-readable results: metrics.json, residuals.csv, residuals_summary.csv, manifest_compact.json and test_log.txt beside this report.
