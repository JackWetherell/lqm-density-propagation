# E001 · Box study · Experimental readout · Revision 2

Readout revision 2 of the same run and check, after Athena's review of revision 1, which is kept unchanged. Protocol Revision 3, SHA-256 e05d0a2ac7ed. Brief Revision 1, SHA-256 c6423f6f1797. Report generated 2026-12-15 08:00 UTC at report code 8bd1caf. Box run: box-001 at code 45ba4d9, check-001 PASS by the checker at 45ba4d9. Reused pilot: pilot-001 at code a2b5bce, check-002 PASS. Author: Claude Code, lead developer. Independent reviewer: claude-numerics, independent numerical reviewer.

## Verdict: READY FOR REVIEW

Reason: every condition on the evidence is met. The verdict is about the evidence. Which box and duration to use is Jack's decision.

| Readout row | Measured |
| --- | --- |
| Question | How large must the box be, and for how long can a trajectory run, before the hard walls change the density that Dataset v1 would store? |
| Finding | No candidate box is adequate for the full 32 a.u. under the rule. Walls at ±12.9, ±16.9 and ±20.9 bohr stay within D = 10⁻⁴ of the reference through 10.85, 14.65 and 18.45 a.u., so each further 4 bohr of wall distance buys 3.80 a.u. The ±40.9 bohr reference stays within 2.4 × 10⁻⁵ of the ±80.9 bohr box for the whole run. This covers three systems under B+. L and W put more density at the walls and were not run. |
| Completed sample | 36 of 36 new trajectories stored (three sentinels, two sectors, walls ±20.9, ±40.9 and ±80.9 bohr, Z and B+), 0 families quarantined, 0 trajectories not admitted. 24 further trajectories (walls ±12.9 and ±16.9 bohr) are reused from the pilot. |
| Numerical reliability | Worst D against the independent route, on all five grids, 2.5 × 10⁻¹³ at D3.1e.g808.B+, t = 27.00 a.u., limit 10⁻⁶. Largest particle-number error 6.2 × 10⁻¹³ at S3.2e.g408.B+, t = 32.00 a.u., limit 10⁻⁸. Smallest density 1.2 × 10⁻³⁹ bohr⁻¹ at A3.1e.g808.Z, t = 0.00 a.u., limit −10⁻¹² bohr⁻¹. Undriven runs, on their own grid and between boxes: largest D 1.6 × 10⁻¹³ at S3.2e.g408.Z, t = 32.00 a.u., limit 10⁻⁶. |
| Box and duration | Adequate through the last sample inside the level of the reference (±40.9 bohr), over six systems. The first sample above it is not counted. ±12.9 bohr: 10.85 a.u. at D = 10⁻⁴, 6.30 a.u. at 10⁻⁶. ±16.9 bohr: 14.65 a.u. at D = 10⁻⁴, 8.60 a.u. at 10⁻⁶. ±20.9 bohr: 18.45 a.u. at D = 10⁻⁴, 10.80 a.u. at 10⁻⁶. Limiting system: D3.2e. |
| Cost and tokens | Dataset v1 figures are estimates for 3,360 trajectories of 32 a.u. in one process. ±12.9 bohr: 128 tokens, 4.0 s per two-electron run, 2.0 h and 6.3 GiB. ±16.9 bohr: 168 tokens, 5.8 s per two-electron run, 2.9 h and 8.2 GiB. ±20.9 bohr: 208 tokens, 8.7 s per two-electron run, 4.3 h and 10.1 GiB. Box run: wall 1798 s, CPU 1793 s, peak RAM 6884 MiB, 252.2 MiB on disk, 0 wavefunction files written. |
| Dataset and pipeline | Two of the eight training requirements are fully supported today and six partly. Changes are listed, none implemented. In the pilot, 34.4% of examples repeat another, a trajectory is worth 1.32 independent examples at the median, and twelve families span 38 directions. The model has 3,168,520 parameters at any box size. A forward pass costs 1.34 times as much at 168 tokens and 1.70 times at 208. |
| Failures | No mandatory check failed in the run shown. |
| Recommendation | Lead's judgement, for Jack to decide: simulate and store with walls at ±40.9 bohr, all 408 points, and cut the model's points out when windows are made. That keeps 32 a.u., 128 tokens and the storage contract. On the central 128 points the ±40.9 and ±80.9 bohr runs agree to D = 1.5 × 10⁻⁵ under B+, a measured agreement of two finite boxes and not a bound. About 17.8 h in one process and 19.8 GiB. If the box must stay closed: ±20.9 bohr through 18.45 a.u. Main uncertainty: L and W. Next step: L and W on the two largest boxes, 24 trajectories. Next owner: Jack, with Athena. |

![Figure 1. Distance D of each candidate box to the reference (walls ±40.9 bohr) for D3.2e under B+, logarithmic axis. Dashed: the protocol's two levels. Solid vertical rules: pulse times. Dotted: where the reference stops being certified. Case: the system whose largest candidate departs first at D = 10⁻⁴.](figures/headline.png)

*Figure 1. Distance D of each candidate box to the reference (walls ±40.9 bohr) for D3.2e under B+, logarithmic axis. Dashed: the protocol's two levels. Solid vertical rules: pulse times. Dotted: where the reference stops being certified. Case: the system whose largest candidate departs first at D = 10⁻⁴.*

## Revision note

This is revision 2 of the readout of `box-001` and `check-001`. No trajectory was generated or changed, the run was not checked again, and protocol Revision 3 stands as recorded. Revision 1 is kept unchanged in `experiments/E001/report-box/`. Athena reviewed it on pull request 10 and recommended changes. Her six findings are all in the code that reads the evidence. None is in the measurement. Each is fixed here and pinned by regression tests.

| Finding | What revision 1 did | What revision 2 does |
| --- | --- | --- |
| 1. The first failing sample was counted as usable | It gave the time of the first sample above the level as the adequate duration: 10.90, 14.70 and 18.50 a.u. at D = 10⁻⁴. Intervals, starts and costs followed from it | The last sample inside the level, the first sample above it and the first sample not certified are kept apart. Durations, intervals, starts and costs come from the last sample inside: 10.85, 14.65 and 18.45 a.u. The same holds at a lapse of the certificate |
| 2. A table with frames missing still read as a whole-run result | It took whatever rows a series had | The table must have the row counts its check recorded, and each series must hold frames 0 to 640 once each, at the right times, with finite values. Otherwise the candidate has no adequacy. A check made from this revision on also records the SHA-256 of its table |
| 3. The pilot given to the report was not tied to the pilot the check accepted | It decided the verdict before looking at the pilot directory | Run ID, manifest and check must equal those the box check recorded, and the pilot must still be a current PASS, before anything is read from it. Otherwise what depends on it is NOT RUN and READY is withheld |
| 4. A run compared with itself counted as a reproduction | It accepted any comparison whose two counts agreed | The comparison command refuses one directory given twice. The report requires another run ID, another manifest and all 36 planned trajectories |
| 5. A comparison of finite boxes was worded as a bound on wall effects | It quoted the certificate bound as the largest wall effect in a stored window | Section 4 separates what is measured from what is estimated, gives the measured distance between the ±40.9 and ±80.9 bohr runs on the central 128 points, and shows the ±55.9 bohr probe as a sensitivity test |
| 6. The listed command did not reproduce the verdict | Its report command left out the reproduction arguments | The commands below include the comparisons, and the report prints the command it was made with |

The central result is unchanged: no candidate box supports 32 a.u. at D = 10⁻⁴. Every adequate duration is one sample, 0.05 a.u., shorter than revision 1 said, and the counts that follow from it change with it.

Two changes go beyond the six findings, and both are the lead's judgement. The recommendation now prefers storing the whole ±40.9 bohr grid to storing its central 128 points. Athena's review notes that a stored crop needs the edge flux and a number check on the full grid, and a stored full grid has both already, so the storage contract need not change. And one concern is added, on pulse edges and a coarser model time step, raised by a configuration Jack passed to the lead on 15 December 2026.

The independent reviewer's scorecard is of the run, the check and revision 1's reader. It then reviewed the reader of this revision at 9eca23e and recommends: pass with reservations. Confirmed at the closing commit: all 338 numbers frozen from the archives before the reader was first run still equal the reader's. Every defect found in the two earlier passes is closed for the input that showed it: a changed table, a changed run record, an uncommitted edit of any module and a path typed in full are now refused or kept out. Reservations that remain, none touching a number or the report of the true run: the paragraph on a table refused for the run's identity still opens by saying that only the row counts hold it, a renamed copy of the run with edited records is accepted as a reproduction by design, and for a later run the table's hash sits in a check outcome that nothing binds.

## 1. Aim and method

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

**Reference and certifier.** No finite box is an unbounded domain, and nothing here measures the error of a box against one. What is measured is agreement between finite boxes: each candidate against the ±40.9 bohr reference and against the ±80.9 bohr certifier, and those two against each other inside each candidate's walls. For a candidate, the difference between its distance to the reference and its distance to the certifier is at most twice the distance between those two inside the candidate's walls, plus a number slack. That holds for any arrays. The protocol calls the reference certified for a candidate at a level of D while that bound is at most a tenth of the level, which tests the reference against a box twice its size. Whether the certifier is itself free of its own walls is an estimate and is labelled so wherever it is used: at the lattice's largest group velocity of 5 bohr per a.u., the bulk of what its walls reflect arrives inside a candidate no earlier than 25.6 a.u. (±20.9) to 27.2 a.u. (±12.9). From then on the protocol adds an allowance from the mass found far out in the certifier at 15 a.u.

**How the protocol changed.** Revision 1 certified the reference from the inward part of its stored flux. The independent reviewer, deriving its predictions before any code or result existed, showed that this cannot work: the stored flux is a net current, and a returning wave under a stronger outgoing one never shows as inward. Revisions 2 and 3 replaced it with the measured certificate above. Both were made before any official run. The reviewer also showed that the two exact relations in the check hold for any arrays, so they test the comparison code and not the trajectories.

**Adequacy rule,** chosen by Jack before the measurement. A candidate box is adequate while its density stays within D = 10⁻⁴ of the certified reference for all six systems. Its adequate duration ends at the last stored sample inside the level. The first sample above the level is reported beside it and is not part of the duration. The 10⁻⁶ level is reported the same way.

**No wavefunction on disk.** Every state was held in RAM, reduced to densities and diagnostics, and discarded. The storage audit of the run found no state file.

## 2. Validation

| Condition on the evidence | Status | Note |
| --- | --- | --- |
| No state file and a clean storage audit | MET |  |
| Every mandatory check of the box run passes | MET |  |
| The pilot stands, it is the one the box check accepted, and every reused archive matches its manifest | MET |  |
| The residual table has the rows its check recorded | MET | row counts match, and the file has the hash committed with revision 1 of the report |
| Every pair of boxes is measured for all six systems at every frame | MET |  |
| The reference is compared with the certifier for every candidate and system, at every frame | MET |  |
| A clean-clone reproduction of the box run agrees | MET | a clean-clone reproduction of the box run agrees |
| The independent review of this run and check recommends a pass | MET | the reviewer recommends: pass |
| The test suite passes | MET | 1149 passed in 210.92s (0:03:30) |

Checks of box-001, check-001: 36 of 36 planned trajectories present, 387,135 residual rows. A pair of boxes is written smaller|larger in the worst-case column.

| Check | Quantity | Worst measured | Limit | Status | Worst case |
| --- | --- | --- | --- | --- | --- |
| storage.state_files | files that hold or could hold a state (files) | 0 | ≤ 0 | PASS | run |
| storage.problems | storage audit problems (problems) | 0 | ≤ 0 | PASS | run |
| storage.manifest | manifest problems (problems) | 0 | ≤ 0 | PASS | run |
| prerequisite.pilot | pilot accepted as passed (1 = yes) | 1 | ≥ 1 | PASS | run |
| admission.residual_ha | eigenpair residual (hartree) | 5.50 × 10⁻¹⁴ | ≤ 10⁻⁹ | PASS | D3.2e.g208 |
| admission.norm_error | abs(state norm - 1) (1) | 2.22 × 10⁻¹⁶ | ≤ 10⁻¹⁰ | PASS | S3.1e.g808 |
| admission.min_signed_amplitude | smallest signed amplitude (a.u.) | -5.96 × 10⁻¹⁶ | ≥ −10⁻¹⁰ | PASS | D3.1e.g408 |
| admission.max_imaginary_amplitude | largest imaginary amplitude (a.u.) | 0 | ≤ 10⁻¹⁰ | PASS | S3.1e.g208 |
| admission.gap_ha | excitation gap (hartree) | 0.1922 | ≥ 10⁻⁴ | PASS | D3.1e.g808 |
| admission.energy_error_ha | abs(iDEA energy - independent lowest energy) (hartree) | 2.18 × 10⁻¹⁴ | ≤ 10⁻⁹ | PASS | D3.2e.g208 |
| admission.admitted | ground state admitted (1 = yes) | 1 | ≥ 1 | PASS | S3.1e.g208 |
| output.number | abs(particle number - N) (1) | 6.24 × 10⁻¹³ | ≤ 10⁻⁸ | PASS | S3.2e.g408.B+, t = 32.00 a.u. |
| output.norm | abs(norm2 - 1) (1) | 3.12 × 10⁻¹³ | ≤ 10⁻⁸ | PASS | S3.2e.g408.B+, t = 32.00 a.u. |
| output.min_density | min density (bohr^-1) | 1.25 × 10⁻³⁹ | ≥ −10⁻¹² | PASS | A3.1e.g808.Z, t = 0.00 a.u. |
| input.x | max abs(x - brief) (bohr) | 1.42 × 10⁻¹⁴ | ≤ 10⁻¹² | PASS | S3.1e.g408.Z |
| input.t | max abs(t - brief) (a.u.) | 0 | ≤ 10⁻¹² | PASS | S3.1e.g208.Z |
| input.v0 | max abs(v0 - brief) (hartree) | 7.99 × 10⁻¹⁵ | ≤ 10⁻¹² | PASS | A3.1e.g808.Z |
| input.u | max abs(u - brief) (hartree) | 8.88 × 10⁻¹⁶ | ≤ 10⁻¹² | PASS | S3.1e.g408.B+ |
| stationarity | D (1) | 1.56 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | S3.2e.g408.Z, t = 32.00 a.u. |
| reuse.sha256 | reused archive matches the pilot manifest (1 = yes) | 1 | ≥ 1 | PASS | S3.1e.nom.Z |
| box.independent | D (1) | 2.48 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | D3.1e.g808.B+, t = 27.00 a.u. |
| box.initial | D at frame 0 (1) | 3.76 × 10⁻¹⁴ | ≤ 10⁻⁶ | PASS | D3.1e.nom\|g808.Z, t = 0.00 a.u. |
| box.mass_bound | (mass outside) / N - D (1) | -5.63 × 10⁻¹⁶ | ≤ 10⁻¹² | PASS | A3.2e.g208\|g808.Z, t = 7.45 a.u. |
| box.undriven | D (1) | 7.53 × 10⁻¹⁴ | ≤ 10⁻⁶ | PASS | D3.2e.wide\|g208.Z, t = 32.00 a.u. |
| box.distance | D (1) | 0.003356 | none | INFO | A3.2e.nom\|g208.B+, t = 31.75 a.u. |
| box.first_crossing.1e-06 | first time D exceeds 1e-06 (a.u.) | 29.95 | none | INFO | S3.1e.g408\|g808.B+ |
| box.first_crossing.1e-04 | first time D exceeds 1e-04 (a.u.) | not measured | none | INFO | S3.1e.g408\|g808.B+ |
| box.response_ratio | induced-response discrepancy (1) | 0.02725 | ≤ 10⁻¹ | PASS (advisory) | S3.2e.nom\|wide.B+ |
| box.triangle | D_ac - D_ab - D_bc (1) | -1.01 × 10⁻¹⁹ | ≤ 10⁻¹² | PASS | D3.2e.wide\|g408\|g808.Z, t = 27.50 a.u. |
| box.certificate.measured | twice the restricted distance of reference and certifier (1) | 3.09 × 10⁻⁵ | none | INFO | A3.2e.g408\|g808@g208.B+, t = 32.00 a.u. |
| box.certificate | certificate bound on D (1) | 3.11 × 10⁻⁵ | none | INFO | A3.2e.g408\|g808@g208.B+, t = 32.00 a.u. |
| box.escape | mass beyond the wall (electrons) | 1.31 × 10⁻⁴ | none | INFO | A3.2e.g808@nom.B+, t = 32.00 a.u. |
| admission.exchange_asymmetry | exchange asymmetry (a.u.) | 6.99 × 10⁻¹⁴ | ≤ 10⁻¹⁰ | PASS | D3.2e.g408 |
| box.independent_cases | cases compared with the independent route (cases) | 57 | ≥ 10⁰ | PASS | run |
| provenance.revisions | distinct source revisions among sessions and manifest (revisions) | 1 | ≤ 10⁰ | PASS | run |
| coverage.missing | planned trajectories not stored (trajectories) | 0 | ≤ 0 | PASS | run |
| coverage.unexpected | stored trajectories the stage does not plan (trajectories) | 0 | ≤ 0 | PASS | run |
| storage.unreadable | archives that cannot be read (files) | 0 | ≤ 0 | PASS | run |

INFO rows are recorded diagnostics with no limit. Advisory rows have a proposed limit that informs the decision and does not fail the check.

The independent route was recomputed for 57 cases. 55 reproduce, bit for bit, the hashes the reviewer committed before the run existed, 0 differ, and 2 are not in the committed list. The reviewer computed and hashed those in scratch before the run and left them out of its list under the compute rule it had frozen. Every one of them agrees with the stored density to the limit in the table above.

Residual table as read: 387,135 rows, where the check recorded 387,135. SHA-256 d169fdddbe5670ff651ec8198a1e2fff144a66ab2a829679a8530795fb8279e4. It equals the hash that revision 1 of the report recorded. The check itself was made before checks recorded a hash of their table. The row count of every comparison equals the check's. Per-frame series that are not whole: none.

Pilot given to the report: pilot-001, manifest 223a70594c50, check-002, the one the box check accepted, and still a current PASS.

Every new trajectory was held to the limits of the brief, on its own grid, with its own undriven control. The reused pilot trajectories were accepted only while the pilot's latest check is a current PASS and each archive matches the pilot's manifest. The two exact relations in the table (`box.triangle` and `box.mass_bound`) hold for any arrays, so they guard the comparison code and say nothing about the trajectories.

The independent route was written by `claude-numerics` from the equations, before any result existed, and frozen in four commits that are merged without squashing. It was recomputed by the checker for 57 cases on all five grids, the reused pilot grids included. Those pilot trajectories of the sentinels had not been compared with an independent density before.

**What the independent review changed and what it left open.** The reviewer's findings before the run are in the protocol's own change lists. After the run it recomputed every distance, crossing, certificate bound and lapse from the stored archives with its own code and found them equal frame for frame. It found two defects in the report code, both fixed before this report was generated and both pinned by a test: the bracket of a crossing time was taken from one system instead of the earliest over the six, and a departure in the very frame the certificate lapses was reported as certified. Two further findings are reported here and not acted on, because acting on them would change the protocol or the reviewed checker after the measurement. First, the condition the protocol gives for its probe at 15 a.u. covers a wave emitted when the pulse starts and not one emitted when it ends. Using the lattice's speed limit alone, the probe should read the mass beyond ±55.9 bohr. The reviewer computed what that does, and section 4 of this revision computes it again from the stored densities: 3 of 6 lapses of the certificate move, by at most 0.50 a.u., and no adequate duration changes. Second, when a pair cannot be measured the checker lists the measurement `box.distance` among the failed mandatory checks. It fails safe and does not occur in this run.

The reviewer also tested, on this run, the certificate that Revision 1 had proposed. In four of the six systems the inward part of the reference's stored flux through ±20.9 bohr integrates to less than 10⁻²⁶ electrons over the whole run, while twice the measured distance between the reference and the certifier inside reaches 1.3 × 10⁻⁵ to 3.1 × 10⁻⁵. The flux certificate would have certified the reference throughout.

One known error in the merged pilot checker, found by `claude-solver` and by the reviewer independently: its diagnostic for the mass outside the nominal box leaves out the two sites at exactly ±12.9 bohr, so the pilot report's largest value of 8.7 × 10⁻⁵ electrons should read 8.9 × 10⁻⁵. It decided nothing there. The merged code is unchanged, and this study counts those sites by index.

### Clean-clone reproduction

| Recorded run | Reproduction | Revisions | Compared | Bitwise identical files | Largest D | Verdicts | Counts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| box-001 | box-r01 | 45ba4d9 and 45ba4d9 | 36 of 36 | 0 | 5.6 × 10⁻¹⁴ | identical | yes |
| cal-001 | cal-r03 | c5ddd86 and 45ba4d9 | 16 of 16 | 0 | 1.6 × 10⁻¹⁴ | identical | no: compares a run that is not the box run shown here |
| pilot-001 | pilot-r02 | a2b5bce and 45ba4d9 | 78 of 78 | 0 | 8.1 × 10⁻¹⁴ | identical | no: compares a run that is not the box run shown here |

Two independent solves are not expected to store the same bytes, because the eigensolver's start vector cannot be seeded. A reproduction whose files are all bitwise identical to the recorded run's deserves a second look.

### Independent review

Scorecard scorecard-box.json. Reviewer claude-numerics, on run box-001, check-001, measured at code 45ba4d9 and checked by the checker at 45ba4d9. Recommendation: pass (a recommendation: the decision is Jack's). Predictions frozen before any implementation existed: 71 held, 21 missed, 4 not testable.

The scorecard records blind as yes and lists 11 disclosures beside it. The first, in the reviewer's words: Blind means that every prediction and every independent output was frozen by commit before any result of this study existed (5618639, 742b93f, 9e24892, 78b88ee, all ancestors of the measured revision; the run started 9 minutes after the last). It was not blind on two qualitative points, because the protocol I was told to read before the freeze carried them: that the nominal box departed from the wider one late in the pilot, and that D was to be plotted against the square root of the escaped mass (with a front speed from arrival times). My square-root law and my timings were derived from the equations, but knowing that. I knew no number.

The reviewer's own corruptions, each planted on a scratch copy of the run, with the expected failing checks written down and hashed before the first check ran. Every rewritten archive also fails storage.manifest, which is left out of the table.

| Corruption | Mandatory checks that failed | As predicted |
| --- | --- | --- |
| control_unmodified (full check A) | none | yes |
| drive_applied_one_interval_late_honest_manifest D3.1e.g208.B+ (full check B) | box.independent | yes |
| density_displaced_one_site S3.2e.g408.Z (full check B) | box.independent, box.initial, box.undriven | yes |
| certifier_wrong_outside_independent_cases A3.2e.g808.Z, D = 2e-6 (full check B) | box.initial, box.undriven | yes |
| reference_swapped_for_cropped_certifier A3.1e.g408.B+ (full check B) | box.independent, output.number | yes |
| altered_reused_pilot_archive S3.2e.wide.B+ (check C, family S3 only) | box.distance, box.independent, box.initial, box.mass_bound, box.triangle, box.undriven, coverage.unexpected, prerequisite.pilot, reuse.sha256 | yes |
| number_loss_1.5e-8 S3.1e.g208.B+ (check D, family S3 only) | output.number | yes |
| stored_drive_wrong S3.1e.g408.B+ (check D) | input.u | yes |
| undriven_run_drifts S3.2e.g208.Z, D = 2e-6 from frame 320 (check D) | box.independent, box.undriven, stationarity | yes |
| negative_density S3.1e.g808.Z (check D) | output.min_density | yes |
| file_that_could_hold_a_state at the run root (check D) | storage.problems, storage.state_files | yes |
| admission_residual_2e-9 S3.2e.g808 (check D) | admission.residual_ha | yes |
| second_revision_in_run_record (check D) | provenance.revisions | yes |

The reviewer's direct tests of the rule for which check counts as a run's evidence, and of the guard on resuming a run. "Accepted" means the rule let the case through, which for some cases is the gap the reviewer was showing.

| Case | Refused by | As predicted |
| --- | --- | --- |
| adequacy asked of an uncertified reference | accepted | yes |
| lapse and crossing in the same frame | accepted | yes |
| adequacy bracket taken from the limiting system only | accepted | yes |
| reused archive altered | reuse.sha256 | yes |
| sub-threshold error in an uncovered certifier run, D = 5e-7 | accepted | yes |
| j_link sign reversed in a certifier run | accepted | yes |
| probe mass multiplied by 100 | accepted | yes |
| reference swapped for the cropped certifier, two electrons | box.independent, output.number | yes |
| planned trajectory missing | coverage.missing | yes |
| drive error stored and applied | box.independent, input.u | yes |
| exact relations and certificate inequality on random arrays | accepted | yes |

### Gaps the reviewer found in the checks

In the reviewer's own words, where "my route" is its independent route:

• No mandatory check reads j_link. A sign reversal passes. I compared the stored flux with my own in all 57 cases instead: largest difference 1.1e-13 per a.u.

• The probe mass (5e-19 to 1.3e-14 electrons) is far below what a comparison at D = 1e-6 can see: multiplied by 100 it passes every check. I confirmed it against my own densities to six digits or better.

• The two-electron undriven run on the certifier grid has no independent density. An error there is seen only by the pair checks at rest, and only above D = 1e-6.

• A reference with no reflection at all (the certifier cut to the reference grid) makes the certificate look better. It is caught by the particle number and the independent density, not by the certificate.

• The exact relations and the certificate inequality hold for any arrays, so they test the comparison code and never a trajectory.

• First crossings, brackets, lapses and adequacy are computed in the readout and have no check. I recomputed crossings and lapses (all frames equal) and found the bracket taken from one system only.

• The study measures B+ only. In the pilot W puts 1.7 to 5.2 times, and L up to 33 times, more population at the nominal edge than B+ for the sentinels, so the adequate durations found here are probably too long for those drives. Not measured.

• After 25.6 a.u. the certifier is trusted on a ballistic argument. In one electron my 1008-point box confirms it to 8e-11; in two electrons nothing larger exists.

• Anything below D = 1e-6 passes by tolerance, and a convention shared by the adapter and my route would pass too. The checker's own restatement of grid, potential and drive is the third reading there.

## 3. Differences between the boxes

The three pairs Jack asked for, under B+. Each row gives the range of first crossings over the six systems, then the worst case.

All six systems cross both levels in every pair, so no pair of candidates agrees to 10⁻⁴ for the whole run. The first departure of any size, measured as a growth of 10⁻¹⁰ from frame 0, is at 3.75 a.u. for the smallest box, long before either level. The largest distance between candidates is 3.4 × 10⁻³, between ±12.9 and ±20.9 bohr (A3.2e at 31.75 a.u.). Integrated over the run, the induced-response ratio of brief §4 is 0.027 at most between ±12.9 and ±16.9 bohr, well inside the brief's proposed 0.10. The two measures answer different questions: the ratio averages over the whole run, most of which is before the walls are felt, and the distance is taken frame by frame.

The undriven runs agree between all boxes to round-off at every frame, so the boxes share one ground state and every difference above is made by the drive.

![Figure 2. Distance D between each pair of candidate boxes under B+, one panel per sentinel and sector, shared logarithmic axes. Dashed rules at D = 10⁻⁶ and 10⁻⁴. Vertical rules mark the end of the first pulse and the reversed pulse.](figures/pairs.png)

*Figure 2. Distance D between each pair of candidate boxes under B+, one panel per sentinel and sector, shared logarithmic axes. Dashed rules at D = 10⁻⁶ and 10⁻⁴. Vertical rules mark the end of the first pulse and the reversed pulse.*

| Pair | First sample above 10⁻⁶, range over the systems | First sample above 10⁻⁴, range over the systems | Largest D | Response ratio | Missing |
| --- | --- | --- | --- | --- | --- |
| ±12.9 against ±16.9 | 6.35 to 8.60 a.u. First D3.2e | 10.90 to 13.90 a.u. First D3.2e | 2.6 × 10⁻³ (D3.1e, t = 26.60 a.u.) | 0.0273 (S3.2e) | none |
| ±12.9 against ±20.9 | 6.35 to 8.60 a.u. First D3.2e | 10.90 to 14.70 a.u. First D3.2e | 3.4 × 10⁻³ (A3.2e, t = 31.75 a.u.) | 0.0238 (D3.2e) | none |
| ±16.9 against ±20.9 | 8.65 to 11.60 a.u. First D3.2e | 14.75 to 19.05 a.u. First D3.2e | 2.5 × 10⁻³ (D3.1e, t = 31.55 a.u.) | 0.0145 (D3.2e) | none |

| Pair | Largest density difference | Largest first-moment difference | Largest mass beyond the smaller wall (electrons) | Undriven runs, largest D |
| --- | --- | --- | --- | --- |
| ±12.9 against ±16.9 | 4.3 × 10⁻³ bohr⁻¹ at x = 0.9 bohr, t = 28.95 a.u. (S3.2e) | 1.4 × 10⁻³ bohr (S3.2e) | 8.9 × 10⁻⁵ (A3.2e) | 4.7 × 10⁻¹⁴ |
| ±12.9 against ±20.9 | 4.3 × 10⁻³ bohr⁻¹ at x = -1.7 bohr, t = 31.75 a.u. (A3.2e) | 1.9 × 10⁻³ bohr (A3.2e) | 1.1 × 10⁻⁴ (A3.2e) | 7.3 × 10⁻¹⁴ |
| ±16.9 against ±20.9 | 2.8 × 10⁻³ bohr⁻¹ at x = 0.9 bohr, t = 32.00 a.u. (S3.2e) | 1.2 × 10⁻³ bohr (D3.2e) | 6.7 × 10⁻⁵ (A3.2e) | 7.5 × 10⁻¹⁴ |
| ±12.9 against ±40.9 | 3.5 × 10⁻³ bohr⁻¹ at x = 0.9 bohr, t = 29.10 a.u. (S3.2e) | 1.5 × 10⁻³ bohr (A3.2e) | 1.3 × 10⁻⁴ (A3.2e) | 6.1 × 10⁻¹⁴ |
| ±16.9 against ±40.9 | 2.6 × 10⁻³ bohr⁻¹ at x = -1.7 bohr, t = 25.85 a.u. (A3.2e) | 9.6 × 10⁻⁴ bohr (D3.2e) | 1.0 × 10⁻⁴ (A3.2e) | 4.3 × 10⁻¹⁴ |
| ±20.9 against ±40.9 | 2.2 × 10⁻³ bohr⁻¹ at x = -1.7 bohr, t = 30.50 a.u. (A3.2e) | 7.1 × 10⁻⁴ bohr (D3.2e) | 6.5 × 10⁻⁵ (S3.2e) | 5.4 × 10⁻¹⁴ |
| ±12.9 against ±80.9 | 3.5 × 10⁻³ bohr⁻¹ at x = 0.9 bohr, t = 29.10 a.u. (S3.2e) | 1.5 × 10⁻³ bohr (A3.2e) | 1.3 × 10⁻⁴ (A3.2e) | 7.0 × 10⁻¹⁴ |
| ±16.9 against ±80.9 | 2.6 × 10⁻³ bohr⁻¹ at x = -1.7 bohr, t = 25.85 a.u. (A3.2e) | 9.7 × 10⁻⁴ bohr (D3.2e) | 1.0 × 10⁻⁴ (A3.2e) | 6.0 × 10⁻¹⁴ |
| ±20.9 against ±80.9 | 2.2 × 10⁻³ bohr⁻¹ at x = -1.7 bohr, t = 30.50 a.u. (A3.2e) | 7.0 × 10⁻⁴ bohr (D3.2e) | 6.5 × 10⁻⁵ (A3.2e) | 4.8 × 10⁻¹⁴ |
| ±40.9 against ±80.9 | 2.0 × 10⁻⁵ bohr⁻¹ at x = -1.5 bohr, t = 31.60 a.u. (A3.2e) | 8.4 × 10⁻⁶ bohr (A3.2e) | 1.2 × 10⁻⁵ (D3.2e) | 3.4 × 10⁻¹⁴ |

## 4. Each candidate against the reference

Each candidate against the ±40.9 bohr reference, and each of the four against the ±80.9 bohr certifier. Three kinds of statement are kept apart below: what was observed directly, what was measured between the two largest boxes, and what is estimated about the certifier.

**Observed directly.** The first sample above each level is the same frame against the reference and against the certifier, for all three candidates. The reference itself first differs from the certifier by more than 10⁻⁶ at 21.95 a.u. and never by 10⁻⁴ (largest D 2.4 × 10⁻⁵, over all 408 points).

The adequate durations lie on a straight line in the wall distance: 3.80 a.u. per 4 bohr at 10⁻⁴ and 2.25 a.u. at 10⁻⁶, which are speeds of 1.05 and 1.78 bohr per a.u. Extended along that line, walls near ±35 bohr would be needed for 32 a.u. at 10⁻⁴. That figure is an extrapolation and an estimate. It agrees with the one box measured beyond it: ±40.9 bohr does stay inside 10⁻⁴ of the ±80.9 bohr box for the whole run.

**The certificate.** By the protocol's rule the reference is certified for the largest candidate at the 10⁻⁴ level through 29.55 a.u. (first sample not certified at 29.60 a.u., A3.2e), and at the 10⁻⁶ level through 19.45 a.u. (first sample not certified at 19.50 a.u., A3.2e). Every adequate duration in the table at the end of this section ends inside that span, and before the earliest time the estimate below gives for the certifier's walls.

![Figure 3. Distance D between each candidate box and the reference under B+, one panel per sentinel and sector, shared logarithmic axes. Dashed rules at D = 10⁻⁶ and 10⁻⁴. Vertical rules mark the end of the first pulse and the reversed pulse.](figures/reference.png)

*Figure 3. Distance D between each candidate box and the reference under B+, one panel per sentinel and sector, shared logarithmic axes. Dashed rules at D = 10⁻⁶ and 10⁻⁴. Vertical rules mark the end of the first pulse and the reversed pulse.*

| Pair | First sample above 10⁻⁶, range over the systems | First sample above 10⁻⁴, range over the systems | Largest D | Response ratio | Missing |
| --- | --- | --- | --- | --- | --- |
| ±12.9 against ±40.9 | 6.35 to 8.60 a.u. First D3.2e | 10.90 to 14.70 a.u. First D3.2e | 2.0 × 10⁻³ (A3.2e, t = 31.85 a.u.) | 0.0236 (S3.2e) | none |
| ±16.9 against ±40.9 | 8.65 to 11.60 a.u. First D3.2e | 14.70 to 19.15 a.u. First D3.2e | 1.7 × 10⁻³ (A3.2e, t = 25.85 a.u.) | 0.0140 (D3.2e) | none |
| ±20.9 against ±40.9 | 10.85 to 14.60 a.u. First D3.2e | 18.50 to 24.45 a.u. First D3.2e | 1.6 × 10⁻³ (A3.2e, t = 31.70 a.u.) | 0.0082 (D3.2e) | none |
| ±12.9 against ±80.9 | 6.35 to 8.60 a.u. First D3.2e | 10.90 to 14.70 a.u. First D3.2e | 2.0 × 10⁻³ (A3.2e, t = 31.85 a.u.) | 0.0236 (S3.2e) | none |
| ±16.9 against ±80.9 | 8.65 to 11.60 a.u. First D3.2e | 14.70 to 19.15 a.u. First D3.2e | 1.7 × 10⁻³ (A3.2e, t = 25.85 a.u.) | 0.0140 (D3.2e) | none |
| ±20.9 against ±80.9 | 10.85 to 14.60 a.u. First D3.2e | 18.50 to 24.45 a.u. First D3.2e | 1.6 × 10⁻³ (A3.2e, t = 31.70 a.u.) | 0.0082 (D3.2e) | none |
| ±40.9 against ±80.9 | 21.95 to 29.95 a.u. First D3.2e | not crossed | 2.4 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) | 0.0001 (D3.2e) | none |

### Measured: how far the two largest boxes agree

Read by the report from the stored densities of the two runs under B+, on the points a model would be given. This is the measured agreement of two finite boxes. It is not a bound on the error of either against an unbounded domain.

On the central 128 points the ±40.9 and ±80.9 bohr runs differ by D = 1.5 × 10⁻⁵ at most over the whole run (A3.2e at 32.00 a.u.). They first differ by more than 10⁻⁶ at 22.30 a.u. (D3.2e), and by more than 10⁻⁴ at no time in the run. Twice these distances plus the number slack reproduce the series the check stored to 5.0 × 10⁻¹⁵, so the archives and the table say the same thing.

| Points compared | Largest D between the ±40.9 and ±80.9 bohr runs | First sample above 10⁻⁶ | First sample above 10⁻⁴ |
| --- | --- | --- | --- |
| central 128 points (within ±12.9 bohr) | 1.5 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) | 22.30 a.u. (D3.2e) | never |
| central 168 points (within ±16.9 bohr) | 1.5 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) | 22.30 a.u. (D3.2e) | never |
| central 208 points (within ±20.9 bohr) | 1.5 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) | 22.30 a.u. (D3.2e) | never |

### The protocol's certificate, and the estimate it rests on

| Candidate box | Largest certificate bound on D | Certified at D = 10⁻⁴ (bound ≤ 10⁻⁵) | Certified at D = 10⁻⁶ (bound ≤ 10⁻⁷) |
| --- | --- | --- | --- |
| ±12.9 bohr | 2.9 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) | through 29.65 a.u. (first sample not certified at 29.70 a.u., A3.2e) | through 19.70 a.u. (first sample not certified at 19.75 a.u., A3.2e) |
| ±16.9 bohr | 3.0 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) | through 29.60 a.u. (first sample not certified at 29.65 a.u., A3.2e) | through 19.45 a.u. (first sample not certified at 19.50 a.u., A3.2e) |
| ±20.9 bohr | 3.1 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) | through 29.55 a.u. (first sample not certified at 29.60 a.u., A3.2e) | through 19.45 a.u. (first sample not certified at 19.50 a.u., A3.2e) |

ESTIMATE, not a measurement: the certifier's own walls, at ±80.9 bohr. A wave packet on this lattice travels at 5 bohr per a.u. at most, so the bulk of anything they reflect arrives inside a candidate no earlier than 27.2 a.u. (±12.9 bohr), 26.4 a.u. (±16.9 bohr), 25.6 a.u. (±20.9 bohr). The propagator is not exactly zero ahead of that front. Its tail falls off faster than exponentially but is there: for the free three-point lattice at dx = 0.2 bohr the amplitude 26 sites out after 1 a.u. is |J₂₆(25)|, which is not zero although the front has covered 25 sites. From those times on the protocol adds an allowance for the certifier itself, from the mass at or beyond ±60.9 bohr at t = 15 a.u.: at most 1.3 × 10⁻¹⁴ electrons (A3.2e), taken to move D inside by at most 1.6 × 10⁻⁷. That allowance is 2√(M/N). It is exact for one electron and leaves out a term linear in M for two, and its radius assumes emission when the pulse starts. For the record, and certifying nothing: the largest population within 1 bohr of the certifier's walls at any time is 4.3 × 10⁻¹⁰ electrons, that of the reference's walls 2.4 × 10⁻⁶ electrons, and the time integral of the stored flux through ±20.9 bohr reproduces the mass beyond it to 3.8 × 10⁻¹⁰ electrons.

### Sensitivity of the certificate to the probe radius

The protocol's allowance for the certifier reads the mass beyond ±60.9 bohr at 15 a.u., a radius that assumes emission when the pulse starts. From the lattice's speed limit alone the radius is ±55.9 bohr. The report reads the mass beyond it from the stored densities, 5.7 × 10⁻¹³ electrons at most, which makes the allowance 1.1 × 10⁻⁶ in place of 1.6 × 10⁻⁷, and applies the certificate and the rule again. Result: 3 of 6 lapses of the certificate move, by at most 0.50 a.u., and no adequate duration changes. The protocol's result stands as recorded. This table is a sensitivity test of it. So is the margin of one tenth: it compares finite boxes and proves nothing about an unbounded one.

| Candidate box | Level of D | First sample not certified, probe at ±60.9 bohr (protocol) | The same, probe at ±55.9 bohr | Adequate through, protocol | Adequate through, probe at ±55.9 bohr |
| --- | --- | --- | --- | --- | --- |
| ±12.9 bohr | 10⁻⁶ | 19.75 a.u. | 19.75 a.u. | 6.30 a.u. | 6.30 a.u. |
| ±12.9 bohr | 10⁻⁴ | 29.70 a.u. | 29.60 a.u. | 10.85 a.u. | 10.85 a.u. |
| ±16.9 bohr | 10⁻⁶ | 19.50 a.u. | 19.50 a.u. | 8.60 a.u. | 8.60 a.u. |
| ±16.9 bohr | 10⁻⁴ | 29.65 a.u. | 29.60 a.u. | 14.65 a.u. | 14.65 a.u. |
| ±20.9 bohr | 10⁻⁶ | 19.50 a.u. | 19.50 a.u. | 10.80 a.u. | 10.80 a.u. |
| ±20.9 bohr | 10⁻⁴ | 29.60 a.u. | 29.10 a.u. | 18.45 a.u. | 18.45 a.u. |

### The adequacy rule applied

| Candidate box | Points | Adequate through, at D = 10⁻⁴ (the rule) | Adequate through, at D = 10⁻⁶ | First sample above, against the ±80.9 box, 10⁻⁴ and 10⁻⁶ | Inside the rule: intervals and starts with eight targets |
| --- | --- | --- | --- | --- | --- |
| ±12.9 bohr | 128 | 10.85 a.u. (first sample above at 10.90 a.u., D3.2e; 0.9 and 1.1 of the level first passed at 10.85 and 10.95) | 6.30 a.u. (first sample above at 6.35 a.u., D3.2e; 0.9 and 1.1 of the level first passed at 6.25 and 6.40) | 10.90 a.u. and 6.35 a.u. | 217 of 640 intervals, 210 starts |
| ±16.9 bohr | 168 | 14.65 a.u. (first sample above at 14.70 a.u., D3.2e; 0.9 and 1.1 of the level first passed at 14.65 and 14.95) | 8.60 a.u. (first sample above at 8.65 a.u., D3.2e; 0.9 and 1.1 of the level first passed at 8.65 and 8.70) | 14.70 a.u. and 8.65 a.u. | 293 of 640 intervals, 286 starts |
| ±20.9 bohr | 208 | 18.45 a.u. (first sample above at 18.50 a.u., D3.2e; 0.9 and 1.1 of the level first passed at 18.05 and 18.70) | 10.80 a.u. (first sample above at 10.85 a.u., D3.2e; 0.9 and 1.1 of the level first passed at 10.85 and 10.90) | 18.50 a.u. and 10.85 a.u. | 369 of 640 intervals, 362 starts |

Adequate through: the time of the last stored sample inside the level, over the six systems. The first sample above the level is one step of 0.05 a.u. later and is not part of the duration, of the intervals or of the starts.

## 5. Evidence of reflection

What leaves, and what it does on return. All measured in the ±80.9 bohr run.

The pulses shake off a small part of the density. By the end of the run up to 1.3 × 10⁻⁴ electrons have passed ±12.9 bohr (A3.2e), 1.0 × 10⁻⁴ have passed ±16.9 and 6.5 × 10⁻⁵ have passed ±20.9. In a box with a wall there, that mass comes back. Figure 4 shows it: the difference between a candidate and the largest box starts at the candidate's walls and moves inward. Figure 6 shows the size: D is far above the escaped mass and follows its square root. That is what interference between the returning wave and the bound density gives, since the density then changes by an amplitude and not by a probability. This reading is the lead's interpretation, and the reviewer derived the same law before the run.

`claude-solver` found a second, smaller effect in a separate test held in RAM, which this report does not rerun: the reversed pulse also acts on electrons that have already left a small box, and that moved the density inside by D of about 5 × 10⁻⁶ by 32 a.u. It is below the rule's level and above 10⁻⁶.

B+ is not the most demanding drive. Over the twelve pilot families, the largest population next to the nominal walls is 4.6 times larger under L than under B+ with two electrons, and 8.6 times with one. W is second. If D follows the square root of that population, L would cross each level sooner than B+ did. This study did not run L or W, so the adequate durations here are upper limits for them.

![Figure 4. Density of the largest box (walls ±80.9 bohr) minus that of each candidate box for D3.2e under B+, within 24 bohr of the centre. Black rules: the walls of the candidate. Each panel has its own colour scale, centred on zero.](figures/maps.png)

*Figure 4. Density of the largest box (walls ±80.9 bohr) minus that of each candidate box for D3.2e under B+, within 24 bohr of the centre. Black rules: the walls of the candidate. Each panel has its own colour scale, centred on zero.*

![Figure 5. D3.2e under B+. Left: mass found beyond the wall position of each box, measured in the ±80.9 bohr run. Right: the certificate bound of each candidate, twice the distance between the ±40.9 and ±80.9 bohr runs inside that candidate's walls. The reference is certified for a candidate at a level of D while the bound is below a tenth of it. Values below the lower edge are round-off.](figures/escape.png)

*Figure 5. D3.2e under B+. Left: mass found beyond the wall position of each box, measured in the ±80.9 bohr run. Right: the certificate bound of each candidate, twice the distance between the ±40.9 and ±80.9 bohr runs inside that candidate's walls. The reference is certified for a candidate at a level of D while the bound is below a tenth of it. Values below the lower edge are round-off.*

| Wall position (bohr) | Largest mass beyond it in the ±80.9 box (electrons) | Earliest time that mass exceeds each level |
| --- | --- | --- |
| ±12.9 | 1.3 × 10⁻⁴ (A3.2e) | 1 × 10⁻¹²: 3.20 a.u.; 1 × 10⁻¹⁰: 3.85 a.u.; 1 × 10⁻⁸: 5.20 a.u.; 1 × 10⁻⁶: 7.50 a.u. |
| ±16.9 | 1.0 × 10⁻⁴ (A3.2e) | 1 × 10⁻¹²: 4.35 a.u.; 1 × 10⁻¹⁰: 5.25 a.u.; 1 × 10⁻⁸: 7.05 a.u.; 1 × 10⁻⁶: 9.95 a.u. |
| ±20.9 | 6.5 × 10⁻⁵ (A3.2e) | 1 × 10⁻¹²: 5.50 a.u.; 1 × 10⁻¹⁰: 6.70 a.u.; 1 × 10⁻⁸: 8.90 a.u.; 1 × 10⁻⁶: 12.40 a.u. |
| ±40.9 | 1.2 × 10⁻⁵ (D3.2e) | 1 × 10⁻¹²: 11.10 a.u.; 1 × 10⁻¹⁰: 14.10 a.u.; 1 × 10⁻⁸: 18.00 a.u.; 1 × 10⁻⁶: 24.15 a.u. |

Front speed implied by those arrivals, in bohr per a.u., between neighbouring wall positions. The lattice allows at most 5.

| Mass level | ±12.9 to ±16.9 bohr | ±16.9 to ±20.9 bohr | ±20.9 to ±40.9 bohr |
| --- | --- | --- | --- |
| 1 × 10⁻¹² electrons | 3.48 | 3.48 | 3.57 |
| 1 × 10⁻¹⁰ electrons | 2.86 | 2.76 | 2.70 |
| 1 × 10⁻⁸ electrons | 2.16 | 2.16 | 2.20 |
| 1 × 10⁻⁶ electrons | 1.63 | 1.63 | 1.70 |

![Figure 6. Largest D of each candidate box against the reference, against the largest mass found beyond that box's walls in the reference, one point per system. Dashed guide: D = √M. Dotted guide: D = M, the least a missing tail alone gives for one electron.](figures/scaling.png)

*Figure 6. Largest D of each candidate box against the reference, against the largest mass found beyond that box's walls in the reference, one point per system. Dashed guide: D = √M. Dotted guide: D = M, the least a missing tail alone gives for one electron.*

Is B+ the most demanding drive? Largest population within 1 bohr of the nominal walls at any time, over the twelve pilot families, by drive.

| Drive | One electron | Two electrons |
| --- | --- | --- |
| Z | 2.5 × 10⁻¹⁵ (A4) | 8.8 × 10⁻¹⁴ (A4) |
| T+ | 1.1 × 10⁻⁶ (D3) | 3.8 × 10⁻⁶ (D3) |
| T- | 1.1 × 10⁻⁶ (D3) | 3.9 × 10⁻⁶ (A3) |
| B+ | 1.7 × 10⁻⁶ (D3) | 1.0 × 10⁻⁵ (A3) |
| B- | 1.7 × 10⁻⁶ (D3) | 9.2 × 10⁻⁶ (D3) |
| L | 1.4 × 10⁻⁵ (S3) | 4.6 × 10⁻⁵ (S3) |
| W | 8.2 × 10⁻⁶ (D3) | 2.4 × 10⁻⁵ (S1) |

## 6. Cost, storage and tokens

Measured wall time and archive size per trajectory, one process and one thread. The two reused boxes are from the pilot's run record and the new ones from this run, which took 30 minutes with a peak of 6.7 GiB. The certifier box dominates both. It is needed once, for this study, and not for production.

A larger box costs more per trajectory and more tokens, and a shorter run costs less of both. Counted to the last sample inside the rule, each candidate gives: ±12.9 bohr, 217 intervals and 210 training starts per trajectory; ±16.9 bohr, 293 and 286; ±20.9 bohr, 369 and 362. Counted to that sample, Dataset v1 would take 0.7 h and 2.1 GiB at ±12.9 bohr, 1.3 h and 3.8 GiB at ±16.9 bohr, and 2.5 h and 5.8 GiB at ±20.9 bohr, in one process. The pilot's B drives start their second pulse as late as interval 240, which the first of these cannot hold at all.

Simulating at ±40.9 bohr costs 37.4 s per two-electron trajectory, so Dataset v1 would take about 17.8 h in one process. Revision 1 said that several processes in parallel would divide that time. A timing test by the lead on 15 December, held in RAM and outside the checked evidence, found that they do not on this machine: two concurrent two-electron trajectories at 408 points gave 1.2 times the throughput of one, and four gave 0.9 times. Each trajectory took 44 s alone, 72 s beside one other and 197 s beside three others. The propagation at this size is limited by memory traffic and not by the number of cores. `claude-solver` measured a peak of 1.8 GiB for one of them. Stored whole it is 19.8 GiB, and stored as the central 128 points 6.3 GiB. Stored whole, one set of trajectories serves a model on 128, 168, 208 or all 408 points. On all 408 an eight-frame window is 408 tokens and a forward pass costs 3.7 times one on 128, by the same arithmetic as section 8.

| Box | Role | Points | Wall time, 1e | Wall time, 2e | Archive, 1e | Archive, 2e |
| --- | --- | --- | --- | --- | --- | --- |
| ±12.9 bohr | candidate | 128 | 0.38 s | 4.00 s | 1.9 MiB | 1.9 MiB |
| ±16.9 bohr | candidate | 168 | 0.41 s | 5.77 s | 2.5 MiB | 2.5 MiB |
| ±20.9 bohr | candidate | 208 | 0.43 s | 8.69 s | 3.1 MiB | 3.1 MiB |
| ±40.9 bohr | reference only | 408 | 0.70 s | 37.44 s | 6.0 MiB | 6.0 MiB |
| ±80.9 bohr | certifies the reference only | 808 | 1.53 s | 241.09 s | 11.9 MiB | 11.9 MiB |

| Box | Duration | Wall hours | GiB on disk | Tokens per window | Starts per trajectory, 8 targets | Starts per trajectory, full pair |
| --- | --- | --- | --- | --- | --- | --- |
| ±12.9 bohr | 16 a.u. | 1.0 | 3.1 | 128 | 313 | 312 |
| ±12.9 bohr | 24 a.u. | 1.5 | 4.7 | 128 | 473 | 472 |
| ±12.9 bohr | 32 a.u. | 2.0 | 6.3 | 128 | 633 | 632 |
| ±16.9 bohr | 16 a.u. | 1.4 | 4.1 | 168 | 313 | 312 |
| ±16.9 bohr | 24 a.u. | 2.2 | 6.2 | 168 | 473 | 472 |
| ±16.9 bohr | 32 a.u. | 2.9 | 8.2 | 168 | 633 | 632 |
| ±20.9 bohr | 16 a.u. | 2.1 | 5.1 | 208 | 313 | 312 |
| ±20.9 bohr | 24 a.u. | 3.2 | 7.6 | 208 | 473 | 472 |
| ±20.9 bohr | 32 a.u. | 4.3 | 10.1 | 208 | 633 | 632 |

ESTIMATE for the 3,360 trajectories of Dataset v1. Basis: mean measured cost per trajectory, one process, cost in proportion to the number of intervals, 1,680 trajectories per sector.

## 7. Does the data pipeline support the proposed training scheme?

Jack and Athena propose eight requirements for training. Two workers checked today's code against them: `claude-data` the window, split and manifest code, and `claude-model` the rollout, metric and baseline code. `claude-model` wrote the rollout and metric code in E001a, so its part is a gap analysis and not an independent review. Nothing was changed. The table says what exists and what is missing.

| Requirement | Today | What exists | What is missing |
| --- | --- | --- | --- |
| 1. Eight history frames in | Full | `windows.window(history=8)`, tested row by row against the brief's contract | Nothing |
| 2. Eight future frames at once | Partly | `windows.target` returns one horizon per call. The start counts are right: 633 starts per trajectory | Targets stacked with a mask for the end of a trajectory. The later drive rows that horizons 2 to 8 may read. A scale for the predicted changes |
| 3. Advance by one predicted frame | Partly | `rollout.rollout` rebuilds every window from its own frames through the shared builder | The rollout refuses a prediction of shape (8, G). It needs a second function that commits the first row and keeps the other seven |
| 4. Paired passes with a consistency loss | Partly | The builder already gives the second window when it is handed the frames up to k and one predicted row. 632 starts per trajectory have the nine frames a pair needs | A pair builder that cannot be handed the true frame k + 1 by mistake. The consistency score in `metrics`. A NumPy window carries no gradient, so in training the model side must put the prediction in |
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

Three points bear on the design. Only 5.3% of the pilot's examples have a driven row in their input window, so almost all training is on free evolution after a pulse. The size of the target change grows almost in proportion to the horizon, by a factor of 7.9 from the first to the eighth with two electrons, so an unscaled squared error would weight the eighth 63 times the first. Both were first seen by `claude-data` and are recomputed here on all 168 trajectories. And `claude-model` found in a scratch prototype, which this report does not rerun, that copying and linear extrapolation agree with themselves exactly in a free rollout, so the consistency score cannot rank them.

Questions the next brief has to settle, since the code cannot: whether the window contract of brief §6 or page 8 of the guide governs the later drive rows; whether late starts are dropped or late horizons masked; one scale per horizon or one for all; whether mirror images count as data, as augmentation or as tests; and the denominator of a score by forecast horizon.

## 8. The model against the box

Measured by `claude-model` as plain arithmetic from pages 1 to 3 and 7 of the architecture guide, with no framework installed. With a bias on every linear map, layer norms before attention and before the MLP, and no learned position table, the encoder has 3,168,520 parameters for inputs B and C and 3,166,472 for input A. The count does not depend on the box, because position enters as an input feature.

With patches of eight points the number of tokens in an eight-frame window equals the number of grid points. A forward pass costs 1.34 times as much at 168 points and 1.70 times at 208 as at 128, less than the square of the token ratio, because the terms linear in the tokens dominate: the part that grows with the square is 7.7% of the work at 128 points and 11.9% at 208. The attention maps grow by 1.72 and 2.64. A paired pass costs 2 times a single one in arithmetic and in stored activations, since the loss goes back through the first prediction. The memory figures are counts of stored values, not measurements.

A larger box need not mean more tokens. On 208 points, patches of thirteen give sixteen per frame and 128 tokens again, at the price of patches 2.6 bohr wide. The last table lists the patch sizes that divide each grid.

Per forward pass of one sample.

| Grid points | Patches per frame | Tokens | Multiply-adds | Against 128 points | Stored activations (estimate) | Attention maps (estimate) |
| --- | --- | --- | --- | --- | --- | --- |
| 128 | 16 | 128 | 437.3 M | 1.00 | 13.3 MiB | 2.00 MiB |
| 168 | 21 | 168 | 587.7 M | 1.34 | 19.0 MiB | 3.45 MiB |
| 208 | 26 | 208 | 744.7 M | 1.70 | 25.6 MiB | 5.28 MiB |

Training part of Dataset v1 against the parameters.

| Grid points | Training starts, both sectors | Supervised values | Supervised values per parameter | Distinct target values per parameter | Parameters per training family |
| --- | --- | --- | --- | --- | --- |
| 128 | 1,488,816 | 1.52e+09 | 481 | 61 | 18,860 |
| 168 | 1,488,816 | 2e+09 | 632 | 80 | 18,860 |
| 208 | 1,488,816 | 2.48e+09 | 782 | 99 | 18,860 |

Other patch sizes that divide each grid.

| Grid points | Points per patch | Patches per frame | Tokens | Parameters | Multiply-adds |
| --- | --- | --- | --- | --- | --- |
| 128 | 4 | 32 | 256 | 3,164,420 | 940.7 M |
| 128 | 8 | 16 | 128 | 3,168,520 | 437.3 M |
| 128 | 16 | 8 | 64 | 3,176,720 | 210.8 M |
| 168 | 4 | 42 | 336 | 3,164,420 | 1289.7 M |
| 168 | 6 | 28 | 224 | 3,166,470 | 808.9 M |
| 168 | 7 | 24 | 192 | 3,167,495 | 681.0 M |
| 168 | 8 | 21 | 168 | 3,168,520 | 587.7 M |
| 168 | 12 | 14 | 112 | 3,172,620 | 379.4 M |
| 168 | 14 | 12 | 96 | 3,174,670 | 322.3 M |
| 208 | 4 | 52 | 416 | 3,164,420 | 1665.0 M |
| 208 | 8 | 26 | 208 | 3,168,520 | 744.7 M |
| 208 | 13 | 16 | 128 | 3,173,645 | 438.0 M |
| 208 | 16 | 13 | 104 | 3,176,720 | 351.1 M |

## 9. The proposed dataset as a training set

The pilot's 168 nominal trajectories are the only sample of the proposed dataset that exists, so both measures below are made on them. Twelve hand-picked families give a median and a range per class. They are not a sample of the 240 families of Dataset v1, whose sampling law the brief leaves open. What follows from symmetry or from the drive table carries over. What depends on the wells chosen does not.

### Repeated examples

Counted by `claude-data` from the stored arrays, through the same window builder that training will use. Two examples count as the same when every one of their sixteen density frames agrees to D ≤ 10⁻⁶ and their eight input drive rows are equal. The counts are the same for any tolerance from 10⁻¹² to 3 × 10⁻⁶, and they equal a prediction the worker wrote from the drive table before the code existed.

Of 106,344 examples with eight targets, 34.4% repeat another one. 14.3% come from undriven trajectories, which repeat a single example 633 times. 7.8% are the past that a B drive shares with its T drive. These two kinds are identical inputs. A further 12.3% are mirror images, on potentials that are symmetric about the centre of the grid: a different input, and a repeat only for a model trained with reflections. The full pair with nine targets gives the same shares.

By class.

| Class | Examples | Unique | Repeat within a trajectory | Shared past | Mirror image | Unique share |
| --- | --- | --- | --- | --- | --- | --- |
| single | 35,448 | 23,252 | 5,056 | 2,768 | 4,372 | 65.6% |
| symmetric | 35,448 | 18,880 | 5,056 | 2,768 | 8,744 | 53.3% |
| asymmetric | 35,448 | 27,624 | 5,056 | 2,768 | 0 | 77.9% |
| all | 106,344 | 69,756 | 15,168 | 8,304 | 13,116 | 65.6% |

By drive.

| Drive | Examples | Repeat within a trajectory | Shared past | Mirror image | Share that repeats |
| --- | --- | --- | --- | --- | --- |
| Z | 15,192 | 15,168 | 0 | 0 | 99.8% |
| T+ | 15,192 | 0 | 0 | 0 | 0.0% |
| T- | 15,192 | 0 | 0 | 7,596 | 50.0% |
| B+ | 15,192 | 0 | 4,152 | 0 | 27.3% |
| B- | 15,192 | 0 | 4,152 | 5,520 | 63.7% |
| L | 15,192 | 0 | 0 | 0 | 0.0% |
| W | 15,192 | 0 | 0 | 0 | 0.0% |

ESTIMATE for Dataset v1, per sector, from the pilot's fractions.

| Split | Scheme | Examples | Unique | Unique counting identical inputs only |
| --- | --- | --- | --- | --- |
| train | eight targets | 744,408 | 488,292 | 580,104 |
| train | full pair | 743,232 | 487,704 | 579,432 |
| validation | eight targets | 159,516 | 104,634 | 124,308 |
| validation | full pair | 159,264 | 104,508 | 124,164 |
| sealed test | eight targets | 159,516 | 104,634 | 124,308 |
| sealed test | full pair | 159,264 | 104,508 | 124,164 |

### Physical diversity

Measured by `claude-model` on the induced response, the density minus its initial value, of the 144 driven trajectories.

**Within a trajectory.** Consecutive examples are nearly parallel, with a median cosine of 0.9991. By the participation ratio of their Gram matrix, the 633 starts of one trajectory are worth 1.23 independent examples at the median with one electron and 1.32 with two, and never more than 3.33. Counted instead as directions holding 99.99% of the weight, one trajectory spans 8 and 9.

**Across families.** All twelve families together span 35 directions with one electron and 38 with two, out of 2,048. If each family brought its own, the totals would be 197 and 263. A held-out family lies almost wholly inside the span of the others: at most 0.0113 (S2) of its response is outside their eight leading spatial modes with two electrons. A shared span does not mean a shared map from past to future. Two families can use the same shapes at different frequencies, and that is what a model has to learn.

**Linearity.** The part of a tilt response that is not odd in the sign of the tilt is 1.3% to 7.1% with two electrons. After its second pulse, a B trajectory is given by the superposition of its T trajectory and a delayed copy to within 2% to 11%. So the data are close to linear response, and B+ and B− add little that T+ and T− do not hold. On the 6 families that are symmetric about the grid centre (D1, D2, D3, D4, S1, S4), T− and B− are exact mirror images of T+ and B+.

**One electron against two.** The two-electron response per electron is not a copy of the one-electron one. For the symmetric double wells the two are nearly orthogonal in space and time, with a median cosine of 0.02.

The example space.

| Sector | Dimensions, one trajectory (median) | Dimensions, one family (median) | All twelve families pooled, 99% / 99.99% | Sum over the twelve, 99% / 99.99% | Effective examples per trajectory (median) |
| --- | --- | --- | --- | --- | --- |
| One electron | 8 | 16 | 12 / 35 | 68 / 197 | 1.23 of 633 |
| Two electrons | 9 | 22 | 13 / 38 | 89 / 263 | 1.32 of 633 |

By class: median, with the range and the family at each end.

| Sector and class | Modes of one response at 99.99% | Example dimensions, one family | Part of the tilt response that is not odd | B not given by superposition of T | Share outside 8 modes of the other families |
| --- | --- | --- | --- | --- | --- |
| 1e single | 3 (2 S4 to 3 S1) | 13.5 (10 S4 to 17 S2) | 0.0225 (0.0119 S2 to 0.0382 S3) | 0.0346 (0.0238 S2 to 0.061 S4) | 0.00193 (4.3 × 10⁻⁴ S4 to 0.0122 S2) |
| 1e symmetric | 4 (4 D1 to 5 D4) | 17 (15 D4 to 21 D2) | 0.0235 (0.0106 D2 to 0.0329 D3) | 0.0561 (0.0246 D1 to 0.0901 D4) | 0.00126 (4.6 × 10⁻⁴ D1 to 0.00316 D4) |
| 1e asymmetric | 5 (4 A1 to 5 A2) | 16 (16 A1 to 25 A2) | 0.0544 (0.034 A1 to 0.0882 A3) | 0.119 (0.0693 A1 to 0.171 A3) | 0.00495 (7.6 × 10⁻⁴ A1 to 0.00887 A4) |
| 2e single | 3 (2 S4 to 3 S1) | 17 (11 S4 to 20 S2) | 0.0237 (0.0132 S2 to 0.0416 S3) | 0.0393 (0.0239 S2 to 0.0605 S4) | 0.0015 (4.3 × 10⁻⁴ S4 to 0.0113 S2) |
| 2e symmetric | 5 (5 D1 to 6 D2) | 23.5 (22 D4 to 32 D2) | 0.031 (0.0166 D2 to 0.0471 D3) | 0.0592 (0.0407 D1 to 0.104 D3) | 0.00302 (0.00111 D1 to 0.00554 D2) |
| 2e asymmetric | 5.5 (5 A1 to 7 A2) | 22.5 (20 A3 to 32 A2) | 0.0373 (0.022 A2 to 0.0709 A4) | 0.097 (0.0481 A1 to 0.107 A4) | 0.00237 (6.3 × 10⁻⁴ A1 to 0.00618 A2) |

Two electrons, per electron, against one electron.

| Class | Difference ratio | Amplitude ratio | Cosine |
| --- | --- | --- | --- |
| single | 0.726 (0.427 S4 to 0.858 S2) | 0.887 (0.802 S1 to 0.93 S4) | 0.65 (0.5 S2 to 0.89 S4) |
| symmetric | 1.03 (0.996 D2 to 1.06 D1) | 0.434 (0.335 D2 to 0.559 D3) | 0.024 (-0.049 D4 to 0.09 D1) |
| asymmetric | 1.19 (0.692 A1 to 1.39 A4) | 0.958 (0.777 A2 to 1.09 A3) | 0.2 (0.081 A4 to 0.74 A1) |

![Figure 7. Dimensions of the space spanned by the eight-in, eight-out training examples of the pilot, counted as the eigenmodes that hold 99.99% of the weight, each trajectory given equal weight. If every family brought its own directions, the twelve families together would reach the sum on the right.](figures/diversity.png)

*Figure 7. Dimensions of the space spanned by the eight-in, eight-out training examples of the pilot, counted as the eigenmodes that hold 99.99% of the weight, each trajectory given equal weight. If every family brought its own directions, the twelve families together would reach the sum on the right.*

### Overfitting risk

Interpretation, by the lead from the two workers' numbers. No model has been trained, so none of this is a statement about forecast error.

**How much independent data there is.** The training part of Dataset v1 has 1,488,816 starts, which looks like half a start per parameter. The count that matters is far smaller. The brief already says families are the independent unit: 168 training families against 3,168,520 parameters is 18,860 parameters per family. 34.4% of the starts repeat another, a trajectory is worth 1.32 independent examples at the median, and new families mostly recombine shapes the others already hold. A model of this size can store 168 families outright. Whether it generalises then rests on how smoothly the dynamics change from one potential to the next and how densely the sampling law covers them, and neither is known yet.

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

Three further points for the training design. Undriven trajectories give 14.3% of all starts and each holds one example, so they need a weight. The targets need a scale per horizon. And asymmetric double wells have six parameters against three for the other classes, so 56 training families sample them about half as densely per axis. `claude-model` expects that class to generalise worst.

## 10. Discussion and conclusion

**Measured.** The crossing times, maxima, escaped masses and costs above, for three systems, two sectors and one driven case. The certificate of the reference, against a box twice its size. The agreement with an independent route on every grid.

**Interpretation.** That the departures are reflections interfering with the bound density. That the straight line in wall distance continues beyond ±20.9 bohr, which one measured point supports. That L and W would depart sooner.

**Numerical limits.** Every comparison here is between finite boxes. The certificate compares the reference with the ±80.9 bohr box, and nothing compares that box with a larger one. By the group-velocity estimate the bulk of what its walls reflect reaches a candidate no earlier than 25.6 a.u., and every adequate duration in this report ends before then. The estimate is not a strict limit, since the lattice propagator has a small tail ahead of the front. After that time the protocol adds an allowance of 1.6 × 10⁻⁷, from 1.3 × 10⁻¹⁴ electrons found beyond ±60.9 bohr at 15 a.u. The allowance is exact for one electron and leaves out a term for two, and its radius is not cautious enough. Section 4 shows what the cautious radius changes. A crossing is located to one sample: the last one inside the level and the first one above it are 0.05 a.u. apart.

**What this is not.** Three hand-picked systems are not the 240 families of Dataset v1. A deeper or wider well, or a stronger tilt, would shed more or less. Nothing here is evidence about a trained model.

**The strongest counterexample to the recommendation.** The recommendation rests on ±40.9 bohr agreeing with ±80.9 bohr, and that was measured for B+ only. If L sheds several times more, their distance, 2.4 × 10⁻⁵ under B+ over all 408 points, could approach 10⁻⁴ late in the run.

### Remaining concerns before production generation

| Concern | Why it matters | Smallest step |
| --- | --- | --- |
| L and W were not run | They put 4.6 times (two electrons) the population at the walls that B+ does | Repeat this study's driven case with L and W on the ±40.9 and ±80.9 bohr boxes: 24 new trajectories, about 28 minutes. The pilot already holds L and W on the two smallest boxes |
| Generation at ±40.9 bohr does not fit one night on this machine | About 17.8 h in one process, and more processes do not divide it (section 6) | Plan for 15 to 18 h with two processes, or shorten the run, or accept a smaller box with a shorter adequate duration. A faster propagator would be a new solver and would need its own validation |
| The sampling law for the 240 families is not fixed | Nothing can be generated, and deeper wells or stronger tilts change how much escapes | Athena fixes ranges for depths, widths, centres and tilts, and the worst corner is added to the box test |
| The pulses switch on and off within one interval | A sudden switch is what sheds the fast tail. A smooth envelope might shed far less and make a smaller box adequate | One sentinel with a ramped pulse, as a separate small test. Not measured here |
| A model on part of a larger box sees an open system | Number is not conserved inside its points, and the first moment and the left population are whole-box quantities | Store all 408 points, so the number check and the flux at any edge are on file and the schema is unchanged. Cut the points out when windows are made, and state the scores on the points the model sees |
| Pulse edges and a coarser model time step | A model stepping 0.10 or 0.20 a.u. reads every second or fourth frame. Three pilot families (S2, D2, A2) use a pulse of 10 intervals, which ends inside a step of 0.20 a.u. | Put every switch time of Dataset v1 on a multiple of four intervals, or say how a drive that changes inside a model step is given to the model. To be settled with the sampling law, before generation |
| The training code does not exist yet for eight frames | Six of the eight requirements are only partly supported | The changes of section 7, before any training |
| The dataset tests new potentials only | Drive shape, amplitude, onset and length are the same in every split | Decide what else is held out before generating |
| The probe radius of the certificate is too generous after 25.6 a.u. | It assumes emission at the start of the pulse only. Section 4 shows that the cautious radius changes no adequate duration | Athena asks that it be kept as a sensitivity test, which this revision does. A later protocol revision could adopt the cautious radius |
| Evidence rule gaps left from the pilot review | A run record edited after a pass, or a file added, is not noticed until the next check | Unchanged since revision 2 of the pilot report. For Athena to rule on |

### Conclusion

In the nominal box the hard walls first move the density by more than 10⁻⁶ at 6.35 a.u. and by more than 10⁻⁴ at 10.90 a.u., so it is adequate through 6.30 and 10.85 a.u. A box of ±20.9 bohr only moves the second to 18.45 a.u. Under the rule Jack chose, none of the three candidates supports a 32 a.u. trajectory.

One recommendation: before freezing Dataset v1, run L and W through the same test on the two largest boxes, and choose between two designs. The first keeps a closed box and shortens the trajectory to what that box supports. The second simulates in a box of ±40.9 bohr, stores all 408 points and gives the model the central 128, or more. It keeps the duration, the token count and the storage contract, and the model then sees an open system from which up to 1.3 × 10⁻⁴ electrons leave. The lead prefers the second. Its cost is about 17.8 h of compute in one process and 19.8 GiB, and its risk is the untested L drive.

### Commands, hashes and tables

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

This report was made with: python experiments/E001/box_report.py --box runs/E001/box-001 --pilot runs/E001/pilot-001 --reproduction runs/E001/box-r01-compare-2 --reproduction runs/E001/cal-r03-compare-2 --reproduction runs/E001/pilot-r02-compare-2 --out runs/E001/box-001/readout-r2b

Comparisons given to it: box-r01 against box-001; cal-r03 against cal-001; pilot-r02 against pilot-001.

Box run box-001: source revision 45ba4d99c0f63cf03f49e2c7614eaa15abfd622c, manifest bed3697889474764deb8ac7b7ed2fbc17a597b1127b28561543217d737840cfb, protocol e05d0a2ac7edf5a3071c144f96112ce0fc09ba881ef81dddd6d41c17a273abd5. Reused pilot pilot-001: source revision a2b5bce4365cd783e11b5633f18e420eb97b4fba, manifest 223a70594c50d38fefa04de963d8f941bacf9cb3d522097c1c92562844dfc313, accepted on check-002. Tests: 1149 passed in 210.92s (0:03:30).
