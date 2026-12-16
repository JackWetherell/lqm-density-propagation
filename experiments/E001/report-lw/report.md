# E001 · L and W on the production box · Experimental readout

Protocol Revision 1, SHA-256 d8cd0bc7eb92. Brief Revision 1, SHA-256 c6423f6f1797. Report generated 2026-12-15 11:02 UTC at report code 51fab34. Run: lw-001 at code 6a9aad6, check-001 PASS by the checker at 6a9aad6. Author: Claude Code, lead developer. Independent reviewer: claude-numerics, independent numerical reviewer.

## Verdict: READY FOR REVIEW

Reason: every condition on the evidence is met. The verdict is about the evidence. Whether the box is accepted is the rule's answer below, and whether to generate Dataset v1 is Jack's decision.

| Readout row | Measured |
| --- | --- |
| Question | Under drives L and W, does the production box, with walls at ±40.9 bohr, still agree with a box twice its size for the whole 32 a.u.? |
| Finding | The production box, walls at ±40.9 bohr, is accepted for neither L nor W under Jack's rule. It agrees with the ±80.9 bohr box through 20.45 a.u. under L and through 23.30 a.u. under W, of 32. D reaches 1.0 × 10⁻³ under L and 1.7 × 10⁻⁴ under W, against 2.4 × 10⁻⁵ under B+ in the box study. Three systems, two sectors. |
| The rule applied | Jack's rule: accepted for a drive if D between the two boxes is at most 10⁻⁴ at every sample for all six systems. L: NOT ACCEPTED. Largest D 1.0 × 10⁻³ (S3.2e, t = 31.80 a.u.). First sample above 10⁻⁶: 12.95 a.u. (S3.2e). Above 10⁻⁴: 20.50 a.u. (S3.2e). W: NOT ACCEPTED. Largest D 1.7 × 10⁻⁴ (A3.2e, t = 31.60 a.u.). First sample above 10⁻⁶: 16.45 a.u. (D3.2e). Above 10⁻⁴: 23.35 a.u. (D3.2e). |
| On the model's points | Largest D between the two boxes on the central 128 points, where a first model would look. L: 8.7 × 10⁻⁴ (S3.2e, t = 31.80 a.u.). W: 1.4 × 10⁻⁴ (A3.1e, t = 32.00 a.u.). |
| Estimate | ESTIMATE, from the speed limit of the lattice, of what the ±80.9 bohr box's own walls could add to D on the production grid: up to 1.4 × 10⁻³ (L) and 4.2 × 10⁻⁴ (W). The reviewer showed before the run that this allowance is too loose to certify anything at this level. It decides nothing. MEASURED by the reviewer against a still larger box, outside the protocol: the ±80.9 bohr run is within 1.5 × 10⁻⁶ (L) and 7.1 × 10⁻⁸ (W) on the production grid. |
| Completed sample | 36 of 36 trajectories stored (three sentinels, two sectors, walls ±40.9 and ±80.9 bohr, drives Z, L and W), 0 families quarantined, 0 trajectories not admitted. |
| Numerical reliability | Worst D against the independent route 2.0 × 10⁻¹³ at A3.2e.g808.L, t = 22.15 a.u., limit 10⁻⁶. Largest particle-number error 6.3 × 10⁻¹³ at S3.2e.g408.Z, t = 32.00 a.u., limit 10⁻⁸. Undriven runs, on their own grid and between the boxes: largest D 1.6 × 10⁻¹³ at S3.2e.g408.Z, t = 32.00 a.u., limit 10⁻⁶. |
| Cost | Wall 2493 s, CPU 2487 s, peak RAM 6861 MiB, 322.7 MiB on disk, 0 wavefunction files written. |
| Failures | No mandatory check failed in the run shown. |
| Recommendation | Lead's judgement, for Jack to decide: do not generate Dataset v1 at ±40.9 bohr for 32 a.u. Jack made that plan subject to this test, and it is not passed. Either shorten every trajectory to what the box supports, 20.45 a.u. at most and less with a margin (about 11.5 h in one process), or first test a smooth pulse envelope, which by the lead's reasoning sheds far less of the fast tail that causes this: one more run of this size, about 42 minutes. The lead recommends the test first. Next owner: Jack, with Athena. |

![Figure 1. Distance D between the ±40.9 bohr box and the ±80.9 bohr box under L (top) and W (bottom), one panel per sector, shared logarithmic axes. Dashed rules at D = 10⁻⁶ and 10⁻⁴, the rule's level. The vertical rule marks the end of the pulse. Values below the lower edge are round-off.](figures/distance.png)

*Figure 1. Distance D between the ±40.9 bohr box and the ±80.9 bohr box under L (top) and W (bottom), one panel per sector, shared logarithmic axes. Dashed rules at D = 10⁻⁶ and 10⁻⁴, the rule's level. The vertical rule marks the end of the pulse. Values below the lower edge are round-off.*

## 1. Aim and method

**Aim.** Jack decided on 15 December 2026 that Dataset v1 is simulated and stored with walls at ±40.9 bohr, all 408 points, for 32 a.u., subject to this test. The box study had compared that box with one twice its size under drive B+ only, and the pilot shows that L and W put more density at the walls than B+ does. The protocol was fixed and committed before any trajectory of this study existed.

**Systems and runs.** The three sentinels of the pilot, S3 (single well), D3 (symmetric double well) and A3 (asymmetric double well), with one and with two electrons. Each runs undriven (Z), under L, a Gaussian bump of 0.08 hartree placed 0.5 bohr to the right of the rightmost well, and under W, the wells made 4% deeper, each for the first 1 a.u. Every case runs on walls at ±40.9 bohr (408 points) and at ±80.9 bohr (808 points): 36 trajectories in one run, none reused. Spacing 0.2 bohr, time step 0.05 a.u., 640 intervals. Hartree atomic units throughout.

**Comparison.** The grids are nested, so the density of the smaller box is compared with the larger one on the larger grid after extension with zeros. Nothing is renormalised or interpolated. For N electrons D(a, b) = dx Σ |a − b| / (2N), as in the brief. This counts in full the mass the larger box holds beyond ±40.9 bohr. The restricted distance is the same sum over central points only.

**The rule,** fixed by Jack before the measurement. Walls at ±40.9 bohr are accepted for a drive if D between the two boxes is at most 10⁻⁴ at every stored sample, for all six systems. The first sample above 10⁻⁶ is reported beside it and decides nothing.

**What the rule is not.** It compares two finite boxes. It does not bound the error of either against an unbounded domain. How far the larger box is free of its own walls is an estimate, in section 4.

**No wavefunction on disk.** Every state was held in RAM, reduced to densities and diagnostics, and discarded. The storage audit of the run found no state file.

## 2. Validation

| Condition on the evidence | Status | Note |
| --- | --- | --- |
| No state file and a clean storage audit | MET |  |
| Every mandatory check of the run passes | MET |  |
| The residual table is the file its check hashed, with the rows it recorded | MET |  |
| Both drives are measured for all six systems at every sample | MET |  |
| Every case the reviewer froze agrees with its independent route | MET | 36 of the 36 trajectories were compared |
| A clean-clone reproduction of the run agrees | MET | a clean-clone reproduction of the run agrees |
| The independent review of this run and check recommends a pass | MET | the reviewer recommends: pass |
| The test suite passes | MET | 1253 passed in 228.90s (0:03:48) |

Checks of lw-001, check-001: 36 of 36 planned trajectories present, 165,638 residual rows.

| Check | Quantity | Worst measured | Limit | Status | Worst case |
| --- | --- | --- | --- | --- | --- |
| storage.state_files | files that hold or could hold a state (files) | 0 | ≤ 0 | PASS | run |
| storage.problems | storage audit problems (problems) | 0 | ≤ 0 | PASS | run |
| storage.manifest | manifest problems (problems) | 0 | ≤ 0 | PASS | run |
| admission.residual_ha | eigenpair residual (hartree) | 5.91 × 10⁻¹⁴ | ≤ 10⁻⁹ | PASS | A3.2e.g808 |
| admission.norm_error | abs(state norm - 1) (1) | 2.22 × 10⁻¹⁶ | ≤ 10⁻¹⁰ | PASS | D3.1e.g408 |
| admission.min_signed_amplitude | smallest signed amplitude (a.u.) | -1.28 × 10⁻¹⁵ | ≥ −10⁻¹⁰ | PASS | D3.2e.g408 |
| admission.max_imaginary_amplitude | largest imaginary amplitude (a.u.) | 0 | ≤ 10⁻¹⁰ | PASS | S3.1e.g408 |
| admission.gap_ha | excitation gap (hartree) | 0.1922 | ≥ 10⁻⁴ | PASS | D3.1e.g808 |
| admission.energy_error_ha | abs(iDEA energy - independent lowest energy) (hartree) | 2.18 × 10⁻¹⁴ | ≤ 10⁻⁹ | PASS | A3.2e.g808 |
| admission.admitted | ground state admitted (1 = yes) | 1 | ≥ 1 | PASS | S3.1e.g408 |
| output.number | abs(particle number - N) (1) | 6.31 × 10⁻¹³ | ≤ 10⁻⁸ | PASS | S3.2e.g408.Z, t = 32.00 a.u. |
| output.norm | abs(norm2 - 1) (1) | 3.16 × 10⁻¹³ | ≤ 10⁻⁸ | PASS | S3.2e.g408.Z, t = 32.00 a.u. |
| output.min_density | min density (bohr^-1) | 4.95 × 10⁻⁴⁰ | ≥ −10⁻¹² | PASS | A3.1e.g408.Z, t = 0.00 a.u. |
| input.x | max abs(x - brief) (bohr) | 1.42 × 10⁻¹⁴ | ≤ 10⁻¹² | PASS | S3.1e.g408.Z |
| input.t | max abs(t - brief) (a.u.) | 0 | ≤ 10⁻¹² | PASS | S3.1e.g408.Z |
| input.v0 | max abs(v0 - brief) (hartree) | 7.99 × 10⁻¹⁵ | ≤ 10⁻¹² | PASS | A3.1e.g808.Z |
| input.u | max abs(u - brief) (hartree) | 3.64 × 10⁻¹⁶ | ≤ 10⁻¹² | PASS | D3.1e.g808.L |
| stationarity | D (1) | 1.58 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | S3.2e.g408.Z, t = 32.00 a.u. |
| lw.independent | D (1) | 2.02 × 10⁻¹³ | ≤ 10⁻⁶ | PASS | A3.2e.g808.L, t = 22.15 a.u. |
| lw.initial | D at sample 0 (1) | 4.64 × 10⁻¹⁴ | ≤ 10⁻⁶ | PASS | D3.1e.g408\|g808.Z, t = 0.00 a.u. |
| lw.undriven | D (1) | 4.64 × 10⁻¹⁴ | ≤ 10⁻⁶ | PASS | D3.1e.g408\|g808.Z, t = 0.05 a.u. |
| lw.distance | D (1) | 0.001004 | none | INFO | S3.2e.g408\|g808.L, t = 31.80 a.u. |
| lw.restricted | D on the central points (1) | 9.47 × 10⁻⁴ | none | INFO | S3.2e.g408\|g808@g408.L, t = 31.80 a.u. |
| lw.mass_relation | abs(D - D on the production grid - (mass outside) / 2N) (1) | 1.63 × 10⁻¹⁹ | ≤ 10⁻¹² | PASS (advisory) | S3.2e.g408\|g808.L, t = 31.70 a.u. |
| lw.escape | mass beyond the wall (electrons) | 5.16 × 10⁻⁴ | none | INFO | S3.2e.g808@nom.L, t = 32.00 a.u. |
| admission.exchange_asymmetry | exchange asymmetry (a.u.) | 1.21 × 10⁻¹³ | ≤ 10⁻¹⁰ | PASS | D3.2e.g408 |
| lw.independent_cases | cases compared with the independent route (cases) | 36 | ≥ 10⁰ | PASS | run |
| provenance.revisions | distinct source revisions among sessions and manifest (revisions) | 1 | ≤ 10⁰ | PASS | run |
| coverage.missing | planned trajectories not stored (trajectories) | 0 | ≤ 0 | PASS | run |
| coverage.unexpected | stored trajectories the stage does not plan (trajectories) | 0 | ≤ 0 | PASS | run |
| storage.unreadable | archives that cannot be read (files) | 0 | ≤ 0 | PASS | run |

INFO rows are recorded diagnostics with no limit. Advisory rows have a proposed limit that informs the decision and does not fail the check.

The independent route was written by the reviewer from the equations before this run existed. It was recomputed here for 36 of the 36 trajectories. None was left out. Of its outputs, 36 reproduce bit for bit the hashes the reviewer committed before the run, 0 differ and 0 are not in the committed list.

Residual table as read: 165,638 rows, where the check recorded 165,638. SHA-256 0ce9ab2e162ae44588fb68d0d1d89e055d0b65e6e366c7358c487e5244a38004. It equals the hash that the check recorded. The row count of every comparison equals the check's. Per-frame series that are not whole: none.

Every trajectory was held to the limits of the brief on its own grid, with its own undriven control. The independent route was written by `claude-numerics` from the equations and frozen in its own worktree before this run existed. It does not use iDEA.

**A fault found while this stage was built, before any official run.** For two electrons, iDEA 1.1.0 cannot propagate a drive that is exactly zero at the last grid point: it builds the perturbation as a sum of Kronecker products in SciPy's DIA format, a diagonal that ends in exact zeros is stored shorter, and SciPy's addition then raises an error. L and W are Gaussians and underflow to exact zeros far from the wells, so on these wide grids every driven step failed. B+ is non-zero everywhere and never met this, which is why the box study ran. The adapter now hands iDEA the smallest positive number at the last point of such a row. That adds at most 10⁻³²³ hartree to a diagonal entry of order 25 hartree, so the Hamiltonian iDEA propagates with is bit for bit the one the drive defines. The drive that is stored and checked is the recipe's, zeros included. The agreement with the independent route, 2.0 × 10⁻¹³ at A3.2e.g808.L, t = 22.15 a.u., is the evidence that the trajectories are the intended ones. The reviewer reproduced the fault in iDEA on a small system, confirmed that the Hamiltonian built from the adapter's row equals the intended one in every entry, and found the propagated state bit for bit the same whatever small value sits at that point.

**What the review found in the code, after the run.** Five defects in the checker and in this report's generator, none touching this run, all fixed before this report was generated and each pinned by a test. The check required one case compared with the independent route where it must require every case the reviewer froze. The report printed the rule's answer even when the check had failed. A distance a hair above the level could print as the level in the ten-digit table and read as inside. Two wordings were loose: a sum printed beside a term from another system, and a tie between systems named as one. `check-001` was made before the first of these fixes and compared all 36 cases.

### Clean-clone reproduction

| Recorded run | Reproduction | Revisions | Compared | Bitwise identical files | Largest D | Verdicts | Counts |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lw-001 | lw-r01 | 6a9aad6 and 6a9aad6 | 36 of 36 | 0 | 4.8 × 10⁻¹⁴ | identical | yes |

### Independent review

Scorecard scorecard-lw.json. Reviewer claude-numerics, on run lw-001, check-001, measured at code 6a9aad6 and checked by the checker at 6a9aad6. Recommendation: pass (a recommendation: the decision is Jack's). Predictions frozen before any implementation existed: 32 held, 4 missed, 5 not testable.

The scorecard records blind as yes and lists 10 disclosures beside it. The first, in the reviewer's words: Blind means that every prediction, the independent route and the hashes of its 36 outputs were frozen by commit (94d542d, 8b36ea8, 86a4bf2, ancestors of the measured revision) before any trajectory of this study existed. The run started at 08:56:38 UTC, six minutes after the last of them.

The reviewer's own corruptions, each planted on a scratch copy of the run, with the expected failing checks written down and hashed before the first check ran. Every rewritten archive also fails storage.manifest, which is left out of the table.

| Corruption | Mandatory checks that failed | As predicted |
| --- | --- | --- |
| K0-control | none | yes |
| K1-drive-late-stored-u | input.u | yes |
| K10-large-box-is-the-small-one | lw.independent | yes |
| K10b-all-W-large-boxes-are-small | lw.independent | yes |
| K10c-K10-with-stale-manifest | lw.independent | yes |
| K11a-trajectory-removed | output.number, lw.independent, lw.initial, coverage.missing | NO |
| K11b-37th-trajectory | coverage.unexpected | yes |
| K12-state-like-file | storage.state_files, storage.problems | yes |
| K13-negative-density | output.min_density | yes |
| K14-v0-2e-12 | input.v0 | yes |
| K14m-v0-0.5e-12 | none | yes |
| K15-second-revision | provenance.revisions | yes |
| K16-small-box-is-the-central-block-of-the-large | output.number, lw.independent | yes |
| K17-K10-with-only-the-one-electron-cases-frozen | none | yes |
| K2-density-one-interval-late | lw.independent | yes |
| K3-sign-of-W | lw.independent | yes |
| K4-amplitude-1pc | lw.independent | yes |
| K5-number-loss | output.number | yes |
| K5m-number-loss-below | none | yes |
| K6-pair-move-2e-6 | lw.independent | yes |
| K6m-pair-move-0.5e-6 | none | yes |
| K7-initial-opposite | lw.initial | yes |
| K8-undriven-opposite | lw.undriven | yes |
| K9-undriven-one-box | stationarity, lw.independent, lw.undriven | yes |
| K10-large-box-is-the-small-one (full check through the command) | lw.independent | yes |
| R1-table-edited (report reader) | report: the table is not the file the check hashed | yes |
| R2-table-and-recorded-hash-edited (report reader) | none | yes |
| R3-series-not-whole (report reader) | report: lw.distance has 7,691 rows where the check recorded 7,692 | yes |
| R4-rounding-at-the-level (report reader) | none | yes |

### Gaps the reviewer found in the checks

In the reviewer's own words, where "my route" is its independent route:

• A reading of the brief shared by the recipe and my drive builder (the centre cR + 0.5, 0.55 as the width w, the sign of W) would pass every comparison. The two guards that need no reference hold on the stored arrays: the work is negative during the pulse in all 24 driven runs, and the first driven sample obeys the lattice double commutator within 1.2 %.

• lw.independent is the only mandatory check that sees a comparison box that is secretly the small one, and lw.independent_cases would pass with a single case compared. In this run all 36 were compared.

• The distance between the boxes, the restricted distances, the masses, the crossings, the allowance and the rule are computed outside the mandatory checks. I recomputed all of them from the stored densities.

• Nothing signs outcome.json. A table edited together with the hash recorded for it is read as genuine, and the allowance, the masses and the wall populations are read from outcome.json alone. The clean-clone reproduction is the guard.

• The report prints the rule's answer even when the check failed. The verdict and the conditions are the guard.

• The spacing and the time step are shared by the candidate and by my route. The study speaks for this lattice, whose speed limit is 5 bohr per a.u.

• Admissions are read from the run record. The independent evidence for the twelve ground states is lw.initial and lw.independent at sample 0.

• The larger box of my own diagnostic comes from my route alone. On the two boxes both codes computed, they agree to 2.0e-13.

## 3. The two boxes compared

Under L the production box is not accepted: D is first above 10⁻⁴ at 20.50 a.u. (S3.2e), so the box agrees through 20.45 a.u., and D reaches 1.0 × 10⁻³ (S3.2e at 31.80 a.u.). Under W it is not accepted: D is first above 10⁻⁴ at 23.35 a.u. (D3.2e), so the box agrees through 23.30 a.u., and D reaches 1.7 × 10⁻⁴ (A3.2e at 31.60 a.u.).

| Drive | System | Largest D between the boxes | D at 32 a.u. | First sample above 10⁻⁶ | First sample above 10⁻⁴ |
| --- | --- | --- | --- | --- | --- |
| L | S3.1e | 5.6 × 10⁻⁴ at 31.80 a.u. | 3.1 × 10⁻⁴ | 13.40 a.u. | 21.00 a.u. |
| L | S3.2e | 1.0 × 10⁻³ at 31.80 a.u. | 6.4 × 10⁻⁴ | 12.95 a.u. | 20.50 a.u. |
| L | D3.1e | 3.3 × 10⁻⁴ at 31.75 a.u. | 1.0 × 10⁻⁴ | 14.70 a.u. | 21.40 a.u. |
| L | D3.2e | 4.6 × 10⁻⁴ at 31.75 a.u. | 2.2 × 10⁻⁴ | 14.05 a.u. | 21.40 a.u. |
| L | A3.1e | 1.0 × 10⁻⁴ at 32.00 a.u. | 1.0 × 10⁻⁴ | 16.60 a.u. | never |
| L | A3.2e | 3.6 × 10⁻⁴ at 31.55 a.u. | 3.2 × 10⁻⁴ | 15.25 a.u. | 21.80 a.u. |
| W | S3.1e | 4.9 × 10⁻⁵ at 31.80 a.u. | 3.1 × 10⁻⁵ | 20.95 a.u. | never |
| W | S3.2e | 1.1 × 10⁻⁴ at 31.80 a.u. | 7.8 × 10⁻⁵ | 19.55 a.u. | 31.70 a.u. |
| W | D3.1e | 1.4 × 10⁻⁴ at 25.45 a.u. | 8.5 × 10⁻⁵ | 16.90 a.u. | 23.60 a.u. |
| W | D3.2e | 1.4 × 10⁻⁴ at 32.00 a.u. | 1.4 × 10⁻⁴ | 16.45 a.u. | 23.35 a.u. |
| W | A3.1e | 1.7 × 10⁻⁴ at 32.00 a.u. | 1.7 × 10⁻⁴ | 17.00 a.u. | 24.95 a.u. |
| W | A3.2e | 1.7 × 10⁻⁴ at 31.60 a.u. | 1.6 × 10⁻⁴ | 16.70 a.u. | 24.25 a.u. |

The same comparison on central points only, leaving out what lies beyond them.

| Drive | Points compared | Largest D between the boxes | First sample above 10⁻⁶ | First sample above 10⁻⁴ |
| --- | --- | --- | --- | --- |
| L | all 408 points | 9.5 × 10⁻⁴ (S3.2e, t = 31.80 a.u.) | 13.20 a.u. (S3.2e) | 20.55 a.u. (S3.2e) |
| L | central 208 points | 8.8 × 10⁻⁴ (S3.2e, t = 31.80 a.u.) | 15.75 a.u. (S3.2e) | 20.80 a.u. (S3.2e) |
| L | central 168 points | 8.7 × 10⁻⁴ (S3.2e, t = 31.80 a.u.) | 15.95 a.u. (D3.1e, D3.2e, S3.2e) | 20.80 a.u. (S3.2e) |
| L | central 128 points | 8.7 × 10⁻⁴ (S3.2e, t = 31.80 a.u.) | 16.00 a.u. (D3.1e, D3.2e) | 20.85 a.u. (S3.2e) |
| W | all 408 points | 1.6 × 10⁻⁴ (A3.1e, t = 32.00 a.u.) | 16.50 a.u. (D3.2e) | 23.65 a.u. (D3.2e) |
| W | central 208 points | 1.4 × 10⁻⁴ (A3.1e, t = 32.00 a.u.) | 17.60 a.u. (D3.1e) | 23.95 a.u. (D3.1e) |
| W | central 168 points | 1.4 × 10⁻⁴ (A3.1e, t = 32.00 a.u.) | 17.75 a.u. (D3.2e) | 23.95 a.u. (D3.1e) |
| W | central 128 points | 1.4 × 10⁻⁴ (A3.1e, t = 32.00 a.u.) | 17.80 a.u. (D3.1e) | 23.95 a.u. (D3.1e) |

For comparison, drive B+ in box-001, from revision 2 of the box report: largest D between the same two boxes 2.4 × 10⁻⁵ (A3.2e, t = 32.00 a.u.), and 1.5 × 10⁻⁵ (A3.2e, t = 32.00 a.u.) on the central 128 points.

What leaves, measured in the ±80.9 bohr run, and the largest population within 1 bohr of each box's walls at any time. In electrons.

| Drive | Largest mass beyond ±12.9 bohr | Largest mass beyond ±40.9 bohr | At the walls of the ±40.9 box | At the walls of the ±80.9 box |
| --- | --- | --- | --- | --- |
| L | 5.2 × 10⁻⁴ (S3.2e) | 2.3 × 10⁻⁴ (S3.2e) | 1.4 × 10⁻⁵ (S3.2e) | 8.8 × 10⁻⁷ (S3.2e) |
| W | 2.4 × 10⁻⁴ (A3.2e) | 9.0 × 10⁻⁵ (D3.2e) | 7.2 × 10⁻⁶ (D3.2e) | 3.7 × 10⁻⁸ (A3.2e) |

## 4. Estimate: the larger box's own walls

Labelled as an estimate throughout, and deciding nothing. The comparison above is between two finite boxes, so it is blind to anything the ±80.9 bohr box's own walls send back. The protocol estimates that from the lattice's largest group velocity, 5 bohr per a.u. What the drive sheds starts within ±12.9 bohr, so it cannot reach the far wall before 13.6 a.u., and to be back inside ±40.9 bohr by 32 a.u. it has to reach that wall by 24 a.u. At 18.8 a.u., half way between, everything that can return in time lies at or beyond ±54.9 bohr, whether it has already turned round or not. For the central 128 points the same argument gives 16.0 a.u. and ±68.9 bohr. The allowance is 2 √(M / N), with M the mass found there. It is exact for one electron and leaves out a term linear in M for two. The speed limit is not strict: the lattice propagator has a small tail ahead of the front.

For L the largest allowance on the whole grid is 1.4 × 10⁻³, from 4.9 × 10⁻⁷ electrons, and the largest sum of a system's D and its own allowance is 2.4 × 10⁻³, which is above 10⁻⁴. For W the allowance is 4.2 × 10⁻⁴, from 4.4 × 10⁻⁸ electrons, and the largest sum is 5.5 × 10⁻⁴, which is above 10⁻⁴.

The reviewer showed before the run, from the equations, that this allowance could not come out below 10⁻⁴ for either drive: it counts everything faster than about 2.9 bohr per a.u., puts it all on the bound density at once and takes a square root. So the line above was settled in advance and certifies nothing. What does bear on the comparison box is the direct measurement below.

| Drive | Points | Probe | Largest mass there (electrons) | Allowance 2√(M/N) | Largest measured D on those points |
| --- | --- | --- | --- | --- | --- |
| L | all 408 points | 18.8 a.u., beyond ±54.9 bohr | 4.9 × 10⁻⁷ (S3.1e) | 1.4 × 10⁻³ | 1.0 × 10⁻³ |
| L | central 128 points | 16 a.u., beyond ±68.9 bohr | 4.2 × 10⁻⁹ (S3.2e) | 9.2 × 10⁻⁵ | 8.7 × 10⁻⁴ |
| W | all 408 points | 18.8 a.u., beyond ±54.9 bohr | 4.4 × 10⁻⁸ (D3.1e) | 4.2 × 10⁻⁴ | 1.7 × 10⁻⁴ |
| W | central 128 points | 16 a.u., beyond ±68.9 bohr | 1.7 × 10⁻¹¹ (D3.2e) | 5.9 × 10⁻⁶ | 1.4 × 10⁻⁴ |

### Measured by the reviewer: the comparison box against a larger one

The reviewer's own diagnostic, outside the protocol and deciding nothing. With its independent route, which does not use iDEA and agrees with the stored densities to 2.0 × 10⁻¹³ at A3.2e.g808.L, t = 22.15 a.u., it ran L and W on all six systems in a box of 1,088 points with walls at ±108.9 bohr. At the lattice's speed limit nothing shed near the wells can reach that wall and be back inside ±40.9 bohr within the run, so that box needs no allowance.

The ±80.9 bohr run stays within 1.5 × 10⁻⁶ of it under L and 7.1 × 10⁻⁸ under W on the production grid. The comparison box of this study was therefore good enough: what its own walls add is less than a five-hundredth of the departure measured, under either drive. Read against the larger box, the rule gives the same answer at the same samples.

| Drive | ±80.9 against the larger box, all 408 points | The same, central 128 points | Rule read against the larger box | ±40.9 agrees with the larger box through | Largest D of ±40.9 against it | Same samples as against ±80.9 |
| --- | --- | --- | --- | --- | --- | --- |
| L | 1.5 × 10⁻⁶ (S3.2e) | 6.4 × 10⁻⁷ | not accepted | 20.45 a.u. | 1.0 × 10⁻³ (S3.2e) | yes |
| W | 7.1 × 10⁻⁸ (D3.2e) | 8.1 × 10⁻⁹ | not accepted | 23.30 a.u. | 1.7 × 10⁻⁴ (A3.2e) | yes |

## 5. Discussion and conclusion

**Measured.** Under L, 5 of the six systems exceed the level, and the largest D is 42 times the largest under B+. Under W, 5 of six exceed it. The departure is not only mass beyond the walls: on the central 128 points the two boxes differ by up to 8.7 × 10⁻⁴ under L and 1.4 × 10⁻⁴ under W. The mass the larger box holds beyond ±40.9 bohr reaches 2.3 × 10⁻⁴ electrons under L and 9.0 × 10⁻⁵ under W.

**Why L and W are worse than B+.** The lead's interpretation, which the reviewer derived from the equations before the run and froze as a prediction. A tilt varies slowly in space. L is a bump 0.55 bohr wide and W acts on the wells themselves, so each reaches large wavenumbers, and a pulse that switches on and off within one interval has no cut-off in energy. Together they shed a small, fast tail. The figure shows its timing: D leaves round-off near 8 a.u., when the fastest wave the lattice carries, 5 bohr per a.u., has reached a wall 40 bohr away, and it passes 10⁻⁴ after 20 a.u., when parts moving at about 4 bohr per a.u. have reached the wall and come back to the wells. There they interfere with the bound density, which is why a returned mass far below 10⁻⁴ moves D by more than 10⁻⁴.

**What the lattice has to do with it.** Parts that fast sit high in the band of the three-point kinetic operator, where it no longer follows the continuum. The result is a statement about this lattice model, which is what Dataset v1 would hold. It is not a statement about the continuum.

**What this is not.** Three hand-picked systems are not the 240 families of Dataset v1. S3 with two electrons sets the limit under L, and a deeper or narrower well may shed more. The durations here are limits for these three systems and need a margin. T+, T− and B− were not run on these boxes.

**Ways forward, for Jack to choose.** None is measured beyond what this report and the box report hold.

| Option | What it keeps | What it costs or risks |
| --- | --- | --- |
| Shorten every trajectory to what the box supports | The box, the drives, the storage contract | 20.45 a.u. at most, 409 of 640 intervals, and less with a margin. About 11.5 h in one process where 32 a.u. takes 18.0 h |
| A smooth pulse envelope for every drive | Possibly 32 a.u., possibly a smaller box | A change to the drives of the brief. Not measured: it needs this test again, about 42 minutes |
| Weaker L and W, or neither | 32 a.u. for the tilts | Less variety of drive, and a new test for whatever replaces them |
| Walls at ±80.9 bohr or beyond | The drives and 32 a.u. | 230.5 s per two-electron trajectory against 37.9 s, so about 108 h in one process |
| Store 32 a.u. and mark the samples that can be used, drive by drive | The stored data | The limits are known for three systems only |

### Conclusion

Under drives L and W the box with walls at ±40.9 bohr does not agree with the box at ±80.9 bohr to D = 10⁻⁴ for 32 a.u. It agrees through 20.45 a.u. under L and through 23.30 a.u. under W. Under B+ it agreed for the whole run.

One recommendation: do not start Dataset v1 at ±40.9 bohr for 32 a.u. Choose first between a shorter trajectory and a smoother pulse. The shorter trajectory needs no further test and takes about 11.5 h in one process, once the sampling law and the generator of Dataset v1 exist. The smoother pulse needs one more run of this size before anything is generated, and may allow the full 32 a.u. or a smaller box. The lead would run that test first.

### Commands and hashes

Run from the project root with the project environment, one BLAS thread, clean tree. The first three steps made the evidence at the run's revision. The reproduction repeated the second and third in a clean clone of that revision under a new run ID. The last two read the evidence at the report's own revision.

| Step | Command |
| --- | --- |
| Tests | python -m pytest -q experiments/E001 agent_connection |
| Generate | python experiments/E001/run.py --stage lw --run-dir runs/E001/lw-001 |
| Check | python experiments/E001/check.py --stage lw --run-dir runs/E001/lw-001 |
| Reproduce, in a clean clone | python experiments/E001/run.py --stage lw --run-dir runs/E001/lw-r01, then python experiments/E001/check.py --stage lw --run-dir runs/E001/lw-r01 |
| Compare | python experiments/E001/compare_runs.py runs/E001/lw-001 runs/E001/lw-r01 --out runs/E001/lw-r01-compare |
| Report | python experiments/E001/lw_report.py --run runs/E001/lw-001 --reproduction runs/E001/lw-r01-compare --out runs/E001/lw-001/readout-b |

Without the --reproduction argument the report has no reproduction in evidence and its verdict is BLOCKED. A first copy of this report, in `readout`, was made one commit earlier and is superseded: one sentence of its conclusion said the shorter trajectory could be generated today, which left out that Dataset v1 has no sampling law or generator yet.

Machine-readable results are beside this report: metrics.json, residuals_summary.csv, manifest_compact.json and test_log.txt. The full residual table stays with the run, and its SHA-256 is in the check outcome. Raw trajectories stay local, outside Git.

This report was made with: python experiments/E001/lw_report.py --run runs/E001/lw-001 --reproduction runs/E001/lw-r01-compare --out runs/E001/lw-001/readout-b

Run lw-001: source revision 6a9aad6a316bab358134be3330c6ae1793c26f7c, manifest 6fef5b7e36c1b408ff11bae2d2b8f9274bfed41ec83a8753116aeb906333aa7e, protocol d8cd0bc7eb9265e0a4565b5e3a2692c2d933947ebcbcab1cbb834f147ece9805. Tests: 1253 passed in 228.90s (0:03:48).
