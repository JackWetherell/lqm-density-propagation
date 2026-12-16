# E001c · Dataset v1, one-electron sector · reviewer's scorecard

**Reviewer** `claude-numerics` · **Run** `v1-1e-001` · **Check** `check-001` · **Generated and checked at** `de9818b98da31a7dba938656705c8fd87b118557` · **Protocol** Revision 2 (`d290c35a…f3d98`) · written 16 December 2026 UTC

## Recommendation

**Pass with reservations**, for the run and its check. This is a recommendation; acceptance is Jack's. The reservations do not touch a trajectory.

What can be relied on:

- **The 1,680 trajectories.** Every stored density agrees with my independent route to 1.45e-12 at every sample (limit 1e-6). The stored grid, times, potential and drive are bitwise equal to my builder's in every archive.
- **The exact relations**, on all 1,680: norm and particle number to 1.1e-13, undriven drift 1.2e-13, B equal to its T through q exactly, reflection of T and of B to 4.3e-13, energy constant on every run of identical rows to 2.2e-13 Ha, work negative during every pulse.
- **Two relations that need no reference.** The lattice sum rule at the first driven sample holds to 4.0e-4 on all 960 tilts and reversals, and the double commutator to 1.36 % on all 1,440 driven trajectories. They fix the sign, the amplitude, the time step, the stencil and the first active interval from the stored arrays alone.
- **The check.** Its headline numbers are reproduced from the archives by my own code, and its residual table agrees with my per-case values to the ten digits it prints. I checked 18 scratch runs with the real command (a control, 11 corrupted copies and 6 edited checkouts). All 18 gave the verdict and the failed checks I had written down first.
- **The evidence trail.** One session, clean tree, one revision for run and check, 1,680 archives matching the manifest by hash, tolerances unchanged.

The reservations:

1. **The sealed test split.** The check takes its info measures (share outside the central block, wall population, separation of B from T) for every trajectory, test families included. Their values are in `outcome.json` and `residuals.csv`, and the worst `v1.edge_population` of check-001 is in a test family. Sections 6 and 9 of the protocol disagree here.
2. **The incomplete pairing.** A run with a system that failed admission always gets REVIEW, and the index takes only a PASS. So the index cannot record an incomplete pairing without a code change. This matters for the two-electron phase.
3. **The anchor of the independent comparison.** How many cases must be compared is read from the hash list in the checkout, and a hash that differs cannot fail the verdict. For check-001 the record is right: 1,680 frozen, 1,680 compared, 1,680 hashes match.

Predictions: **46 held, 7 missed, 2 not testable** of 55. No missed prediction points at a fault in the data; each is a range or a clause of mine that was wrong.

## The check's headline numbers, recomputed from the archives

| Quantity | Check | Mine | Agree |
| --- | --- | --- | --- |
| worst particle-number error | 1.0613732115416497e-13 at V1A009 Z, sample 638 | 1.0613732115416497e-13 at sample 638 with dx = x[1] - x[0], as the checker takes it; 9.21e-14 at sample 640 with dx = 0.2 | yes |
| worst stationarity | 1.2005096285528693e-13 at V1D020 Z, sample 640 | 1.2005e-13, same case and sample | yes |
| worst reflection (T and B) | 4.3241518333342753e-13 at V1D047, sample 2 | 4.3242e-13, same case and sample, both pairs | yes |
| worst D against my route | 1.4482302451304212e-12 at V1D054 T-, sample 458 | 1.4482e-12, same case and sample; the sample of the largest D is the same in all 1,680 cases | yes |
| largest share outside the central 128 points, train and validation | 2.477230247300154e-04 at V1D046 W, sample 640 (its worst over all families is this validation family) | 2.47723024730012e-04, same case and sample | yes |
| largest sum-rule departure | 4.041526206971513e-04 at V1S059 T- | 4.041526206965962e-04, same case | yes |
| B against T through q | 0.0 in 480 pairs | 0.0 in 480 pairs | yes |
| smallest density | 1.428583409167675e-41 | 1.428583409167675e-41 | yes |

Method: One pass of my own code over all 1,680 archives, with my route recomputed for each (327 CPU-seconds), and a comparison of the per-case values with the 5,960,492 rows of the check's residual table.

Against the residual table (it prints ten digits, so 5e-10 relative is the finest agreement it can show):

| Series | Largest relative difference |
| --- | --- |
| v1.independent, largest per case (1,680) | 4.8e-10 |
| output.norm (1,680) | 4.9e-10 |
| stationarity (240) | 3.9e-10 |
| reflection (80) | 3.8e-10 |
| reflection.reversal (80) | 3.9e-10 |
| v1.sum_rule (960) | 4.3e-10 |
| v1.outside_window, largest and last, train and validation (1,224) | 4.8e-10 |
| v1.edge_population, train and validation (1,224) | 4.8e-10 |
| branch.separation_after_q, train and validation (408) | 4.4e-10 |
| output.number (1,680), absolute | 1.4e-14 |

The particle number differs in the fourteenth digit because the checker takes dx as `x[1] − x[0]` and I take 0.2. With its dx I get its number to the last digit.

- My measures of the 204 train and validation families, computed from my own densities and sealed before the run (SHA-256 8844977c..., in commit f0d707a), agree with the same measures of the stored densities to 2.2e-10 relative (share outside, largest D, wall population, separation of B from T) and 1e-12 bohr in X.
- x, t, v0 and u of all 1,680 archives are bitwise equal to my builder's.
- A scratch run of four families alone reproduces the official archives: inputs bitwise, densities to D = 2.2e-14, every diagnostic to 7e-14. Not bitwise, because iDEA's eigensolver is unseeded. The 1,680 one-electron cases and their recipes are equal whether planned alone or with the two-electron sector. A run holding both sectors was not made (a two-electron trajectory costs about a minute).

## Predictions, one by one

Scoring rule: A row is held only if every clause of it held; the clause that missed is named. A floor counts as held when the value is at or below its upper end. Fractions are counted on train and validation families of the named class. No statistic of a test family's physics is used.

| # | Prediction | Verdict | Found |
| --- | --- | --- | --- |
| P2.1 | Z stationary: D(n[k], n[0]) at most 1e-6, expected at most 1e-8 | **held** | Largest 1.20e-13 (V1D020, sample 640), all 240 families. The checker prints the same value. |
| P2.2 | All seven drives of a family share n[0] | **held** | Bitwise equal in all 240 families. |
| P2.3 | B equals its T through sample q; rows equal before q and different at q | **held** | D = 0 exactly through q in all 480 pairs; rows before q bitwise equal; at q they differ by 0.81 to 2.04 Ha. |
| P2.4 | B leaves its T at sample q+1 by D between 7e-6 and 5e-5 (falsified outside 4e-6 to 8e-5) | **held** | Train and validation, 408 pairs: 8.365e-06 to 3.904e-05, all inside both ranges. |
| P2.5 | Symmetric class: T- equals reflected T+, and B- reflected B+ | **held** | Largest D 4.32e-13 for both pairs (V1D047, sample 2), 80 families. |
| P2.6 | Symmetric class under Z and W keeps the mirror symmetry; X = 0, N_left = 1/2 | **held** | D to the mirror image at most 4.33e-13, \|X\| at most 9.0e-13 bohr, \|N_left - 1/2\| at most 2.2e-13. |
| P2.7 | Symmetric class under L, T, B breaks the mirror symmetry by D above 1e-4 | **held** | Smallest of the largest D over L, T+, B+ in any symmetric family: 1.3e-2. |
| P2.8 | A single well at exactly c = 0 has the same reflection | **not testable** | No train or validation family has c = 0.00. |
| P2.9 | Norm and particle number 1 at every sample, error at most 1e-8 | **held** | Largest error 1.06e-13 (norm2) and 9.2e-14 (dx sum n with dx = 0.2), all 1,680. |
| P2.10 | Density non-negative | **held** | Smallest stored value 1.4e-41 bohr^-1. |
| P2.11 | Energy E_kin + dx sum (v0 + u) n constant on every run of identical rows, spread at most 1e-8 Ha | **held** | Largest spread 2.2e-13 Ha over all 1,680, from stored E_kin, n, v0, u. |
| P2.12 | Work dx sum u (n[k] - n[0]) negative at samples 1...m; field-free energy gain equals minus the work at m | **held** | Negative at every sample of the pulse in all 1,440 driven trajectories; equality to 2.8e-14 Ha. |
| P2.13 | Tilts: X[k] - X[0] has the sign of minus the tilt at samples 1...m | **held** | All 960 tilt and reversal trajectories. |
| P2.14 | W on a single well moves X only through the walls: at most 1e-8 bohr for k <= 160, at most 1e-4 bohr anywhere | **held** | Train and validation single wells: 2.0e-14 bohr for k <= 160, 2.5e-05 bohr over the run. |
| P3.1 | Lattice f-sum rule at the first driven sample: R = (1 - dx^2 E_kin[0])(1 - eps), departure at most 1e-3, R below 1, R inside 0.975 to 0.995 | **missed** | The relation held: departure 5.2e-05 to 4.04e-4 on all 960 (the checker prints 4.04e-4 at the same case). R is below 1 everywhere. The range missed: on train and validation R runs from 0.9857 to 0.9961, above 0.995 in 64 of 816, because E_kin[0] is lower in double wells than I assumed (see P4.10). |
| P3.2 | First driven sample of every drive follows the double commutator within 5 %; the reversed drive misses by at least 150 % | **held** | Largest mismatch 1.36 % over all 1,440 driven trajectories (1.33 % on train and validation); the reversed prediction misses by 200 %. |
| P3.3 | A drive applied one interval late leaves n[1] = n[0] and R = 0 | **held** | Shown by corruption: with every drive of V1S001 one interval late the check fails v1.independent at sample 1 and the sum-rule row reads 1.0. |
| P3.4 | Pulse edges from X alone: the largest centred jumps of the second difference sit exactly at 0, m (and q, q+m); value within 25 % (1 % at k = 0) | **missed** | The frames held in all 816 tilt and reversal trajectories of train and validation, and the value at k = 0 is within 0.3 %. The 25 % missed for 6 of 1632 later edges: ratio 0.786 to 1.311. |
| P3.5 | Single class: n_B[k] close to n_T[k] - (n_T[k-q] - n0), median residual at most 0.25 of the largest response, in at least 80 % of families | **held** | 68 of 68; ratio median 0.024, largest 0.123. |
| P3.6 | n_T- close to 2 n0 - n_T+ within 0.3 of the response: at least 80 % of single and 50 % of asymmetric families | **held** | Single 68 of 68 (largest ratio 0.13); asymmetric 65 of 68 (largest 0.35). |
| P4.1 | Single wells: (E1 - E0) / (sqrt(A)/w) between 0.65 and 0.92, smaller for smaller w sqrt(A) | **held** | 0.719 to 0.843, 68 of 68; rank correlation with w sqrt(A) 1.000. |
| P4.2 | First driven sample of a tilt: D / (F dt^2/2) between 0.3 and 0.8 bohr^-1 (falsified outside 0.25 to 0.9); D between 7e-6 and 5e-5 | **held** | Ratio 0.267 to 0.668, all 816 inside the falsifying range; the lower end is below my stated 0.3. D 8.44e-06 to 3.90e-05. |
| P4.3 | Single wells under T: amplitude of X within a factor 1.6 of (2F/w10^2)\|sin(w10 m dt/2)\| in at least 80 %; nearly constant amplitude | **held** | 68 of 68; measured over hand 0.970 to 0.992. Measured 0.0081 to 0.0721 bohr, median 0.0347. Amplitude of the second half of the run over the first: 0.9974 to 1.0015. |
| P4.4 | Single wells under B: late amplitude of X at most 2.3 times that of its T | **held** | Largest ratio 1.999, smallest 0.041, 68 families. |
| P4.5 | Largest D(n[k], n0) of the dataset is in a double-well family under T or B, between 0.06 and 0.35 | **held** | 0.184, V1A012 (asymmetric), drive B-. |
| P4.6 | Largest D(n[k], n0) in the single class between 0.015 and 0.12 | **held** | 0.0711, V1S023, drive B-. |
| P4.7 | L pushes left: X[1] < X[0] in every family; single wells: effective force 0.015 to 0.04 Ha/bohr and X below X[0] during the pulse | **held** | Sign in 204 of 204; single wells 0.0231 to 0.0343 Ha/bohr, 68 of 68 inside; X below X[0] during the pulse in 68 of 68. |
| P4.8 | Double wells: largest D under L below that under T+ in at least 70 % | **held** | 134 of 136. |
| P4.9 | Largest D under W between 0.002 and 0.04 in every family | **held** | 0.0029 to 0.0132, 204 of 204. W is the smallest of T+, L, W in 182 of 204 families. |
| P4.10 | Kinetic energy of the ground state between 0.18 and 0.48 Ha in every family | **missed** | 0.097 to 0.347 Ha; 131 of 204 inside. Single wells start at 0.209, symmetric double wells at 0.097 and asymmetric at 0.108. I had taken omega/4 of one well for every class. |
| P5.1 | Single wells under T: dominant period of X between 4.2 and 8.5 a.u. in at least 90 % | **held** | 4.69 to 7.66 a.u., 68 of 68. |
| P5.2 | Symmetric class: 2 pi/(E1 - E0) above 32 a.u. in 45 % to 95 % of families; longest 100 to 1000 a.u.; shortest 10 to 30 a.u. | **held** | 84 % of 68 (hand estimate 79 %); longest 266 a.u., shortest 20.8 a.u. |
| P5.3 | Symmetric class: rank correlation of the hand barrier integral with ln(1/(E1 - E0)) at least 0.85 | **held** | 0.987 over 64 families with a barrier; gap over hand splitting 0.65 to 1.14, median 1.00. |
| P5.4 | Smallest one-electron gap at least 2e-3 Ha; every ground state admitted | **held** | Smallest gap 2.36e-2 Ha (V1D065), from the run's admission records and from my own energies; 240 of 240 admitted, none quarantined. |
| P5.5 | Asymmetric class: 2 pi/(E1 - E0) above 32 a.u. in 15 % to 60 % of families | **held** | 44 % of 68 (hand estimate 40 %); periods 11.0 to 94 a.u. |
| P5.6 | Symmetric families with period above 128 a.u.: \|X[640] - X[0]\| under B+ below half of that under T+ in at least 70 % | **held** | 15 of 15. |
| P5.7 | Symmetric families with period above 64 a.u. under T+: N_left above 1/2 and X below X[0] at the end | **held** | 37 of 37. |
| P6.1 | Z: share outside the central 128 points at most 1e-11 | **held** | Largest 4.8e-16 on train and validation. |
| P6.2 | No drive puts more than 1e-10 outside by sample 20 | **held** | Largest 4.8e-16. |
| P6.3 (not blind) | Final share under T and B below the larger of L and W in at least 80 % of families | **held** | 204 of 204. |
| P6.4 (not blind) | L leads in at least 60 % of single wells; W leads in at least 60 % of asymmetric families with hand detuning above 0.2 Ha; symmetric within a factor 3 | **held** | Single: L above W in 67 of 68. Left-heavy asymmetric: W above L in 16 of 16. Symmetric: within a factor 3 in 67 of 68. |
| P6.5 | Largest share outside between 1e-5 and 3e-3, under L or W, in a double-well family | **held** | 2.477e-04 at the last sample, V1D046 (symmetric), drive W. The checker's headline is the same value at the same case. |
| P6.6 | Tilts: largest share between 1e-8 and 1e-4; grows with F (rank correlation above 0.4 in each class); B is 1 to 4 times its T in at least 60 % | **held** | Largest 6.89e-05 (V1D010, B-). Rank correlation with F: 0.50, 0.59, 0.55. B+ over T+ inside 1 to 4 in 186 of 204, median 1.80. |
| P6.7 | Single wells under W: final share falls with sqrt(2A) w (rank correlation below -0.4); at least three of six named families in the upper half | **held** | Rank correlation -0.84; 6 of 6 named families in the upper half. |
| P6.8 | Largest share in the last tenth of the run in at least 90 % of driven trajectories; still rising between samples 600 and 640 under L and W in at least 80 % of families | **missed** | First part held: 1161 of 1224. Second part missed: rising under both L and W in 109 of 204 families. Under L the share peaks before the last tenth in 59 families, so some mass re-enters the central block before the end; I did not trace where it comes from. The largest fall from one sample to the next is 0.35 % of the peak. |
| P6.9 | Wall populations (outermost 5 points): every driven case above the static tail, L largest in most single wells; ranges Z below 1e-15, L 1e-9 to 1e-5, W 1e-11 to 1e-6, tilts 1e-12 to 1e-7 | **missed** | Ordering held: all 1224 driven cases above ten times their static value, L the largest in 68 of 68 single wells. Z 1.9e-30. L 5.5e-09 to 4.7e-06, inside. W 3.3e-08 to 3.2e-06, above my upper end. Tilts 5.3e-11 to 3.9e-07, above my upper end. My stated falsifier (a value above 1e-4) was not met, but two ranges were. |
| P6.10 | Nothing emitted returns inside the central block unless faster than 2.1 bohr per a.u. | **not testable** | Needs a larger box. P6.8 shows that under L some mass re-enters the central block before the end. |
| P7.1 | Norm error: candidate at most 1e-10 (limit 1e-8) | **held** | 1.06e-13. |
| P7.2 | Z drift: candidate at most 1e-8, largest in the symmetric families with the smallest gap | **missed** | The floor held by five orders (1.20e-13). The place missed: on train and validation the largest drift is in an asymmetric family, and its rank correlation with 1/gap is 0.31. The admission residuals are at most 3.9e-14 Ha, so a residual over a gap of 0.02 Ha or more would be near 1e-12 at most, and the drift cannot be told from round-off. |
| P7.3 | Reflection residual: candidate at most 1e-7, largest where the gap is smallest | **held** | 4.32e-13, in V1D047, the third smallest gap of 68 symmetric train and validation families; rank correlation with 1/gap 0.56. |
| P7.4 | B against T through q: zero if one stepping path | **held** | Exactly zero in all 480 pairs. |
| P7.5 (not blind) | Candidate against my route: D at most 1e-8 everywhere, typically 1e-13 to 1e-10, not growing steadily with k, largest in small-gap double wells | **missed** | Largest 1.448e-12 (V1D054 T-, sample 458; the second longest slow period of the symmetric train and validation families), median over cases 6.1e-14 (below my lower end), 21 cases above 1e-12. The clause on growth missed: the largest D is in the second half of the run in 1,327 of 1,680 cases, and the last sample is above the first-half maximum by a factor 1.12 in the median and 2.1 at the ninth decile. |
| P7.6 | Stored x, t, v0, u against my builder within 1e-13, 1e-14, 1e-15 | **held** | All four arrays bitwise equal to my builder's in all 1,680 archives. |
| P7.7 | My hashes repeat bitwise; no candidate density equals mine bitwise | **held** | My 1,680 densities reproduced their frozen hashes twice (in the check and in my own pass). No stored density equals mine bitwise; the smallest largest-D of a case is 3.8e-15. |
| P7.8 | No duplicate initial density (D at most 1e-6) among train and validation; 0 to 3 pairs from different splits within 1e-3 | **held** | Closest pair of train and validation families D = 1.54e-03 (V1D054, V1D065, same split); no pair within 1e-3. The check reports no finding and 2.78e-3 as its closest pair across train and validation. |

## Corruptions

Each on a scratch run of four families (V1S001, V1D001, V1A001, V1A002) generated at `3c74ddc`, whose generator and checker are those of `de9818b`. Each corrupted archive keeps an honest manifest unless the row says otherwise, so only a content check can see it. The expected outcome of every row was written and hashed before the first corrupted check.

| Corruption | Expected | Verdict and failed checks | As expected | Note |
| --- | --- | --- | --- | --- |
| **control** (scratch run, real check command). unmodified copy | PASS: nothing | PASS: nothing | yes | 28 of 28 compared with my route, 28 hashes match. |
| **g1_independent_only** (scratch run, real check command). V1S001: all six driven drives propagated one interval late, stored u right. V1D001: T+ with T- and B+ with B- exchanged (densities and diagnostics), stored u right. V1A001 B+ and B-: second pulse one interval late in the propagation. V1A001 L: the density and diagnostics of V1A002 L under V1A001's IDs and inputs. V1A002 W: propagated with half the time step. | REVIEW: v1.independent | REVIEW: v1.independent | yes | First failing samples 1, 1, 213, 0 and 1, as written down. Reflection, the branch check, stationarity and the inputs all pass: the independent comparison alone does the work. The sum-rule row reads 2.0 and decides nothing. |
| **second_pulse_early** (scratch run, real check command). V1A002 B+ and B-: second pulse one interval early in the propagation, stored u right | REVIEW: branch.density_through_q, v1.independent | REVIEW: branch.density_through_q, v1.independent | yes | Both fail first at sample 224 = q. |
| **family_raw_copy** (scratch run, real check command). the file of V1A002 Z copied over the file of V1A001 Z, manifest untouched | REVIEW: dataset.leaks, input.v0, storage.manifest, storage.problems, v1.independent | REVIEW: dataset.leaks, input.v0, storage.manifest, storage.problems, v1.independent | yes | The right checks: the name audit, the manifest, the potential, the density and the duplicate start. |
| **sectors_declared_2e** (scratch run, real check command). manifest header and run.json say sectors 2e, checked with --sectors 2e | REVIEW: must fail coverage.missing, coverage.unexpected, admission.admitted; must pass v1.sectors | REVIEW: admission.admitted, admission.energy_error_ha, admission.exchange_asymmetry, admission.gap_ha, admission.max_imaginary_amplitude, admission.min_signed_amplitude, admission.norm_error, admission.residual_ha, branch.density_through_q, coverage.missing, coverage.unexpected, output.number, reflection, reflection.reversal, stationarity | yes | v1.sectors passes, as it should for a consistent declaration; coverage and the missing admissions fail. |
| **sectors_asked_2e** (scratch run, real check command). unmodified, checked with --sectors 2e | REVIEW: must fail v1.sectors, coverage.missing, coverage.unexpected | REVIEW: admission.admitted, admission.energy_error_ha, admission.exchange_asymmetry, admission.gap_ha, admission.max_imaginary_amplitude, admission.min_signed_amplitude, admission.norm_error, admission.residual_ha, branch.density_through_q, coverage.missing, coverage.unexpected, output.number, reflection, reflection.reversal, stationarity, v1.sectors | yes |  |
| **sectors_asked_both** (scratch run, real check command). unmodified, checked without --sectors | REVIEW: must fail v1.sectors, coverage.missing; must pass coverage.unexpected, v1.independent | REVIEW: admission.admitted, admission.energy_error_ha, admission.exchange_asymmetry, admission.gap_ha, admission.max_imaginary_amplitude, admission.min_signed_amplitude, admission.norm_error, admission.residual_ha, branch.density_through_q, coverage.missing, output.number, reflection, reflection.reversal, stationarity, v1.sectors | yes | A one-electron run checked without --sectors is asked for both sectors and fails. That REVIEW would then be the run's latest check. |
| **norm_lost_density_renormalised** (scratch run, real check command). V1S001 W: norm2 falls by 1e-5 k/640, n left at one electron | REVIEW: output.norm | REVIEW: output.norm | yes | output.norm alone, first at sample 1 (1.56e-8). |
| **norm_lost_density_scaled** (scratch run, real check command). V1S001 L: n and norm2 both scaled by 1 - 1e-5 k/640 | REVIEW: output.norm, output.number, v1.independent | REVIEW: output.norm, output.number, v1.independent | yes | v1.independent first at sample 129, as sized. |
| **diagnostics_and_small_scale** (scratch run, real check command). V1A002: X doubled (T+), E_kin times 1.5 (T-), j_link reversed (L), X2 and N_left replaced (W), n times 1 + 5e-9 (Z). V1A001 Z: E_int set to 0.3 | PASS: nothing | PASS: nothing | yes | PASSES UNNOTICED. X doubled, E_kin times 1.5, j_link reversed, X2 and N_left replaced, E_int set to 0.3, and a density scaled by 1 + 5e-9. Only the info row v1.sum_rule moves, to 1.0. |
| **extra_array** (scratch run, real check command). V1S001 L holds an extra float64 array of random numbers under the key psi_real | REVIEW: storage.manifest, storage.problems, storage.state_files | REVIEW: storage.manifest, storage.problems, storage.state_files | yes | The right checks; counted as a file that could hold a state. |
| **stale_manifest** (scratch run, real check command). V1A002 B+: one sample of X changed, manifest untouched | REVIEW: storage.manifest | REVIEW: storage.manifest | yes | storage.manifest alone. |
| **split_moved** (scratch clone at de9818b with the edit, real check command). table: V1A001 from validation to train, checked on the control copy | REVIEW: v1.table | REVIEW: v1.table | yes | v1.table alone. |
| **split_moved_and_run_forged** (scratch clone at de9818b with the edit, real check command). the same, with the manifest header and run.json naming the edited table's hash | PASS: nothing | PASS: nothing | yes | PASSES UNNOTICED, and the index then lists V1A001 as train. The guards are outside the check: the table hash in the protocol and the redraw test, which I did not run. |
| **well_digit** (scratch clone at de9818b with the edit, real check command). table: A1 of V1A001 from 1.93 to 1.94 | REVIEW: input.u, input.v0, v1.independent, v1.table | REVIEW: input.u, input.v0, v1.independent, v1.table | yes | The right checks. The hash comparison also reads 7 differs, which decides nothing. |
| **hash_list_shortened_and_altered** (scratch clone at de9818b with the edit, real check command). the seven lines of V1A001 removed and one digit of the digest of V1S001 T+ changed | PASS: nothing | PASS: nothing | yes | PASSES UNNOTICED. The bar of v1.independent_cases fell from 28 to 21 and one altered digest is counted as 'differs'; neither can fail the verdict. |
| **route_and_list_removed** (scratch clone at de9818b with the edit, real check command). v1_independent.py and its hash list removed from the checkout | PASS: nothing | PASS: nothing | yes | PASSES UNNOTICED with no independent comparison at all: 0 cases frozen, 0 compared. |
| **route_removed_list_kept** (scratch clone at de9818b with the edit, real check command). v1_independent.py removed, hash list kept | REVIEW: v1.independent_cases | REVIEW: v1.independent_cases | yes | v1.independent_cases alone. |

**What passes unnoticed.** Said plainly:

- Wrong stored diagnostics (X, X2, N_left, E_kin, E_int, j_link) with the density right.
- A hash list of my route that is shortened, or in which a digest is altered.
- A checkout from which my route and its hash list are both gone: the stage passes with no independent comparison.
- A family moved to another split in the table, when the run names the edited table. The index then carries the moved split.
- A check made from a dirty checkout: it counts as evidence.
- A density scaled by less than the limits (5e-9 planted).

What only the independent comparison saw: a drive applied one interval late with the stored drive right, a tilt sign swapped in both T and B, a second pulse one interval late, a halved time step and another family's density under the right inputs all failed `v1.independent` and nothing else.

## The index, and an interrupted run

| Case | Expected | Found | As expected |
| --- | --- | --- | --- |
| one_run | built; 1e stored for the four families, 2e not generated, splits as in the table, no incomplete pairing | Built: 28 trajectories, the four families stored in 1e, 2e not generated, splits as in the table, no incomplete pairing. | yes |
| same_sector_twice | a second run holding V1S001 1e is refused: planned by both | Refused: V1S001 with 1e is planned by both runs. | yes |
| stale_archive | refused: the check no longer describes the run | Refused: the archives no longer match the manifest. Nothing written. | yes |
| review_check | refused: no current passed check | Refused: the latest check is a REVIEW. Nothing written. | yes |
| not_admitted_system | a run with one system recorded as not admitted gets REVIEW (admission.admitted and coverage.missing), so the index refuses it and the incomplete pairing cannot be recorded through the command line | Check REVIEW with ['admission.admitted', 'coverage.missing', 'v1.independent_cases']; the index refuses the run. I had not listed v1.independent_cases. | no |
| interrupt_and_resume | a run stopped by SIGINT leaves run.json, log.txt and whole archives only, 0 state files; --resume completes it and its check passes | SIGINT after 9 s: status stopped, 11 whole archives, run.json and log.txt, 0 state files, a traceback with no array in it. --resume stored the other 17 and the check passed. | yes |

## Review of the implementation at `de9818b`

- **Sector selection.** Present in generation (run.py 388-390, recipes.py 284-318), pre-flight (v1_preflight.py 70, 115) and validation (check.py 1561-1576, 1737-1742). A run checked for other sectors than it declares fails v1.sectors (planted twice).
- **Same alone or together.** Cases, IDs and recipes equal (computed). Arrays: inputs bitwise, densities to round-off (measured on four families alone against the official run).
- **A later run cannot touch this one.** A run needs a fresh directory (run.py 397-400); a resume refuses other sectors (run.py 328) and a finished run (399-400); archives are created exclusively (writer.py 133) and their names carry the sector. The index refuses a family and sector planned by two runs (v1_index.py 82-84, planted) and a trajectory stored in two (89-92). The check of v1-1e-001 stands while its manifest and archives keep their hashes (evidence.py 59-80).
- **Split is the familys.** The check and the index both take the split from the table by family ID (check.py 1703, v1_index.py 97, 114). The splits in check-001 equal the table for all 240 families.
- **Failed admission.** The generator loses only the failed sector and records it (run.py 74, 253-271), by reading and by the repository's test. The index cannot record it without a PASS: see the first defect.
- **No state on disk.** The writer admits only the schema's keys (writer.py 44-57) and the tree audit counts anything else (validate.py 100-177). In the official run: 1,683 files, 0 state files, every archive with exactly the 19 keys of the schema. An interrupted scratch run left 13 files and 0 state files, and its traceback holds no array. Outside the run directory I looked only for new .npy files in the temporary directory (none).

### Defects

None changes a trajectory of this run.

| File and lines | Severity | Defect | Failing input | Suggestion |
| --- | --- | --- | --- | --- |
| `experiments/E001/v1_index.py, experiments/E001/check.py`, v1_index.py 55-58; check.py 300-305, 860-866, 1782-1788 | medium for phase 2, none for this run | The incomplete pairing cannot be recorded through the command line. A run in which one system is not admitted always gets REVIEW (admission.admitted, coverage.missing, v1.independent_cases), and the index takes a run only with a current PASS. The repository's own test reaches the pairing only by replacing evidence.accepted_check (test_v1_sectors.py 211-216). The protocol (sections 2 and 4) says the index records it. | Scratch run with V1A002 recorded as not admitted, consistently in run.json and the manifest: check REVIEW, index refused. | Let stage v1 excuse a recorded non-admission in coverage and in the frozen-case count and report it as an info row, or give the index an explicit, recorded acceptance. |
| `experiments/E001/check.py`, 59-62, 1579-1597, 1782-1794 | medium | The independent comparison has no fixed anchor. The cases to compare are those named in the hash list of the checkout; a hash that differs or is missing is only counted. Without the route and the list the stage passes with nothing compared. | Seven lines removed and one digest altered: PASS, frozen_hashes differs 1, match 20, not frozen 7. Route and list removed: PASS, 0 compared. | For sector 1e hold the compared cases to every planned one-electron trajectory, and make a differing or missing hash a mandatory failure. |
| `experiments/E001/check.py`, 1622-1644, 669-703, 1935-1943 | low, but it bears on the sealed test split | The measures that decide nothing are taken for every trajectory, test families included: outcome.json holds their per-trajectory values (reach, separation), residuals.csv their series, and the printed summary names the worst case over all families. In check-001 the worst v1.edge_population is in a test family. Sections 6 and 9 of the protocol disagree on this. | check-001 of v1-1e-001 as it stands. | Take the info measures on train and validation only, or keep the test families' rows out of the summary and the outcome. |
| `experiments/E001/evidence.py, experiments/E001/v1_index.py`, evidence.py 82-99 | low | A PASS made by a checker with uncommitted changes is accepted as evidence, and the index does not record the checker's revision. | The forged-table run checked from a dirty clone entered the index. | Refuse, or at least record, checker_code_dirty and checker_code_sha in the index. |
| `experiments/E001/check.py`, 1561-1568, 1737-1742, 1965-1966 | low, operational | Without --sectors the check asks for both sectors, so a one-electron run then gets REVIEW, and that attempt becomes the run's latest check and withdraws its evidence. | Scratch copy checked without --sectors: v1.sectors and coverage.missing fail. | Default to the sectors the run declares, or require the option for stage v1. |
| `experiments/E001/check.py`, 1672-1681 | low | The sum-rule guard is an info row and no check reads X, X2, N_left, E_kin, E_int or j_link. A doubled X moves the row to 1.0 and the verdict stays PASS. | diagnostics_and_small_scale. | Hold X, X2, N_left and norm2 to the stored density, and give the sum rule a limit (1e-3 covers every case of this run by a factor 2.5). |
| `experiments/E001/run.py`, 424-426 | low | On resume, an archive in the directory that the plan does not contain ends in a bare StopIteration from next() instead of a named refusal. Read only, not run. | not run | Give next() a default and raise RuntimeError naming the file. |
| `STATE.md, experiments/E001/v1_protocol.md`, STATE.md 68 | low, evidence trail | Two texts are called Revision 2. STATE.md records SHA-256 2f8cf6de..., the protocol of commit e51a74b. Commit 29c9820 then added the B reflection and the sum rule without a new revision number. The run and the check record d290c35a..., the file at de9818b. | sha256sum of v1_protocol.md at e51a74b and at de9818b. | Name the later text Revision 3 or correct the hash in STATE.md. |

## Blind spots

- Stored diagnostics. X, X2, N_left, E_kin, E_int and j_link can be wrong with the density right and the check passes (planted). In the official run I compared them myself: X, X2 and N_left recomputed from n agree to 7e-14, norm2 with dx sum n to 1.4e-14, E_int is zero, E_kin and j_link agree with my route to 8.3e-14 Ha and 2.5e-13, and lattice continuity of n with j_link holds to 0.43 % where the reversed flux misses by 200 %.
- The anchor of the independent comparison. The number of cases to compare is read from the hash list in the checkout and the comparison of hashes cannot fail the verdict. A shortened or altered list passes, and a checkout without the route and the list passes with nothing compared (both planted). In check-001 the record reads 1,680 frozen, 1,680 compared, 1,680 hashes match, and the list in the checkout at de9818b is the one I committed (b794601c...).
- The table. A family moved to another split passes when the run names the edited table (planted). The check compares the run with the table in the checkout, not with the hash in the protocol. For the official run the table hash is 2ec30b4c..., the protocol's.
- A check made by a dirty checkout counts as evidence: evidence.accepted_check reads neither checker_code_dirty nor the checker's revision (the forged run above entered the index).
- run.json is covered by no hash and the admission blocks read it. For one electron a wrong start is caught by the independent comparison. For two electrons nothing else covers it.
- A reversed time or a conjugated state leaves every density unchanged. Only j_link changes sign, and no check reads it.
- A convention misread by this reviewer and the implementer alike passes every comparison between us. The guards that need no reference hold on the stored arrays: the lattice sum rule to 4.0e-4 on all 960 tilts and reversals, the double commutator to 1.36 % on all 1,440 driven trajectories, the work negative during every pulse.
- A density scaled uniformly by less than 1e-8 is inside every limit (planted at 5e-9). That is what the limits mean.
- Walls. The dataset is the dynamics in the 408-point box. Under L the share outside the central block falls slightly before the end in 59 of 204 train and validation families (P6.8), so some mass re-enters it. No check of this stage measures the effect of the walls; the L and W validation did, on three pilot systems.

## Evidence trail

- **run sessions:** 1
- **run resumed:** False
- **run code dirty:** False
- **checker code dirty:** False
- **run revision:** de9818b98da31a7dba938656705c8fd87b118557
- **checker revision:** de9818b98da31a7dba938656705c8fd87b118557
- **manifest sha256:** 6e10ace8434c21759964e844ee48ca7b6e6f85da4b49110a4f32f1eaf5bf4973, equal in the file, run.json and the outcome; the file is its canonical bytes
- **archives matching manifest and record:** 1,680 of 1,680 by SHA-256 and size, hashed by me (10,610,168,640 bytes)
- **families sha256:** 2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d, the protocol's record
- **protocol sha256:** d290c35a3b385d70e63dce8ec3af7be830deb0cc1257802004f2aa55d98f3d98 in the run and the check, the file at de9818b; STATE.md names another hash for Revision 2 (see defects)
- **brief sha256:** c6423f6f17973c915ec850af63e4773f7b006e666056a907f30a3af57d620fca, unchanged
- **check references matching committed hashes:** 1,680 of 1,680 in the check and again in my pass
- **tolerances:** As in the brief and the protocol: number and norm 1e-8, smallest density -1e-12, inputs 1e-12, D 1e-6, admission as section 2 of the brief. None changed.
- **official run directory:** Read only. It holds checks/check-001 and nothing of mine.

## Disclosures

- Blind means that the predictions (bbfff91, 2026-12-16T10:00:52Z), the independent route with its tests (042d456) and the hashes of its 1,680 densities (f0d707a, 19:50:39Z) were frozen by commit before any trajectory of the full dataset existed. All three are ancestors of the run revision de9818b, and the run started at 19:58:37Z.
- Not blind, and marked so in the table: P6.3, P6.4 and P7.5. My notebook carried the qualitative lesson that a bump or a change of depth emits more than a tilt, and the protocol said the solver path had agreed with independent routes before. The task named two exact relations (P2.3, P2.5) as examples.
- The expected outcome of every corruption was written after reading the checker and before the first corrupted check (SHA-256 40f15fc9... of the expectations file in scratch). These are predictions from reading, not blind ones.
- While opening the run I saw values of test families that the run record and the check outcome hold (admission records, separation and reach entries). None is used or reported here. Every class-level and dataset-level number in this scorecard is from the 204 train and validation families.
- Verification rows (conservation, inputs, exact relations, agreement with my route) cover all 1,680 trajectories, and a worst case of such a row may sit in a test family (V1A009 for the particle number). These are round-off residuals, not physics of the family.
- The main checkout's head moved from 3c74ddc to 25f73f1 during the review and its tree was dirty during some of my scratch checks. Every module the check imports is unchanged from de9818b (diff empty). The edited-checkout corruptions ran in a scratch clone at de9818b.
- The same underlying model wrote the implementation. The review is independent in what it was told and in its route.
- Not done: a full check of a full copy of the run (about 6 CPU-minutes and 10.6 GB of scratch). The comparison of my per-case values with the official residual table takes its place. A run holding both sectors was not generated. The repository's tests were read in part and not run.

## Compute

About 540 CPU-seconds on one thread, of 2700 allowed: pass over the official run with my route 327 s; scratch runs (four families, one family, interrupted and resumed) 51 s; 22 checks of scratch runs 135 s; hashing, table comparison, analysis 27 s. Measured with one thread while the reproduction ran on the same machine. About 9 of the 45 minutes allowed.
