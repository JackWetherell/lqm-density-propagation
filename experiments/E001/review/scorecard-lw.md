# E001 · L and W on the production box · reviewer's scorecard

**Reviewer** `claude-numerics` · **Run** `lw-001` · **Check** `check-001` · **Measured and checked at** `6a9aad6a316bab358134be3330c6ae1793c26f7c` · **Protocol** Revision 1 (`d8cd0bc7…ece9805`) · written 15 December 2026 UTC

## Recommendation

**Pass**, for the run, its check and the numbers of the report. This is a recommendation; acceptance is Jack's. It is about whether the evidence can be relied on, not about whether the box should be accepted.

What can be relied on:

- **The 36 trajectories.** Every stored density agrees with my independent route to 2.0e-13 at every sample (limit 1e-6). The stored grids, potentials and drives equal mine exactly, in all 36 archives.
- **The check.** I planted 22 corruptions on copies of the run. Each of the 19 sized above a limit failed exactly the checks I had written down before running it, and the 3 sized below a limit passed. The unmodified control reproduced all 31 records of the official outcome value for value, and one corruption run through the command gave the same failure as in process.
- **The report's numbers.** From the stored densities, with my own code, I recomputed 330 numbers of the check's outcome (none differs), 53,844 rows of its table (all agree to the ten digits printed) and 330 numbers of a report I generated (329 agree; the other is which of three tied systems is named).
- **The answer of the rule.** Not accepted for L: D is first above 1e-4 at sample 410 (20.50 a.u., S3.2e), the last sample inside is 409 (20.45 a.u.), and D reaches 1.004e-3. Not accepted for W: first above at sample 467 (23.35 a.u., D3.2e), last inside 466 (23.30 a.u.), D reaches 1.749e-4. My sealed measures, computed from my own densities before the run existed, give the same samples and the same values to 5e-14.
- **The comparison box.** Measured directly against walls at ±108.9 bohr, the ±80.9 bohr run is within 1.5e-6 under L and 7.1e-8 under W on the production grid, for the whole 32 a.u. and all six systems. No crossing sample changes when the rule is read against the larger box.

What should be fixed before this code is used again, none of which touches this run: the five defects below. The one that matters is that `lw.independent_cases` would pass with a single case compared.

## The rule, recomputed from the stored densities

| Drive | System | Largest D | at sample | First above 1e-6 (a.u.) | First above 1e-4 (a.u.) | Against ±108.9: largest D | first above 1e-4 (a.u.) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L | S3.1e | 5.618e-4 | 636 | 13.40 | 21.00 | 5.618e-4 | 21.00 |
| L | S3.2e | 1.004e-3 | 636 | 12.95 | 20.50 | 1.004e-3 | 20.50 |
| L | D3.1e | 3.308e-4 | 635 | 14.70 | 21.40 | 3.308e-4 | 21.40 |
| L | D3.2e | 4.560e-4 | 635 | 14.05 | 21.40 | 4.561e-4 | 21.40 |
| L | A3.1e | 9.955e-5 | 640 | 16.60 | never | 9.955e-5 | never |
| L | A3.2e | 3.586e-4 | 631 | 15.25 | 21.80 | 3.585e-4 | 21.80 |
| W | S3.1e | 4.940e-5 | 636 | 20.95 | never | 4.940e-5 | never |
| W | S3.2e | 1.127e-4 | 636 | 19.55 | 31.70 | 1.127e-4 | 31.70 |
| W | D3.1e | 1.350e-4 | 509 | 16.90 | 23.60 | 1.350e-4 | 23.60 |
| W | D3.2e | 1.382e-4 | 640 | 16.45 | 23.35 | 1.382e-4 | 23.35 |
| W | A3.1e | 1.712e-4 | 640 | 17.00 | 24.95 | 1.713e-4 | 24.95 |
| W | A3.2e | 1.749e-4 | 632 | 16.70 | 24.25 | 1.749e-4 | 24.25 |

The report states "agrees through" 20.45 a.u. for L and 23.30 a.u. for W. Both are the last sample inside the level (409 and 466), one sample before the first above it (410 and 467). I checked the function behind it on made-up series as well: never exceeded gives sample 640, exceeded at sample 0 gives no sample, and a value exactly at the level is inside.

## The comparison box, measured directly

This is my own diagnostic, outside the protocol. The larger box has 1,088 points and walls at ±108.9 bohr, computed with my independent route for L and W on all three sentinels in both sectors. By the lattice speed limit, nothing shed within ±12.9 bohr can be back inside ±40.9 bohr before 32.8 a.u. The stored densities of `lw-001` are compared with it.

| Drive | System | ±80.9 against ±108.9, central 408 points: largest | at sample | central 128 points: largest | Allowance of the protocol | ±40.9 against ±108.9: largest D | first above 1e-6 (a.u.) | first above 1e-4 (a.u.) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L | S3.1e | 1.04e-6 | 640 | 3.49e-7 | 1.40e-3 | 5.618e-4 | 13.40 | 21.00 |
| L | S3.2e | 1.52e-6 | 640 | 4.38e-7 | 1.37e-3 | 1.004e-3 | 12.95 | 20.50 |
| L | D3.1e | 8.95e-7 | 640 | 6.16e-7 | 9.43e-4 | 3.308e-4 | 14.70 | 21.40 |
| L | D3.2e | 1.04e-6 | 639 | 6.39e-7 | 1.02e-3 | 4.561e-4 | 14.05 | 21.40 |
| L | A3.1e | 1.22e-7 | 639 | 9.33e-8 | 3.03e-4 | 9.955e-5 | 16.60 | never |
| L | A3.2e | 5.54e-7 | 640 | 3.37e-7 | 6.94e-4 | 3.585e-4 | 15.25 | 21.80 |
| W | S3.1e | 1.12e-9 | 640 | 7.44e-12 | 3.79e-5 | 4.940e-5 | 20.95 | never |
| W | S3.2e | 2.13e-9 | 640 | 1.71e-11 | 3.46e-5 | 1.127e-4 | 19.55 | 31.70 |
| W | D3.1e | 5.34e-8 | 640 | 6.45e-9 | 4.19e-4 | 1.350e-4 | 16.90 | 23.60 |
| W | D3.2e | 7.15e-8 | 640 | 8.07e-9 | 4.12e-4 | 1.382e-4 | 16.45 | 23.35 |
| W | A3.1e | 5.40e-8 | 640 | 7.59e-9 | 3.58e-4 | 1.713e-4 | 17.00 | 24.95 |
| W | A3.2e | 6.88e-8 | 640 | 6.22e-9 | 3.38e-4 | 1.749e-4 | 16.70 | 24.25 |

- The ±80.9 bohr run is at most 1.52e-6 (L, S3.2e) and 7.15e-8 (W, D3.2e) from the larger box on the central 408 points, and 6.39e-7 and 8.07e-9 on the central 128. Every largest value falls in the last 0.1 a.u. of the run.
- Replacing the ±80.9 bohr run by the larger box changes D(g408, ·) by at most 1.08e-7 at any sample. All 24 first samples above 1e-6 and 1e-4 are the same, and so is the answer of the rule for both drives.
- The allowance of the protocol is 900 to 34,000 times what the walls of the ±80.9 bohr box actually do on the production grid. It was bound to exceed the level (prediction P8c) and says nothing against the comparison.
- For one electron I also have walls at ±160.9 bohr (1,608 points, sealed before the run). The two larger boxes give the same error of the ±80.9 bohr run to 8e-6 of its value, so 1,088 points are enough.
- Cost: 134 to 181 CPU-seconds per two-electron trajectory on a loaded machine, peak 2.46 GiB. All six two-electron cases were computed; nothing is left.

## Predictions

32 held, 4 missed, 5 not testable, of 41, from `lw_predictions.md` (sections 2 to 6). A range counts as missed when any system falls outside it. Section 7 is scored under corruptions.

The pattern is the one of the box study, milder. The exact relations, the causality, both verdicts, the crossing ranges, the allowance and the pick of the largest system held. The four misses are sizes or orderings set by the fast tail of the emitted spectrum:

- **P3c.** I placed the first crossing of 1e-4 in one of two windows, 22 to 26 or 29 to 32 a.u. Under L it came at 20.50 a.u., inside my range of 20 to 31.5 but 1.5 a.u. before the earlier window. All five systems that cross under L do so between 20.50 and 21.80 a.u., so that window was late for every one of them.
- **P6a.** The mass beyond ±40.9 bohr under L is 2.64e-6 for A3 with one electron, below my range of 1e-5 to 3e-4. Its right-well population is 12 %, as I had it, but the bump sits where that lobe is thin: the density under the bump is 0.13 of D3's, not the 0.24 the populations suggest.
- **P7b.** D3 with one electron is 3.04 times below the largest system under L, where I wrote within a factor 3.
- **P7e.** My single pick under W was D3 with two electrons. A3 with two electrons is the largest; D3 with two electrons is the first to cross.

| ID | Prediction | Verdict | Found |
| --- | --- | --- | --- |
| E1 | D between the boxes at sample 0 at round-off (candidate at most 1e-8, my route at most 1e-10) | held | Stored: at most 4.64e-14 over 18 pairs. My route: 1.3e-13. |
| E2 | Undriven runs stay at most 1e-8 from their first sample and between the boxes | held | Own first sample: at most 1.58e-13. Between the boxes: at most 4.64e-14. |
| E3 | Restricted distances are nested, 128 to 168 to 208 to 408 points to D | held | 0 violations in 18 pairs, 641 samples and four steps of the chain. |
| E4 | D minus the restricted distance on 408 points equals the outside mass over 2N | held | Largest residual 8.13e-20, with the points at +-40.9 bohr counted as outside. |
| E5 | D is at least the outside mass over N, less the number slack | held | 0 violations. |
| E6 | Triangle inequality between a stored density, mine and the other box | held | 0 violations. |
| E7 | Sample 0 of the Z, L and W runs of one system and box is one ground state | held | Largest distance between them 0.00e+00: identical. |
| E8 | Causality: D at most 1e-9 through sample 112 and D on 128 points at most 1e-9 through sample 224 | held | 4.65e-14 through sample 112 and 3.00e-13 through sample 224. |
| E9 | D3 stays mirror symmetric under W and Z to 1e-9, and L breaks it | held | Asymmetry at most 8.11e-14 under W and Z, at least 1.43e-02 under L. |
| E10 | The work is negative at samples 1 to 20 of every driven run | held | Negative in all 24 driven runs, from the stored densities and drives alone. |
| E11 | First driven sample obeys the lattice double commutator within 2 % (one electron) and 10 % (two) | held | Largest miss 1.15 % for one electron and 1.19 % for two, 12 runs each. |
| F | Floors: number and norm error at most 1e-10, smallest density not negative, lw.independent at most 1e-7 | held | Number 6.04e-13, norm 3.16e-13, smallest density 4.95e-40, largest D against my route 2.02e-13 (A3.2e.g808.L, sample 443). |
| P1 | L is not accepted; largest D 3e-4, range 6e-5 to 1.5e-3 | held | Not accepted. Largest D 1.004e-03 (S3.2e, sample 636). |
| P2 | W is not accepted, by less; largest D 2.5e-4, set by D3 or A3, range 5e-5 to 1e-3 | held | Not accepted. Largest D 1.749e-04 (A3.2e, sample 632). |
| P3a | No system exceeds 1e-4 before 16 a.u. (sample 320) | held | Largest D before sample 320 is 7.47e-06. |
| P3b | A first sample above 1e-4 lies between 20 and 31.5 a.u. for the limiting system | held | L: 20.50 a.u. (S3.2e). W: 23.35 a.u. (D3.2e). |
| P3c | That crossing falls while the second lobe returns (22 to 26 a.u.) or the first (29 to 32 a.u.) | missed | W at 23.35 a.u. is in the first window. L at 20.50 a.u. is in neither: 1.5 a.u. before the earlier one. |
| P4 | First sample above 1e-6: 8 to 20 a.u. under L and for D3 and A3 under W, 14 to 24 a.u. for S3 under W | held | L: 12.95 a.u. to 16.60 a.u. W on D3 and A3: 16.45 a.u. to 17.00 a.u. W on S3: 19.55 a.u. and 20.95 a.u. |
| P5 | The largest D of the limiting system of each drive is reached in the last 4 a.u. (samples 560 to 640) | held | Samples 636 (L, S3.2e), 632 (W, A3.2e, the largest) and 640 (W, D3.2e, the first to cross). |
| P6a | Largest mass beyond +-40.9 bohr under L, per system: 1e-5 to 3e-4 | missed | 2.64e-06 for A3.1e, below the range. The other five: 2.18e-05 to 2.30e-04. |
| P6b | The same under W: 2e-6 to 2e-4 | held | 5.63e-06 to 9.03e-05. |
| P6c | It is reached at or within 2 a.u. of the last sample | held | All twelve at sample 640. |
| P7a | Largest under L: S3 with two electrons | held | S3.2e, 1.004e-03. |
| P7b | S3 and D3 with one electron, D3 and A3 with two, within a factor 3 of it | missed | Ratios 1.79 to 3.04. D3.1e is 3.04 times below. |
| P7c | A3 with one electron the smallest under L | held | A3.1e, 9.955e-05. |
| P7d | Largest under W is D3 or A3, and S3 is the smallest in both sectors | held | Largest A3.2e (1.749e-04). S3: 4.94e-05 and 1.13e-04. |
| P7e | Single pick under W: D3 with two electrons | missed | A3.2e is the largest (1.749e-04); D3.2e reaches 1.382e-04 and is the first to cross. |
| P8a | Allowance for 408 points under L about 1.5e-3, range 2e-4 to 5e-3 | held | 1.401e-03 (S3.1e, mass 4.90e-07). |
| P8b | The same under W about 8e-4 for the largest system, range 1e-4 to 3e-3 | held | 4.186e-04 (D3.1e, mass 4.38e-08). |
| P8c | D plus the allowance is above 1e-4 for both drives | held | 2.377e-03 under L and 5.537e-04 under W. |
| P8d | Allowance for 128 points: 2e-5 to 6e-4 under L, 2e-6 to 1e-4 under W | held | 9.17e-05 under L and 5.86e-06 under W. |
| P9 | Largest D between a driven density and its own first sample: 2e-3 to 6e-2 | held | 7.19e-03 to 2.03e-02 over the twelve. |
| P10 | Every mandatory check passes with two orders to spare, lw.independent at most 1e-7 | held | PASS. lw.initial 4.64e-14, lw.undriven 4.64e-14, stationarity 1.58e-13, number 6.31e-13, lw.independent 2.02e-13. |
| P11a | At the largest D of the limiting system under L, at least 0.3 of it is on the central 128 points | held | 0.86. |
| P11b | Before 16 a.u. the distance on the central 128 points stays at most 1e-6 | held | Largest value before sample 320 is 9.79e-07: held by 2 %. |
| sec5 | The error of the +-80.9 bohr box inside +-40.9 bohr is 1e-7 to 3e-6 | held | Against walls at +-108.9 bohr, on the central 408 points: 1.22e-07 to 1.52e-06 under L, 1.12e-09 to 7.15e-08 under W. Held at the upper end; under W it is below my lower end. |
| sec3 | Populations per wavenumber of section 3 (the mechanism table) | not testable | No stored quantity or plantable data fault tests it. The totals agree within a factor 2 with the mass beyond +-12.9 bohr at 32 a.u. |
| sec6a | Section 6: a central block misaligned in the comparison is seen by lw.initial | not testable | No stored quantity or plantable data fault tests it. The comparison code refuses grids that are not nested, so the fault cannot be planted in data. |
| sec6b | Section 6: an unconverged ground state of one box is seen by four checks | not testable | No stored quantity or plantable data fault tests it. Not planted. |
| sec6c | Section 6: a wrong N in the divisor of D is seen by nothing | not testable | No stored quantity or plantable data fault tests it. A fault of the code, not of the data. By reading and by recomputation the divisor is 2N in both sectors. |
| sec6d | Section 6: a convention shared by the recipe and my builder is seen by nothing | not testable | No stored quantity or plantable data fault tests it. By construction. The two reference-free guards (E10, E11) hold on the stored arrays. |

One correction to my own part 1. In section 5 of the predictions and in my return I called the constant of the allowance sound but not tight. That was a misreading. 2 √(M/N) bounds the change of D when the reference is replaced, which is twice a restricted distance, and √(M/N) is the leading bound on that distance for one electron and for two. The constant is right. The allowance is loose for the other reasons I gave: what it counts and where it puts it.

## The solver workaround

I agree with the claim, and could not break it.

- **The fault is real.** On a 24-point two-electron system, iDEA's own step with a row that ends in exact zeros raises `ValueError: operands could not be broadcast together with shapes (1,576) (1,573)`.
- **The Hamiltonian is the drive's, bit for bit.** Built the way `propagate_step` builds it, with the row from `idea_safe_rows`, every entry equals the static Hamiltonian plus u_i + u_j from the untouched row (0 entries differ).
- **The value at the last point does nothing.** The propagated state is bitwise the same with 5e-324, 1e-300 or 1e-20 there, and moves by 9e-13 with 1e-8, so the comparison can see a change.
- **On the real grids** the workaround touches 20 rows at the last column in 10 of the 12 two-electron driven cases (not W on g408 for S3 and A3, where the last point is not zero). The sum u_i + u_j changes at up to 1,203 entries, by at most 1e-323, and none survives the addition to a diagonal whose smallest entry is 45.4 hartree: the driven diagonal is bitwise equal in all 12.
- **The adapter with the workaround** agrees with my dense subspace route, fed the untouched drive, to 1e-14 on that small system.
- **The stored drive is the recipe's.** It equals my own drive exactly in 36 of 36 archives. Mine is zero at the last point wherever the workaround applies, so 5e-324 was not stored.
- The claim rests on the diagonal being far from zero. That holds for any grid of this project (2/dx² is 50 hartree).

## Corruptions

"Expected" is section 7 of the predictions, frozen before the implementation existed. After reading the checker and before running any check I wrote and hashed which checks I then expected to fail; all 29 of 29 outcomes match that. Against the frozen text one misses: a removed trajectory fails every check that needs it, not coverage alone.

| Corruption | Expected (frozen) | Mandatory checks that failed | As expected |
| --- | --- | --- | --- |
| K0-control | nothing; row for row the official outcome | none | yes |
| K1-drive-late-stored-u | recipe equality alone (lw.independent too if it compares u) | input.u | yes |
| K10-large-box-is-the-small-one | lw.independent on the g808 case alone, first failing where the boxes depart; the measured D reads zero and the rule accepts for that system | lw.independent | yes |
| K10b-all-W-large-boxes-are-small | not in section 7; added for the reader | lw.independent | yes |
| K10c-K10-with-stale-manifest | a rewritten archive also fails any hash or manifest row | storage.manifest, lw.independent | yes |
| K11a-trajectory-removed | coverage alone | output.number, lw.independent, lw.initial, coverage.missing | no |
| K11b-37th-trajectory | coverage alone | coverage.unexpected | yes |
| K12-state-like-file | storage audit alone | storage.state_files, storage.problems | yes |
| K13-negative-density | smallest density alone | output.min_density | yes |
| K14-v0-2e-12 | recipe equality alone | input.v0 | yes |
| K14m-v0-0.5e-12 | nothing | none | yes |
| K15-second-revision | one source revision alone | provenance.revisions | yes |
| K16-small-box-is-the-central-block-of-the-large | section 6 of the predictions: number check yes (M_out missing), lw.independent yes, rule reads M_out/(2N), too small | output.number, lw.independent | yes |
| K17-K10-with-only-the-one-electron-cases-frozen | section 6: a fault that leaves the particle number alone is seen by lw.independent only; for a case I do not freeze it is seen by nothing | none | yes |
| K2-density-one-interval-late | lw.independent alone, first at sample 1, D there 5e-5 to 2e-4 | lw.independent | yes |
| K3-sign-of-W | lw.independent alone, first at sample 1 | lw.independent | yes |
| K4-amplitude-1pc | lw.independent alone (D about 1 % of the response, 1e-5 to 1e-3) | lw.independent | yes |
| K5-number-loss | particle number alone | output.number | yes |
| K5m-number-loss-below | nothing | none | yes |
| K6-pair-move-2e-6 | lw.independent alone | lw.independent | yes |
| K6m-pair-move-0.5e-6 | nothing | none | yes |
| K7-initial-opposite | lw.initial alone | lw.initial | yes |
| K8-undriven-opposite | lw.undriven alone | lw.undriven | yes |
| K9-undriven-one-box | Z stationarity, lw.undriven and lw.independent together | stationarity, lw.independent, lw.undriven | yes |
| K10-large-box-is-the-small-one (full check through the command) | lw.independent on the g808 case alone, first failing where the boxes depart; the measured D reads zero and the rule accepts for that system | lw.independent | yes |
| R1-table-edited (report reader) | one lw.distance value changed in residuals.csv, outcome untouched: the table condition is NOT MET and the rule is not read from the edited table | report: the table is not the file the check hashed | yes |
| R2-table-and-recorded-hash-edited (report reader) | W distances scaled below the level in residuals.csv and residuals_sha256 and residual rows updated in outcome.json: NOT caught, the report says W ACCEPTED (nothing signs outcome.json; the clean-clone reproduction is the guard) | none | yes |
| R3-series-not-whole (report reader) | one lw.distance row of S3.2e L removed, hash and row count updated: L is NOT RUN (a frame is absent) and the coverage condition is NOT MET | report: lw.distance has 7,691 rows where the check recorded 7,692 | yes |
| R4-rounding-at-the-level (report reader) | a distance of 1.00000000004e-4 is printed as 1.000000000e-04 and read back as inside the level: the report's rule accepts where the check's own crossing says exceeded (defect, not caught) | none | yes |

Sizes that decided: K2 first fails at sample 1 with D 8.26e-5 (predicted 5e-5 to 2e-4), K3 at sample 1, K4 at sample 5 with a largest D of 7.19e-5, K10 at sample 259 with 1.007e-6, where the two boxes first differ by more than 1e-6.

R3 was caught by a guard I had not named: the number of rows the check recorded for `lw.distance`. K17 runs the checker with my list of frozen cases cut to the one-electron ones; with the list as frozen, the same corruption is K10 and is caught.

**Not caught, as expected:**

- The three mates sized below a limit (K5m, K6m, K14m).
- **K17.** With only the one-electron cases frozen, a ±80.9 bohr density that is the ±40.9 bohr one extended with zeros passes every mandatory check, and its D reads zero. This is defect 1.
- **R2.** A table edited together with the hash recorded for it is read as genuine, and the report then gives W as accepted. Nothing signs `outcome.json`. The clean-clone reproduction is the guard.
- **R4.** A distance of 1.00000000004e-4 is printed as 1.000000000e-04 and read back as inside the level. This is defect 3.

**Caught by the check, yet the report still prints the rule's answer (K10b):** with all six ±80.9 bohr densities under W replaced, `lw.independent` fails and the conditions say so, and the report gives W as "accepted: D stays within 10⁻⁴ at every sample, with a largest value of 0 (S3.1e at 0.00 a.u.)". This is defect 2.

## Defects

None affects `lw-001`, its check or the numbers of its report.

1. **`experiments/E001/check.py`, lines 1485-1488** (medium for a later run, none for this one). lw.independent_cases is held to at least 1 compared case, not to the cases the reviewer froze (36 lines in review/lw_independent_outputs.sha256) or to the 36 the stage plans.
   - Failing input: lw_independent.CASES cut to its 18 one-electron cases, and the stored density of S3.2e.g808.L replaced by the zero-extended density of S3.2e.g408.L (manifest kept consistent).
   - Observed: verdict PASS, no failed check, lw.independent_cases = 18, frozen hashes all match, D(g408, g808) of S3.2e under L reads 0.0.
   - This run: not affected: 36 of 36 were compared and the report states the count.
2. **`experiments/E001/lw_report.py`, lines 163-216 and 504-510** (low). The rule's answer is read from the table and printed whatever the verdict of the check that wrote the table. The verdict line and the conditions are the only guard.
   - Failing input: The six stored g808 densities under W replaced by the zero-extended g408 densities.
   - Observed: check verdict REVIEW (lw.independent fails), conditions numerical and independent NOT MET, and the report still gives W as ACCEPTED: "accepted: D stays within 10⁻⁴ at every sample, with a largest value of 0 (S3.1e at 0.00 a.u.)".
   - This run: not affected: the check passed.
3. **`experiments/E001/blocks.py and experiments/E001/lw_report.py`, lines blocks.py 275, lw_report.py 105** (low). The table holds ten significant digits and the report takes the rule from the table, so a distance up to 5e-10 (relative) above the level is read as inside it, while the check's own crossing in outcome.json says exceeded.
   - Failing input: A distance of 1.00000000004e-4 at one sample.
   - Observed: printed as 1.000000000e-04; crossing from full precision at sample 1, from the printed value none.
   - This run: not affected: no stored distance comes closer to 1e-4 than 1.8e-05 (relative) or to 1e-6 than 7.8e-05.
4. **`experiments/E001/lw_report.py`, lines 196-205 and 616-620** (wording). "Largest D plus allowance" is the largest sum over systems of a system's own D and its own allowance, printed after the largest allowance of what can be another system. The three numbers in the sentence do not add up.
   - Failing input: lw-001 itself, drive W.
   - Observed: allowance 4.186e-04 (D3.1e), largest D 1.749e-04 (A3.2e), printed sum 5.537e-04 (D3.1e); the two printed terms add to 5.935e-04.
   - This run: no effect on the statement that the sum is above 1e-4.
5. **`experiments/E001/lw_report.py`, lines 146 (one line)** (wording). When several systems first exceed a level at the same sample, one is named as limiting by table order.
   - Failing input: lw-001, drive L, central 168 points, level 1e-6.
   - Observed: D3.1e, D3.2e and S3.2e all cross at sample 319; the report names S3.2e.
   - This run: one label in one row of the restricted table.

The traps I named in part 1 are not defects here. Outside masses are summed by index and include the points at ±40.9 bohr. The probe mass is taken at |x| ≥ r − 1e-9, which keeps the grid point on the radius, and my own by-index sum gives the same masses to 1e-12. The probe samples are 376 and 320, by rounding. The divisor is 2N in both sectors.

## Blind spots

- A reading of the brief shared by the recipe and my drive builder (the centre cR + 0.5, 0.55 as the width w, the sign of W) would pass every comparison. The two guards that need no reference hold on the stored arrays: the work is negative during the pulse in all 24 driven runs, and the first driven sample obeys the lattice double commutator within 1.2 %.
- lw.independent is the only mandatory check that sees a comparison box that is secretly the small one, and lw.independent_cases would pass with a single case compared. In this run all 36 were compared.
- The distance between the boxes, the restricted distances, the masses, the crossings, the allowance and the rule are computed outside the mandatory checks. I recomputed all of them from the stored densities.
- Nothing signs outcome.json. A table edited together with the hash recorded for it is read as genuine, and the allowance, the masses and the wall populations are read from outcome.json alone. The clean-clone reproduction is the guard.
- The report prints the rule's answer even when the check failed. The verdict and the conditions are the guard.
- The spacing and the time step are shared by the candidate and by my route. The study speaks for this lattice, whose speed limit is 5 bohr per a.u.
- Admissions are read from the run record. The independent evidence for the twelve ground states is lw.initial and lw.independent at sample 0.
- The larger box of my own diagnostic comes from my route alone. On the two boxes both codes computed, they agree to 2.0e-13.

## Disclosures

- Blind means that every prediction, the independent route and the hashes of its 36 outputs were frozen by commit (94d542d, 8b36ea8, 86a4bf2, ancestors of the measured revision) before any trajectory of this study existed. The run started at 08:56:38 UTC, six minutes after the last of them.
- My own measures of the study, from my own densities, were sealed unread in scratch before the run. Their hashes are in the message of 86a4bf2 and matched when I opened them in part 2, after recording that the run and its check were unopened.
- Not blind on three statements of the protocol itself: that the two boxes agreed under B+, that L and W put more density at the walls than B+ in the pilot, and that T+ and T- put less.
- I reviewed box-001 earlier and carry four qualitative lessons from it in my notebook, one of them that a narrow bump or a change of depth emits more than a tilt.
- Before opening anything in part 2 the lead told me that the check of lw-001 had passed, that the run was made as the protocol stands, and how the adapter works around a fault of iDEA 1.1.0.
- In part 1 I opened the first 40 lines of conftest.py (fixture sizes, no values) and saw file names in the experiment and review directories.
- The corruption expectations were written and hashed after I had read the checker and before any check of a corrupted copy ran. Section 7 of the predictions, frozen before the implementation existed, is scored beside them.
- All but one corruption were checked by calling the checker's own check() in one process, with my references served from my frozen archives. The official check had recomputed those 36 references and found every hash equal. The unmodified control reproduced all 31 records and the pairs of the official outcome value for value, and one corruption was also run through the command. That full check gave the same failed check and the same first failure as the in-process one.
- The lead was writing lw_notes.md while I worked. It is not under review. In the report I generated I saw its Finding row and the first lines of its estimate paragraph, and I did not check its wording.
- In section 5 of my predictions and in my part-1 return I called the constant of the allowance sound but not tight. That was a misreading: 2 sqrt(M/N) bounds the change of D when the reference is replaced, which is twice the restricted distance, and sqrt(M/N) is the leading bound on that distance for either N. The constant is right.

## Evidence trail

- Run `lw-001`: one session at `6a9aad6`, clean tree, not resumed, one thread. Check `check-001` by the checker at the same revision, clean tree, verdict PASS.
- The protocol and the brief have the hashes the run and the check recorded, and have not changed since the protocol was committed.
- All 36 archives have the hashes of the manifest and of the run record. The table has the hash its check recorded.
- The 36 references the check recomputed have the hashes I committed before the run.
- The limits in the checker are those of section 4 of the protocol: 1e-6 for D, 1e-8 for number and norm, -1e-12 for the density, 1e-12 for the inputs.
- My three freezes (94d542d, 8b36ea8, 86a4bf2) are ancestors of the measured revision, and my six frozen files are unchanged in it.

## Ran and read

- **Ran:** my recomputation from the stored archives; the report generator into scratch; the larger box for 12 cases; the checker's `check()` 24 times in one process (a control, 22 corrupted copies and one with the list of frozen cases cut) and once through the command; the report's functions on doctored copies of the official check; iDEA's own step construction on a small system and the driven diagonals of the 12 two-electron cases.
- **Read, not run:** `run.py`, `recipes.py`, `box.py`, `solver_idea.py`, `check.py` (the L and W stage and what it calls), `lw_report.py`, `blocks.py`, `evidence.py`, and the names and one function of the lead's tests. I did not run the lead's test suite.
- **Not reviewed:** `lw_notes.md` and the interpretation it holds, beyond the two places named under Disclosures.
- Compute, CPU as measured on a loaded machine: 954 s for the larger box, 888 s for the full check, about 95 s for everything else.
