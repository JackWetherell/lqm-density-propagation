# Review of the revised reader of the E001 box study · readout revision 2

**Reviewer:** claude-numerics, independent numerical reviewer · **Written:** 15 December 2026 UTC
**Reviewed:** commit `9eca23e` on `claude/e001-box` after a delta review at `c7bb580` and a confirmation, first pass at `34863c8` (full SHA in the JSON beside this file), reading `box-001` at `45ba4d9` and its `check-001`
**Files reviewed:** `box_readout.py`, `box_report.py`, `compare_runs.py`, `box.py`, the digest line of `check.py`, `test_box_report.py`, `test_compare_runs.py`

## Recommendation at `9eca23e`: pass with reservations

Updated on 15 December 2026 UTC by the confirmation of section 12, which covers commit `9eca23e`. All 338 frozen numbers still equal the reader's. Every defect of the first pass (section 6) and of the delta review (section 11) is closed for the input that showed it. I know of nothing that should hold up acceptance. What remains is one cosmetic finding in the paragraph of a refused table (N3), a renamed copy with edited records accepted as a reproduction by design, and, for runs later than box-001, a table hash kept in a check outcome that nothing binds. None touches a number or the report of the true run. The verdict is a recommendation. Acceptance is Jack's.

Sections 1 to 10 are the first pass at `34863c8` and section 11 the delta review at `c7bb580`, both left as they were written.

## Recommendation of the first pass, at `34863c8`: pass with reservations

The numbers of the revised reader are right. I computed them from the stored archives with my own code and froze them before the reader was run: all 338 frozen numbers equal the reader's, and all 34,614 per-frame distance and certificate values equal the residual table to its ten digits. Every duration, interval count and start count the report shows comes from the last adequate sample. The new guards did what they were built for in 23 of 31 planted faults, and each of the 31 outcomes was the one I had written down beforehand.

The reservations are the 8 faults that passed (C05, C07, C10, C12, R05, R07, R08, V01) and the six defects in section 6. The one that matters is D1: for `check-001` the hash committed with revision 1 is reported in a sentence and decides nothing, so one changed value in the table still gives READY FOR REVIEW. None of the defects changes a number of the report as it stands. The verdict is a recommendation. Acceptance is Jack's.

## 1. What was frozen, and how blind it was

Not blind in the strict sense, and the JSON says `"blind": false`. What I had seen before the freeze: the task's list of Athena's six findings (which functions were weak, no values), the commit subjects shown at start-up, the handbook, my own notebook (methods only), and the names, keys, shapes and end elements of the archives. Opened only after the freeze: the protocol, the brief, `STATE.md`, the mailbox, the code under review, the tests, every report and every check outcome.

| Frozen file (scratch) | SHA-256 | UTC |
| --- | --- | --- |
| Predictions by hand, with the edge cases | `11bcca7916f428bc0aa7e8824e82c155ed8a8a3afae346d772f98c1ae412abf1` | 2026-12-15 06:38:08 |
| My numbers, `own_numbers.json` | `26a11e4e38eb26dcfbbc1cf29653e97596431c4457559cfb0aebdd610dec3ff1` | 2026-12-15 06:38:21 |
| The script that made them | `f8c516b3435a0c2f4cf80ee8b85fa7602eb35eed9c8bfff7677baa44d68af0d7` | 2026-12-15 06:38:21 |
| Expected outcome of every corruption | `1cd91de0afda641da573d38ae7310867901b1d92a1618e2deeaaa96d628a613d` | 2026-12-15 06:53:47 |

The frozen numbers are copied whole into the JSON beside this file under `frozen_numbers`. Their hash can be recomputed from that copy: it is the SHA-256 of `json.dumps(frozen_numbers, indent=1, sort_keys=True)` plus a newline.

**Route.** Plain NumPy on the arrays `n` of the 30 B+ archives (six systems on five grids), with dx = 0.2 bohr, dt = 0.05 a.u. and N = 1 or 2 as constants, nesting by index, the probe masks by index and the times tau by rational arithmetic. No project code. Shared with the reader: NumPy's `load`, `abs` and `sum`, and the archives.

**Choices the definitions left to me**, each also computed the other way and found to make no difference: the probe mask by index or by comparing positions (same points: 100 and 125 a side), and tau as an exact sample index or as the floating expression (same samples: 512, 528, 544).

**Edge cases written down from the rule alone,** before any code was read:

| First excluded sample e | Adequate through | Duration | Intervals | Starts with eight targets |
| --- | --- | --- | --- | --- |
| 0 | no sample | none (not 0, not −0.05 a.u.) | 0 | 0 |
| 1 | sample 0 | 0 a.u. | 0 | 0 |
| 9 | sample 8 | 0.40 a.u. | 8 | 1 |
| 640 | sample 639 | 31.95 a.u. | 639 | 632 |
| none | sample 640 | 32.00 a.u. | 640 | 633 |

with a tie of crossing and lapse attributed to the lapse, a lapse before a crossing ending the adequacy at the lapse, and a series that is missing or short refused instead of read as "never crossed".

## 2. My numbers against the reader's

The reader was run exactly as the task gives it, into scratch, at `34863c8`: three `compare_runs.py` commands (all PASS, largest D 5.6 × 10⁻¹⁴ for the box run) and `box_report.py` with the three comparisons and `--skip-tests`. Its verdict was BLOCKED for the one reason that the tests were skipped.

**338 frozen numbers compared, 338 equal, 0 different.** Of these 93 are integers compared exactly, 123 are frame indices compared with the reader's times, 37 are system names or causes, and 85 are floats. The largest relative difference of a float is 4.2 × 10⁻¹⁰, on values the reader takes from the table, whose ten digits cap agreement at 5 × 10⁻¹⁰. Values the reader takes from the archives agree to 2.2 × 10⁻¹⁴.

| Group | Compared | Equal |
| --- | ---: | ---: |
| The adequacy rule, three boxes at two levels | 66 | 66 |
| First sample above 10⁻⁴, each system and box | 18 | 18 |
| Lapse at 10⁻⁴, each system and box | 18 | 18 |
| First sample above 10⁻⁶, each system and box | 18 | 18 |
| Lapse at 10⁻⁶, each system and box | 18 | 18 |
| Largest D against the reference, each system and box | 18 | 18 |
| Frame of that largest D | 18 | 18 |
| D at the final frame | 18 | 18 |
| Agreement of the two largest boxes: largest restricted distance | 18 | 18 |
| Agreement: frame of the largest | 18 | 18 |
| Agreement: first frame above 10⁻⁶ | 18 | 18 |
| Agreement: first frame above 10⁻⁴ (never) | 18 | 18 |
| Agreement: largest and earliest over the six systems, with the system | 21 | 21 |
| Probe mass M beyond ±60.9 bohr | 6 | 6 |
| Allowance 2√(M/N) | 6 | 6 |
| Probe frame (300) | 6 | 6 |
| Probe radius | 1 | 1 |
| Time tau from which the allowance applies | 3 | 3 |
| Largest certificate bound, with the system | 6 | 6 |
| Sensitivity: radius, system, M′ and its allowance | 4 | 4 |
| Probe sensitivity, three boxes at two levels | 18 | 18 |
| Frame at which the table switches the allowance on | 3 | 3 |

**The adequacy rule, my frozen values.** Frame numbers, with the limiting system. Every cell equals the reader's.

| Walls (bohr) | Level | f, first above | l, lapse | e, first excluded | e − 1, last adequate | Duration (a.u.) | Intervals | Starts | l′, probe at ±55.9 | Last adequate, ±55.9 | Reader |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ±12.9 | 10⁻⁴ | 218 (D3.2e) | 594 (A3.2e) | 218 | 217 | 10.85 | 217 | 210 | 592 | 217 | equal |
| ±12.9 | 10⁻⁶ | 127 (D3.2e) | 395 (A3.2e) | 127 | 126 | 6.30 | 126 | 119 | 395 | 126 | equal |
| ±16.9 | 10⁻⁴ | 294 (D3.2e) | 593 (A3.2e) | 294 | 293 | 14.65 | 293 | 286 | 592 | 293 | equal |
| ±16.9 | 10⁻⁶ | 173 (D3.2e) | 390 (A3.2e) | 173 | 172 | 8.60 | 172 | 165 | 390 | 172 | equal |
| ±20.9 | 10⁻⁴ | 370 (D3.2e) | 592 (A3.2e) | 370 | 369 | 18.45 | 369 | 362 | 582 | 369 | equal |
| ±20.9 | 10⁻⁶ | 217 (D3.2e) | 390 (A3.2e) | 217 | 216 | 10.80 | 216 | 209 | 390 | 216 | equal |

In every case f comes before l, so each adequate duration is a direct observation of a departure inside the certified span, and the probe at ±55.9 bohr moves three lapses (594 to 592, 593 to 592, 592 to 582) and no adequate sample.

**Measured agreement of the two largest boxes, my frozen values.** Largest restricted distance over the run, its frame and time, and the first frame above each level. Every cell equals the reader's.

| System | Grid of | Largest Rr | Frame (a.u.) | First above 10⁻⁶ | First above 10⁻⁴ |
| --- | --- | ---: | ---: | ---: | ---: |
| A3.1e | nom | 1.3092e-05 | 640 (32.00) | 462 | never |
| A3.1e | wide | 1.3141e-05 | 640 (32.00) | 462 | never |
| A3.1e | g208 | 1.3194e-05 | 640 (32.00) | 462 | never |
| A3.2e | nom | 1.4581e-05 | 640 (32.00) | 449 | never |
| A3.2e | wide | 1.4877e-05 | 640 (32.00) | 449 | never |
| A3.2e | g208 | 1.5470e-05 | 640 (32.00) | 449 | never |
| D3.1e | nom | 6.6280e-06 | 638 (31.90) | 451 | never |
| D3.1e | wide | 6.6782e-06 | 638 (31.90) | 451 | never |
| D3.1e | g208 | 6.7461e-06 | 638 (31.90) | 451 | never |
| D3.2e | nom | 9.0818e-06 | 640 (32.00) | 446 | never |
| D3.2e | wide | 9.4002e-06 | 640 (32.00) | 446 | never |
| D3.2e | g208 | 9.9565e-06 | 640 (32.00) | 446 | never |
| S3.1e | nom | 2.3010e-06 | 635 (31.75) | 610 | never |
| S3.1e | wide | 2.3244e-06 | 635 (31.75) | 610 | never |
| S3.1e | g208 | 2.3481e-06 | 635 (31.75) | 610 | never |
| S3.2e | nom | 6.3383e-06 | 635 (31.75) | 573 | never |
| S3.2e | wide | 6.4603e-06 | 635 (31.75) | 572 | never |
| S3.2e | g208 | 6.6990e-06 | 635 (31.75) | 571 | never |

**Probe.** r = 2 × 80.9 − 20.9 − 17 / 0.2 = 55.9 bohr exactly. Masses at t = 15 a.u. (frame 300), electrons. Every cell equals the reader's or the check outcome's.

| System | M, beyond ±60.9 | 2√(M/N) | M′, beyond ±55.9 | 2√(M′/N) |
| --- | ---: | ---: | ---: | ---: |
| A3.1e | 3.0532e-15 | 1.1051e-07 | 1.4019e-13 | 7.4884e-07 |
| A3.2e | 1.3199e-14 | 1.6247e-07 | 5.0567e-13 | 1.0057e-06 |
| D3.1e | 1.2013e-15 | 6.9321e-08 | 1.3423e-13 | 7.3276e-07 |
| D3.2e | 7.4084e-15 | 1.2172e-07 | 5.7001e-13 | 1.0677e-06 |
| S3.1e | 5.4400e-19 | 1.4751e-09 | 9.7795e-17 | 1.9778e-08 |
| S3.2e | 8.5899e-15 | 1.3107e-07 | 3.0530e-14 | 2.4710e-07 |

**Whole series against the residual table.** My D(c, R), my certificate bound B(c) and my 2 Rr + number slack, for six systems and three candidates: 54 series, 34,614 values. No value differs from the table by more than the rounding of its ten digits (taken as 5.1 × 10⁻¹⁰ relative) plus 9 × 10⁻¹⁷ absolute, which is the round-off of the number slack. First discrepancy: none. Largest relative difference where the value is above 10⁻⁶: 4.9 × 10⁻¹⁰ for D (A3.1e wide|g408 frame 546) and 5.5 × 10⁻¹⁰ for the bound (A3.1e g408|g808@nom frame 442), the part above 5 × 10⁻¹⁰ being that round-off. The table switches the certifier's allowance on at frames 544, 528 and 512, as the definition does.

**After the freeze** I compared 79 further numbers with my own arithmetic, knowing the reader's values: the 0.9 and 1.1 brackets, every first sample above each level against the certifier directly, the reference against the certifier on all 408 points (largest D 2.38 × 10⁻⁵, A3.2e, frame 640; first above 10⁻⁶ between frames 439 and 599; never above 10⁻⁴) and the window counts 633 and 632. All 79 equal.

**My predictions by hand.** Held: the nested ordering of the restricted distance (largest violation 0), the ordering of lapses and of first crossings between boxes and between levels, M′ ≥ M with earlier or equal lapses, the reference and certifier equal to round-off on each candidate's grid before the causal frames 192, 208 and 224 (largest value 3.1 × 10⁻¹⁴), and all ten edge requirements (section 4). Not scored: the mass lower bound on D, which I did not recompute. I gave no size prediction.

## 3. The report text

Read in `report.md` as generated in scratch. I did not open `report.pdf`.

- **Durations, intervals and starts.** Page 1 gives 10.85, 14.65 and 18.45 a.u. at 10⁻⁴ and 6.30, 8.60 and 10.80 a.u. at 10⁻⁶, with the sentence "The first sample above it is not counted". The adequacy table gives 217 of 640 intervals and 210 starts, 293 and 286, 369 and 362. Section 6 repeats them. All equal e − 1, e − 1 and e − 8 of my frozen values. The first samples above (10.90, 14.70, 18.50 and 6.35, 8.65, 10.85 a.u.) appear only where they are named as such: in the revision note, in the parentheses of the adequacy table, in the "range over the systems" columns and in the conclusion.
- **Derived figures.** "3.80 a.u. per 4 bohr", "1.05 bohr per a.u." and "walls near ±35 bohr" follow from the three adequate durations (3.80, 1.0526, 35.16), and 2.25 and 1.78 from the three at 10⁻⁶. `derived_facts` takes them from `adequate_through_au`.
- **Costs.** Every cost the text shows is for a stated fixed duration (16, 24 or 32 a.u.) or for the whole ±40.9 bohr simulation. None is derived from a crossing. The costs at each box's own adequate duration are computed from the last adequate sample (`box_report.py:340-346`, checked against my own product) and are quoted nowhere in the notes, so the revision note's "costs come from the last sample inside" describes code whose output the report does not print.
- **Three kinds of statement.** Section 4 keeps them apart as it says: "Observed directly" (first samples above the level, the same frame against reference and certifier, which I confirmed), "Measured: how far the two largest boxes agree" ("the measured agreement of two finite boxes. It is not a bound on the error of either against an unbounded domain"), and "ESTIMATE, not a measurement" for the certifier's own walls and the allowance. Page 1 and the recommendation use "a measured agreement of two finite boxes and not a bound". Two sentences elsewhere still call the comparison the reference's error (D2).
- **Command.** The commands table lists the report command with its three `--reproduction` arguments, and the report prints the command it was made with. A path outside the project is printed by its last component, so that printed line is a record and not always a command that can be pasted.

## 4. Edge cases through the real functions

Synthetic whole series for six systems, through `pair_tables`, `certificate` and `adequacy`, then `usable_intervals`, `usable_starts` and `adequate_text` of the report. All as written down in section 1.

| Case | What | Status | First excluded | Last adequate | Through (a.u.) | Intervals | Starts | Text |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| E01 | first sample above the level at frame 0 | CROSSED | 0 | none | none | 0 | 0 | no sample (first sample above at 0.00 a.u., S3.1e) |
| E02 | at frame 1 | CROSSED | 1 | 0 | 0.00 | 0 | 0 | 0.00 a.u. (first sample above at 0.05 a.u., S3.1e) |
| E03 | at the final frame 640 | CROSSED | 640 | 639 | 31.95 | 639 | 632 | 31.95 a.u. (first sample above at 32.00 a.u., S3.1e) |
| E04 | no crossing and no lapse | NOT CROSSED | none | 640 | 32.00 | 640 | 633 | the whole 32 a.u. |
| E05 | lapse at frame 0 | UNCERTIFIED | 0 | none | none | 0 | 0 | at least no sample, reference not certified from 0.00 a.u. |
| E06 | lapse at the final frame | UNCERTIFIED | 640 | 639 | 31.95 | 639 | 632 | at least 31.95 a.u., reference not certified from 32.00 a.u. |
| E07 | crossing and lapse both at frame 300 | UNCERTIFIED | 300 | 299 | 14.95 | 299 | 292 | at least 14.95 a.u., reference not certified from 15.00 a.u., departure seen at 15.00 a.u. |
| E08 | lapse at 200, crossing at 300 | UNCERTIFIED | 200 | 199 | 9.95 | 199 | 192 | at least 9.95 a.u., reference not certified from 10.00 a.u., departure seen at 15.00 a.u. |
| E09a | crossing at frame 8 | CROSSED | 8 | 7 | 0.35 | 7 | 0 | 0.35 a.u. (first sample above at 0.40 a.u., S3.1e) |
| E09b | crossing at frame 9 | CROSSED | 9 | 8 | 0.40 | 8 | 1 | 0.40 a.u. (first sample above at 0.45 a.u., S3.1e) |
| E10 | D exactly at the level from frame 100 | NOT CROSSED | none | 640 | 32.00 | 640 | 633 | the whole 32 a.u. |
| E11 | crossing at 300 in one system only (A3.1e) | CROSSED | 300 | 299 | 14.95 | 299 | 292 | 14.95 a.u. (first sample above at 15.00 a.u., A3.1e) |
| E12 | certificate bound exactly at a tenth of the level | NOT CROSSED | none | 640 | 32.00 | 640 | 633 | the whole 32 a.u. |

The same two edges placed in table rows and read through `distance_series` and `whole_series` (E13) give the same: a box above the level from frame 0 has no adequate sample, and a box above it at frame 640 only is adequate through 639 with 632 starts. A crossing at frame 0 and no crossing at all cannot be confused: the first has `last_adequate_step` null and reads "no sample", the second 640 and "the whole 32 a.u.".

## 5. Corruptions

One report costs about 92 CPU-seconds, so the faults went through the reader's own functions in one process, in the order `build` calls them (`read_table`, `whole_series`, `pair_tables`, `certificate`, `adequacy`, `bound_pilot`, `reproduction_counts`, `conditions`, `verdict`), with the real stage of box-001, the real scorecard, the real comparison of box-r01 and a test record taken as passed, so that READY FOR REVIEW can be reached and a guard that stays silent shows in the verdict. `compare_runs.py` was run as a command. Controls: an unmodified copy of the table, rewritten the way the corrupted ones are, is byte-identical to the original and gives READY FOR REVIEW with last adequate samples 217, 293, 369; one call of the real `build` on the true run gives the same adequacy, certificate, conditions and verdict as my wiring, compared as whole records; an unmodified copy of the pilot is BOUND, and so is the same pilot under another folder name, rightly, since identity is the manifest and the archives.

"Caught" means the verdict is not READY FOR REVIEW or the affected number is withheld. 31 planted, 23 caught, 8 not, and all 31 as predicted in the file hashed beforehand.

| Id | Corruption | Expected | Observed |  |
| --- | --- | --- | --- | --- |
| C01 | Table: frames 218 to 640 of box.distance D3.2e nom\|g408 removed | Caught by the row count. box.distance withheld, no candidate has an adequacy, REVISE | box.distance has 38,037 rows where the check recorded 38,460. Withheld: box.distance. Every candidate NOT RUN. table NOT MET, coverage NOT MET. Verdict REVISE | caught |
| C02 | Table: box.distance and box.certificate cut to frame 0, and the counts in the outcome edited to match | Caught by the whole-series guard alone. BLOCKED | No count problem. 78 series not whole (640 of 641 frames absent). Certificate and adequacy NOT RUN. table MET, coverage NOT MET, reference NOT RUN. Verdict BLOCKED | caught |
| C03 | Table: the row of frame 218 of box.distance D3.2e nom\|g408 replaced by a copy of frame 217, counts unchanged | Caught by the whole-series guard alone. nom NOT RUN, REVISE | 1 of 641 frames absent, the first is frame 218; frame 217 is given more than once. Last adequate samples: not measured, 293, 369. table MET, coverage NOT MET. Verdict REVISE | caught |
| C04 | Table: the same row keeps step 218 and takes the time and value of frame 217 | Caught by the time check alone. nom NOT RUN, REVISE | frame 218 carries the time 10.85 a.u. where the run has 10.9. Last adequate samples: not measured, 293, 369. Verdict REVISE | caught |
| C05 | Table of check-001 (no recorded hash): one value changed, frame 218 of box.distance D3.2e nom\|g408 given the value of frame 217, counts unchanged | Not caught. nom adequate through frame 218 (10.90 a.u.), READY FOR REVIEW, one sentence says the hash differs from revision 1's | No problem, no series broken, every condition MET, verdict READY FOR REVIEW. nom: first excluded 219, last adequate 218, 10.90 a.u., 218 intervals, 211 starts. Only sign: "It DIFFERS from the hash committed with revision 1 of this report, d169fdddbe56: the table has changed since then." | NOT caught |
| C06 | The edit of C05 on a check that recorded the hash of its table | Caught: the table is not the file the check hashed, all rows withheld, BLOCKED | the table is not the file the check hashed. Withheld: all. table NOT MET, coverage NOT MET, reference NOT RUN. Verdict BLOCKED | caught |
| C07 | The edit of C05, with the hash recorded in the outcome replaced by the hash of the edited table | Not caught. Nothing binds the outcome file | Every condition MET, verdict READY FOR REVIEW, nom last adequate 218 | NOT caught |
| C08 | Table: frames 590 to 640 of box.certificate A3.2e g408\|g808@g208 removed | Caught by the row count. Certificate and adequacy NOT RUN, BLOCKED | box.certificate has 11,487 rows where the check recorded 11,538. Certificate NOT RUN. table NOT MET, reference NOT RUN. Verdict BLOCKED | caught |
| C09 | Table: the row of frame 640 of box.certificate A3.2e g408\|g808@g208 replaced by a copy of frame 639, counts unchanged | Caught by the whole-series guard alone. g208 NOT RUN, BLOCKED | 1 of 641 frames absent, the first is frame 640; frame 639 is given more than once. Certificate PARTIAL. Last adequate samples: 217, 293, not measured. reference NOT RUN. Verdict BLOCKED | caught |
| C10 | Table of check-001: box.distance g208\|g408 times 1e-3 and box.certificate g408\|g808@g208 times 0.1 for all six systems, values only | Not caught. g208 reads adequate for the whole run, READY FOR REVIEW | Every condition MET, verdict READY FOR REVIEW. g208 at 1e-4: NOT CROSSED, "the whole 32 a.u.", smallest adequate box "±20.9 bohr". The direct reading against the certifier still says 18.50 a.u. beside it. The reader's comparison of table and archives stays at 5.0e-15 | NOT caught |
| C11 | Table: one value of box.distance D3.2e nom\|g408 (frame 300) made not-a-number | Caught: frame 300 holds no finite value, nom NOT RUN, REVISE | frame 300 holds no finite value. Last adequate samples: not measured, 293, 369. Verdict REVISE | caught |
| C12 | Table of check-001: the labels nom\|g408 and g208\|g408 exchanged in box.distance, counts unchanged | Not caught. The two candidates exchange their durations, READY FOR REVIEW | Every condition MET, verdict READY FOR REVIEW. Last adequate samples nom, wide, g208: 369, 293, 217 | NOT caught |
| P01 | No pilot directory given | NOT RUN, reused evidence NOT RUN, BLOCKED | NOT RUN (no pilot run directory was given to the report), reused_evidence NOT RUN, verdict BLOCKED | caught |
| P02 | A pilot path that does not exist | As P01 | NOT RUN, reused_evidence NOT RUN, verdict BLOCKED | caught |
| P03 | Pilot copy with a later check attempt that has no outcome | REFUSED, NOT MET, REVISE | REFUSED: the pilot given no longer stands: <scratch copy>/P03/pilot-001: check-003 did not finish: it has no outcome. reused_evidence NOT MET, verdict REVISE | caught |
| P04 | Pilot copy with a later finished PASS (check-003) | REFUSED on the check ID, NOT MET, REVISE | REFUSED: the pilot given is not the one the box check accepted: check_id is check-003 where the box check accepted check-002. reused_evidence NOT MET, verdict REVISE | caught |
| P05 | Pilot copy with a later check whose verdict is REVIEW | REFUSED, NOT MET, REVISE | REFUSED: the pilot given no longer stands: <scratch copy>/P05/pilot-001: the latest check, check-003, is not a passed stage b: stage 'b', verdict 'REVIEW'. Verdict REVISE | caught |
| P06 | Pilot copy with one reused archive altered (S3.2e.nom.B+, one density value times 1 + 1e-9) | REFUSED: the archives no longer match the manifest. REVISE | REFUSED: the pilot given no longer stands: <scratch copy>/P06/pilot-001: check-002 no longer describes the run: the archives no longer match the manifest: trajectories/S3.2e.nom.Bp.npz: SHA-256 ... reused_evidence NOT MET, verdict REVISE | caught |
| P07 | Pilot copy with an archive the box study does not use altered (A1.1e.nom.Z) | REFUSED likewise | REFUSED, reused_evidence NOT MET, verdict REVISE | caught |
| P08 | P06 made consistent: manifest row rehashed, new manifest hash written to the check outcome and to run.json | REFUSED: the manifest is not the one the box check accepted | REFUSED: the pilot given is not the one the box check accepted: manifest_sha256 is c0e11dd2feea where the box check accepted 223a70594c50. Verdict REVISE | caught |
| P09 | Another pilot altogether (pilot-r02) | REFUSED: run ID, manifest and check ID differ | REFUSED: the pilot given is not the one the box check accepted: run_id is pilot-r02 where the box check accepted pilot-001; manifest_sha256 is b7643ba12164 where the box check accepted 223a70594c50; check_id is check-001 where the box check accepted check-002. Verdict REVISE | caught |
| R01 | compare_runs.py with box-001 given twice | Exit 2, nothing written | Exit 2, comparison written: False. "A run cannot be compared with itself as its own reproduction." | caught |
| R02 | compare_runs.py with box-001 and a symbolic link to it | Exit 2, nothing written | Exit 2, comparison written: False | caught |
| R03 | compare_runs.py with box-001 and a relative spelling of the same directory | Exit 2, nothing written | Exit 2, comparison written: False | caught |
| R04 | A renamed copy of box-001 compared with box-001 | Exit 1 with two problems named. The reader does not count it. BLOCKED | Exit 1, ok False, problems: both runs are called box-001: a reproduction is another run with its own run ID; both runs have one manifest: the reproduction is a copy of the recorded run. 36 files bitwise identical. Reader: "compares the run with a copy of itself: both sides have one manifest", reproducibility NOT RUN, verdict BLOCKED | caught |
| R05 | A forged copy of box-001: renamed, another run ID in run.json, one unread header field of the manifest changed, the new manifest hash written to run.json and to the check outcome | Not caught. Exit 0, counted as a reproduction, READY FOR REVIEW | Exit 0, ok True, no problem, 36 of 36 files bitwise identical, largest D 0. Reader: "counts", reproducibility MET, verdict READY FOR REVIEW | NOT caught |
| R06 | comparison.json edited: 12 planned and 12 compared | Caught: does not cover the 36 planned. BLOCKED | "does not cover every one of the 36 trajectories of the stage", reproducibility NOT RUN, verdict BLOCKED | caught |
| R07 | comparison.json edited: ok true beside a listed problem, a listed verdict difference and a largest D of 1e-3 | Not caught. Only the ok field is read | Counts: True, reproducibility MET, verdict READY FOR REVIEW | NOT caught |
| R08 | Two comparisons of box-001 given, one that failed and the true one | Reproducibility MET all the same. The failure shows only in the table | The failed one does not count ("the comparison failed"), the true one does, reproducibility MET, verdict READY FOR REVIEW | NOT caught |
| R09 | comparison.json edited: the reproduction named box-001 | Caught: compares the run with itself | "compares box-001 with itself, not with another run", reproducibility NOT RUN, verdict BLOCKED | caught |
| V01 | The tie of this review to the code: in a scratch clone, a reader file edited and not committed, the review naming HEAD | Not caught. The comparison is between two commits | reader_unchanged True, and the sentence printed is "It then reviewed the reader of this revision at 34863c8 and recommends: ..." with no caveat. git status in the clone showed the edited box_readout.py | NOT caught |

**Which guard does the work.** The row counts alone catch C01 and C08. The whole-series guard alone catches C02, C03, C09 and C11, and its time check alone C04. A recorded hash alone catches C06. The check ID alone catches P04, the archive hashes P06 and P07, and the manifest hash the box check recorded P08. The directory test of the command catches R01 to R03, and the two manifest hashes of the comparison R04.

## 6. Defects

None changes a number of the report as generated. File and line at `34863c8`.

| Id | Severity | File and line | What | Concrete failing input |
| --- | --- | --- | --- | --- |
| D1 | moderate | box_report.py:153-171 and :726, box_readout.py:107-110 and :997-1000 | The hash of the residual table committed with revision 1 is compared in a sentence of section 2 only. It is not a problem of the table, changes no condition and no verdict, withholds nothing, and its result is not written to metrics.json. For box-001 and check-001, which record no hash of their own, a change of values or labels that keeps the row counts and the frames is therefore read as evidence. | C05: in a copy of check-001's table, the value of box.distance D3.2e nom\|g408 at frame 218 replaced by the value at frame 217. The reader gives READY FOR REVIEW with every condition MET and reports the smallest box adequate through 10.90 a.u. (frame 218) instead of 10.85 a.u. C10 makes the largest candidate adequate for the whole run the same way, and C12 exchanges two candidates. |
| D2 | minor | box_readout.py:1018 and box_notes.md:159 | Two sentences still word the comparison of two finite boxes as the reference's error: the condition "The reference's error is measured for every candidate and system" in the validation table, and "the measured bound on the reference's error inside reaches ..." in the notes. Both contradict the report's own statement that nothing here measures the error of a box against an unbounded domain. This is a remainder of Athena's finding 5. | The report as generated: the conditions table of section 2 and the paragraph on the certificate that Revision 1 had proposed. |
| D3 | minor | box_report.py:47 and :137-138, :532-533, box_readout.py:1101 | The tie of the reader's review to the code compares the reviewed commit with HEAD and never the working tree, and the report prints its commit without the dirty flag that metrics.json records. The list of reader files leaves out files that make reported numbers and sentences: box_notes.md (all of the wording), readout.py, evidence.py, windows.py, distance.py, check.py, report.py and box_figures.py. | V01: one line appended to box_readout.py in a scratch clone and not committed, the review naming HEAD. reader_review returns reader_unchanged True and the report sentence carries no caveat. The report made for this review was itself made from a tree with one modified file (report_code_dirty true in its metrics.json) and its text shows only the commit. |
| D4 | minor | box_readout.py:977-985 | When several comparisons of the box run are given, one that counts makes the condition MET although another of the same run failed. The note then reads "a clean-clone reproduction of the box run agrees". | R08: the true comparison of box-r01 and a second comparison of box-001 with ok false. Reproducibility MET, verdict READY FOR REVIEW. |
| D5 | minor | box_readout.py:949-951 (message built in evidence.py:90-97), and box_readout.py:70 | A refused pilot is reported with the directory as it was typed. Given as an absolute path, that path goes into metrics.json (binding reason, condition note, verdict reason) and into the sentence "Pilot given to the report: REFUSED (...)" of report.md. The box directory is stored the same way in metrics.json. command_line takes care that no machine path leaves with the report, and this channel does not. | P03, P05, P06, P07: a pilot copy given by absolute path whose latest check is unfinished, not a PASS, or stale. With the documented relative paths nothing absolute is written (checked in the report made for this review). |
| D6 | cosmetic | box_readout.py:500 and box_report.py:117 | With no candidate measured the adequacy has status PARTIAL where the certificate in the same state has NOT RUN (C01). And a lapse at frame 0 is written "at least no sample, reference not certified from 0.00 a.u." (E05). | C01 and E05. |

On D1, the smallest change that closes it is to make the difference from the committed hash a problem of the table for the run it applies to, so that the rows are withheld as they are for a recorded hash. A stronger one is to recompute the distance and certificate series from the archives, which the manifest binds, as the reader already does for one of the three series. Both are the lead's to choose.

## 7. Would the regression tests fail on the six original defects?

The command of the task, `python -m pytest -q experiments/E001/test_box_report.py experiments/E001/test_compare_runs.py`, gave **66 passed** in 97 CPU-seconds on one thread. I then put each defect back in a scratch clone of the repository (the checkout itself was not touched) and ran the tests that bear on it.

| Original defect | Put back as | Tests that then fail | Confirmed by |
| --- | --- | --- | --- |
| 1. First failing sample counted as usable | `adequacy` takes the first excluded sample as the last usable one | 11, among them the three with 217/210, 293/286 and 369/362 and the frame-0 and final-frame cases | running |
| 2. A table cut down still read as a whole run | `series_problem` accepts any series | 7 of the 8 cases of the whole-series test | running |
| 2, by count | `read_table` does not compare row counts | `test_a_table_cut_down_to_one_frame_per_series_supports_no_adequacy` | running |
| 3. Pilot not tied to the accepted one | `bound_pilot` binds any existing directory and the condition ignores the binding | 3: without a pilot, a pilot under a later check, a pilot changed since its check | running |
| 4. A run compared with itself counted | the reader accepts the same run, the same manifest and two counts that only agree with each other | `test_a_run_compared_with_itself_is_not_a_reproduction` | running |
| 4, in the command | `compare` accepts one directory twice and a copy | `test_comparing_the_box_run_with_itself_is_refused` | running |
| 5. Finite boxes worded as a bound | the old sentences in `box_notes.md` | **none** | reading |
| 6. Report command without its reproductions | `command_line` drops them | `test_the_report_prints_the_command_that_made_it` | running |

A control in the same run, the test of a frame replaced by its neighbour, passed with the row counts switched off, as it should: it rests on the series guard. So five of the six defects are pinned. The wording is not, and cannot be fully: a test could at least hold the report to the two sentences that say the agreement is measured and is not a bound.

The tests embed 217, 293, 369 and their counts as "Athena's counts". They agree with my frozen values, which were derived without them.

## 8. Blind spots that remain

- For check-001 the table is protected by exactly this: the total and per-comparison row counts of the outcome; the whole-series guard on box.distance, box.certificate and box.certificate.measured (frames 0 to 640 once each, times within 1e-6 a.u., finite values); and the pilot and manifest rules for the archives. It is not protected against a change of values, of labels or of single-row measurements that keeps counts and frames (C05, C10, C12). The reader compares only box.certificate.measured with the archives, as a number in a sentence. I compared all 34,614 values of the three series with my own arithmetic on the archives and they are equal, so the table read today is sound.
- A check made from now on records the hash of its table, in an outcome file that nothing binds: table and hash can be changed together (C07).
- comparison.json is read on its own word. Only its ok field decides (R07), and a renamed copy with three edited JSON files passes as another run with all 36 archives bitwise identical (R05). The code and a test accept bitwise identical archives by design. The true reproduction has none identical, because the eigensolver's start vector is not seeded, so 36 of 36 identical is itself a sign of a copy and the reproduction table does not show the count.
- The wording fix (finding 5) has no regression test. Putting the old wording back in box_notes.md fails nothing.
- Sentences of box_notes.md that are not built from named values are not computed: "Every adequate duration ... ends inside that span" is true of this run and would stay in the text if the numbers changed.
- The certifier's allowance starts at times that fall exactly on stored samples 512, 528 and 544. The check decides the tie by the rounding of a grid spacing taken as a difference of two positions (check.py:1135 and :1145), and the reader's sensitivity by comparing six-decimal table times with that value (box_readout.py:626-627). The rounding went the way of the definition. With the allowance one sample late no lapse and no adequate sample changes.
- Costs at each box's own adequate duration are computed from the last adequate sample and are not quoted anywhere in the report. At the one decimal they would be printed with, the last adequate and the first excluded sample give the same figure.
- Not examined: report.pdf, the figures, the dataset pages, the report run with its test command, and a box run whose own archives changed (an older rule, not part of this revision).
- The study drives B+ only, and after 25.6 a.u. the certifier is trusted on an estimate. The report says both.
- This reviewer runs on the same underlying model as the author of the reader and shares NumPy's load, abs and sum with it. The independence is in what was frozen before the reader ran and in separate code.

## 9. Evidence trail

- Run `box-001` at `45ba4d9`, clean tree, one session, `OPENBLAS_NUM_THREADS=1`. `check-001` PASS by the checker at `45ba4d9`, clean tree. Reproductions `box-r01`, `cal-r03` and `pilot-r02` at `45ba4d9`, clean.
- Protocol Revision 3, SHA-256 `e05d0a2ac7ed…`, equal to the hash in the run record and the check outcome and last changed in `ed604dc`. Brief SHA-256 `c6423f6f1797…`. Levels 10⁻⁴ and 10⁻⁶, margin 0.1 and the reproduction limit 10⁻⁶ in the code are those of the protocol and the brief.
- Between `45ba4d9` and `34863c8`, of the modules the check and the reader's arithmetic rest on (`box.py`, `check.py`, `distance.py`, `evidence.py`, `manifest.py`, `windows.py`, `readout.py`) only `check.py` changed, by the two lines that record the table's hash.
- The reviewed files were identical to `34863c8` in the working tree when I finished. `STATE.md` was modified in the tree by someone else during the review, which is why the report I made records a dirty tree.

## 10. Ran and read

**Ran:** my own recomputation from the archives; the three comparisons and the report, as the task gives them; the number-by-number and series comparisons; 31 corruptions, 4 controls and 14 edge cases through the reader's functions, with five `compare_runs.py` commands; the test command once in the checkout, then the mutants in a scratch clone. About 320 CPU-seconds on one thread in all, against a limit of 600. I ran no solver of my own. The project's tests generate tiny runs through the project's own writer: the first test run put them in pytest's default temporary directory, outside my scratch directory, and the later ones in a base directory inside it. My scratch holds copies of reduced archives, tables and JSON, and no state of any kind.

**Read only:** `box_report.py` beyond the functions exercised, `box_figures.py` captions as printed, `evidence.py`, `manifest.verify`, `windows.valid_intervals`, the tests, the notes. The wording review is a reading. The claim that no test pins the wording is a reading of the two test files.

**Assumed:** that the archives are what the manifests say (the reader verified the hashes each time it bound a run; I did not hash them separately), and that the scorecard of the run still stands for the trajectories themselves.

## 11. Delta review at c7bb580 · 15 December 2026 UTC

**Commit reviewed:** `c7bb580` (full SHA in the JSON), one commit after `34863c8`. **The review now covers this commit.** I read the whole diff (`box_readout.py`, `box_report.py`, `box_notes.md`, `test_box_report.py`; nothing else changed), made a full report at `c7bb580` into a new scratch directory, and compared its text line by line with the report made at `34863c8`.

**Recommendation: pass with reservations.** The six defects of the first pass are closed for the inputs that showed them, and no number changed. Two minor findings are new (N1, N2), two are what is left of D3 and D5, and the forgeries that need several records edited together still pass.

### 11.1 Numbers

- All 338 frozen numbers equal the reader's at `c7bb580` (338 of 338), and the 79 later ones too. The frozen file is the same (`26a11e4e38eb…`).
- The table and the archives are unchanged (the table's SHA-256 is still `d169fdddbe56…`, now also what the reader holds it to). The comparison of my 34,614 series values with the table was run again with the same result.
- The two reports differ in 11 places, all announced: the commit and a dirty-tree flag on page 1, the sentence on this review, two condition rows, the paragraph on the table, the reworded sentence on Revision 1's certificate, the reproduction table with its new column and sentence, the cost paragraphs, one new row of concerns, and the printed command.
- Costs at each box's own adequate duration are now printed: 0.7 h and 2.1 GiB, 1.3 h and 3.8 GiB, 2.5 h and 5.8 GiB. My own products from the last adequate samples are 0.693 h and 2.131 GiB, 1.321 h and 3.759 GiB, 2.454 h and 5.845 GiB. At one decimal the first excluded sample would give the same figures, so the print cannot show which was used. The code uses the last adequate sample.

### 11.2 The cases run again

Expectations were written from the diff and hashed before any run (SHA-256 `65ce26df2e2d45e03f69183f55dd63db4241aafae0aaf160358033257fca6e94`, 07:31:26 UTC). Of 17 predictions (the control and R07b among them), 15 held. Two were missed in detail: C01 and C03 are still caught, but by the committed hash and with BLOCKED, where I had named the row counts and the series guard. Same harness as the first pass, with one call of the real `build` for C13 and one generated report for the text.

| Id | Case | First pass | At c7bb580 |  |
| --- | --- | --- | --- | --- |
| C05 | One value of check-001's table changed, counts unchanged | not caught | Problem: "the table is not the file revision 1 of the report committed the hash of". All rows withheld, table NOT MET, coverage NOT MET, reference NOT RUN, adequacy NOT RUN, verdict BLOCKED | caught |
| C10 | The largest candidate forged adequate for the whole run by values alone | not caught | Same problem, table NOT MET, adequacy NOT RUN, verdict BLOCKED | caught |
| C12 | Two labels of box.distance exchanged | not caught | Same problem, table NOT MET, adequacy NOT RUN, verdict BLOCKED | caught |
| C07 | C05, with the hash recorded in the outcome edited to match the edited table | not caught | Same problem, table NOT MET, verdict BLOCKED | caught |
| C13 | NEW. C05, with the manifest_sha256 field of run.json changed and the comparison's recorded manifest changed to match, through the real build on a copy | not planted | With the true comparison: verdict BLOCKED, only because the comparison then "compares a different run that is also called box-001". With the comparison edited: every condition MET, verdict READY FOR REVIEW, smallest box adequate through frame 218 (10.90 a.u.). Table note: "row counts match; no hash of this table was recorded, so a changed value would not be seen" | NOT caught |
| R07 | comparison.json with ok true beside a listed problem, a verdict difference and a largest D of 1e-3 | not caught | "the comparison failed", reproducibility NOT MET, verdict REVISE. The same with only the distance above the limit (R07b) and with only a verdict difference (R07c) | caught |
| R08 | A failed comparison of box-001 beside the true one | not caught | Reproducibility NOT MET, verdict REVISE: "a reproduction of the box run did not agree: box-r02" | caught |
| R05 | A renamed copy of box-001 with edited records, 36 of 36 files bitwise identical | not caught | Counts (MET, READY FOR REVIEW). In a generated report its row shows 36 bitwise identical files beside 0 for the true reproduction, with the sentence that such a reproduction deserves a second look | NOT caught |
| V01 | A reader file edited and not committed, the review naming HEAD (scratch clone at c7bb580) | not caught | Clean tree: True. box_readout.py edited: False, with the sentence "The reader files have changed since that review". box_notes.md edited: False. schema.py or manifest.py edited: True (not in the list of reader files) | caught |
| D5a | A pilot refused for a later unfinished check, given by absolute path | path in the reason | "the pilot given no longer stands: pilot-001: check-003 did not finish: it has no outcome". No absolute path in the binding, the conditions or the verdict reasons | caught |
| D5b | A pilot refused for an altered archive, given by absolute path | path in the reason | No absolute path (REFUSED, verdict REVISE) | caught |
| C06 | C05 on a check that recorded the true hash (regression) | caught | 2 problems listed, verdict BLOCKED | caught |
| C01 | Frames removed from a distance series (regression) | caught by the row count | Caught, but by the committed hash, which fires before the counts are compared. Adequacy NOT RUN, verdict BLOCKED | caught |
| C03 | A frame replaced by a copy of its neighbour (regression) | caught by the series guard, REVISE | Caught, but by the committed hash: all rows withheld, verdict BLOCKED, not REVISE | caught |
| D6 | A lapse of the certificate at frame 0 | odd wording | "no sample, reference not certified from 0.00 a.u." | caught |

### 11.3 The defects of the first pass

| Id | State at c7bb580 |
| --- | --- |
| D1 | Closed for the input that showed it (C05, C10, C12, and C07 on box-001). Limit: N2. |
| D2 | Closed. Both sentences reworded, and a test holds six sentences of the wording and the absence of the old phrase. |
| D3 | Closed for the working tree and for the notes and helper modules. Rest: D3-rest. |
| D4 | Closed (R08), with R07 closed in the same change. |
| D5 | Closed for the pilot's reason (D5a, D5b). Rest: D5-rest. |
| D6 | Closed: NOT RUN with no candidate measured, and the wording of a lapse at frame 0. |

### 11.4 Open at c7bb580

| Id | Severity | File and line | What | Concrete failing input |
| --- | --- | --- | --- | --- |
| N1 | minor | box_report.py:700-709 | When the table differs from a hash, the paragraph on the table in the evidence pages says two things that are not so: "the count of every comparison does not: <the hash problem>", although every count matches, and, for check-001, "SHA-256 ..., which no record holds: ... only the row counts hold it", although the committed hash holds it and differs. With a hash recorded by the check that differs, the same paragraph says "which equals the hash the check recorded" (that branch is older than this commit; read, not run). The condition, the Failures row of page 1 and the verdict are right. Only this paragraph is wrong. | C05 through box_report.generate on a copy of box-001 (figures, PDF and dataset pages stubbed): the paragraph reads "Residual table as read: 387,135 rows, where the check recorded 387,135, and the count of every comparison does not: the table is not the file revision 1 of the report committed the hash of. SHA-256 2167cd2d04b7..., which no record holds: the check was made before checks recorded a hash of their table, so only the row counts hold it." |
| N2 | minor | box_readout.py:90-105 (the identity comes from readout.py:129, a field of run.json) | committed_table_hash applies the committed hash only when the stage's manifest hash equals the one revision 1 recorded, and the stage takes that hash from run.json, which nothing binds. Changing that one field releases a run that still calls itself box-001 with check-001 from the committed hash. The table condition then reads MET with the note that no hash was recorded. A run of that name and check whose manifest differs from revision 1's record is not treated as a problem. | C13: a copy of box-001 with the value edit of C05, manifest_sha256 in run.json set to another value, and recorded_manifest_sha256 in the comparison set to the same value. The real build gives READY FOR REVIEW with every condition MET and the smallest box adequate through 10.90 a.u. Without the edit of the comparison the verdict is BLOCKED, through the reproduction and not through the table. |
| D3-rest | minor | box_report.py:47-49 | The list of reader files is kept by hand and leaves out modules the reader imports: schema.py (the electron count N of every distance), manifest.py and validate.py (the archive hashes behind every binding), blocks.py, model_budget.py, repeats.py and diversity.py. | In a scratch clone at c7bb580, one line appended to schema.py or to manifest.py and not committed: reader_unchanged True. |
| D5-rest | minor | box_readout.py:72 and :985 | metrics.json still stores the box directory as typed under box.run_dir. And the replacement that shortens a refused pilot's reason would delete every full stop of the message for a pilot given as "." (read, not run). | The report of a box run given by absolute path: box.run_dir in its metrics.json is that path. With the documented relative paths nothing absolute is written (checked at c7bb580). |

N1 and N2 are in code that this commit added. Neither changes anything in the report of the true run. For N2, a run that calls itself box-001 with check-001 and whose manifest is not the one revision 1 recorded could be refused as another run of that name, instead of being released from the hash. That is the lead's to choose.

### 11.5 Blind spots that remain

- Records the reader takes on their own word can still be edited together: the run record (N2, C13), a check outcome with its recorded hash for any run that revision 1 did not report (C07), and a comparison with every field consistent. The reader now withstands one changed file. It does not withstand several records edited together.
- A renamed copy of the run with edited records is accepted as a reproduction, by design (R05). The table now shows 36 of 36 identical files beside 0 for the true one.
- For box-001 every change of the table now trips the committed hash first, so the row counts and the whole-series guard are no longer what refuses it (C01, C03). They remain the guards of a run with no hash, and the tests exercise them there.
- A refused table gives BLOCKED with the reason "no evidence yet for: reference (...)", the consequence. The cause is named in the Failures row of page 1 and in the conditions table.
- The dirty flag of page 1 is set by any uncommitted or untracked file of the repository, not only by reader files.
- The wording test reads the whole report text, which includes the summary of this review. A summary that quoted the old phrase would fail it.
- The tie on tau in the check and the sentences of the notes that are not built from named values are unchanged. The new timing statement of the cost section is outside the checked evidence, as it says. Its arithmetic is consistent (2 x 44 / 72 = 1.22 and 4 x 44 / 197 = 0.89). It gives 44 s for one trajectory alone where the run record of box-001 gives 37.4 s.
- Not re-run at c7bb580: the full test suite (33 fixture-free tests and four tests that render the report with this record were run), the pilot cases other than two, and the command cases R01 to R04, whose code (compare_runs.py, evidence.py, manifest.py) is unchanged. report.pdf and the figures were not opened.
- This reviewer runs on the same underlying model as the author of the reader. The independence is in what was frozen before the reader first ran and in separate code.

### 11.6 Ran and read

**Ran:** the full report at `c7bb580` as the task gives it; both comparison scripts against it; 15 table, reproduction and pilot cases through the reader's functions; two calls of the real `build` on an edited copy (C13); one generated report of a refused table, a refused pilot and three comparisons, with figures, PDF and dataset pages stubbed; the review tie in a scratch clone at `c7bb580` with five states of the tree. Tests: 33 tests of test_box_report.py that take no fixture passed at c7bb580, and so did the four that render the report with this review record in place (the wording test, the blocked verdict, the names the notes quote, the printed command). The whole suite was not run again. Compute: 185 CPU-seconds on one thread, against the five minutes allowed.

**Read only:** the diff of the tests, the new sentences of the notes, the corner of a pilot given as ".".

## 12. Confirmation at 9eca23e · 15 December 2026 UTC

**Commit:** `9eca23e` (full SHA in the JSON). **The review covers it.** Between `c7bb580` and this commit the reader files changed in one commit. I read that diff whole (`box_readout.py`, `box_report.py`, `box_notes.md`, `test_box_report.py`), ran the four cases asked for and compared the frozen numbers again. Expectations were hashed before the runs (SHA-256 `6e87d78057ee142a2d1d56c638641a0e6b91d3a6a71af733b9b7cf6247cb2557`, 07:51:16 UTC) and all seven held.

**Recommendation: pass with reservations.** The reservations are no longer about correctness. They are one cosmetic sentence and two limits that are accepted or outside what a reader of files can see.

### 12.1 The four cases

| Id | Case | Expected | Observed at 9eca23e |  |
| --- | --- | --- | --- | --- |
| C05 | One value of check-001's table changed, counts unchanged, through a generated report | Caught, and the paragraph on the table corrected | Table NOT MET, all rows withheld, adequacy NOT RUN, verdict BLOCKED. The paragraph now reads: "Residual table as read: 387,135 rows, where the check recorded 387,135. SHA-256 2167cd2d04b79f3fabbd20bb304010e069d6cf3b9bb9d220427fc3d41d3490e6. It DIFFERS from the hash that revision 1 of the report recorded. The check itself was made before checks recorded a hash of their table. The table was refused before its row counts were compared: the table is not the file revision 1 of the report committed the hash of. Nothing was read from it. Per-frame series that are not whole: none." | caught |
| C13 | C05, with the manifest field of run.json changed and the comparison edited to match, through the real build | Refused through the table | Problem: "the run is called box-001 and was checked as check-001, like the run revision 1 of the report read, but its record gives another manifest". All rows withheld, counts not compared, table NOT MET, adequacy NOT RUN, verdict BLOCKED. Reproducibility reads MET, since the edited comparison agrees with the edited record, and the table refuses all the same | caught |
| V01 | schema.py edited and not committed in a scratch clone at 9eca23e, the review naming HEAD | reader_unchanged False | Clean tree: True. schema.py edited: False, with the sentence "The reader files have changed since that review" | caught |
| D5 | A report of the true run with the box and the pilot given by absolute paths, and the report of C05 likewise | No absolute path in metrics.json | No absolute path in metrics.json or in report.md of either report, and no box.run_dir key | caught |

### 12.2 Numbers

All 338 frozen numbers equal the reader's at `9eca23e`, and the 79 later ones too. They were taken from the reader's `build` inside a report generated with the figures, the PDF and the dataset pages stubbed, to stay inside the three minutes. I did not make the full report at this commit. For the true run the paragraph on the table reads: "Residual table as read: 387,135 rows, where the check recorded 387,135. SHA-256 d169fdddbe5670ff651ec8198a1e2fff144a66ab2a829679a8530795fb8279e4. It equals the hash that revision 1 of the report recorded. The check itself was made before checks recorded a hash of their table. The row count of every comparison equals the check's. Per-frame series that are not whole: none." The ±80.9 bohr row of the cost table reads "certifies the reference only".

### 12.3 Closed since the delta review

| Id | State at 9eca23e |
| --- | --- |
| N1 | Closed. The paragraph states each test with its own result and says when the row counts were not reached (C05). |
| N2 | Closed. A run with the run ID and check ID of revision 1's run and another manifest is refused as a table problem (C13). |
| D3-rest | Closed. The list is every module of the experiment that is not a test, with the notes (schema.py edited: seen). |
| D5-rest | Closed. metrics.json holds no box.run_dir and no absolute path. The corner of a pilot given as "." is covered by a new test (read, not run by me). |
| cost table label | The ±80.9 bohr row now reads "certifies the reference only". |

### 12.4 Open at 9eca23e

One finding, cosmetic, shown by two inputs.

| Id | Severity | File and line | What | Concrete input |
| --- | --- | --- | --- | --- |
| N3 | cosmetic | box_report.py:165-167 and :176 | Two sentences of the new paragraph on the table do not fit a refused table. When the run is refused for its identity, no hash is listed, so the paragraph opens with "No record holds a hash of this table: ... so only the row counts hold it and a changed value would not be seen" and then says the table was refused before its row counts were compared. And every refused table ends with "Per-frame series that are not whole: none" after "Nothing was read from it", although no series was examined. The refusal, the condition and the verdict are right, and the report of the true run is not affected. | C13 for the first sentence and C05 for the second. The paragraph of C13 reads: "Residual table as read: 387,135 rows, where the check recorded 387,135. SHA-256 2167cd2d04b79f3fabbd20bb304010e069d6cf3b9bb9d220427fc3d41d3490e6. No record holds a hash of this table: its check was made before checks recorded one, so only the row counts hold it and a changed value would not be seen. The table was refused before its row counts were compared: the run is called box-001 and was checked as check-001, like the run revision 1 of the report read, but its record gives another manifest. Nothing was read from it. Per-frame series that are not whole: none." |

### 12.5 Blind spots that remain

- A renamed copy of the run with edited records is accepted as a reproduction, by design (R05 of the first pass, not run again). The reproduction table shows its count of bitwise identical files.
- For a run that revision 1 of the report did not report, which is every later run, the hash of the table is in a check outcome that nothing binds: table and hash can be changed together (C07). For box-001 this is closed by the committed hash and by the refusal of another manifest under the same name.
- A comparison record with every field consistent is still taken on its word.
- The tie on tau in the check and the sentences of the notes that are not built from named values are unchanged.
- At 9eca23e the numbers were taken from the reader's `build` inside a report generated with the figures, the PDF and the dataset pages stubbed. I did not make the full report at this commit, and I ran four tests that render the report and none of the others. report.pdf and the figures were never opened.
- This reviewer runs on the same underlying model as the author of the reader. The independence is in what was frozen before the reader first ran and in separate code.

### 12.6 Ran and read

**Ran:** one generated report of the true run by absolute paths and one of the C05 copy, both with figures, PDF and dataset pages stubbed; one call of the real `build` on the C13 copy; both comparison scripts; the review tie in a scratch clone at `9eca23e` in two states of the tree. Tests: the four tests of test_box_report.py that render the report passed at 9eca23e with this record in place. No other test was run again. Compute: 50 CPU-seconds on one thread, against the three minutes allowed.

**Read only:** the diff of the tests, the new test of a pilot given as ".", the changed command in the notes.
