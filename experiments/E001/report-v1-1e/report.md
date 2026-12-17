# E001c · Dataset v1, the one-electron sector · Lab report

**Verdict on the evidence: READY FOR REVIEW** (every condition on the evidence is met). Generated 2026-12-16 21:22 UTC by Claude Code, lead developer at report code `21e4982`. Protocol Revision 3.

**Question.** Is the one-electron part of Dataset v1 complete, numerically sound and ready for the first transformer, with eight frames in and eight frames out?

|  | Readout |
| --- | --- |
| Sample | 240 families (80 of each class) × 7 drives, one electron, run `v1-1e-001` at `de9818b`. Walls ±40.9 bohr, 408 points, 641 samples to 32 a.u. |
| Generation | 1680 of 1680 trajectories stored in 21.2 minutes in one process, 9.88 GiB, 0 state files. All 240 ground states admitted. |
| Numerical accuracy | Check PASS. Largest D against the reviewer's independent route 1.4 × 10⁻¹² (V1D054.1e.g408.T- at 22.90 a.u.), over 1680 trajectories. Particle number within 1.1 × 10⁻¹³. |
| Response size | The largest D from the initial density has median 2.3 × 10⁻² and maximum 1.8 × 10⁻¹ over the driven training trajectories. |
| Timescales | 87 of 204 training and validation families have a slowest period longer than the 32 a.u. run (57 symmetric, 30 asymmetric, 0 single). |
| Leaving the window | At most 2.5 × 10⁻⁴ of the electron is outside the central 128 points (V1D046.1e.g408.W). |
| Training windows | 744,408 training windows of eight in and eight out, of which 519,656 are neither repeats nor mirror images. 1,063,440 in all three splits. |
| Baselines to beat | At the eighth step the median error is 3.2 × 10⁻³ for copy and 8.4 × 10⁻⁴ for linear extrapolation, on 631,008 driven training windows. |
| Diversity | The pooled training responses need 6 modes for 99 % of their squared size and 11 for 99.99 %, on 128 points. |
| Readiness | The lead recommends starting the first transformer on this sector. The data needs no change. The points listed under Readiness are for the model code and the training plan. |

![Left: the largest distance of each driven density from its initial density, on the central 128 points, by drive and class. Right: the error of the two baselines at each of the eight forecast steps. Training and validation families on the left, training windows on the right.](figures/headline.png)

*Left: the largest distance of each driven density from its initial density, on the central 128 points, by drive and class. Right: the error of the two baselines at each of the eight forecast steps. Training and validation families on the left, training windows on the right.*

## 1. Conditions on the evidence

| Condition | Status | Note |
| --- | --- | --- |
| run complete, one sector, from a clean commit | MET | status complete, sectors ['1e'], dirty False |
| check passed, by the checker at the run's revision | MET | check-001 PASS, failed none |
| every planned trajectory stored, none not admitted | MET | 1680 of 1680 |
| no file that holds or could hold a state | MET | 0 files |
| every trajectory compared with the independent route | MET | 1680 compared, 1680 frozen |
| window pipeline compatible with eight in, eight out | MET | verdict PASS |
| test split left out of every exploratory analysis | MET | 252 test archives passed over unopened |
| index over the phase built for this table | MET |  |
| reproduced in a clean clone | MET | counts |
| reviewed independently | MET | recommendation: pass with reservations |
| tests pass | MET | 1579 passed in 299.23s (0:04:59) |

## 2. Generation

| Quantity | Value |
| --- | --- |
| Run, source revision, sectors | `v1-1e-001`, `de9818b`, ['1e'] |
| Trajectories stored / planned | 1680 / 1680 |
| Ground states admitted | 240 of 240 |
| Wall time, CPU time, sessions | 21.2 minutes, 21.0 minutes, 1 |
| One trajectory | 0.71 s on average, 0.79 s at most, 6.0 MiB |
| Stored | 9.88 GiB in 1683 files |
| Peak memory | 117 MiB |
| Files that hold or could hold a state | 0 |
| Threads | {'MKL_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'} |
| Family table, SHA-256 | `2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d` |
| Manifest, SHA-256 | `6e10ace8434c21759964e844ee48ca7b6e6f85da4b49110a4f32f1eaf5bf4973` |

The two-electron sector is not generated. The index over the phases lists every family with its one-electron sector stored and its two-electron sector not generated, and each family keeps its split for both.

## 3. Numerical accuracy and conservation

Check `check-001`, verdict PASS, by the checker at `de9818b`. Every limit is the brief's. The worst value of each comparison over all 1,680 trajectories, the test families included: these are numerical checks, not exploratory analysis.

| Comparison | Worst value | Limit | Status |
| --- | --- | --- | --- |
| Particle number, every sample | 1.1 × 10⁻¹³ (V1A009.1e.g408.Z at 31.90 a.u.) | 1.0 × 10⁻⁸ | PASS |
| Norm, every sample | 1.1 × 10⁻¹³ (V1A009.1e.g408.Z at 31.90 a.u.) | 1.0 × 10⁻⁸ | PASS |
| Smallest density | 1.4 × 10⁻⁴¹ (V1D032.1e.g408.Z at 0.00 a.u.) | -1.0 × 10⁻¹² | PASS |
| Stored potential against the table | 8.7 × 10⁻¹⁵ (V1A019.1e.g408.Z) | 1.0 × 10⁻¹² | PASS |
| Stored drive against the table | 8.9 × 10⁻¹⁶ (V1S023.1e.g408.T+) | 1.0 × 10⁻¹² | PASS |
| Undriven run against its first sample | 1.2 × 10⁻¹³ (V1D020.1e.g408.Z at 32.00 a.u.) | 1.0 × 10⁻⁶ | PASS |
| Symmetric wells: T+ against reflected T− | 4.3 × 10⁻¹³ (V1D047.1e.g408.T+ at 0.10 a.u.) | 1.0 × 10⁻⁶ | PASS |
| Symmetric wells: B+ against reflected B− | 4.3 × 10⁻¹³ (V1D047.1e.g408.B+ at 0.10 a.u.) | 1.0 × 10⁻⁶ | PASS |
| B against its T through the reversal sample | 0 (V1S001.1e.g408.B+ at 0.00 a.u.) | 1.0 × 10⁻⁶ | PASS |
| Every trajectory against the reviewer's independent route | 1.4 × 10⁻¹² (V1D054.1e.g408.T- at 22.90 a.u.) | 1.0 × 10⁻⁶ | PASS |
| First driven step against the lattice sum rule (not a limit) | 4.0 × 10⁻⁴ (V1S059.1e.g408.T-) | none | INFO |

The reviewer froze its independent route and the hashes of its 1,680 densities before any trajectory existed. Recomputed in the check, 1680 of its densities have the frozen hash, 0 differ and 0 were not frozen. Kernels shared by both routes: 1e.cross_check, 1e.reference, shared_by_all_reviewer_routes, shared_with_the_candidate.

## 4. Dataset, splits and diversity

![The 240 sampled families: every potential, every well and every pulse, coloured by split. This is table data. The black curves are the six training systems shown in the next figure.](figures/families.png)

*The 240 sampled families: every potential, every well and every pulse, coloured by split. This is table data. The black curves are the six training systems shown in the next figure.*

| Class | Train | Validation | Test |
| --- | --- | --- | --- |
| Single well | 56 | 12 | 12 |
| Symmetric double well | 56 | 12 | 12 |
| Asymmetric double well | 56 | 12 | 12 |

Column by column, every parameter of the validation and test families lies inside the range of the training families of its class, with these exceptions: A1 of the single class in test (2.2 to 2.94 against 2.22 to 2.98 in train); w2 of the asymmetric class in validation (0.95 to 1.2 against 0.95 to 1.19 in train).

![Six training systems at rest, two of each class: static potential and stored initial density.](figures/systems.png)

*Six training systems at rest, two of each class: static potential and stored initial density.*

![Left: share of the pooled training response left out by the leading modes. Middle: modes needed as training families are pooled. Right: share of each family's response outside the training span.](figures/diversity.png)

*Left: share of the pooled training response left out by the leading modes. Middle: modes needed as training families are pooled. Right: share of each family's response outside the training span.*

| Set | Families | Modes for 99 % | Modes for 99.99 % | Participation ratio |
| --- | --- | --- | --- | --- |
| train | 168 | 6 | 11 | 3.0 |
| validation | 36 | 6 | 11 | 3.2 |

A mode count is the fewest directions on the 128 points that hold that share of the squared induced density, with every trajectory given equal weight. It is a linear measure and says nothing about how hard the map in time is.

## 5. Responses, timescales and the window

![Induced density n(x, t) − n(x, 0) for each drive, one training family of each class, on the 128 points the model reads. Each panel has its own full scale.](figures/responses.png)

*Induced density n(x, t) − n(x, 0) for each drive, one training family of each class, on the 128 points the model reads. Each panel has its own full scale.*

![Left: response sizes by class. Middle: the slowest period of each system, from its excitation gap, against the 32 a.u. of a run. Right: the dominant period of the first moment after T+ against the gap's, where at least one period fits. Points on the line move at the gap's period. Points below it are asymmetric wells whose first moment is led by a faster motion inside one well. Training and validation families.](figures/distributions.png)

*Left: response sizes by class. Middle: the slowest period of each system, from its excitation gap, against the 32 a.u. of a run. Right: the dominant period of the first moment after T+ against the gap's, where at least one period fits. Points on the line move at the gap's period. Points below it are asymmetric wells whose first moment is led by a faster motion inside one well. Training and validation families.*

| Drive | Trajectories | Median of the largest D | Largest |
| --- | --- | --- | --- |
| T+ | 168 | 3.0 × 10⁻² | 1.7 × 10⁻¹ |
| T− | 168 | 3.0 × 10⁻² | 1.7 × 10⁻¹ |
| B+ | 168 | 3.5 × 10⁻² | 1.8 × 10⁻¹ |
| B− | 168 | 3.5 × 10⁻² | 1.8 × 10⁻¹ |
| L | 168 | 1.9 × 10⁻² | 4.2 × 10⁻² |
| W | 168 | 9.3 × 10⁻³ | 1.3 × 10⁻² |

Period of the first moment after the last switch, training trajectories: 56 below floor, 451 longer than record, 501 ok. A record shorter than one period has no period, only a lower bound.

![The largest share of the electron outside the central 128 points during each driven trajectory, by drive and class. Training and validation families.](figures/escape.png)

*The largest share of the electron outside the central 128 points during each driven trajectory, by drive and class. Training and validation families.*

![The density over the whole stored box, on a logarithmic scale, for the family with the largest share outside the window (V1D046).](figures/reach.png)

*The density over the whole stored box, on a logarithmic scale, for the family with the largest share outside the window (V1D046).*

| Drive | Largest share outside the central 128 points |
| --- | --- |
| Z | 4.8 × 10⁻¹⁶ |
| T+ | 4.2 × 10⁻⁵ |
| T− | 4.2 × 10⁻⁵ |
| B+ | 6.9 × 10⁻⁵ |
| B− | 6.9 × 10⁻⁵ |
| L | 2.1 × 10⁻⁴ |
| W | 2.5 × 10⁻⁴ |

## 6. Training windows and the eight-in, eight-out pipeline

|  | Train | Validation | Test |
| --- | --- | --- | --- |
| Windows | 744,408 | 159,516 | 159,516 |
| Padded starts | 8,232 | 1,764 | 1,764 |
| Undriven, identical to the initial density | 106,344 | 22,788 | 22,788 |
| Prefix of B shared with its T | 57,064 | 12,608 | 12,040 |
| Mirror images | 61,512 | 13,280 | 13,196 |
| Neither repeat nor mirror | 519,656 | 110,876 | 111,528 |

Counts are from the table and the pulse parameters alone, for history 8, horizon 8 and stride 1 with the stationary start, so they include the test split without reading it.

| Check of the existing window pipeline | Status | Trajectories |
| --- | --- | --- |
| integrity | PASS | 1680 |
| crop | PASS | 1680 |
| assembly | PASS | 1428 |
| no future | PASS | 1428 |
| stationary start | PASS | 1428 |
| forecast drive | PASS | 1680 |
| drive table | PASS | 1680 |
| drive alignment | PASS | 816 |
| branch | PASS | 408 |
| boundaries | PASS | 1428 |
| dtype units | PASS | 1428 |
| input quality | PASS | 1428 |
| census matches table | PASS | 1680 |
| isolation | PASS |  |
| table matches run | PASS |  |
| repeats match table | PASS | 1428 |

Of the 252 test trajectories the window module read file bytes for the SHA-256, array headers, and schema_version, run_id, family_id, system_id, trajectory_id, drive_id, sector, x, t, u. It did not read the density and every field computed from it.

## 7. Baselines

![Copy and linear extrapolation at each forecast step. Left: median error by split. Middle: mean error over mean true change. Right: linear extrapolation by the kind of window.](figures/baselines.png)

*Copy and linear extrapolation at each forecast step. Left: median error by split. Middle: mean error over mean true change. Right: linear extrapolation by the kind of window.*

| Split | Baseline | Windows | Median, step 1 | Median, step 8 | 99th pct, step 8 | Largest, step 8 | Error / change, step 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | copy | 631,008 | 4.1 × 10⁻⁴ | 3.2 × 10⁻³ | 1.6 × 10⁻² | 2.8 × 10⁻² | 1.00 |
| train | linear | 631,008 | 2.4 × 10⁻⁵ | 8.4 × 10⁻⁴ | 3.9 × 10⁻³ | 6.7 × 10⁻³ | 0.26 |
| validation | copy | 135,216 | 4.8 × 10⁻⁴ | 3.8 × 10⁻³ | 2.2 × 10⁻² | 3.0 × 10⁻² | 1.00 |
| validation | linear | 135,216 | 2.9 × 10⁻⁵ | 1.0 × 10⁻³ | 5.4 × 10⁻³ | 7.4 × 10⁻³ | 0.26 |

Windows have eight exact input frames and eight targets on the central 128 points, stride one, switches included. A free rollout of either baseline from the stationary start never leaves the initial density, so its error is the response itself. A model is worth having where it beats linear extrapolation.

## 8. Reproduction and review

| Repeat | Compared | Largest D | Bitwise identical | Counts |
| --- | --- | --- | --- | --- |
| `v1-1e-r01` | 1680 of 1680 | 3.2 × 10⁻¹³ | 0 | yes |

Independent review by claude-numerics: recommendation **pass with reservations**. Predictions frozen before the run: 46 held, 7 missed, 2 not testable. Recommendation: pass with reservations for run v1-1e-001 and its check-001. All 1,680 stored densities agree with the reviewer's independent route to 1.45e-12 at every sample (limit 1e-6), the stored inputs equal the reviewer's bitwise, every exact relation holds at round-off, and the headline numbers of the check were reproduced from the archives. The reservations do not touch a trajectory: the check's info measures reach into the sealed test families, the index cannot record an incomplete pairing without a code change, and the independent comparison has no fixed anchor in the checker.

| # | Severity | Finding of the reviewer |
| --- | --- | --- |
| 1 | medium for phase 2, none for this run | The incomplete pairing cannot be recorded through the command line. |
| 2 | medium | The independent comparison has no fixed anchor. |
| 3 | low, but it bears on the sealed test split | The measures that decide nothing are taken for every trajectory, test families included: outcome.json holds their per-trajectory values (reach, separation), residuals.csv their series, and the printed summary names the worst case over all families. |
| 4 | low | A PASS made by a checker with uncommitted changes is accepted as evidence, and the index does not record the checker's revision.. |
| 5 | low, operational | Without --sectors the check asks for both sectors, so a one-electron run then gets REVIEW, and that attempt becomes the run's latest check and withdraws its evidence.. |
| 6 | low | The sum-rule guard is an info row and no check reads X, X2, N_left, E_kin, E_int or j_link. |
| 7 | low | On resume, an archive in the directory that the plan does not contain ends in a bare StopIteration from next() instead of a named refusal. |
| 8 | low, evidence trail | Two texts are called Revision 2. |

After the review the checker was changed, with a test for each change, and the protocol became Revision 3. Fixed: the measures that only describe the physics are no longer taken for test families (finding 3); every planned one-electron trajectory must be compared with the independent route and be one the reviewer froze, whatever the hash list in the checkout holds (finding 2); a check asked for no sectors takes those the run declares (finding 5); the stored moments are held to the stored density (part of finding 6); a resume that finds an archive the run does not plan says so (finding 7); the protocol text has its own revision number (finding 8). Left open: an incomplete pairing still cannot enter the index without a person accepting a REVIEW, which matters when the two-electron sector is generated and is Jack's to decide (finding 1); the evidence rule accepts a check made from a dirty checkout (finding 4), though this run's check was made from a clean one; the stored energies and flux are held to nothing (rest of finding 6). The check shown here is the first one, made before these changes. Its outcome and residual table hold measures of the 36 test families that nobody used, and section 10 of the protocol records that.

Stored X, X2 and N_left against the same sums over the stored density, on all 1680 archives, read only, after the review: largest difference exactly zero (limit 1.0 × 10⁻¹⁰).

Tests: 1579 passed in 299.23s (0:04:59).

## 9. Readiness for the first transformer

The lead recommends starting the first transformer on this sector. The data needs no change. The points listed under Readiness are for the model code and the training plan.

| # | For the model code and the training plan |
| --- | --- |
| 1 | The window builder does not hand out the drive rows of forecast steps 2 to 8: a caller has to slice rows k+1 to k+7 itself, and a slice past the end returns fewer rows without an error. A small function that checks the range should come with the model code. |
| 2 | Scaling statistics exist for the density, the drive and the potential only. The scheme predicts changes of the density, which have none yet. |
| 3 | The copy forecast from a stationary start never leaves the initial density, and the undriven trajectories and shared prefixes are repeats. Sampling has to weight or drop them. |
| 4 | Under L and W the stored density departs from a larger box after about 20 a.u. No end mask is stored. One can be applied at training. |
| 5 | Held-out families lie outside the training range in A1 of the single class (test), w2 of the asymmetric class (validation), each by one or two lattice steps and inside the sampled range. |

## 10. Commands

`python experiments/E001/v1_report.py --run runs/E001/v1-1e-001 --reproduction runs/E001/v1-1e-r01-compare --moments runs/E001/v1-1e-001-readout-notes/moments.json --out runs/E001/v1-1e-001-readout-b`

`python experiments/E001/run.py --stage v1 --run-dir runs/E001/v1-1e-001 --sectors 1e` · `python experiments/E001/check.py --stage v1 --run-dir runs/E001/v1-1e-001 --sectors 1e` · `python experiments/E001/v1_index.py --out <index>.json runs/E001/v1-1e-001`
