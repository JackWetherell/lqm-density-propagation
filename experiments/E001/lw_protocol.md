# E001 · L and W on the production box · Protocol

**Revision 1, 15 December 2026 UTC.** Written by Claude Code, lead developer, from Jack's decisions of the same day. Fixed and committed before any trajectory of this study exists. It follows [brief.md](brief.md), Revision 1, and changes none of its limits. [box_protocol.md](box_protocol.md), Revision 3, and its run `box-001` stay as they are.

Hartree atomic units throughout: lengths in bohr, times in a.u., energies in hartree.

## 1. Question

Jack decided that Dataset v1 is simulated and stored with walls at ±40.9 bohr, all 408 points, for 32 a.u., subject to this validation. The box study showed that box agreeing with one twice its size under drive B+. The pilot showed that drives L and W put more density at the walls than B+ does. The question here: **under L and under W, does the ±40.9 bohr box still agree with the ±80.9 bohr box for the whole 32 a.u.?**

## 2. Systems and runs

- **Systems.** The three sentinels of the pilot, S3, D3 and A3, with one and with two electrons. Six systems.
- **Boxes.** `g408`: 408 interior points, walls ±40.9 bohr, the production box. `g808`: 808 interior points, walls ±80.9 bohr, the comparison box. Spacing 0.2 bohr, time step 0.05 a.u., 640 intervals, 641 stored samples at t_k = 0.05 k.
- **Drives**, as section 4 of the brief defines them: Z (none), L (`+0.08 g(x, cR + 0.5, 0.55) P[k]` hartree) and W (`+0.04 v0(x) P[k]`), with `P[k] = 1` for `0 ≤ k < m` and m = 20 for all three sentinels.
- **Run.** 36 new trajectories in one run, `lw-001`: 6 systems × 2 boxes × 3 drives. Nothing is reused from another run, so every ground state of this run has its own undriven control.
- **Not run.** T+, T−, B− and B+ on these boxes. B+ is in `box-001`. Section 7 says what that leaves open.

## 3. Definitions

For N electrons and two densities on nested grids, D(a, b)_k = dx Σ |a_k − b_k| / (2N) on the larger grid, after the smaller density is extended with zeros. Nothing is renormalised or interpolated. This counts in full the mass the larger box holds beyond the walls of the smaller one.

The **restricted distance** on a set of central points is the same sum over those points only: the central 408 (the whole production grid), 208, 168 and 128 points. It leaves out what lies beyond them.

A level is exceeded at a first stored sample. The sample before it is the last one inside the level.

## 4. Mandatory checks

Each has the limit the brief gives it. One failure makes the verdict of the check REVIEW.

| Check | Limit |
| --- | --- |
| Storage audit, and no file that holds or could hold a state | 0 problems, 0 files |
| Admission of all 12 ground states, as in the brief | as in the brief |
| Particle number and norm of every stored sample | error ≤ 10⁻⁸ |
| Smallest density | ≥ −10⁻¹² bohr⁻¹ |
| Stored grid, times, static potential and drive equal the recipe | exactly, to 10⁻¹² |
| Undriven run of every system on its own grid: D to its own first sample | ≤ 10⁻⁶ |
| One source revision, clean tree | exactly |
| Coverage: all 36 planned trajectories, no other | exactly |
| `lw.initial`: D(g408, g808) at sample 0, every system and drive | ≤ 10⁻⁶ |
| `lw.undriven`: D(g408, g808) of the Z runs at every sample | ≤ 10⁻⁶ |
| `lw.independent`: D between each stored density and the reviewer's independent route, at every sample, for every case the reviewer froze | ≤ 10⁻⁶ |

The protocol asks the reviewer to freeze all 36 cases. If its compute rule admits fewer, the report says which were not compared.

## 5. Measured, deciding nothing in the check

For each system and each of L and W, at every sample:

- D(g408, g808), with its largest value, the first sample above 10⁻⁶ and above 10⁻⁴, and the last sample inside each;
- the restricted distance on the central 408, 208, 168 and 128 points, with the same summaries;
- the mass the ±80.9 bohr run holds beyond ±40.9 bohr and beyond ±12.9 bohr;
- the largest population within 1 bohr of the walls of each box, at any time.

## 6. The rule, fixed before measuring

Jack's rule of 15 December 2026:

> Walls at ±40.9 bohr are **accepted for a drive** if, for all six systems, D(g408, g808) ≤ 10⁻⁴ at every stored sample from 0 to 640.

- D is the distance of section 3 with extension by zeros, the stricter of the two measures.
- Otherwise the box is **not accepted** for that drive, and the report gives the last sample inside the level, the earliest over the six systems, as the duration the box supports for it.
- The same is reported at 10⁻⁶, beside it. It decides nothing.
- The production box is validated by this study when it is accepted for both L and W.

**What the rule is and is not.** It is a comparison of two finite boxes. It does not bound the error of either against an unbounded domain. How far the ±80.9 bohr box is itself free of its own walls is an estimate, reported beside the result and labelled so:

- A wave packet on this lattice travels at 1/dx = 5 bohr per a.u. at most. What the drive sheds starts within ±12.9 bohr at t ≥ 0, so it cannot reach the far wall before t_e = (80.9 − 12.9) / 5 = 13.6 a.u. To be back inside ±a by 32 a.u. it has to reach that wall by t_l = 32 − (80.9 − a) / 5.
- At the time t_p = (t_e + t_l) / 2, everything that can return in time lies at or beyond r_p = 80.9 − 5 (t_l − t_e) / 2, whether it has already turned round or not. For the whole production grid, a = 40.9: t_p = 18.8 a.u. and r_p = 54.9 bohr. For the central 128 points, a = 12.9: t_p = 16.0 a.u. and r_p = 68.9 bohr.
- The **allowance** is 2 √(M / N), with M the mass the ±80.9 bohr run holds at |x| ≥ r_p at t_p. It is exact for one electron and leaves out a term linear in M for two.
- The speed limit is not a strict one: the lattice propagator has a small tail ahead of the front.

The report states, for each drive, the largest D, the allowance, and whether D plus the allowance is still within 10⁻⁴. A result that holds only without the allowance is reported as such. The decision rule above is on the measured D alone, as Jack approved it.

## 7. What this study does not establish

- Three hand-picked systems are not the 240 families of Dataset v1. A deeper or wider well, or a stronger drive, sheds more or less.
- T+, T− and B− were not run on these boxes. T+ is the first pulse of B+ and no more. T− and B− are mirror images of T+ and B+ only for a potential that is symmetric about the centre of the grid, which of the three sentinels is D3 alone. In the pilot, T+ and T− put less population at the nominal walls than B+ does, and B− about as much.
- Nothing compares the ±80.9 bohr box with a larger one.

## 8. Commands

From the project root, project environment, one BLAS thread, clean tree:

| Step | Command |
| --- | --- |
| Tests | python -m pytest -q experiments/E001 agent_connection |
| Generate | python experiments/E001/run.py --stage lw --run-dir runs/E001/lw-001 |
| Check | python experiments/E001/check.py --stage lw --run-dir runs/E001/lw-001 |
| Report | python experiments/E001/lw_report.py --run runs/E001/lw-001 --out runs/E001/lw-001/readout |

Expected cost, an estimate from `box-001`: about 42 minutes of one-thread compute and a peak of about 7 GiB for the run, and about 12 minutes for the check. No wavefunction is written anywhere: states are held in RAM, reduced and discarded, by the generator, the checker, the reviewer and the tests alike.

## 9. Out of scope

No trajectory of Dataset v1, no sampling law, no change to the archive schema, no training. A result against the rule is reported to Jack and decides nothing by itself.
