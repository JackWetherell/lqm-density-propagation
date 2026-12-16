# Interpretation for the report of the L and W validation

Written by the lead developer. Each `## key` below is one passage of the report. Measured values
are quoted by name in braces and filled in by lw_report.py from the measurement, so no number
here can differ from the tables. Statements of interpretation say so.

## aim_and_method
**Aim.** Jack decided on 15 December 2026 that Dataset v1 is simulated and stored with walls at ±40.9 bohr, all 408 points, for 32 a.u., subject to this test. The box study had compared that box with one twice its size under drive B+ only, and the pilot shows that L and W put more density at the walls than B+ does. The protocol was fixed and committed before any trajectory of this study existed.

**Systems and runs.** The three sentinels of the pilot, S3 (single well), D3 (symmetric double well) and A3 (asymmetric double well), with one and with two electrons. Each runs undriven (Z), under L, a Gaussian bump of 0.08 hartree placed 0.5 bohr to the right of the rightmost well, and under W, the wells made 4% deeper, each for the first 1 a.u. Every case runs on walls at ±40.9 bohr (408 points) and at ±80.9 bohr (808 points): 36 trajectories in one run, none reused. Spacing 0.2 bohr, time step 0.05 a.u., 640 intervals. Hartree atomic units throughout.

**Comparison.** The grids are nested, so the density of the smaller box is compared with the larger one on the larger grid after extension with zeros. Nothing is renormalised or interpolated. For N electrons D(a, b) = dx Σ |a − b| / (2N), as in the brief. This counts in full the mass the larger box holds beyond ±40.9 bohr. The restricted distance is the same sum over central points only.

**The rule,** fixed by Jack before the measurement. Walls at ±40.9 bohr are accepted for a drive if D between the two boxes is at most 10⁻⁴ at every stored sample, for all six systems. The first sample above 10⁻⁶ is reported beside it and decides nothing.

**What the rule is not.** It compares two finite boxes. It does not bound the error of either against an unbounded domain. How far the larger box is free of its own walls is an estimate, in section 4.

**No wavefunction on disk.** Every state was held in RAM, reduced to densities and diagnostics, and discarded. The storage audit of the run found no state file.

## validation
Every trajectory was held to the limits of the brief on its own grid, with its own undriven control. The independent route was written by `claude-numerics` from the equations and frozen in its own worktree before this run existed. It does not use iDEA.

**A fault found while this stage was built, before any official run.** For two electrons, iDEA 1.1.0 cannot propagate a drive that is exactly zero at the last grid point: it builds the perturbation as a sum of Kronecker products in SciPy's DIA format, a diagonal that ends in exact zeros is stored shorter, and SciPy's addition then raises an error. L and W are Gaussians and underflow to exact zeros far from the wells, so on these wide grids every driven step failed. B+ is non-zero everywhere and never met this, which is why the box study ran. The adapter now hands iDEA the smallest positive number at the last point of such a row. That adds at most 10⁻³²³ hartree to a diagonal entry of order 25 hartree, so the Hamiltonian iDEA propagates with is bit for bit the one the drive defines. The drive that is stored and checked is the recipe's, zeros included. The agreement with the independent route, {independent_d}, is the evidence that the trajectories are the intended ones. The reviewer reproduced the fault in iDEA on a small system, confirmed that the Hamiltonian built from the adapter's row equals the intended one in every entry, and found the propagated state bit for bit the same whatever small value sits at that point.

**What the review found in the code, after the run.** Five defects in the checker and in this report's generator, none touching this run, all fixed before this report was generated and each pinned by a test. The check required one case compared with the independent route where it must require every case the reviewer froze. The report printed the rule's answer even when the check had failed. A distance a hair above the level could print as the level in the ten-digit table and read as inside. Two wordings were loose: a sum printed beside a term from another system, and a tie between systems named as one. `check-001` was made before the first of these fixes and compared all 36 cases.

## results
Under L the production box is {result_L}. Under W it is {result_W}.

## estimate
Labelled as an estimate throughout, and deciding nothing. The comparison above is between two finite boxes, so it is blind to anything the ±80.9 bohr box's own walls send back. The protocol estimates that from the lattice's largest group velocity, 5 bohr per a.u. What the drive sheds starts within ±12.9 bohr, so it cannot reach the far wall before 13.6 a.u., and to be back inside ±40.9 bohr by 32 a.u. it has to reach that wall by 24 a.u. At 18.8 a.u., half way between, everything that can return in time lies at or beyond ±54.9 bohr, whether it has already turned round or not. For the central 128 points the same argument gives 16.0 a.u. and ±68.9 bohr. The allowance is 2 √(M / N), with M the mass found there. It is exact for one electron and leaves out a term linear in M for two. The speed limit is not strict: the lattice propagator has a small tail ahead of the front.

For L the largest allowance on the whole grid is {allowance_full_L}, from {allowance_mass_full_L} electrons, and the largest sum of a system's D and its own allowance is {with_allowance_L}. For W the allowance is {allowance_full_W}, from {allowance_mass_full_W} electrons, and the largest sum is {with_allowance_W}.

The reviewer showed before the run, from the equations, that this allowance could not come out below 10⁻⁴ for either drive: it counts everything faster than about 2.9 bohr per a.u., puts it all on the bound density at once and takes a square root. So the line above was settled in advance and certifies nothing. What does bear on the comparison box is the direct measurement below.

## larger_box
The reviewer's own diagnostic, outside the protocol and deciding nothing. With its independent route, which does not use iDEA and agrees with the stored densities to {independent_d}, it ran L and W on all six systems in a box of 1,088 points with walls at ±108.9 bohr. At the lattice's speed limit nothing shed near the wells can reach that wall and be back inside ±40.9 bohr within the run, so that box needs no allowance.

The ±80.9 bohr run stays within {g808_error_L} of it under L and {g808_error_W} under W on the production grid. The comparison box of this study was therefore good enough: what its own walls add is less than a five-hundredth of the departure measured, under either drive. Read against the larger box, the rule gives {larger_box_answer}.

## finding
The production box, walls at ±40.9 bohr, is {validated} under Jack's rule. It agrees with the ±80.9 bohr box through {through_rule_L} a.u. under L and through {through_rule_W} a.u. under W, of 32. D reaches {max_d_L} under L and {max_d_W} under W, against {bplus_max_d} under B+ in the box study. Three systems, two sectors.

## recommendation
Lead's judgement, for Jack to decide: do not generate Dataset v1 at ±40.9 bohr for 32 a.u. Jack made that plan subject to this test, and it is not passed. Either shorten every trajectory to what the box supports, {supported_au} a.u. at most and less with a margin (about {hours_supported} h in one process), or first test a smooth pulse envelope, which by the lead's reasoning sheds far less of the fast tail that causes this: one more run of this size, about {run_minutes} minutes. The lead recommends the test first. Next owner: Jack, with Athena.

## discussion
**Measured.** Under L, {over_L} of the six systems exceed the level, and the largest D is {ratio_L_bplus} times the largest under B+. Under W, {over_W} of six exceed it. The departure is not only mass beyond the walls: on the central 128 points the two boxes differ by up to {central_128_L} under L and {central_128_W} under W. The mass the larger box holds beyond ±40.9 bohr reaches {escaped_g408_L} electrons under L and {escaped_g408_W} under W.

**Why L and W are worse than B+.** The lead's interpretation, which the reviewer derived from the equations before the run and froze as a prediction. A tilt varies slowly in space. L is a bump 0.55 bohr wide and W acts on the wells themselves, so each reaches large wavenumbers, and a pulse that switches on and off within one interval has no cut-off in energy. Together they shed a small, fast tail. The figure shows its timing: D leaves round-off near 8 a.u., when the fastest wave the lattice carries, 5 bohr per a.u., has reached a wall 40 bohr away, and it passes 10⁻⁴ after 20 a.u., when parts moving at about 4 bohr per a.u. have reached the wall and come back to the wells. There they interfere with the bound density, which is why a returned mass far below 10⁻⁴ moves D by more than 10⁻⁴.

**What the lattice has to do with it.** Parts that fast sit high in the band of the three-point kinetic operator, where it no longer follows the continuum. The result is a statement about this lattice model, which is what Dataset v1 would hold. It is not a statement about the continuum.

**What this is not.** Three hand-picked systems are not the 240 families of Dataset v1. S3 with two electrons sets the limit under L, and a deeper or narrower well may shed more. The durations here are limits for these three systems and need a margin. T+, T− and B− were not run on these boxes.

**Ways forward, for Jack to choose.** None is measured beyond what this report and the box report hold.

| Option | What it keeps | What it costs or risks |
| --- | --- | --- |
| Shorten every trajectory to what the box supports | The box, the drives, the storage contract | {supported_au} a.u. at most, {supported_intervals} of 640 intervals, and less with a margin. About {hours_supported} h in one process where 32 a.u. takes {hours_full} h |
| A smooth pulse envelope for every drive | Possibly 32 a.u., possibly a smaller box | A change to the drives of the brief. Not measured: it needs this test again, about {run_minutes} minutes |
| Weaker L and W, or neither | 32 a.u. for the tilts | Less variety of drive, and a new test for whatever replaces them |
| Walls at ±80.9 bohr or beyond | The drives and 32 a.u. | {wall_2e_large} s per two-electron trajectory against {wall_2e_small} s, so about {hours_large} h in one process |
| Store 32 a.u. and mark the samples that can be used, drive by drive | The stored data | The limits are known for three systems only |

## conclusion
Under drives L and W the box with walls at ±40.9 bohr does not agree with the box at ±80.9 bohr to D = 10⁻⁴ for 32 a.u. It agrees through {through_rule_L} a.u. under L and through {through_rule_W} a.u. under W. Under B+ it agreed for the whole run.

One recommendation: do not start Dataset v1 at ±40.9 bohr for 32 a.u. Choose first between a shorter trajectory and a smoother pulse. The shorter trajectory needs no further test and takes about {hours_supported} h in one process, once the sampling law and the generator of Dataset v1 exist. The smoother pulse needs one more run of this size before anything is generated, and may allow the full 32 a.u. or a smaller box. The lead would run that test first.

## commands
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
