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

**A fault found while this stage was built, before any official run.** For two electrons, iDEA 1.1.0 cannot propagate a drive that is exactly zero at the last grid point: it builds the perturbation as a sum of Kronecker products in SciPy's DIA format, a diagonal that ends in exact zeros is stored shorter, and SciPy's addition then raises an error. L and W are Gaussians and underflow to exact zeros far from the wells, so on these wide grids every driven step failed. B+ is non-zero everywhere and never met this, which is why the box study ran. The adapter now hands iDEA the smallest positive number at the last point of such a row. That adds at most 10⁻³²³ hartree to a diagonal entry of order 25 hartree, so the Hamiltonian iDEA propagates with is bit for bit the one the drive defines. The drive that is stored and checked is the recipe's, zeros included. The agreement with the independent route, {independent_d}, is the evidence that the trajectories are the intended ones.

## results
Under L the production box is {result_L}. Under W it is {result_W}.

## estimate
Labelled as an estimate throughout, and deciding nothing. The comparison above is between two finite boxes, so it is blind to anything the ±80.9 bohr box's own walls send back. The protocol estimates that from the lattice's largest group velocity, 5 bohr per a.u. What the drive sheds starts within ±12.9 bohr, so it cannot reach the far wall before 13.6 a.u., and to be back inside ±40.9 bohr by 32 a.u. it has to reach that wall by 24 a.u. At 18.8 a.u., half way between, everything that can return in time lies at or beyond ±54.9 bohr, whether it has already turned round or not. For the central 128 points the same argument gives 16.0 a.u. and ±68.9 bohr. The allowance is 2 √(M / N), with M the mass found there. It is exact for one electron and leaves out a term linear in M for two. The speed limit is not strict: the lattice propagator has a small tail ahead of the front.

For L the allowance on the whole grid is {allowance_full_L}, from {allowance_mass_full_L} electrons, and the largest D plus its allowance is {with_allowance_L}. For W it is {allowance_full_W}, from {allowance_mass_full_W} electrons, and the largest D plus its allowance is {with_allowance_W}.

## finding
The production box, walls at ±40.9 bohr, is {validated} under Jack's rule. Under L it is {result_L}. Under W it is {result_W}. Under B+ the same comparison gave {bplus_max_d} in the box study. Three systems, two sectors.

## recommendation
NOT WRITTEN. Owner: Claude Code

## discussion
NOT WRITTEN. Owner: Claude Code

## conclusion
NOT WRITTEN. Owner: Claude Code

## commands
Run from the project root with the project environment, one BLAS thread, clean tree:

| Step | Command |
| --- | --- |
| Tests | python -m pytest -q experiments/E001 agent_connection |
| Generate | python experiments/E001/run.py --stage lw --run-dir runs/E001/lw-001 |
| Check | python experiments/E001/check.py --stage lw --run-dir runs/E001/lw-001 |
| Report | python experiments/E001/lw_report.py --run runs/E001/lw-001 --out runs/E001/lw-001/readout |

A reproduction is the Generate and Check commands in a clean clone of the run's revision with a new run ID, then compare_runs.py on the two run directories, and the Report command with one --reproduction argument for the comparison.

Machine-readable results are beside this report: metrics.json, residuals_summary.csv, manifest_compact.json and test_log.txt. The full residual table stays with the run, and its SHA-256 is in the check outcome. Raw trajectories stay local, outside Git.
