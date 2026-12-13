# E000 report · run-001

**iDEA reproduces the independent reference on this grid.** Run `run-001` passes every acceptance check in the [brief](brief.md). The largest distance between the iDEA and reference densities is D = 6.0 × 10⁻¹⁴, at s = +1 and t = 4.00 a.u., against a limit of 10⁻⁶. All five deliberate errors fail the check.

A pass supports a pilot at this discretisation. It establishes neither continuum accuracy nor learnability.

## Run identity

| Item | Value |
| --- | --- |
| Run ID | `run-001` |
| Code revision | `ec1ce2077f89bee40a24722e04a6440328e9f111` on `claude/e000-idea`, clean tree |
| Review head | The commit that adds this report. Code files are unchanged from the code revision. |
| Solver | `iDEA-latest` 1.1.0 from PyPI, wheel SHA-256 `6b21f8b168e92a2fba15077bc870d61eedfeb3ebb91208d9ff19dab5d7bdb8ba`. The installed sources are identical to `JackWetherell/iDEA` at `0e136e4`, "Release 1.1.0". |
| Environment | Python 3.11.4, NumPy 2.4.6, SciPy 1.17.1. All 103 resolved packages are in [requirements-lock.txt](../../requirements-lock.txt). |
| Machine | Holly, i9-11900K, Linux x86_64. CPU only, `OPENBLAS_NUM_THREADS=1`. |
| Precision | float64 and complex128 throughout |
| Seeds | None set. See [Repeatability](#repeatability). |
| Raw output | `runs/E000/run-001/` on Holly, not committed |

Raw files and their SHA-256:

| File | Contents | SHA-256 |
| --- | --- | --- |
| `idea.npz` | The candidate: `x`, `t`, `signs`, `n` with the density computed directly | `e93592772efea8be2d2b289449bc4b48d35b064c2174cc8b269c221b4fba2def` |
| `idea_observable.npz` | Same layout, with iDEA's built-in density observable | `f722fbe69db714610a88611068154a5567c492ddb963a70eb2c5c35fb37a6c03` |
| `raw.npz` | Wavefunctions `td_space` (3, 81, 79, 79), their norms and the ground state | `05f282e3d9cc58078ec3f8f3c92f3f8c117ed2457fe3fbd70ff6dd0f84f781f9` |

The run directory also holds `run.json` (provenance, configuration, diagnostics, timings), `log.txt`, `check.txt` and `test_log.txt`.

## Commands

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E000/idea_adapter.py --run-id run-001
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E000/reference.py --check runs/E000/run-001/idea.npz
OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E000/residuals.py runs/E000/run-001
E000_RUN_DIR=runs/E000/run-001 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest experiments/E000 -v -rP
```

The adapter took 1.4 s of wall time: 0.05 s for the ground state and 0.23, 0.27 and 0.24 s for the propagations at s = 0, +1 and −1. The check took 0.8 s and the test suite 7.7 s.

## Acceptance checks

The check printed:

```text
Maximum number error 5.951e-14, minimum density 3.612e-11
Maximum TV 6.001e-14 at sign 1, time 4.00 a.u.
Zero-drive drift TV 1.479e-14, mirror residual TV 1.101e-15
PASS
```

| Check | Pass condition | run-001 | Result |
| --- | --- | --- | --- |
| Particle number | \|Δx ∑ n − 2\| ≤ 10⁻⁸ | 5.95 × 10⁻¹⁴ | Pass |
| Positivity | minimum density ≥ −10⁻¹² bohr⁻¹ | +3.61 × 10⁻¹¹ bohr⁻¹ | Pass |
| Independent reference | D(iDEA, reference) ≤ 10⁻⁶ | 6.00 × 10⁻¹⁴ at s = +1, t = 4.00 | Pass |
| Stationary control | D(zero drive, its initial density) ≤ 10⁻⁶ | 1.48 × 10⁻¹⁴ | Pass |
| Reflection control | D(positive drive, reversed negative drive) ≤ 10⁻⁶ | 1.10 × 10⁻¹⁵ | Pass |
| Deliberate errors | Each must fail | All five fail. See [Controls](#controls). | Pass |

Each value is the worst over all relevant times and signs. Nothing was renormalised.

## Residuals by sign and time

[residuals.csv](residuals.csv) has one row for each of the 3 signs and 81 times. Its columns are D against the reference for both densities, the particle-number error, the minimum density, both first moments, the distance from the initial density and the mirror residual.

| Sign | Largest D | At time (a.u.) | Mean D | First moment at t = 4, iDEA (bohr) | First moment at t = 4, reference (bohr) |
| --- | --- | --- | --- | --- | --- |
| 0 | 4.31 × 10⁻¹⁴ | 3.95 | 2.90 × 10⁻¹⁴ | 0.000000000000 | 0.000000000000 |
| +1 | 6.00 × 10⁻¹⁴ | 4.00 | 3.27 × 10⁻¹⁴ | −0.200503424719 | −0.200503424719 |
| −1 | 5.50 × 10⁻¹⁴ | 4.00 | 3.18 × 10⁻¹⁴ | +0.200503424719 | +0.200503424719 |

**First discrepancy.** At t = 0 the two ground-state densities already differ by D = 9.8 × 10⁻¹⁵. This is the same for all three signs because one ground state is reused. No sample exceeds the tolerance, so there is no first failing sample.

**Largest discrepancy.** D = 6.00 × 10⁻¹⁴ at s = +1, t = 4.00, the last sample.

**Shape.** D grows roughly linearly, by about 10⁻¹⁴ per atomic unit of time, and shows no step at the pulse boundary: it is 1.9 to 2.7 × 10⁻¹⁴ at t = 0.95, 1.00 and 1.05. The particle-number error of the direct density also grows linearly, to +6 × 10⁻¹⁴. Both are consistent with rounding accumulated over 80 steps. For scale, the driven response D(n(t), n(0)) is 1.9 × 10⁻³ at t = 0.5 and 3.4 × 10⁻² at t = 4, eleven orders of magnitude above the discrepancy.

![First moment and distance to the reference against time](first_moment_and_tv.png)

Top: first moment for the three drives. Lines are iDEA and dots are the reference at every eighth sample. Bottom: D between the iDEA and reference densities on a logarithmic axis, with the 10⁻⁶ tolerance.

## Controls

Each control writes a modified copy of `run-001/idea.npz` and runs the frozen `reference.py --check` on it. Swapped signs and the frozen trajectory come from the brief. Jack requested the pulse-indexing and norm-drift controls on 2026-12-12. Five rows are deliberate errors that must fail. The last row is expected to pass, for the reason given below the table.

| Control | What changed | Number error | Largest D against the reference | Verdict |
| --- | --- | --- | --- | --- |
| Unmodified run | Nothing | 5.95 × 10⁻¹⁴ | 6.00 × 10⁻¹⁴ | PASS |
| iDEA observable | Built-in density observable on the same run | 1.33 × 10⁻¹⁵ | 7.17 × 10⁻¹⁴ | PASS |
| Swapped pulse signs | The s = +1 and s = −1 trajectories exchanged | 5.95 × 10⁻¹⁴ | 6.73 × 10⁻² at t = 4.00 | REVIEW |
| Frozen trajectory | Every frame replaced by the initial density | 4.44 × 10⁻¹⁶ | 3.37 × 10⁻² at t = 4.00 | REVIEW |
| Pulse one row early | s = +1 rerun with the pulse in `v_ptrb` rows 0 to 19 | 5.95 × 10⁻¹⁴ | 1.60 × 10⁻³ at t = 4.00 | REVIEW |
| Pulse one row late | s = +1 rerun with the pulse in rows 2 to 21 | 5.95 × 10⁻¹⁴ | 6.25 × 10⁻⁴ at t = 2.45 | REVIEW |
| Norm drift, direct density | Wavefunction norm squared scaled by 1 − 10⁻⁶ t/4 | 2.00 × 10⁻⁶ | 5.00 × 10⁻⁷ | REVIEW |
| Norm drift, iDEA observable | The same drifted wavefunction through the built-in observable | 1.33 × 10⁻¹⁵ | 7.17 × 10⁻¹⁴ | PASS |

Two of these explain choices in the adapter.

- **Pulse rows.** iDEA's `propagate` steps from `t[j-1]` to `t[j]` using `v_ptrb[j]` and never reads row 0. The 20-interval pulse therefore sits in rows 1 to 20. Rows 0 to 19 are what the mask `t < 1` selects, and that drives only 19 intervals. A unit test pins this convention on a small system.
- **Norm drift.** The drift is sized so that only the particle-number check can catch it: D stays at 5 × 10⁻⁷, inside its limit. iDEA's density observable divides every frame by its norm, so the same faulty wavefunction passes all checks through it. The last row is that blind spot, shown on purpose. The candidate density is therefore computed directly from `td_space`.

## How the brief maps onto iDEA

| Brief | iDEA 1.1.0 | Evidence |
| --- | --- | --- |
| 79 interior points, −7.8 to +7.8 bohr, Δx = 0.2 | `x = np.linspace(-7.8, 7.8, 79)` | Unit test |
| Dirichlet walls at ±8 | The finite-difference matrix is truncated at the ends of the grid, which is a zero one spacing beyond | Kinetic matrix equals the brief's tridiagonal to 10⁻¹¹ |
| Three-point kinetic matrix | `stencil=3`. The default is 13. | Same test |
| W = 1/(1 + \|x − y\|) | `softened_interaction(x, strength=1, softening=1)` | Equal to relative 10⁻¹⁴ |
| Two-electron Hamiltonian | `iDEA.methods.interacting.hamiltonian` | Equals the brief's matrix, assembled separately in the test, to 10⁻¹¹ in every element |
| Symmetric singlet ground state | `electrons="ud"`, `solve(k=0)` | Exchange asymmetry 4.6 × 10⁻¹⁴, eigenpair residual 4.3 × 10⁻¹⁴, E = −2.983603595873 Ha. The lowest antisymmetric spatial state is 0.133 Ha higher. |
| u = s × 0.05 x per electron for 0 ≤ t < 1 | `v_ptrb` rows 1 to 20, applied by iDEA to each electron | Unit tests and the pulse controls |
| Samples at Δt = 0.05 from 0 to 4 | `t = np.arange(81) * 0.05` | Unit test |

**No mismatch in the stencil or boundaries was found.**

### Internal substeps and tolerances

- **Ground state.** iDEA calls `scipy.sparse.linalg.eigsh(H, k=2, which="SA")` with SciPy's defaults: tolerance 0, meaning machine precision, and 20 Lanczos vectors. It requests two states for an up-down pair and returns the lower.
- **Propagation.** Each trajectory is 80 intervals of 0.05 a.u.: 20 driven, then 60 free. The split at t = 1 is exact because it falls between rows 20 and 21. Each interval is one call to `scipy.sparse.linalg.expm_multiply(-1j * dt * (H + V_j), psi)`, a truncated Taylor series with tolerance 2⁻⁵³. iDEA adds no substeps. The Hamiltonian is constant within an interval, so there is no time-step error to converge.
- **Inside one call.** For ‖Δt·H‖₁ ≈ 5.1, SciPy chooses one scaling step and Taylor degree 26 for the free intervals, 27 for the driven ones. I obtained this by calling SciPy's selection routine in a scratch probe. The run does not record it.
- **Reference.** `eigsh` with k = 1, tolerance 10⁻¹² and a start vector of ones, then `expm_multiply` in its interval form.

### Conversions

iDEA returns the spatial factor ψ(x₁, x₂, t) of the up-down pair, normalised so that ∑ |ψ|² Δx² = 1. The adapter computes the spin-summed density as the sum of both marginals,

```text
n(x, t) = Δx ∑ₓ′ |ψ(x, x′, t)|² + Δx ∑ₓ′ |ψ(x′, x, t)|²     in bohr⁻¹,
```

which equals 2 Δx ∑ₓ′ |ψ(x, x′, t)|² for a symmetric ψ. iDEA works in Hartree atomic units, so there are no unit conversions and no rescaling. The wavefunction norm stays within 2.9 × 10⁻¹⁴ of one. The direct density and iDEA's observable differ by at most 1.5 × 10⁻¹⁴ bohr⁻¹.

## Repeatability

The run is not bitwise reproducible. SciPy 1.17 draws the eigensolver's start vector from operating-system entropy unless the caller passes `v0` or `rng`. iDEA passes neither and offers no argument for them, so no seed can be set through its interface.

I repeated the documented commands in a fresh clone at the code revision, as `repro-001`. It passes the check with a largest D of 5.96 × 10⁻¹⁴, and all 23 tests pass against it. Its density differs from `run-001` by at most 1.4 × 10⁻¹⁴ bohr⁻¹, or D = 1.0 × 10⁻¹⁴. The sign of the ground-state wavefunction can flip between runs. The density is unaffected.

## Test log

All 23 tests pass against `run-001`. The full output is in `runs/E000/run-001/test_log.txt`.

```text
test_controls.py::test_genuine_output_passes PASSED
test_controls.py::test_idea_observable_output_passes PASSED
test_controls.py::test_swapped_pulse_signs_fail PASSED
test_controls.py::test_frozen_trajectory_fails PASSED
test_controls.py::test_incorrect_pulse_indexing_fails[one row early (t < 1 mask)] PASSED
test_controls.py::test_incorrect_pulse_indexing_fails[one row late] PASSED
test_controls.py::test_artificial_norm_drift_fails_with_the_direct_density PASSED
test_controls.py::test_artificial_norm_drift_is_hidden_by_the_idea_observable PASSED
test_idea_adapter.py::test_grid_and_times_match_the_brief PASSED
test_idea_adapter.py::test_kinetic_matrix_is_the_three_point_stencil_with_walls_at_8_bohr PASSED
test_idea_adapter.py::test_static_potential_and_interaction_match_the_brief PASSED
test_idea_adapter.py::test_many_body_hamiltonian_matches_the_brief PASSED
test_idea_adapter.py::test_ground_state_is_a_converged_symmetric_singlet PASSED
test_idea_adapter.py::test_interval_drive_is_twenty_tilted_intervals_then_zero PASSED
test_idea_adapter.py::test_idea_perturbation_puts_the_pulse_in_rows_1_to_20 PASSED
test_idea_adapter.py::test_idea_uses_row_j_for_the_interval_ending_at_t_j PASSED
test_idea_adapter.py::test_spin_summed_density_adds_both_marginals_without_renormalising PASSED
test_idea_adapter.py::test_adapter_never_imports_the_reference PASSED
test_idea_adapter.py::test_run_writes_the_layout_required_by_the_brief PASSED
test_idea_adapter.py::test_direct_density_agrees_with_idea_observable_on_a_healthy_run PASSED
test_idea_adapter.py::test_run_refuses_to_reuse_a_run_directory PASSED
test_residuals.py::test_tv_is_zero_for_equal_and_one_for_disjoint_two_electron_densities PASSED
test_residuals.py::test_residual_table_pairs_each_sign_with_its_mirror PASSED
============================== 23 passed in 7.67s ==============================
```

## Limits

- **Same discretisation only.** Both calculations solve the same 79-point problem. Agreement says nothing about convergence in Δx or box size.
- **Shared numerical kernels.** iDEA and the reference both call SciPy's `eigsh` and `expm_multiply`, from the same SciPy build. They use different entry points of `expm_multiply`, single-step and interval, but an error in the shared kernel would be common to both and invisible to this comparison.
- **Ad hoc check of that risk.** I built the brief's Hamiltonian as a dense 6241 × 6241 matrix and propagated with its full eigendecomposition from LAPACK, which uses neither kernel. That calculation agrees with `run-001` to D = 1.3 × 10⁻¹⁴ and with the reference to D = 7.2 × 10⁻¹⁴, so most of the iDEA-to-reference distance lies on the reference side. This was a scratch script. It is not committed and is not part of the acceptance evidence. Jack can decide whether it joins the protocol.
- **Independence.** The adapter shares no code or arrays with the reference, and a test enforces that it never imports it. It was not written blind: I had read the reference source and its quoted first moments beforehand.
- **Reference not audited here.** I ran `reference.py` unchanged and did not review it. That audit is Athena's.
- **Athena's separate calibration.** I have not seen it. Comparing the two is still to do.
- **Not pushed.** The branch is local to Holly. Review needs either an authorised push or an archive of the tracked files.

## Decision requested

Jack: accept, revise, rerun or stop. No pilot data has been generated and E001 has not been started.
