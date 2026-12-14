# E001 · Ground-truth electron density trajectories

**LQM · Experimental brief · Revision 1 · 14 December 2026 UTC**  
Jack Wetherell leads the science. Athena specifies the experiment and reviews the evidence. Claude Code leads implementation.

**Question.** Can we generate reproducible, numerically resolved density responses across unseen one-dimensional potentials, and how hard are they to forecast from a ground-state start?

**Decision.** After calibration and the pilot, Jack chooses whether to freeze Dataset v1, revise the physics or sampling, or stop. E001 supplies reusable trajectories and a baseline. E002 will compare memory lengths and model inputs. Keep those choices open.

> **No wavefunctions on disk.** Use states in RAM to calculate densities and observables. Discard them after reduction. This applies to every electron count, every run, every test and every reviewer. Section 5 defines the storage contract.

**Required return to Jack.** A measured lab report in PDF and Markdown, with a one-page experimental readout first, backed by machine-readable results. Produce a partial readout even if calibration fails. Section 9 is the report specification.

## 1. Start here, Claude

Work in [JackWetherell/lqm-density-propagation](https://github.com/JackWetherell/lqm-density-propagation), reviewed at `440d9816e2306e5e3b0ab9b6417872cdb5b5d73e`. Read `CLAUDE.md`, `.claude/subagents.md`, `STATE.md`, the current brief and the `E001` mailbox thread. Check the actual head, changes, project environment and jobs on Holly. Preserve existing work.

1. Use the latest compatible main revision. Record its SHA, create a local `claude/e001-pilot` branch and place this file at `experiments/E001/brief.md`. Record its SHA-256 before measurement. Keep E000 frozen. Record Jack's E000 decision only as he states it.
2. Dispatch the five workers below. Implement and test the interfaces with synthetic arrays first. Use the project `.venv`, locked dependencies, one BLAS thread per process and CPU only. Start with one process. Measure time, peak RAM and bytes per trajectory before estimating a batch. Respect the worker compute limit in the handbook. Claude owns official runs.
3. Run **E001a** first. Proceed to **E001b** once its prerequisites pass. Stop after the pilot report for Jack's decision. **E001c is a proposed design for later approval.** No production generation, PyTorch installation, GPU training or transformer fitting in this handoff.
4. Work locally under the existing GitHub permissions. Use the permanent `agent-connection` branch for public-safe coordination only. Keep scientific data and unpublished findings local. Do not merge the mailbox branch into main.

The electron sectors, grid, time horizon, matched pilot, seven drive types and family split follow the planning discussion. The exact recipes, thresholds, file layout and command names below are Athena's proposed working defaults. Apply them consistently for this pilot. Flag necessary departures before measuring the affected cases. Preserve failed cases and version any amended protocol.

| Worker | First assignment | Return to Claude |
| --- | --- | --- |
| `claude-solver` | Implement iDEA ground states, interval drives, RAM-only reduction and a strict output writer. | Solver tests, conventions, timings and memory estimate. |
| `claude-data` | Implement the file validator, family grouping, manifests and one window builder shared by training and rollout. | Synthetic leakage tests, schema and split audit. |
| `claude-model` | Implement copy, linear extrapolation, forecast metrics and a test rollout loop in NumPy. | One-step and rollout results, with controlled failures. |
| `claude-numerics` | Independently derive the predictions and implement the calibration comparison. | Timestamped hashes of predictions and independent outputs, then per-case discrepancies and verdict. |
| `claude-repro` | Repeat calibration from a clean clone of the recorded code SHA and repeat one pilot family per class. | Commands, environment, comparison and storage audit. |

Give each worker a base SHA, owned files, test command, scratch path, thread and stop point. For numerics, supply the equations, cases and check command in this brief before any results. Freeze predictions and independent reduced outputs before opening the implementation, mailbox, state, tests or reports. The lead handles integration, official execution, commits and reports. Reproduction must detach **inside the clone** using `git -C "$clone" checkout --detach "$sha"`.

## 2. Fixed physical problem

Use Hartree atomic units throughout. Propagate a closed system from its nondegenerate ground state with a prescribed scalar potential applied per electron. Use `float64` for real arrays, `complex128` for in-memory propagation, iDEA-latest 1.1.0 with explicit `stencil=3`, and the project lock file.

| Quantity | Definition |
| --- | --- |
| Primary sector | Two interacting electrons, `"ud"`, ground state `k=0`, spatially symmetric singlet. |
| Matched control | One electron, `"u"`, same static potential, grid and perturbation. Keep sector IDs and scores separate. |
| Derived control | For two noninteracting opposite-spin electrons occupying the same orbital under a spin-independent drive, use twice the one-electron density. Label as derived. No extra trajectory or independent example. |
| Hamiltonian | `H[k] = Σᵢ (Tᵢ + v₀(xᵢ) + u[k](xᵢ)) + Σᵢ<ⱼ 1/(1 + abs(xᵢ − xⱼ))`. The pair sum is empty for one electron. |
| Space | 128 interior points. `x[i] = (i − 63.5) × 0.2` bohr for i = 0…127. End samples ±12.7 bohr. Dirichlet walls at ±12.9 bohr. |
| Kinetic energy | Tridiagonal, diagonal `1/dx²`, neighbours `−1/(2 dx²)`. Re-evaluate both the potential and interaction on every comparison grid. |
| Time | `t[k] = k × 0.05` a.u., k = 0…640. End at 32 a.u. Record 641 densities and 640 piecewise-constant drives. |
| Indexing | Drive `u[k]` acts on interval `[t[k], t[k+1])`. For iDEA interacting propagation use `v_ptrb[0] = 0` and `v_ptrb[1:] = u`. Test the one-electron path independently. |

Reuse one ground state per static potential and sector across the seven drives. Make each restart from a fresh in-memory copy. Keep the interaction fixed. Use a direct density calculation without frame renormalisation, smoothing, clipping or imposing symmetry.

**Admission.** Check the eigenpair residual on a Euclidean-unit vector (≤ 10⁻⁹ Ha), physical norm error (≤ 10⁻¹⁰), nodeless ground state up to global sign and numerical tails, and two-electron exchange symmetry (maximum absolute difference ≤ 10⁻¹⁰ in atomic units). Independently check the lowest two spatial energies. Use the exchange-symmetric subspace for the singlet excitation gap. Do not infer this gap from the energy ordering of unverified excited iDEA states. Flag a gap below 10⁻⁴ Ha or an unresolved ground-state ordering. Quarantine the whole matched family, report why and retain its ID. Never silently replace a failed pilot case.

## 3. E001a · Calibration before the pilot

Use the new grid and time horizon. The anchor has two Gaussian wells of depth 2 Ha, width 1.1 bohr and centres ±1.5 bohr, with the Gaussian convention in §4. For each sector run zero drive and both signs of `u(x,t) = ±0.05 x` on `[0,1)`, then zero. Compare at every frame. The old 79-point reference is specific to E000. Its numbers are not targets for this box.

**Independent route.** Build the Hamiltonian and pulse directly from the equations in a separate implementation. Do not import the adapter, share drive arrays or read its outputs before freezing. A tridiagonal spectral solve works for one electron. For two, use a separately assembled sparse Kronecker sum and segmented propagation, with an independent dense spectral cross-check on a reduced symmetric box grid of 32 interior points at the same walls (dx = 25.8/33 bohr). Explicitly name any common numerical kernels. Run the adapter on that reduced grid too. Compare densities, never eigenvector signs.

For N electrons define `D(a,b) = dx Σᵢ abs(aᵢ − bᵢ) / (2N)`. All bounds below use the worst relevant case and time. Report the first failure as well as the maximum.

| Required check | Acceptance condition |
| --- | --- |
| Every output | Correct shapes, units, intervals and ordering. Real finite observables. Maximum particle-number error ≤ 10⁻⁸. Minimum density ≥ −10⁻¹² bohr⁻¹. State norm error ≤ 10⁻⁸ before disposal. |
| Independent density | Maximum D ≤ 10⁻⁶ for both sectors and all anchor cases, including the reduced-grid cross-check. |
| Stationarity and reflection | Zero drive against its initial density, and the positive tilt against the reversed negative tilt for the symmetric anchor, each D ≤ 10⁻⁶. For asymmetric wells reflect both potential and drive. |
| Uniform potential | Add a spatially constant 0.1 Ha for the first 20 intervals to a driven anchor. Maximum D against the original trajectory ≤ 10⁻⁶. |
| Timing | First nonzero tilt is at interval 0, last at 19. Repeat with +0.05 x on active intervals 5…24 of a 40-interval diagnostic in each sector. Test array mapping exactly and check the first-moment switch within one frame on the tilt case. |
| Deliberate faults | The checker must reject swapped signs, a frozen driven density, a one-interval shift, a 1% norm loss introduced in RAM, and an unexpected state field at the writer boundary. No corrupted state may be serialised. |

Also derive the initial tilt response from the lattice double commutator before seeing outputs. Check its sign and leading magnitude. For a tilt of slope F, use the change in first moment `X(t) − X(0)`. On a constant tilt segment from a to b, the field-free energy change is `−F [X(b) − X(a)]`. Only a symmetric preparation guarantees zero initial moment here. Record these as physical diagnostics and investigate discrepancies.

**Advance to E001b** when the required checks, negative controls, clean-clone calibration and storage audit pass. Otherwise return a reproducible failure with the affected stage and revision. A same-grid pass establishes implementation agreement. The pilot tests spatial resolution and box size separately.

## 4. E001b · Twelve matched families

Use the following fixed pilot design. The rows are inputs, not simulation results. Reserve all pilot families for development and exclude them and their mirrors from the eventual benchmark.

Define `g(x,c,w) = exp(−(x−c)²/(2w²))` and `v₀(x) = −Σᵣ Aᵣ g(x,cᵣ,wᵣ)`. Each triple is (depth in Ha, centre in bohr, width in bohr). Empty second triples mean a single well. The final three columns give the tilt magnitude in Ha/bohr, first pulse length in intervals and second pulse start index.

```csv
id,class,A1,c1,w1,A2,c2,w2,F,m,q
S1,single,2.4,0.0,1.10,,,,0.020,20,160
S2,single,2.8,-0.6,0.95,,,,0.035,10,240
S3,single,2.2,0.5,1.35,,,,0.050,20,120
S4,single,3.0,0.0,1.50,,,,0.025,40,200
D1,symmetric,2.0,-1.6,1.00,2.0,1.6,1.00,0.020,20,160
D2,symmetric,2.2,-1.9,1.10,2.2,1.9,1.10,0.035,10,240
D3,symmetric,2.4,-1.5,0.95,2.4,1.5,0.95,0.050,20,120
D4,symmetric,2.1,-2.1,1.20,2.1,2.1,1.20,0.025,40,200
A1,asymmetric,2.1,-1.6,1.00,1.8,1.6,1.10,0.020,20,160
A2,asymmetric,2.0,-1.9,1.20,2.3,1.9,1.00,0.035,10,240
A3,asymmetric,2.5,-1.5,0.95,2.1,1.5,1.05,0.050,20,120
A4,asymmetric,2.2,-2.1,1.15,1.9,2.1,1.20,0.025,40,200
```

Use `P[k] = 1` for `0 ≤ k < m` and `Q[k] = 1` for `q ≤ k < q+m`, zero elsewhere. Let `cR` be the rightmost well centre. Keep zero-based indices throughout.

| Drive ID | Per-electron perturbation u[k](x) | Diagnostic |
| --- | --- | --- |
| Z | 0 | Stationarity |
| T+ | `+F x P[k]` | Tilt |
| T− | `−F x P[k]` | Opposite tilt |
| B+ | `+F x (P[k] − Q[k])` | Same past as T+, then a reversal |
| B− | `−F x (P[k] − Q[k])` | Same past as T−, then a reversal |
| L | `+0.08 g(x,cR+0.5,0.55) P[k]` Ha | Local displacement |
| W | `+0.04 v₀(x) P[k]` | Deepen the wells together. Even for symmetric v₀. |

Expect **84 trajectories per sector, 168 total**, excluding calibration, diagnostics and repeats. Apply the admission, output and Z checks to every applicable run. Verify T+ against reflected T− on symmetric systems. For B and its corresponding T, verify equal densities through frame q within D ≤ 10⁻⁶, identical drives before q and different drives at q. Measure subsequent separation. A density difference above tolerance at q would indicate leakage or misalignment. Suppress duplicate shared prefixes when weighting training examples later.

**Resolution study.** Before reviewing outcomes, designate S3, D3 and A3 in both sectors. For each, repeat Z and B+ with one change at a time.

- Wider box at fixed dx. Use walls ±16.9 bohr and 168 interior points. Compare on the wider grid with the original zero-extended by 20 sites at each end. Include the tail mass and the largest population in each outermost 1 bohr.
- Finer grid at fixed walls. Use dx = 0.1 bohr and 257 interior points. Compare at coincident points `fine[1::2]` with coarse quadrature, and report each native-grid norm separately. Never renormalise the restricted density.
- Smaller time step. Use dt = 0.025 a.u. and 1,280 intervals with each original drive row repeated twice. Compare every second output. Require D ≤ 10⁻⁶. This checks the propagation and indexing for an unchanged piecewise-constant drive.

Compare raw densities and induced responses `δn(t) = n(t) − n(0)` on the common grid. For B+, divide the summed absolute difference of induced responses by the summed absolute nominal response over space and time. Report the wider-box and finer-grid ratios separately. **Proposed readiness criterion** for each sentinel is ≤ 0.10 for each ratio. A larger discrepancy calls for revisiting the domain, resolution or horizon before scale-up. Do not discard a difficult system to improve the score. These comparisons estimate sensitivity rather than a rigorous error bound.

## 5. Persistence and provenance

**Write only reduced data.** Never serialise a ground state, orbital, time-dependent state, coefficient vector, real/imaginary or amplitude/phase representation, state object or full configuration-space probability array. This includes temporary files, memory maps, caches, debug dumps, plots, logs, test fixtures, reviewer outputs and checkpoints. No sampled exceptions. The E000 runner writes `raw.npz`. Do not call its writer or run its state-writing tests as part of E001. Leave existing E000 evidence intact.

Process one trajectory at a time per worker. A full iDEA evolution in RAM is acceptable if measured memory permits. Reduce before returning from the solver boundary. Dispose of evolution arrays promptly and keep only the shared initial state in RAM until its family is complete. Resume at the last verified trajectory by regenerating the initial state. Recompute from the stored recipe if an additional observable is needed.

Use fresh local `runs/E001/<run-id>/` directories. Each trajectory gets one named NPZ file plus a manifest row. Load with `allow_pickle=False`. Use fixed-width Unicode for IDs, integers for indices and counts, and finite float64 for physical data. Names below are the proposed allowlist. Let G be interior point count and K the number of intervals.

| NPZ keys | Shape | Content |
| --- | --- | --- |
| `schema_version, run_id, family_id, system_id, trajectory_id, drive_id, sector` | Scalar each | Schema `lqm-e001-v1`, unique IDs and `1e` or `2e`. |
| `x, v0` | (G,) each | Position in bohr and static potential in Ha. |
| `t` | (K+1,) | Time in atomic units. |
| `u` | (K,G) | Per-electron perturbation in Ha by interval. |
| `n` | (K+1,G) | Raw spin-summed density in bohr⁻¹. `n[0]` supplies n₀ throughout. |
| `j_link` | (K+1,G−1) | Particle flux on interior links, positive towards increasing x. |
| `norm2, X, X2, N_left, E_kin, E_int` | (K+1,) each | Squared norm, unnormalised first and second spatial moments, left population and energy expectations in Ha. E_int is zero for one electron. |
| `P_same` | (K+1,) for 2e only | Probability of both electrons on the same side of the fixed cut at x = 0. Opposite-side probability is norm2 minus P_same. |

For one electron use `nᵢ = abs(ψᵢ)²`. For two, multiply the sum of both spatial marginals of `abs(ψ)²` by dx. For the link i→i+1 use `Im(conj(ψᵢ) ψᵢ₊₁) / dx` per coordinate, integrating spectator coordinates with dx and summing the particle contributions. Test the current sign with a known phase gradient. Compute `X = dx Σ xᵢ nᵢ`, `X2 = dx Σ xᵢ² nᵢ`. Use x < 0 for the left side and x ≥ 0 for the right. This is a spatial partition, not a well assignment for a single well. Observables beyond n are diagnostic labels only.

Validate keys, dtypes, shapes and provenance **before the first byte is written**. Reject unexpected fields, including a real-valued array disguised as an extra diagnostic. Test that a rejected object creates no file. Check success, exception and restart paths for unapproved writes. Reopen every archive and audit its contents. Any persisted wavefunction fails the run. The expected uncompressed numeric payload is about 321 MiB for the pilot and 6.27 GiB for both sectors of Dataset v1, excluding metadata, calibration and repeats. Measure actual disk use.

Keep a run record and a canonical, versioned manifest with recipe, spin, interaction, units, grids, pulse indices, paired Z ID, group, source revision, solver and package versions, seeds or unseeded routines, SHA-256 of every file and the brief hash. Log timings and host metadata separately from deterministic content hashes. The same source files and split seed must reproduce the same manifest hash. A fresh eigensolve is compared numerically. Never overwrite an existing run.

## 6. Sampling and isolation

**Pilot.** All twelve families are development cases. Exercise the split code on a dry partition using rows 1 and 2 of each class for training, 3 for validation and 4 for test. Label this a software check. No pilot system is an unseen benchmark.

**Version 1, after approval.** Generate 80 new families per class. Group by analytic static potential up to an additive constant and reflection before assigning splits. Retain the original potential for physics. Keep every drive, electron count, resolution, repeat, mirror and derived example in that group. Never split a trajectory in time across partitions.

| Partition | Families per class | Total families | Trajectories per sector | One-step windows per sector |
| --- | ---: | ---: | ---: | ---: |
| Train | 56 | 168 | 1,176 | 752,640 |
| Validation | 12 | 36 | 252 | 161,280 |
| Sealed test | 12 | 36 | 252 | 161,280 |
| Total | 80 | 240 | 1,680 | 1,075,200 |

Counts include Z and repeated prefixes, before sampling weights. Across both sectors there are 3,360 stored trajectories. Freeze production parameter ranges, sampling law and replacement rule after the pilot. Use sorted family IDs and a seeded NumPy PCG64 permutation per class, seed 20261214, processing single, symmetric and asymmetric in that order. Save assignments before creating windows. Fit scaling on training systems only, separately by field and sector. Keep evaluation data unavailable to fitting and model selection.

**Leak checks.** Assert empty overlap of family IDs, system IDs and file hashes between splits. Compare initial densities within each sector across every pair of splits and against pilot families. Use the smaller D over direct and reversed positions on the common production grid. Proposed thresholds are D ≤ 10⁻⁶ for duplicate rejection and 10⁻⁶ < D ≤ 10⁻³ for manual near-duplicate review. Hold suspect families together before sealing. A regenerated duplicate must be detected even with a new ID and hash.

**Window contract.** Store the full trajectory once. For interval k, fetch eight pairs `(n[j], u[j])` for j = k−7…k. For j < 0 use `(n₀, 0)`. The target is `n[k+1]`. Relative time is `(j−k) dt`. Never overwrite the original n₀ with a subtrajectory's first frame. The rollout uses the very same function with predicted densities. Parameterise history lengths 1, 2, 8 and 32. Preserve raw fields so the A/B/C token comparison remains possible. The nominal grid supports 16 patches of eight points, giving 128 tokens for an eight-frame history.

- At stride 1, K = 640 gives 640 one-step windows with a stationary start, 633 without it for eight input frames. The first seven contain padding. For a horizon of H predicted steps, k ≤ K−H. Never cross a trajectory boundary.
- Sample families, then drives, then start times. Report padded, driven, post-pulse and zero-drive counts. Keep controls separately identifiable. Consecutive windows share history, so estimate uncertainty over families.
- Test with marker arrays. Change a future density, the target and later drives and demand unchanged inputs. Shift the allowed drive by one row and demand detection. Include deliberately leaked mirror pairs and an extreme held-out value that must leave training statistics unchanged.

## 7. Scoring and the scale-up decision

Run copying and linear extrapolation `2n[k] − n[k−1]` on **both** exact histories and autonomous rollouts. At k = 0 use the stationary past. A cold rollout receives only n₀ and the schedule, plus v₀ where the input contract allows it. No later exact frame is fed back. Both simple baselines stay at n₀ from rest and count as one comparator there. Score solver-seeded restarts separately. A sensitivity test applies to a nonuniform physical drive and a drive-aware predictor. It does not apply to a pure offset or a drive-blind baseline.

For each sector, family and drive report mean and maximum D, final D, first-moment error, number drift, minimum density and integrated negative mass. Score common horizons at 1, 4, 8, 16 and 32 a.u. Include phase or peak-time error where identifiable. For symmetric breathing examine X2. A zero dipole need not mean a static density.

For frames 1…h define

```text
S = mean_t D(n[t], n[0])
E = mean_t D(prediction[t], n[t])
R = E / S
```

R is zero for a perfect forecast and one for a stationary prediction on a resolved driven trajectory. Use absolute errors only for Z or an unresolved denominator. Estimate a fixed-grid numerical floor per sector from the largest observed anchor disagreement and zero-drive drift, bounded below by 10⁻¹². Require S > 10 times that floor to quote R. For later production, repeat independent comparisons on a prespecified validation subset covering each class before any fitting. Never estimate the floor from test model errors.

Report each family first, then the median, spread and worst family within class and sector. Show every pilot family. Report family counts, not the number of overlapping windows, as the independent sample count. Preserve zero and low-response cases in the audit.

**Recommend scale-up only if** storage, reproducibility, numerical and leakage checks pass, the sentinel comparisons meet §4, and at least 20 of the 24 driven trajectories in each class and sector have resolved S at 32 a.u. Report exceptions individually. This is a proposed dataset-readiness rule. A failed rule triggers diagnosis and a revised proposal. Claims of learned predictability require a later drive-conditioned baseline, proposed as a small temporal convolutional network after approval of training and dependencies.

## 8. Commands and evidence

Implement these entry points under `experiments/E001/`. They are the requested interface for this work. The lead commits the implementation and tests before measuring. Set the variables from the repo root, use fresh run IDs for repeats and use the main checkout's interpreter from a reproduction clone.

```bash
export OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1
PY=.venv/bin/python
E=experiments/E001
A=runs/E001/cal-001
B=runs/E001/pilot-001
"$PY" -m pytest -q "$E" agent_connection
"$PY" "$E/run.py" --stage a --run-dir "$A"
"$PY" "$E/check.py" --stage a --run-dir "$A"
# Continue only after independent review and clean-clone reproduction pass.
"$PY" "$E/run.py" --stage b --run-dir "$B" --calibration "$A"
"$PY" "$E/check.py" --stage b --run-dir "$B" --calibration "$A"
"$PY" "$E/report.py" --calibration "$A" --pilot "$B" --out "$B/readout"
```

The check commands above are also the commands for the independent reviewer after the freeze. Store reduced independent comparisons separately from solver outputs. The generator must not read reference outputs. The calibration argument to the pilot identifies a passed prerequisite and its provenance only. Each checker returns a nonzero status on failed mandatory checks, identifies the first and worst cases and retains a machine-readable outcome. If a run stops, run the report generator on the available records, omitting `--pilot` if necessary. Never turn missing evidence into a pass.

For clean-clone reproduction, use fresh directories and add `--families S1,D1,A1` to the pilot generation and check commands. Verify every drive in both sectors. Compare matching grids and recipes, maximum D ≤ 10⁻⁶, identical control verdicts and zero saved state files. Mark these partial runs explicitly. The full-pilot coverage checks apply to the original run. Record all differences, including any failure to reproduce a verdict. Do not demand bitwise equality of independently solved densities.

## 9. Required lab report for Jack

Deliver **`report.pdf` and `report.md` from the same measured results**, with `metrics.json`, `residuals.csv`, a compact manifest, test log and plotted figures. Generate locally using the existing stack, for example Matplotlib PdfPages. Keep raw data outside Git. Record the code SHA used for measurement separately from the report revision. Prepare the portable report under `experiments/E001/` for review. Share only as authorised.

Use one residual row per applicable case, check and frame with stage, run ID, family, sector, drive, grid, comparison ID, step, time, quantity, units, measured value, threshold and status. Use explicit missing values with reasons. Derive headline extrema from these rows. In the report test, independently recompute the worst case and coverage from the saved tables, verify the displayed rounded numbers, and simulate a missing family to ensure a partial run cannot appear complete.

### Page 1 · Experimental readout

Lead with the decision, then the evidence. Fit this page on a single sheet. Include experiment, revision, UTC date, code SHA, run IDs, author and independent reviewer. Use one verdict from **READY FOR REVIEW**, **REVISE**, or **BLOCKED**. Jack makes the scientific decision.

| Readout row | What Jack should see |
| --- | --- |
| Question and finding | One sentence each. State what the experiment can establish. |
| Completed sample | Attempted, accepted and quarantined families and trajectories by sector. |
| Numerical reliability | Worst D against the independent route, number drift, minimum density, grid and box sensitivities. Include units, limits and case IDs. |
| Physical signal | Resolved cases by class, median response and weakest driven family. |
| Forecast difficulty | Copy and linear one-step scores beside their cold-rollout scores. |
| Resources | Wall time, CPU time, peak RAM, measured disk bytes, wavefunction files written and projected Dataset v1 cost. Label estimates. |
| Recommendation | One decision requested from Jack, main remaining uncertainty and next owner. |

Include one legible figure showing the most informative driven case with its undriven counterpart and the drive switch times. Give the case-selection rule. Report failures on page 1 even when most cases pass.

### Following pages · Evidence

1. **Aim and method.** State the hypotheses, equations, preparation, units, grid and pulse conventions, versioned inputs, admission criteria, independent route and shared numerical dependencies.
2. **Calibration.** Give a measured value, limit, status and worst case for each check. Include every planted fault and the checker that caught it. Plot first moment and D versus time with pulse boundaries.
3. **Pilot physics.** Plot matched one- and two-electron density changes on common axes, with a signed colour scale centred on zero. Compare per-electron responses for different N. Show single, symmetric and asymmetric examples, a branching pair and the breathing response. Identify the worst convergence case.
4. **Dataset audit and prediction.** Show missing/rejected cases, cross-split distance minima, window counts, storage audit and reproducibility. Plot error against horizon, separating exact-history scores from free rollouts. Include the strongest counterexample to the recommendation.
5. **Discussion and conclusion.** Distinguish measured results from interpretation, numerical limitations from model limitations, and pilot diagnostics from unseen-test evidence. Give one recommendation with cost, risks and the smallest next experiment. Link commands, hashes, test evidence and machine-readable tables.

Leave failed checks visible. Mark unavailable entries **NOT RUN** with a reason and owner. Never invent a result, replace a missing plot with a simulated example or imply that a transformer has been trained. Verify PDF rendering, labels, units, captions and agreement between both reports and the source tables. End the handoff with the report locations, run IDs, review SHA and decision for Jack.
