# E001a calibration · independent reviewer's scorecard

Reviewer `claude-numerics` · run `cal-001` · check `check-001` · code `c5ddd86d8c2020197ddadd37cd046e6860e16153` · written 14 December 2026 UTC

**Recommendation: pass.** This is a recommendation. Acceptance is Jack's.

## In short

- The sixteen stored trajectories agree with my frozen independent densities to D = 2.5 × 10⁻¹³ or better. The limit is 10⁻⁶. I measured this myself from the arrays, without `check.py`, and my numbers equal the checker's residual rows to the ten digits the table holds.
- The stored diagnostics (`j_link`, `norm2`, `X`, `X2`, `N_left`, `E_kin`, `E_int`, `P_same`) agree with my own to 2.1 × 10⁻¹² or better, each in its own unit.
- Of 102 predictions frozen before any result existed, 89 held, 5 missed and 8 could not be tested. All five misses are errors in my own hand estimates. None points at the implementation.
- I planted 16 corruptions on scratch copies and wrote down, before running anything, which mandatory checks each should trip. All 16 came out as written.
- The checker uses my code without weakening any mandatory check, and its limits are the brief's. It has gaps, listed in section 7. The main one: a flux with the wrong sign passes every mandatory check.

## 1. What was reviewed, and how blind the review was

| Step | Commit or time (UTC) |
| --- | --- |
| Predictions frozen (`review/predictions.md`, SHA-256 `08c63bf3…5b9f`) | `690d0aa`, 03:11:41 |
| Independent route, comparison code and output hashes frozen | `76f7bb2`, 03:31:16 |
| Both merged into `claude/e001-pilot` | `0cb2604`, 03:35:41 |
| Calibration run `cal-001` at code `c5ddd86` | started 04:24:39, ended 04:25:02 |
| Check `check-001` | 04:25:19 |
| My corruption expectations written and hashed (`5fd6d37a…`, scratch) | 04:36:48, before the first check on a copy |

`independent.py`, `calibration.py` and `predictions.md` are unchanged since their freeze commits (empty diffs against `c5ddd86` and against the current head).

The review was blind: every prediction and every independent output was fixed before the implementation, any run, the mailbox or `STATE.md` was opened. Disclosures:

- Before the first freeze I listed the file names of experiments/E000 in my worktree, including a report, a residual table and a plot. I opened none of them.
- A line-length scan over experiments/E001/*.py printed a line number and a length for schema.py and test_schema.py. No content was shown.
- The session context showed five recent commit subjects of the pilot branch and the lead's memory index. They hold no values.
- The task told me which kernels the candidate uses (eigsh and expm_multiply). It gave no expected value.
- My notebook from an earlier experiment holds formulas (the lattice f-sum rule, the edge rule) but no numbers. I re-derived them here.
- I run on the same underlying model as the implementers. The independence is in what I was told and in the route I took.

## 2. The candidate against my frozen outputs

Loaded from `runs/E001/cal-001/trajectories/` with `allow_pickle=False` and compared with `runs/E001/ind-001/` by my own script. The stored `x`, `t`, `v0` and `u` equal mine bit for bit in all sixteen cases.

| Case | Largest D against my reference | Frame | Largest D against my second route | Frame | First frame above 10⁻⁶ |
| --- | --- | --- | --- | --- | --- |
| `1e.nom.Z` | 3.54e-14 | 436 | 2.39e-13 | 640 | none |
| `1e.nom.T+` | 3.96e-14 | 401 | 2.38e-13 | 640 | none |
| `1e.nom.T-` | 3.91e-14 | 514 | 2.37e-13 | 640 | none |
| `1e.nom.T+U` | 4.13e-14 | 407 | 2.35e-13 | 640 | none |
| `1e.red.Z` | 1.48e-14 | 621 | 5.41e-14 | 640 | none |
| `1e.red.T+` | 1.17e-14 | 640 | 4.89e-14 | 639 | none |
| `1e.red.T-` | 1.20e-14 | 631 | 4.91e-14 | 640 | none |
| `1e.k40.D+` | 1.31e-14 | 8 | 1.52e-14 | 40 | none |
| `2e.nom.Z` | 1.09e-13 | 111 | no second route |  | none |
| `2e.nom.T+` | 1.11e-13 | 444 | no second route |  | none |
| `2e.nom.T-` | 1.10e-13 | 220 | no second route |  | none |
| `2e.nom.T+U` | 1.10e-13 | 444 | no second route |  | none |
| `2e.red.Z` | 2.35e-13 | 453 | 2.96e-14 | 639 | none |
| `2e.red.T+` | 2.54e-13 | 224 | 2.89e-14 | 638 | none |
| `2e.red.T-` | 2.54e-13 | 224 | 2.99e-14 | 638 | none |
| `2e.k40.D+` | 1.11e-13 | 0 | no second route |  | none |

The largest value in the table, 2.54 × 10⁻¹³ on `2e.red.T-`, is the floor of my own reference and not of the candidate: on the same case the candidate is within 3.0 × 10⁻¹⁴ of my dense route, while my two routes differ from each other by 2.5 × 10⁻¹³. The same holds for the one-electron cases, where the larger column is my stepping route's own drift.

Stored diagnostics against `runs/E001/ind-001-obs/`, largest absolute difference over all cases and frames:

| Field | Largest difference | Case and frame | Size of the field |
| --- | --- | --- | --- |
| `j_link` | 1.53e-13 a.u.⁻¹ | `2e.red.T+`, frame 623 | 0.0286 a.u.⁻¹ |
| `norm2` | 4.06e-14  | `2e.nom.T+`, frame 640 | 1  |
| `X` | 3.93e-13 bohr | `2e.red.T+`, frame 249 | 0.201 bohr |
| `X2` | 2.12e-12 bohr² | `2e.red.Z`, frame 452 | 4.06 bohr² |
| `N_left` | 1.56e-13  | `2e.red.T+`, frame 215 | 1.06  |
| `E_kin` | 2.71e-13 Ha | `2e.red.Z`, frame 453 | 0.263 Ha |
| `E_int` | 2.69e-13 Ha | `2e.red.Z`, frame 567 | 0.378 Ha |
| `P_same` | 6.06e-13  | `2e.red.Z`, frame 567 | 0.247  |

**Agreement with `check-001`.** For all 16 reference and 11 second-route comparisons my largest D and its frame equal the checker's rows (largest relative difference 4 × 10⁻¹⁰, the rounding of the table). The same holds for the 88 diagnostic comparisons the checker records. `outcome.json` reports that all 27 independent archives it recomputed match my frozen hashes, and I confirmed that the copies of my frozen outputs in the main checkout verify against both hash lists. The checker does not compare `X` or `norm2` with my route. I did: see the table.

Reference-free checks on the stored arrays alone, all at round-off: stationarity D ≤ 7.5 × 10⁻¹⁴, reflection D ≤ 3.0 × 10⁻¹⁴, uniform potential D ≤ 3.7 × 10⁻¹⁵, the delayed pulse against the undelayed one D ≤ 2.3 × 10⁻¹⁴, lattice continuity between `n` and `j_link` to 5 × 10⁻⁴ of the largest rate (the expected dt² error; a reversed flux would give 2.0).

## 3. Predictions scored

**89 held, 5 missed, 8 not testable**, out of 102.

Scoring rule for round-off floors (section 7 of the predictions and item 4.1): a floor range counts as held when the measured value is at or below its upper end. Four measured values fall below the lower end of my range, which means my floor estimate was pessimistic there: the number error on the 40-interval cases (2.7 × 10⁻¹⁵), the 2e reflection distance on the reduced grid (5.5 × 10⁻¹⁶), the 1e work-energy residual (6.3 × 10⁻¹⁴ Ha) and the 2e distance to my dense route (3.0 × 10⁻¹⁴).

### The five misses

| No. | What I predicted | What was measured | Why I was wrong |
| --- | --- | --- | --- |
| 3.4 | Two intervals give four times the first step, to the same accuracy (1e-4) | deviation -3.50e-04 to -2.02e-04 | I wrote "to the same accuracy" for two intervals. The correction grows as the square of the elapsed time, so it is four times larger. The physics is as derived. |
| 5.4 | The static-force term stays within a few percent of F M during the pulse, so a[k] is about -F M up to frame la and half of it at la + 1 | by the last full frame a[k] has fallen to 0.84 to 0.90 of -F M; a[la+1] is 0.32 to 0.39; the static force reaches 12 to 19 percent of F M | My hand estimate of the mean curvature of the wells was three to four times too low (0.1 against 0.33 to 0.47 Ha/bohr²), so the restoring force during the pulse is larger than I allowed. The edge frames and the jump sizes still came out as predicted. |
| 6.9 | Peak of n0 per electron, 2e: 0.25 to 0.45 bohr^-1 | 0.2482 (nom, 0.7 percent under the range), 0.2612 (red) | A factor-of-two shape estimate missed by 0.7 percent. Repulsion spreads the pair slightly more than I allowed. |
| 6.10 | Density at the end samples below 1e-8 bohr^-1 in every frame | rises to 6.0e-08 (1e nom), 2.9e-07 (2e nom), 9.2e-08 (1e red) and 1.0e-06 (2e red), from static values between 1.3e-18 and 1.0e-14 | I bounded the driven tail by a static decay estimate. The sudden switch launches fast components that reach the wall within the run. My notebook already warned against this. |
| 8.3 | Swapped signs: the edge frames are unchanged, only the sign of the first step shows it | the checker's planted fault fails timing.switch_on and timing.switch_off by 20 frames each | I did not think through my own edge finder. It looks for a jump of a given sign, so under a reversed response the on-edge and off-edge exchange roles and both are reported 20 frames away. This makes the timing check a second catcher of swapped signs. |

Miss 6.10 is the one with a consequence for the project. On the nominal two-electron grid the density at the end samples rises from 1.0 × 10⁻¹⁶ to 2.9 × 10⁻⁷ bohr⁻¹ during the run, and from 1.0 × 10⁻¹⁴ to 1.0 × 10⁻⁶ on the reduced grid. It does not affect a same-grid calibration. It bears on the wider-box sentinel of the pilot.

### Every prediction

Numbers refer to the sections of `predictions.md`. Measured values come from the candidate's stored arrays, from `run.json`, or from the checker's planted faults, unless the row says otherwise.

| No. | Prediction | Measured | Verdict |
| --- | --- | --- | --- |
| 1.1 | Units and normalisation: n in bohr^-1 integrating to N | abs(dx sum n - N) at most 3.1e-13 over all frames of 16 cases | held |
| 1.2 | nom grid: 128 points, x[i] = (i - 63.5) 0.2, ends +-12.7, 64 points each side, none at zero | stored x equals this bit for bit (largest difference 0); ends 12.7; 64 points at x < 0 | held |
| 1.3 | red grid: 32 points, dx = 25.8/33, ends about +-12.118, same walls | stored x equals mine bit for bit; dx 0.781818; ends 12.118 | held |
| 1.4 | Three-point kinetic matrix, truncated at the walls | read in solver_idea.py (iDEA with stencil=3 and the adapter's own matrix); confirmed by D at most 2.5e-13 and by the lattice term in the first step on red (6.4 and 8.0 percent) | held |
| 1.5 | Two electrons on the product grid, interaction 1/(1 + r), 1 Ha on the diagonal | E_int agrees with my route to 2.7e-13 Ha, P_same to 6.1e-13 | held |
| 1.6 | State norm is 1 with the dx (1e) and dx^2 (2e) measures | abs(norm2 - 1) at most 1.5e-13 | held |
| 1.7 | Density is the raw marginal sum, never renormalised | abs(N norm2 - dx sum n) at most 1.3e-15; observables.py divides by nothing | held |
| 1.8 | v0 is the two-well anchor, even, about -1.578 at zero and about -2.05 at its minima near +-1.45 | stored v0 equals mine bit for bit and is exactly even; grid minimum -2.0485 Ha at x = +-1.5; -1.5842 Ha at x = +-0.1 (zero is not a grid point) | held |
| 1.9 | t[k] = 0.05 k with 641 frames (nom, red) and 41 (k40) | stored t equals this bit for bit (largest difference 0) | held |
| 1.10 | Row u[k] acts on [t[k], t[k+1]); frame k+1 is the first to feel it | first moment leaves its initial value at frame 1 (pulses from interval 0) and frame 6 (pulse from interval 5) in all 12 tilt cases | held |
| 1.11 | T+ and T-: +-0.05 x on rows 0 to 19, zero after | stored u equals mine bit for bit (largest difference 0) | held |
| 1.12 | T+U: the same plus 0.1 Ha on rows 0 to 19 | u(T+U) - u(T+) lies in [0.09999999999999998, 0.10000000000000003] on rows 0 to 19 and is zero after | held |
| 1.13 | D+: +0.05 x on rows 5 to 24 of 40 | stored u equals mine bit for bit | held |
| 1.14 | Array shapes of nom, red and k40 | all sixteen archives have the predicted shapes and float64 arrays | held |
| 1.15 | Two routes that evaluate each interval's exponential to round-off agree to round-off | largest D against my reference 2.54e-13, against my second route 2.39e-13 | held |
| 1.16 | A finite-order integrator at the interval length would differ by 1e-5 to 1e-4 in D | no such integrator exists in the candidate | not testable |
| 2.1 | Ground state is nodeless, even and (2e) exchange-symmetric | smallest signed amplitude -5.4e-17 (limit -1e-10); exchange asymmetry at most 9.2e-15; n0 even to 1.8e-14 | held |
| 2.2 | Z: every frame equals frame 0; X = 0; N_left = N/2; j_link = 0 | D at most 7.5e-14; abs(X) at most 4.5e-14 bohr; abs(N_left - N/2) at most 1.5e-13; abs(j_link) at most 1.3e-14 | held |
| 2.3 | T- is the mirror image of T+ in n, X, X2, N_left, E_kin, E_int, P_same and j_link | D at most 3.0e-14; X 8.8e-14; X2 2.6e-14; N_left 3.1e-13; E_kin 2.8e-14; E_int 2.2e-15; P_same 1.8e-15; j_link 1.8e-14 | held |
| 2.4 | T+U equals T+ in every observable | D at most 3.7e-15; other fields at most 1.8e-14 | held |
| 2.5 | D+ is T+ delayed by five frames, and equals n0 through frame 5 | D at most 2.3e-14 (frames 5 to 40) and 2.3e-14 (frames 0 to 5) | held |
| 2.6 | n(t) is even in t about the switch-on | stated in the predictions as not testable from stored frames | not testable |
| 2.7 | A reversed time direction leaves every density unchanged and flips only the current | no reversed candidate run exists. In my own route the reversed-phase mutant passed every density test and failed only the continuity test (part 1). See corruption j_link_sign_reversed for what the checker sees | not testable |
| 2.8 | With no interaction the 2e density is twice the 1e density | the candidate has no such run. My own route: below 1e-12 in D (test_independent.py) | not testable |
| 2.9 | Norm is conserved at every frame | abs(norm2 - 1) at most 1.5e-13 | held |
| 2.10 | The energy of the constant Hamiltonian is conserved on each run of equal drive rows | work-energy residual at most 4.4e-13 Ha over all segments of 12 tilt cases | held |
| 3.1 | X(t) - X(t_on) has the sign of -F on every frame of the active segment | true in 12 of 12 tilt cases | held |
| 3.2 | First driven step equals F M dt^2/2 with M = N norm2 - dx^2 E_kin, to a relative 1e-4 | measured over predicted, minus 1: -8.75e-05 to -5.05e-05 over 12 cases | held |
| 3.3 | Omega_L^2 between -0.2 and +0.5 Ha/bohr^2 | 0.329 (1e nom), 0.431 (2e nom), 0.359 and 0.473 (red), continuum form. My point estimate of +0.1 was three to four times too low | held |
| 3.4 | Two intervals give four times the first step, to the same accuracy (1e-4) | deviation -3.50e-04 to -2.02e-04: four times the one-step correction, as the tau^2 law requires, and above 1e-4. My wording was wrong | missed |
| 3.5 | 1e nom: E_kin(0) 0.08 to 0.15 Ha, M 0.994 to 0.997, X[1] - X[0] -6.21e-5 to -6.23e-5 bohr | E_kin(0) 0.10200 Ha, M 0.99592, X[1] - X[0] -6.224086e-05 bohr | held |
| 3.6 | 2e nom: E_kin(0) 0.15 to 0.35 Ha, M 1.986 to 1.994, X[1] - X[0] -1.241e-4 to -1.246e-4 bohr | E_kin(0) 0.24243 Ha, M 1.99030, X[1] - X[0] -1.243830e-04 bohr | held |
| 3.7 | 1e red: E_kin(0) 0.07 to 0.15 Ha, M 0.91 to 0.96, X[1] - X[0] -5.7e-5 to -6.0e-5 bohr | E_kin(0) 0.10490 Ha, M 0.93588, X[1] - X[0] -5.848974e-05 bohr | held |
| 3.8 | 2e red: E_kin(0) 0.14 to 0.35 Ha, M 1.79 to 1.91, X[1] - X[0] -1.12e-4 to -1.19e-4 bohr | E_kin(0) 0.26274 Ha, M 1.83940, X[1] - X[0] -1.149546e-04 bohr | held |
| 3.9 | On red the initial curvature is 4 to 10 percent below the continuum value | 6.4 percent (1e), 8.0 percent (2e) | held |
| 3.10 | X_2e / X_1e at the first step equals M2/M1, which is 2 within 0.5 percent on nom | 1.99841 against M2/M1 = 1.99846 | held |
| 3.11 | 1e nom: X[20] - X[0] between -0.0238 and -0.0254 bohr | -0.024287 bohr | held |
| 3.12 | 2e nom: X[20] - X[0] between -0.0476 and -0.0507 bohr | -0.048122 bohr | held |
| 3.13 | Lattice Bloch term below 1e-5 and wall terms below 1e-10 | cannot be separated from the measured first step | not testable |
| 4.1 | Work-energy residual 1e-13 to 1e-10 Ha, relative below 1e-6 | at most 6.3e-14 Ha (1e, below my lower estimate) and 4.4e-13 Ha (2e); relative at most 1.8e-10 | held |
| 4.2 | Energy gained over the pulse is positive, 1.19e-3 to 1.27e-3 Ha (1e nom) and 2.38e-3 to 2.54e-3 Ha (2e nom), the same for both signs | 1.214352e-03 and 2.406122e-03 Ha; T+ and T- differ by 1.2e-14 Ha | held |
| 4.3 | E0 is constant after the pulse, and before a delayed pulse | change over those segments at most 4.4e-13 Ha | held |
| 4.4 | A one-interval shift breaks the relation on the intended segments by about 1e-4 Ha | 1.16e-04 Ha (1e) and 2.28e-04 Ha (2e) for a late shift of the stored arrays; 1.13e-04 and 2.22e-04 Ha for a pulse one interval short | held |
| 4.5 | The relation tests only E_kin + E_int: a compensating error is invisible to it | with E_kin + 0.01 and E_int - 0.01 the residual is unchanged (4.4e-13 Ha) | held |
| 5.1 | Before the switch-on the first moment stays at round-off (below 1e-10 bohr) | at most 5.0e-16 bohr | held |
| 5.2 | First departure at frame fa + 1: frame 1, or 6 for D+ | frames 1 and 6, 12 of 12 cases | held |
| 5.3 | Discrete acceleration: half the field term at frame fa, the full term at fa + 1 | 0.49996 to 0.49997 and 0.9994 to 0.9996 of -F M | held |
| 5.4 | The static-force term stays within a few percent of F M during the pulse, so a[k] is about -F M up to frame la and half of it at la + 1 | by the last full frame a[k] has fallen to 0.84 to 0.90 of -F M; a[la+1] is 0.32 to 0.39; the static force reaches 12 to 19 percent of F M. Same cause as the low estimate in 3.3 | missed |
| 5.5 | Centred jump at frame fa equals -F M within 5 percent | measured over predicted 0.9994 to 0.9996, at the predicted frame in 12 of 12 | held |
| 5.6 | Centred jump at frame la + 1 (20, or 25 for D+) equals +F M within 5 percent | measured over predicted 1.019 to 1.030, at the predicted frame in 12 of 12 | held |
| 5.7 | Everywhere else the jump is below 0.1 abs(F) M | 0.021 to 0.030 of abs(F) M | held |
| 5.8 | A drive one interval late moves departure, on-edge and off-edge by +1 frame | frame errors [1, 1, 1] (1e) and [1, 1, 1] (2e) on the stored arrays shifted in RAM; the checker's planted late shifts fail all three timing checks | held |
| 5.9 | A drive one interval early moves them by -1 on the delayed pulse | frame errors [-1, -1, -1] and [-1, -1, -1] on the stored D+ arrays advanced in RAM; the checker's planted early shift fails all three | held |
| 5.10 | For a pulse from interval 0, an early shift moves only the off-edge, to frame 19 | frame errors [0, 0, -1] and [0, 0, -1] for a 19-interval pulse from my own route | held |
| 6.1 | 1e ground energy -1.80 to -1.68 Ha | -1.709733 Ha (iDEA) | held |
| 6.2 | 1e density is one broad hump or a shallow double hump, not two lobes | two maxima at x = +-0.9 with the centre at 90 percent of the peak | held |
| 6.3 | 1e E_kin 0.08 to 0.15 Ha | 0.10200 Ha | held |
| 6.4 | 2e ground energy -3.25 to -2.95 Ha | -2.983604 Ha (iDEA) | held |
| 6.5 | 2e E_int 0.25 to 0.45 Ha | 0.38679 Ha | held |
| 6.6 | Gaps (1e lowest, 2e singlet) 0.15 to 0.45 Ha | 0.27788 and 0.40075 Ha (nom); 0.26003 and 0.40885 Ha (red) | held |
| 6.7 | P_same(0) for 2e between 0.2 and 0.45 | 0.28629 (nom), 0.24737 (red) | held |
| 6.8 | Peak of n0, 1e: 0.25 to 0.45 bohr^-1 | 0.2574 (nom), 0.2617 (red) | held |
| 6.9 | Peak of n0 per electron, 2e: 0.25 to 0.45 bohr^-1 | 0.2482 (nom, 0.7 percent under the range), 0.2612 (red) | missed |
| 6.10 | Density at the end samples below 1e-8 bohr^-1 in every frame | rises to 6.0e-08 (1e nom), 2.9e-07 (2e nom), 9.2e-08 (1e red) and 1.0e-06 (2e red), from static values between 1.3e-18 and 1.0e-14 | missed |
| 6.11 | Post-pulse dipole amplitude 0.1 to 0.35 bohr per electron | 0.163 (1e nom), 0.103 (2e nom), 0.164 and 0.1004 (red) | held |
| 6.12 | Dipole period 14 to 42 a.u. | 22.6 (1e nom), 15.7 (2e nom), 24.2 and 15.3 a.u. (red), from zero crossings; 2 pi over the gap gives 22.6 and 15.7 | held |
| 6.13 | Largest D(n[k], n[0]) on a tilt 0.02 to 0.15 | 0.0560 (1e nom), 0.0342 (2e nom), 0.0554 and 0.0312 (red) | held |
| 6.14 | D(n[1], n[0]) on a tilt 1.5e-5 to 4e-5 | 1.74e-05, 1.96e-05, 1.63e-05, 1.58e-05 | held |
| 6.15 | N_left - N/2 on T+ is positive during the pulse and reaches at most about 0.1 N | positive on every active frame; largest 0.056 N (1e) and 0.034 N (2e) | held |
| 6.16 | The change of X2 is even in F | X2 of T+ and T- agree to 2.6e-14 bohr^2 while X2 changes by up to 0.027 bohr^2 | held |
| 6.17 | j_link is negative during the T+ pulse | every link is at or below zero on frames 1 to 20 in all four T+ cases | held |
| 7.1 | Particle-number error: limit 1e-8, floor 1e-14 to 1e-11 | 2.7e-15 to 3.1e-13 | held |
| 7.2 | State-norm error: limit 1e-8, same floor | 2.7e-15 to 1.5e-13 | held |
| 7.3 | Minimum density is at or above zero exactly | smallest stored density 8.3e-20 bohr^-1 | held |
| 7.4 | Stationarity D: limit 1e-6, floor 1e-15 to 1e-9 | 1.2e-14 to 7.5e-14 | held |
| 7.5 | Reflection D: limit 1e-6, floor 1e-15 to 1e-9 | 5.5e-16 to 3.0e-14 | held |
| 7.6 | Uniform-potential D: limit 1e-6, floor 1e-15 to 1e-12 | 1.7e-15 to 3.7e-15 | held |
| 7.7 | Independent density D, 1e: limit 1e-6, floor 1e-14 to 1e-11 | 1.2e-14 to 4.1e-14 against my reference, 1.5e-14 to 2.4e-13 against my second route | held |
| 7.8 | Independent density D, 2e: limit 1e-6, floor 1e-13 to 1e-8 | 1.1e-13 to 2.5e-13 against my reference, 2.9e-14 to 3.0e-14 against my dense route on red | held |
| 7.9 | My two routes on red agree to 1e-15 to 1e-11 | 2.5e-13 (2e) and 4.0e-14 (1e), from part 1 | held |
| 7.10 | D+ against delayed T+ sits at the stationarity floor | 2.3e-14 (1e), 1.2e-14 (2e) | held |
| 8.1 | Swapped signs: the independent density catches it at frame 1 with D 3e-5 to 8e-5, largest 0.04 to 0.3 | checker's planted fault fails independent.reference with largest D 0.1120 (1e) and 0.0684 (2e); from the stored arrays the first frame above the limit is 1 with D 3.48e-05 and 3.92e-05 | held |
| 8.2 | Swapped signs: reflection cannot see it when both members are swapped | the reflection distance is 3.04e-14 for the pair and 3.04e-14 for the swapped pair | held |
| 8.3 | Swapped signs: the edge frames are unchanged, only the sign of the first step shows it | the checker's planted fault fails timing.switch_on and timing.switch_off by 20 frames each. My edge finder is signed, so under a reversed response the two edges exchange roles. The miss is on the safe side: a second mandatory check catches the fault | missed |
| 8.4 | Frozen density: the independent density catches it at frame 1 (6 for D+) with D 1.5e-5 to 4e-5, largest 0.02 to 0.15 | checker's planted fault: largest D 0.0560 and 0.0342; first frame above the limit 1 on T+ and 6 on D+ | held |
| 8.5 | Frozen density: the timing check catches it (no departure, no edge) | true when the first moment is frozen with the density: my corruption frozen_all_fields fails switch_departure, switch_on and switch_off. The checker's own planted fault freezes n alone and keeps X, so timing is not exercised there | held |
| 8.6 | Late shift: every frame holds the previous one; first failure at fa + 1 with D about 2e-5; largest 3e-4 to 1.5e-3; timing catches it at the exact frame | checker's planted faults: largest D 8.85e-04 and 6.78e-04 (nom), 8.03e-04 and 6.18e-04 (D+); all three timing checks fail by one frame; D at frame 1 is 1.74e-05 | held |
| 8.7 | Early shift on D+: every frame holds the next one; first failure at frame 5; timing catches it | largest D 8.08e-04 and 6.20e-04; first frame above the limit 5 with D 1.74e-05; all three timing checks fail | held |
| 8.8 | Early shift on T+: frames 0 to 19 agree; first failure at frame 20 with D about 2e-5; later largest 1e-3 to 5e-3; the delayed identity breaks | my own route with a 19-interval pulse against the stored T+: frames 0 to 19 agree to 1.1e-13; first failure at frame 20 with D 1.74e-05; largest 2.79e-03 (1e) and 1.72e-03 (2e); delayed identity off by 5.02e-04 | held |
| 8.9 | 1 percent norm loss: number error 0.01 N, norm error 0.01, D = 0.005 exactly; timing blind | number error 0.010000000000000009 and 0.019999999999999574; norm error 0.010000000000000009; D 0.005000000000000088; no timing check fails | held |
| 8.10 | State field: only the writer's allowlist sees it, before the first byte, and no file appears | both disguises rejected by writer.check_payload in both sectors; files created 0 | held |
| 8.11 | A norm loss hidden by a renormalised density is seen only through norm2 | corruption hidden_norm_loss_norm2_only: failed ['output.norm'] | held |
| 9.1 | A reversed flux passes every density check | corruption j_link_sign_reversed: no mandatory check fails apart from the manifest; the unlimited diagnostic.j_link row rises to 0.054 a.u.^-1 | held |
| 9.2 | Continuity between n and j_link is the guard: residual of order dt^2 for the right sign | relative residual 5.4e-04 away from the pulse edges; 2.00 if the flux were reversed | held |
| 9.3 | No acceptance check reads E_kin, E_int, P_same, X2 or N_left | corruption diagnostics_tampered: no mandatory check fails apart from the manifest | held |
| 9.4 | A static offset in v0 changes no density; only a comparison of stored inputs sees it | corruption v0_offset_1e-9: failed ['independent.reference.inputs'] | held |
| 9.5 | Arrays stored reversed in x are seen on tilts and not on Z | D of the stored arrays against their own mirror image: 3.1e-14 on Z, 0.112 on T+ | held |
| 9.6 | Stored X, X2 and N_left can be recomputed from n as a guard | stored and recomputed agree to 2.7e-15 | held |
| 9.7 | Anything below 1e-6 in D passes | corruption density_change_D_0.8e-6: no mandatory check fails apart from the manifest; at 1.2e-6 independent.reference fails at frame 30 | held |
| 9.8 | Errors shared through the brief (well shape, interaction form, conventions) | by construction no comparison between the candidate and my route can show them | not testable |
| 9.9 | Spatial discretisation and box size | all calibration checks are same-grid; left to the pilot | not testable |
| 9.10 | Blind-spot table rows for a wrong drive amplitude, time step, stencil, well shape, interaction or start state | would need solver-level faults, which I did not plant. The first-step rule covers amplitude, time step and stencil in principle | not testable |

## 4. How `check.py` uses my code

- It calls `independent.observables` once per case and uses that as the reference, recomputed at check time from tracked code. The densities it recomputes are my frozen ones: all 27 archive hashes match. This is sound.
- It passes every stored trajectory to `calibration.compare_case` with the limit 10⁻⁶, and fails on any input mismatch and on any frame above the limit. A distance that cannot be computed fails. This is how I meant it to be used.
- It reads the first-moment switch through `calibration.tilt_diagnostics` and requires the three frame errors (first departure, on-edge, off-edge) to be exactly zero. That is the exact reading I recommended. A tolerance of one frame would accept the one-interval shift the brief requires the checker to reject.
- It records `j_link`, `X2`, `N_left`, `E_kin`, `E_int`, `P_same` and the ground-state energies against my route with no limit, and the sign of the response, the first-step ratio and the work-energy residual as diagnostics. The brief sets no limit on any of these, so recording them is faithful to it. See section 7 for what this leaves open.
- `faults.py` builds the brief's five faults in RAM and hands them to the same output, independent and timing checks. Each is rejected in both sectors. No fault is written to disk: the only writer call offers random numbers in a temporary directory, and I confirmed that a scratch copy holds only the expected files after a full check.

No use of my code weakens a mandatory check.

**Limits against the brief.**

| Quantity | Brief | Code | Verdict |
| --- | --- | --- | --- |
| Particle-number error | ≤ 10⁻⁸ | `blocks.NUMBER_TOL = 1e-8` | unchanged |
| State-norm error | ≤ 10⁻⁸ | `blocks.NORM_TOL = 1e-8` | unchanged |
| Minimum density | ≥ −10⁻¹² bohr⁻¹ | `blocks.MIN_DENSITY_PER_BOHR = -1e-12` | unchanged |
| D: independent, stationarity, reflection, uniform potential | ≤ 10⁻⁶ | `blocks.DISTANCE_TOL = 1e-6` | unchanged |
| Eigenpair residual | ≤ 10⁻⁹ Ha | `1e-9` in `check.py` and `solver_idea.py` | unchanged |
| Physical norm of the ground state | ≤ 10⁻¹⁰ | `1e-10` | unchanged |
| Exchange asymmetry | ≤ 10⁻¹⁰ | `1e-10` | unchanged |
| Gap flag | below 10⁻⁴ Ha | `1e-4` | unchanged |
| First and last driven interval | 0 and 19; 5 and 24 | exact match required | unchanged |
| First-moment switch | "within one frame" | frame error 0 | the exact reading, reported to Athena before measurement |
| Planted faults | must be rejected | at least one mandatory check must fail | unchanged |

Limits that are not in the brief and were set elsewhere: the nodeless floor of −10⁻¹⁰ and the 10⁻⁹ Ha bound on iDEA's energy against an independent lowest energy (the lead, reported to Athena), the 10⁻¹¹ bound on stored inputs against my route (my task), and 10⁻¹² against the checker's own restatement in stage b.

**Anything wrong in `check.py`, `faults.py` or the solver code?** I found no error. `solver_idea.py` maps the drive to iDEA as the brief says (row 0 zero, interval k in row k + 1), `observables.py` reduces exactly as section 5 defines and never divides by the norm, and `writer.py` validates before the first byte and writes exclusively. Smaller observations are in section 8.

## 5. My corruptions

Each row is one scratch copy of `cal-001` (reduced archives only) with reduced fields of one archive changed by NumPy, then the brief's check command. A rewritten archive no longer matches the manifest, so `storage.manifest` fails on every such copy. That is expected and is left out of the two check columns below. Unless a row names another case, the archive changed is `CAL.2e.k40.D+`, which takes part in no pair check and has no second route, so a change there can be caught by one check alone. The stray file is random numbers, not a state.

| Corruption | What I changed | Mandatory checks I expected to fail | Mandatory checks that failed | As expected |
| --- | --- | --- | --- | --- |
| `control_unmodified` | nothing: an exact copy | none | none | yes |
| `j_link_sign_reversed` | `j_link` multiplied by −1 in `2e.nom.T+` | none | none | yes |
| `norm_loss_0.7e-8_all_fields` | `n`, `norm2` and every other state-quadratic field scaled by 1 − 0.7 × 10⁻⁸: number error 1.4 × 10⁻⁸, norm error 0.7 × 10⁻⁸, D 3.5 × 10⁻⁹ | `output.number` | `output.number` | yes |
| `norm_loss_1.2e-8_all_fields` | the same with 1 − 1.2 × 10⁻⁸: number error 2.4 × 10⁻⁸, norm error 1.2 × 10⁻⁸ | `output.norm`, `output.number` | `output.norm`, `output.number` | yes |
| `norm_loss_0.4e-8_all_fields` | the same with 1 − 0.4 × 10⁻⁸: number error 0.8 × 10⁻⁸, norm error 0.4 × 10⁻⁸, both under their limits | none | none | yes |
| `hidden_norm_loss_norm2_only_1.2e-8` | `norm2` alone scaled by 1 − 1.2 × 10⁻⁸, the density left at N, as a renormalising reducer would store it | `output.norm` | `output.norm` | yes |
| `density_one_frame_late_n_only` | `n[k]` replaced by `n[k−1]`; `X` and the other fields untouched | `independent.reference` | `independent.reference` | yes |
| `first_moment_one_frame_late_X_only` | `X[k]` replaced by `X[k−1]`; the density untouched | `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | yes |
| `density_change_D_1.2e-6` | 1.2 × 10⁻⁵ bohr⁻¹ moved between two grid points of frame 30, which is D = 1.2 × 10⁻⁶ | `independent.reference` | `independent.reference` | yes |
| `density_change_D_0.8e-6` | the same with 0.8 × 10⁻⁵ bohr⁻¹, which is D = 0.8 × 10⁻⁶ | none | none | yes |
| `v0_offset_1e-9` | `v0` + 10⁻⁹ Ha at every point | `independent.reference.inputs` | `independent.reference.inputs` | yes |
| `stored_drive_one_row_late` | stored `u` moved one row later (rows 6 to 25 instead of 5 to 24); outputs untouched | `independent.reference.inputs`, `timing.first_active`, `timing.last_active` | `independent.reference.inputs`, `timing.first_active`, `timing.last_active` | yes |
| `stray_array_file` | a file `psi_debug.npy` of random numbers placed at the run root; no archive changed | `storage.problems`, `storage.state_files` | `storage.problems`, `storage.state_files` | yes |
| `removed_archive` | `CAL.1e.red.Tm.npz` left out of the copy | `coverage.missing`, `independent.reference`, `output.number`, `reflection` | `coverage.missing`, `independent.reference`, `output.number`, `reflection` | yes |
| `diagnostics_tampered` | `E_kin` + 0.01, `E_int` − 0.01, `P_same` × 1.1, `X2` × 1.01, `N_left` + 0.01, `X` × 1.02; density untouched | none | none | yes |
| `frozen_all_fields` | every frame of every field set to frame 0 | `independent.reference`, `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | `independent.reference`, `timing.switch_departure`, `timing.switch_off`, `timing.switch_on` | yes |

`storage.manifest` failed on the 13 copies with a rewritten archive and on the copy with a removed archive, and passed on the control and on the stray-file copy, also as expected.

What the rows show:

- **Control.** An exact copy passes, with the same status and the same worst value in every check as the official `check-001`.
- **Reversed flux.** No mandatory check sees it. The unlimited row `diagnostic.j_link` rises from 1.5 × 10⁻¹³ to 0.054 a.u.⁻¹. This is my time-reversal blind spot, confirmed on the real checker.
- **Norm loss.** For two electrons the number check is twice as sensitive as the norm check, so a loss of 0.7 × 10⁻⁸ trips `output.number` alone, 1.2 × 10⁻⁸ trips both, and 0.4 × 10⁻⁸ trips neither. A loss hidden behind a density kept at N trips `output.norm` alone.
- **Density.** A density one frame late trips `independent.reference` alone (first failure at frame 6, largest D 6.2 × 10⁻⁴). A change of D = 1.2 × 10⁻⁶ in one frame trips it at that frame, and 0.8 × 10⁻⁶ passes. So the independent comparison is doing the work at the limit, at the frame where the change is.
- **First moment.** A stored `X` one frame late trips the three switch checks and nothing else. The timing check therefore reads `X` and not the density.
- **Inputs.** A `v0` offset of 10⁻⁹ Ha trips only the input comparison against my route. A stored drive moved by one row trips that and both interval checks.
- **Storage.** A stray array file trips both storage checks. A removed archive trips coverage, the manifest and every check that needs it.
- **Diagnostics.** With `E_kin`, `E_int`, `P_same`, `X2`, `N_left` and `X` all changed, no mandatory check fails. The changes show only in rows without a limit.

The sixteen checks took about 6 CPU-minutes in total: 21 to 24 s each, one thread each, four at a time.

## 6. Evidence trail

| Item | What I found |
| --- | --- |
| Run ID | `cal-001` in `run.json`, in the manifest header and in the `run_id` field of all 16 archives |
| Code revision | `c5ddd86d8c2020197ddadd37cd046e6860e16153` in `run.json`, in the manifest (`source_revision`) and in `outcome.json` for both the run and the checker |
| Clean tree | `code_dirty: false` in `run.json`; `checker_code_dirty: false` in `outcome.json` |
| Command | recorded in `run.json`: `run.py --stage a --run-dir runs/E001/cal-001` |
| Manifest hash | `sha256sum manifest.json` gives `011a8981e8def2d5d2ad0afcb23678541bd8f1cf924a833ddc0b1ce16d8ad908`, as in `run.json` and `outcome.json` |
| Archive hashes | 16 of 16 files agree in SHA-256 and size with the manifest and with `run.json` |
| Brief hash | `c6423f6f17973c915ec850af63e4773f7b006e666056a907f30a3af57d620fca` in `run.json`, manifest and `outcome.json`; equals the file, and the brief I derived from |
| Environment | Python 3.11.4, NumPy 2.4.6, SciPy 1.17.1, iDEA-latest 1.1.0, `OPENBLAS_NUM_THREADS=1`, float64 stored and complex128 in memory |
| Seeds | recorded in the manifest: the ground-state eigensolve is unseeded (iDEA does not expose the start vector), the admission eigensolve uses seed 0, propagation draws no random number |
| State files | 0 in `run.json` and in the storage audit of the check |
| Freeze order | `690d0aa`, `76f7bb2` and the merge `0cb2604` are ancestors of `c5ddd86`, and all precede the run |
| Repeatability of the check | my control copy reproduces `check-001` exactly |
| Tolerances | the brief's, unchanged (section 4) |
| Head during my review | moved from `c5ddd86` to `63862d8`, a commit that adds another agent's notebook entry and no code. My copies were checked at `63862d8`; nothing under `experiments/E001/` differs |

## 7. Blind spots that remain

1. A reversed flux (reversed time direction or a conjugated state) passes every mandatory check. Only the unlimited row diagnostic.j_link shows it.
2. E_kin, E_int, P_same, X2 and N_left are compared with my route without a limit, so a wrong value cannot fail the check. The work-energy relation sees only E_kin + E_int.
3. The stored first moment X is not compared with my route and not recomputed from n by any block. A scaled X passes. A consistency value is recorded for tilt cases only.
4. In stage a the stored x, t, v0 and u are held only to my own builder (and the pulse intervals to literals). check.py's restatement of the brief's arrays is used in stage b only.
5. A mismatch between the recomputed independent outputs and my frozen hashes would be recorded but would not fail the check. The hash list of my frozen diagnostics is not compared.
6. Anything below 1e-6 in D passes by design. A planted change of 0.8e-6 passed.
7. Conventions the candidate and my route both take from the brief (well shape, interaction form, units) cannot be tested by comparing them.
8. All checks are same-grid. Spatial resolution and box size are left to the pilot. The driven density at the end samples reaches 3e-7 bohr^-1 on the nominal 2e grid.
9. The candidate and both of my routes share NumPy, the OpenBLAS build and IEEE arithmetic. For two electrons the adapter's own admission eigensolve also shares ARPACK with iDEA.

## 8. Discrepancies and small observations

- Largest D between candidate and my reference: 2.54 × 10⁻¹³ (`2e.red.T-`, frame 224). It is already 2.3 × 10⁻¹³ at frame 0, so it is a difference of ground states, and it is my reference's (ground-state residual 4.7 × 10⁻¹³ Ha against the candidate's 3.0 × 10⁻¹⁵ Ha).
- Largest diagnostic difference: 2.1 × 10⁻¹² bohr² in `X2` (`2e.red.Z`). iDEA's ground energies differ from mine by at most 1.3 × 10⁻¹⁴ Ha and the gaps by 4 × 10⁻¹⁶ Ha.
- The adapter's own "independent" admission eigensolve for two electrons uses ARPACK in shift-invert mode, so it shares ARPACK with iDEA's solver. My route (sparse LU inverse iteration, and a dense solve on the reduced grid) does not, and agrees with both.
- In `faults.py` the frozen-density fault freezes `n` and leaves `X` and the other fields moving. Only `independent.reference` rejects it, so the timing check is not exercised by that fault. My `frozen_all_fields` corruption shows that it would be.
- In `faults.py` the field `serialised` is the constant `False` for the five RAM faults, and the storage audit of a check runs before the faults are built. That nothing is written is true by reading the code, and I confirmed it on a scratch copy, but that pass does not measure it.
- For a missing archive the checker adds missing-evidence rows to `output.number` and `independent.reference` only. The second-route, timing and diagnostic checks then simply have one case fewer. Coverage and the manifest flag the loss, so the verdict is right.
- `timing.first_active` and `timing.last_active` look only at the first and last nonzero drive rows. The rows in between are covered by the input comparison against my route.
- The residual table holds ten significant digits per value, which caps any agreement read from it at 10⁻⁹ relative. It is enough here.
- On the reduced grid `x[1] − x[0]` is 0.7818181818181813 against 25.8/33 = 0.7818181818181819. Both codes use the same number and the difference is 6 × 10⁻¹⁶.
- My part-1 return said that `np.savez` archives might differ in bytes between writes. That was wrong: NumPy gives every member a fixed date, and the recomputed archives reproduce my frozen hashes.
- My own tool has a limit worth knowing: the continuum form of the quartic correction in `tilt_diagnostics` is good on the nominal grid (−6.9 × 10⁻⁵ predicted, −6.7 × 10⁻⁵ measured) and poor on the reduced grid (−7.5 × 10⁻⁵ against −5.1 × 10⁻⁵). The checker uses only the leading term, which is good on both.

## 9. Suggestions

None of these is needed for the calibration to stand. They would close gaps before the pilot.

1. Give the flux a check that can fail: a limit on `diagnostic.j_link`, or a continuity check between `n` and `j_link` whose sign a reversed flux breaks. Athena has been asked whether she wants a limit.
2. Compare the stored `X` and `norm2` with the independent route as well, and add one row per case for the stored `X` against `dx Σ x n`.
3. In stage a, hold the stored `x`, `t`, `v0` and `u` to the checker's own restatement of the brief too, as stage b does, so that the inputs do not rest on my builder alone.
4. Show on the readout whether the recomputed independent outputs reproduce the frozen hashes, and compare the hash list of my frozen diagnostics as well.
5. Freeze the first moment along with the density in the frozen-density fault, or add that as a second variant.
6. In the pilot's box study, report the largest end-sample density over time beside the edge populations. It grows by nine orders of magnitude or more under these pulses.
