# Review of Dataset v2 (`v2-h100-001`) against the reviewer's frozen predictions

Reviewer `claude-numerics`, branch `claude/e003-numerics`, written 2026-12-19. Scripts:
[v2_review.py](v2_review.py) (committed at `f5d1422` before any of its runs, summary fix `c3132dd`).

## Recommendation

**Accept Dataset v2 (`v2-h100-001`) as the E003 reference.** Every exact relation I froze before any
trajectory existed holds on the run's own arrays, at round-off and at least 140 times inside its
tolerance. The run agrees with my spectral route to 6.9e-13 in n and 5.0e-14 in j over all 1,020
training and validation trajectories. Every response guard (first-step and second-switch ratios,
continuity ratio, energy inequalities, summed-current and kick signs) is inside its frozen range on
every training, validation and test family. My predictions that missed are hand estimates that were wrong about
the physics, not defects in the data (section 3.4).

**Reservations attach to the checker, not to the data.** `v2_check.check` caught 28 of the 28
planted faults it is meant to see, each by the checks I expected. It does not look at the stored
diagnostics, it does not hold the run directory to an exact file set, and its outcome records no
code revision (section 5.3). I checked all three by hand for this run, so they do not hold up
acceptance. Fix them before the checker is reused, for example for the h = 0.05 and 0.025 follow-up.

## 1. Blindness and the evidence trail

- **Freeze.** Predictions `review/v2_predictions.md`, commit `087acfa`, 2026-12-19T08:03:35Z,
  SHA-256 `a08b788b2d609859ff5bfc091708599731a55816fd4df04a6f2091ad9f4e1703`, unchanged at
  `896134e` (empty diff). My route and tests were committed by `bb06a4d` and also unchanged.
- **Opening record.** Written in scratch before I opened the run, the protocol or the checker,
  SHA-256 `0e6b09cb...70be`. Worktree head `896134e`, clean.
- **Corruption expectations.** Written after reading `v2_check.py` and before the first corruption
  ran. Hashed in scratch at 08:23:35Z (`29885be5...2856`) and committed as `EXPECTED` in
  `v2_review.py` at `f5d1422`.
- **What I was told before opening.** The run ID, the generator commit `3853a3c`, that the official
  check passed, that my tolerances had been copied into the checker, and where the pre-flight keeps
  the smallest gap. None of this carried a value I had predicted.
- **Mailbox.** My inbox and the `E003` thread were both empty.
- **Not opened.** `plan.md`, `STATE.md`, other agents' notebooks, `experiments/E003/conftest.py`.
- **Run provenance.**
  - `record.json`: command `v2_generate.py --run-id v2-h100-001`, `code_sha` `3853a3c`,
    `code_dirty` false, iDEA 1.1.0, NumPy 2.4.6, SciPy 1.17.1, `OPENBLAS_NUM_THREADS=1`,
    104 CPU-seconds.
  - The brief, family table and drive table hashes in the record equal the files at HEAD.
  - The generator, recipes and E001 modules are unchanged from `3853a3c` to `896134e`.
  - The generator does not import my route.
  - The ground-state solve is unseeded (ARPACK start vector), so a repeat run is reproducible to
    round-off, not bitwise.
- **Official check.**
  - `outcome.json` carries no code revision, command or package versions. It was written at
    08:18:33Z, 29 s after `ec842e0`, and `v2_check.py` has not changed since.
  - The real command run from my worktree at `896134e` on a full copy of the run reproduced
    `check-001` field for field, every float included (section 5.1).
  - The lead's branch moved to `de2b866` during this review. The diff of `v2_check.py`,
    `v2_independent.py`, `v2_protocol.md`, `v2_generate.py`, `v2_drives.csv` and `experiments/E001/`
    against `896134e` is empty.
- **Tolerances.** `v2_check.TOLERANCES` equals my frozen table for grid (1e-12), n and j (1e-10),
  number (1e-10), initial current and common frame 0 (1e-14), Z drift (1e-10) and delay identities
  (1e-10). Z drift in the checker covers n only. My row also named the Z current, which the
  two-routes check bounds at 1e-10. The onset floor of 1e-8 is the lead's.
- **Checker tests.**
  - `test_v2_check.py` gives 10 passed in the main checkout at `de2b866`.
  - All 10 skip where the run is absent, which includes my worktree and any clean clone.

## 2. Scoring rules

- **Splits.** Training (168 families) and validation (36) are scored with values. Test (36) gets
  pass and fail counts only, against the same frozen bound or range. My route was not run on any
  test family. No test value, worst case or family name appears here or in my scratch outputs.
- **Held.** A floor range counts as held when the measured value is at or below its upper end.
  Ranges are held when every family falls inside them.
- **Not testable.** Predictions that need a run the candidate did not make: refinement, orders in
  h, time reversal.
- **Guards.** All are computed from stored arrays only (n, j_link, u, v0, x). The drive table is
  used for s, A, J and the slope.

## 3. Frozen predictions on the run

### 3.1 Exact relations (predictions sections 3 and 6)

Measured over training and validation. Test counts are against the tolerance.

| Prediction | Tolerance | Frozen floor | Measured max | Where | Verdict | Test pass / fail |
| --- | --- | --- | --- | --- | --- | --- |
| Number, `max abs(dx sum n - 1)` | 1e-10 | [1e-16, 2e-12] | 5.1e-14 | V1S051 | held | 36 / 0 |
| Z drift, n | 1e-10 | [1e-16, 1e-12] | 3.7e-14 | V1D073 | held | 36 / 0 |
| Z drift, j | 1e-10 | [1e-16, 1e-12] | 1.9e-14 | V1S013 | held | 36 / 0 |
| `j[0]` | 1e-14 | exactly 0 | 0 | all | held | 36 / 0 |
| Frame 0 common to the five drives | 1e-14 | 0 | bitwise | all | held | 36 / 0 |
| P, D equal Z through frame A | 1e-10 | - | bitwise | all | held | 36 / 0 |
| Delay identities, A <= k <= J | 1e-10 | [1e-15, 2e-12] | 2.2e-14 | V1S053 | held | 36 / 0 |
| P, D at A+1 repeat C, L at frame 1 | 1e-10 | - | 1.5e-14 | V1S027 | held | 36 / 0 |
| Break of the P identity at J+1, `abs(dx sum)` | [3.9e-3, 1.0e-2] | - | 3.95e-3 to 9.91e-3 | | held | 36 / 0 |
| Mirror, n[0] (symmetric) | 1e-10 | [0, 1e-13] | 2.4e-13 | V1D065 | **floor missed**, tolerance held | 12 / 0 |
| Mirror, Z frames n and j (symmetric) | 1e-10 | [0, 1e-13] | 2.4e-13 | V1D065 | **floor missed**, tolerance held | 12 / 0 |
| Feasibility, `max(dx^2 j^2 - n_l n_{l+1})` | 1e-14 | <= 1e-16 | -3e-51 (negative everywhere) | | held | 36 / 0 |
| G1 to G4 slack | 1e-10 | [1e-16, 1e-12] | 1.6e-15 (G2) | V1A035 | held | 36 / 0 each |
| G1 to G4 not vacuous (each family reaches below) | - | < -1e-6 somewhere | G1 -3.0e-3, G2 -1.4e-3, G3 -8.3e-5, G4 -4.3e-3 at the least | | held | |
| Refinement identity | 1e-10 | - | - | | not testable (no refined run); bitwise on my route | |
| Time reversal | - | - | - | | not testable; K02 below shows what sees it | |

The mirror floor I froze was too optimistic, as on my own route. The floor is set by the
tunnelling gap, about eps ||H|| / gap, and V1D065 has the smallest gap of all 240 potentials
(section 6). iDEA's ground states are more symmetric than mine: worst 2.4e-13 against my 1.3e-12.

### 3.2 First steps after a switch, continuity, signs (sections 4 and 5)

| Guard | Frozen | Train + validation range | Verdict | Test pass / fail |
| --- | --- | --- | --- | --- |
| R1, C | single [0.995, 0.9995]; double [0.994, 1.001] | 0.9968 (V1S059) to 0.9996 (V1D003), each class inside its range | held | 36 / 0 |
| R1, L | [0.98, 1.02] | 0.9946 (V1S059) to 0.9989 (V1A015) | held | 36 / 0 |
| R2, P (removal of the tilt at J) | [0.99, 1.01] | 0.9968 to 0.9995 | held | 36 / 0 |
| R2, D (addition of G_L at J) | [0.95, 1.05] | 0.9869 (V1A014) to 1.032 (V1A052) | held | 36 / 0 |
| `dx sum j[1]` of C to its sum rule `2Fh(1 - dx^2 <T>)`, `<T>` from `sqrt(n0)` | [0.99, 1.01] | 0.9968 to 0.9996 | held | 36 / 0 |
| First step against its series to h^3, relative, C | <= 1e-4 (estimate [1e-8, 3e-5]) | 4.2e-7 to 4.2e-6 | held | 36 / 0 |
| Same, L | <= 1e-4 (estimate [1e-8, 3e-5]) | 3.7e-6 to 3.24e-5 (V1S059) | bound held, estimate missed by 8 % | 36 / 0 |
| `<ad_H^3 X>` at rest, relative | zero to rounding | <= 1.4e-15 | held | 36 / 0 |
| rho_c, C | [2e-4, 3e-2], point 1e-3 | 2.005e-4 (V1A036) to 1.5e-3 | held (point good) | 36 / 0 |
| rho_c, P | same | 2.7e-4 to 1.5e-3 | held | 36 / 0 |
| rho_c, L | same | 3.5e-3 to 9.8e-3 | held (point low by up to 10x) | 36 / 0 |
| rho_c, D | same | 3.7e-3 to 1.13e-2 | held | 36 / 0 |
| rho_c with j reversed | [1.9, 2.1] | 1.995 to 2.000 | held | 36 / 0 each drive |
| C first step: every resolved link has sign -s | 0 wrong links | 0 | held | 36 / 0 |
| C first step: summed current sign -s | | | held | 36 / 0 |
| L first step: summed current negative | | | held | 36 / 0 |
| L first step: every resolved link left of c_R negative, right positive | 0 wrong links | 16 to 37 wrong links in **every** family | **missed** | 0 / 36 |
| P at J+1: kick has sign +s | | | held | 36 / 0 |
| D at J+1: kick is positive | | | held | 36 / 0 |

R1 and R2 also satisfy the checker tolerances I proposed (`abs(R1 - 1) <= 0.01` for a tilt and
0.03 for a bump; `abs(R2 - 1) <= 0.01` for P and 0.05 for D). R2 for D uses 64 % of its margin
(V1A052).

**Why the L link signs missed.** Every wrong link lies 1.95 bohr or more from c_R, and its
current is at most 1.4e-4 of max abs j. There the leading term `-h G' b` decays like a Gaussian of
width 0.55 bohr. The O(h^3) terms sample G at sites closer to its centre, where G is much larger,
and they dominate. A per-link sign rule holds only where the leading term dominates. I stated it
for all resolved links (`b > 1e-8`). The tilt rule holds because G' is uniform for a tilt.

### 3.3 Sizes (section 4.3)

| Quantity | Frozen | Train + validation | Verdict | Test pass / fail |
| --- | --- | --- | --- | --- |
| C `abs(dx sum j[1])` | [3.9e-3, 1.0e-2] | 3.95e-3 to 9.94e-3 | held | 36 / 0 |
| C `max abs j[1]` | [8e-4, 8.5e-3] | 1.0e-3 to 6.2e-3 | held | 36 / 0 |
| C `max abs (n[1] - n[0])` | single [8.7e-5, 4.4e-4]; all [3e-5, 1e-3] | 4.1e-5 to 3.0e-4 | held | 36 / 0 |
| L `abs(dx sum j[1])` | single [3e-3, 9e-3]; all [1e-4, 1e-2] | down to 2.0e-5 (V1A033) | **missed** in 7 asymmetric training families | 36 / 0 |
| L `max abs (n[1] - n[0])` | [1e-4, 3e-3] | down to 2.1e-6 (V1A033) | **missed** in 19 training and 4 validation families | 33 / 3 |

The L sizes miss where the right well of an asymmetric pair holds little of the electron, so the
bump has little density to act on. This matters for the evaluation and not for acceptance. Some L
and D trajectories have very small responses, so the brief's resolution thresholds on the R_q
denominators will exclude or weight them.

### 3.4 Prediction about stored (n, j) that missed badly

I predicted that the energy rebuilt from stored n and j would be constant on every run of identical
rows to within 1e-6 Ha. It is not: the worst case is 9.2e-3 Ha (V1D040), and 1 of 168 training,
0 of 36 validation and 0 of 36 test families stay within 1e-6.

The rebuild uses `Re(conj(psi_l) psi_{l+1}) = sqrt(n_l n_{l+1} - dx^2 j_l^2)`. That assumes a phase
step below pi/2 on every link. Driven double wells form near-nodes where the true real part is
negative (on my own route under C in V1D040, at the barrier, with `sqrt(n n)` near 9e-4).

This is the phase-branch ambiguity of proposal Eq. (3), seen directly in the reference data. No
guard should be built on that rebuild, and none of the guards above is. R2 uses the same weight and
held everywhere.

## 4. Two-route agreement and stored diagnostics (training and validation)

Candidate: iDEA, with an ARPACK ground state and one `expm_multiply` per interval, as recorded.
Mine: LAPACK `dstev` per distinct Hamiltonian, frames taken spectrally. Kernels shared: NumPy, IEEE
arithmetic, the OpenBLAS build, and the reading of the brief. The inputs x, t, v0 and u are bitwise
equal to my independent construction in all 1,020 trajectories.

| Split | Drive | max dn | median dn | max dn at frame 0 | max dj | median dj | max dj at frame 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | Z | 6.8e-13 | 2.7e-14 | 6.7e-13 | 1.8e-14 | 1.1e-14 | 1.1e-14 |
| train | C | 6.9e-13 | 3.1e-14 | 6.7e-13 | 4.6e-14 | 1.8e-14 | 1.1e-14 |
| train | P | 6.8e-13 | 3.2e-14 | 6.7e-13 | 5.0e-14 | 2.0e-14 | 1.1e-14 |
| train | L | 6.7e-13 | 3.2e-14 | 6.7e-13 | 4.1e-14 | 1.8e-14 | 1.5e-14 |
| train | D | 6.7e-13 | 3.0e-14 | 6.7e-13 | 4.6e-14 | 2.0e-14 | 1.1e-14 |
| validation | Z | 3.4e-13 | 2.9e-14 | 3.2e-13 | 1.8e-14 | 1.1e-14 | 9.2e-15 |
| validation | C | 3.3e-13 | 2.8e-14 | 3.2e-13 | 3.6e-14 | 1.9e-14 | 1.2e-14 |
| validation | P | 3.3e-13 | 3.1e-14 | 3.2e-13 | 4.0e-14 | 2.2e-14 | 9.2e-15 |
| validation | L | 3.3e-13 | 3.4e-14 | 3.2e-13 | 2.9e-14 | 1.7e-14 | 1.0e-14 |
| validation | D | 3.3e-13 | 3.0e-14 | 3.2e-13 | 2.9e-14 | 1.9e-14 | 9.2e-15 |

- **Largest discrepancy.** V1D054 under C (gap 0.024 Ha), 6.93e-13 at frame 100. Its value by
  frame (0, 1, 2, 5, 10, 25, 50, 75, 100) is 6.66, 6.66, 6.66, 6.65, 6.64, 6.62, 6.73, 6.81 and
  6.93 in units of 1e-13. It is flat from frame 0, so it is a difference between the two ground
  states, mostly mine (section 3.1), and not a propagation error.
- **Where it occurs.** 155 of 1,020 trajectories exceed 1e-13, all in 35 double-well families. In
  134 of them the frame-0 value is at least 0.9 of the maximum.
- **Current.** Largest 5.0e-14 (V1D054 P, frame 77).
- **Frozen floors.** Both held: n in [1e-15, 2e-12], j in [1e-15, 1e-11]. The margin to the 1e-10
  tolerance is 144x in n and 2,000x in j.

**Stored diagnostics, which no check reads.** These are the largest differences over training and
validation.

| Field | vs my route | vs recomputation from the stored n |
| --- | --- | --- |
| `norm2` | 6.4e-14 | 5.3e-15 |
| `X` | 4.5e-12 (V1D054) | 1.2e-14 |
| `X2` | 7.0e-13 | 3.0e-14 |
| `N_left` | 1.05e-12 | 5.3e-15 |
| `E_kin` | 7.0e-14 | - |
| `E_int` | 0 | - |

They are correct for this run. Section 5.3 shows the checker would not notice if they were not.

## 5. Corruptions against `v2_check.check`

### 5.1 How the harness works, and how it was validated

- **In process.** `v2_check.check` runs in process on a scratch copy holding the five archives of
  each of V1S001, V1D001 and V1A002 (all training). It gets the record with the manifest cut to
  those families, `v2_drives.csv` cut to the same rows, and my drive table filtered to match.
- **Rewriting.** Each archive is rewritten with the same keys, dtypes and ID fields, and the
  manifest hash is updated, unless the fault is a stale hash. So only content checks can see the
  change.
- **Faults that need a propagation.** These use my spectral route with frame 0 set to the run's
  own frame 0, so that the bitwise common-frame-0 check is not tripped by accident.
- **Control (K00).** PASS.
- **The real command on a full copy** (372 MB):
  - the unmodified copy reproduced `check-001` field for field, every float included;
  - K22 planted on that copy gave exit 1, failed families [V1A002], checks `grid_and_drive` and
    `two_routes`;
  - that is identical to the in-process result.

### 5.2 Results

The expectation for each fault was frozen before it ran. The table also lists my reference-free
guards (section 3) that fire on the corrupted family beyond the control's background. The
background is the L link signs and the energy rebuild everywhere, and the L density size in
V1A002.

| ID | Fault (frozen name) | Expected failing checks | Observed | My guards that fire |
| --- | --- | --- | --- | --- |
| K00 | control | none | none | - |
| K01 | V1S001 Z: one element of u + 2e-12 | grid_and_drive | as expected | - |
| K02 | F1: j reversed in all five drives | two_routes | as expected | R1, R2, rho_c (about 2), every sign rule, series |
| K03 | F3b: V1D001 L, n from frame 50 times 1 - 2e-10 | number | as expected | number |
| K04 | V1S001 L: `j[0, 63] = 2e-14` | initial_state | as expected | j0 |
| K05 | V1D001: frame 0 moved 6e-11 in all drives, Z frame 50 back | stationarity | as expected | z drift, mirror |
| K06 | V1D001: P and Z frame A moved 6e-11 in opposite senses | timing | as expected | pre-switch, mirror |
| K07 | V1D001: P frame A+10 and C frame 10 moved 6e-11 in opposite senses | delay_identities | as expected | delay |
| K08 | V1S001 Z: E_kin changed, manifest hash stale | integrity + every value check of V1S001 | as expected | - |
| K09 | complex `.npy` in the run directory | no_state_on_disk | as expected | - |
| K10 | frozen table: a_au + 1e-11 | drive_table | as expected | - |
| K11 | F1': j reversed in P only | two_routes, delay_identities | as expected | R2(P), rho_c(P), delay, P/C repeat, break at J+1 |
| K12 | F2a: P stored u one row late, trajectory right | grid_and_drive | as expected | R1 at the stored first row divides by zero (crash) |
| K13 | F2b: P propagated one row late | two_routes, timing, delay_identities | as expected | R2(P), kick sign, delay, P/C repeat, break |
| K14 | F2c: P propagated one row early | two_routes, timing, delay_identities | as expected | pre-switch, R2(P), delay, P/C repeat, break |
| K15 | F3a: C, n from frame 50 times 1 - 1e-3 | two_routes, number | as expected | number (rho_c silent, as frozen) |
| K16 | F4a: truncated archive | integrity + every value check | **also no_state_on_disk** | (cannot load) |
| K17 | F4b: key E_kin removed | integrity + every value check | as expected | - |
| K18 | F4c: one NaN in n | integrity + every value check | as expected | rho_c, G1 |
| K19 | F4d: n stored as float32 | integrity + every value check | as expected | number, delay, frame 0 |
| K20 | F4e: archive deleted | integrity + every value check | as expected | (cannot load) |
| K21 | F5a: G_R and G_L swapped in the propagation, stored u right | two_routes | as expected | R1(L), R2(D), G3, G4, L and D signs, series |
| K22 | F5b: swapped in stored u and propagation | grid_and_drive, two_routes | as expected | L summed sign, D kick sign |
| K23 | F6a: bump 0.08 Ha in the propagation, stored u right | two_routes | as expected | R1(L) about 0.5, R2(D), series, L summed size |
| K24 | F6b: bump 0.08 Ha in stored u and propagation | grid_and_drive, two_routes | as expected | L summed size |
| K25 | F6b': bump 0.18 Ha in both | grid_and_drive, two_routes | as expected | none |
| K26 | F7: j one link to the right, all drives | two_routes | as expected | rho_c (all drives), feasibility; R1, R2 silent as frozen |
| K27 | slope s F in place of 2 s F, stored and propagated | grid_and_drive, two_routes | as expected | sum rule against the table's F, C sizes, break |
| K28 | P never switches off, stored and propagated | grid_and_drive, two_routes | as expected | R2(P) divides by zero (crash) |
| M01 | C: E_kin + 1 Ha and X sign reversed | none (a gap) | PASS | - |
| M02 | random real (101, 256) `.npy` in trajectories/ and a `.npz` with a non-contract name | none (a gap) | PASS | - |
| M03 | an extra valid archive (`V1S001.1e.v2h050.Z`) outside the manifest | none (a gap) | PASS | - |
| M05 | run_id `v2-h100-999` inside one archive | none (a gap) | PASS | - |

- **Score: 32 of 33 as expected.**
- **The one difference.** K16 also failed `no_state_on_disk`. The scratch screen reports a file it
  cannot read as one that could hold a state ("File is not a zip file"). That is conservative and
  correct, and I missed it.
- **Single-check faults.** K01 to K07, K09 and K10 each make exactly one check fail. That shows
  each of grid, two routes, number, initial state, stationarity, timing, delay identities, state
  screen and drive table can fail on its own at its frozen level.

**Scoring of predictions section 7, frozen before the checker existed.**

| My label | Checker check | Note |
| --- | --- | --- |
| C1 | integrity | |
| C2 | grid_and_drive | |
| C3, C4 | two_routes | the checker combines n and j |
| C5 | number | |
| C6 | stationarity | n only |
| C7 | initial_state | |
| C8 | delay_identities | |
| C9 to C12 | my guards in this review | |
| C13 | none | mirror is not in the checker |
| C14 | none | refinement does not apply |

- `timing` is the lead's addition. It catches F2b and F2c on its own row.
- **Every "Fires" entry held, with four differences:**
  - F2b also fires C8, because I shifted P alone. The frozen silence assumed every drive shifted.
  - F5a fires G3 in an asymmetric double well too, where I had written "single wells".
  - My guard design without a zero-denominator rule crashes, not fails, on F2a and on a pulse that
    never ends.
  - The geometric sign rules (L current leftward, D kick rightward) see F5b, which I had listed as
    invisible to internal checks. They are not purely internal: they encode the brief's placement
    of G_R to the right.
- **Section 8 (errors no check sees).** M01 to M05 confirm it, and F9 stays unplantable.

### 5.3 Gaps in the checker, with minimal reproductions

Each reproduction prints PASS.

```
python experiments/E003/review/v2_review.py corrupt --run runs/E003/data/v2-h100-001 \
    --out <scratch> --only M01 M02 M03 M05
```

1. **Stored diagnostics are never compared** (M01). `norm2`, `X`, `X2`, `N_left`, `E_kin` and
   `E_int` are written into every archive and listed in protocol section 4. The integrity audit
   checks only their shape, dtype and finiteness. Suggested row: compare the first four with a
   recomputation from the stored n, and all six with the reviewer's route, at 1e-10. Both pass on
   this run (section 4).

   ```python
   _rewrite(run, "V1S001", "C", lambda a: a.update(E_kin=a["E_kin"] + 1.0, X=-a["X"]))
   v2_check.check(run, "m01", out, reference=v2.reference, reviewer_table=reviewer,
                  frozen_table=table)["verdict"]  # "PASS"
   ```

2. **"No state on disk" uses the E001 scratch screen and not a layout** (M02, M03). The screen
   flags complex, object and square real arrays. It passes:
   - a real (101, 256) array beside the archives, which is the shape of all frames' real and
     imaginary parts stored side by side;
   - the same array inside a `.npz` with a non-contract name;
   - a valid archive that is not in the manifest.

   Protocol section 6 promises that "the run directory holds only the expected files". Suggested
   row: the file set must equal `record.json`, `log.txt` and exactly the manifest's archives.
   For this run I listed the directory by hand: 1,202 regular files, no links, and the archive
   names equal the manifest's 1,200 entries exactly.

3. **Provenance of the outcome.** `outcome.json` records no code revision, command, package
   versions or thread setting. Suggested fields: `git rev-parse HEAD`, a dirty flag, `sys.argv`,
   the package versions. For `check-001`, the reproduction in 5.1 closes this gap.

4. **Minor.**
   - **M05.** The run ID inside an archive is not compared with the record's run ID.
   - **The refinement follow-up.** `family_checks` calls `reference(family, drive,
     allow_held_out=True)` at its default h = 0.1, whatever `record["h_au"]` says. A refined run
     would fail on array shapes and not be checked. Pass `h_au` through.
   - **Reporting.** `outcome["trajectories"]` is `5 * len(results)`, not the number of archives
     found.

## 6. Smallest tunnelling gap and the 1e-10 margin

- **Smallest gap.** The pre-flight reports 0.023616 Ha over all 240 static potentials, at V1D065,
  a training family. My training-only scan found V1D065 at 0.02362 Ha too. So no validation or
  test potential has a smaller gap.
- **The frame-0 floor.** The difference between two correct ground-state solvers grows as
  eps ||H|| / gap. On my route `asymmetry * gap <= 3.5e-14` Ha/bohr over all symmetric training
  families. That bounds the worst frame-0 disagreement over all 240 families near 1.5e-12.
- **Observed.** The largest observed is 6.9e-13 (V1D054, gap 0.024 Ha). The worst mirror asymmetry
  of the run is 2.4e-13 (V1D065).
- **Verdict: the 1e-10 margin holds by a factor of 65 or more.** It would erode only for a gap
  near 3e-4 Ha, which no potential of the table has. The admission flag `min_gap_ha` = 1e-4 sits
  below that.

## 7. Open points

- **For Jack and Athena.**
  - My route and the generator take the same readings of the brief and agree bitwise on v0 and u:
    - single-well bumps at c +- 0.5;
    - ordinals in the order train, validation, test;
    - `V = s 2 F x`, with positive s pushing current left.
    
    A shared misreading would be invisible to every check (F9). Whether these readings match the
    intent is a question for the brief.
  - `record.json` and `preflight.json` keep ground-state energies and gaps for every family, test
    families included. Protocol section 6 restricts checks to pass or fail for test families.
    Whether the sealing also covers these static admission numbers is for Athena. I did not read
    the test entries.
- **For the lead.**
  - Gaps 1 to 3 of section 5.3, before the checker is reused.
  - `test_v2_check.py` skips all ten tests where the run is absent, so a clean-clone reproduction
    does not exercise the checker.

## 8. Reproduction

From the worktree root, `OPENBLAS_NUM_THREADS=1`, with the main checkout's interpreter.

```
python experiments/E003/review/v2_review.py score   --run <main>/runs/E003/data/v2-h100-001 --out <scratch>
python experiments/E003/review/v2_review.py corrupt --run <main>/runs/E003/data/v2-h100-001 --out <scratch>
python experiments/E003/review/v2_review.py cli     --run <main>/runs/E003/data/v2-h100-001 --out <scratch> \
    --official <main>/runs/E003/checks/v2-h100-001/check-001/outcome.json
```

Measured CPU time on one thread:

| Command | CPU time |
| --- | --- |
| `score`, all 240 families, my route on 204 of them | 9.4 s |
| `corrupt`, 33 faults | 8.2 s |
| `cli`, two full checks of 1,200 trajectories plus a 372 MB copy | 26 s |

`score` writes `score.json`, train and validation values plus test counts, and `extremes.json`.
`corrupt` writes `corrupt.json`. All of them go only under `--out`.
