# E003 Dataset v2: reviewer's predictions, frozen before any trajectory

Author `claude-numerics`, branch `claude/e003-numerics`, base `7aae82b`. Written from the equations
in the task, `experiments/E003/brief.md`, `Project-Proposal.pdf` and
`vizualisation/LQM-Architecture.pdf`. This file is committed alone and never edited. Scoring goes in
a separate file. Every hand number states its formula. The closed forms were evaluated by a scratch
script that solves no eigenproblem and propagates nothing.

Not opened before this freeze: `experiments/E003/plan.md`, `STATE.md`, the mailbox, the other
workers' worktrees, the iDEA source, any run or dataset directory.

## 0. Blindness disclosures

- Proposal Figure 1 and architecture Figure 2 show reference values for training family V1D001 under
  an illustrative pulse `u = 0.044 x` from t = 2.6 to 5.6 (a left population at stated values, a
  negative central current at a stated scale). I read them. Nothing below is predicted from them.
  The sign of the current under a positive slope is derived independently in 4.1.
- I read the training rows of the family table, and structural facts of all rows without printing a
  validation or test value: 80 rows per class, 56/12/12 per split and class, every symmetric row
  has `A1 == A2`, `w1 == w2`, `c1 == -c2` exactly, every double well has `c1 < c2`, singles leave
  `A2, c2, w2` empty, splits are interleaved in file order. Training ranges: F 0.02 to 0.05,
  depths 1.81 to 2.98 Ha, widths 0.95 to 1.5 bohr.
- The candidate's kernels (ground state by `scipy.sparse.linalg.eigsh`, intervals by
  `scipy.sparse.linalg.expm_multiply`) are as described in the docstring of my E001 route, not read.
- The task states "P equal to C delayed by A frames for k >= A". That holds only for A <= k <= J
  (3.4). I predict from the equations, not from that sentence.

## 1. Units, grid, operator

- Hartree atomic units. x in bohr, t in a.u., v0 and u in Ha, n in bohr^-1, link current j in
  a.u. of time^-1 (particles per unit time in one dimension), `dx * sum(n)` dimensionless.
- `x[i] = (i - 63.5) * 0.2`, i = 0..127, so x runs from -12.7 to 12.7 and `x[127 - i] == -x[i]`
  exactly in floating point when built as a half-integer index times 0.2. Walls at +-12.9 bohr.
- H_k is real symmetric tridiagonal: diagonal `1/dx**2 + v0 + u[k]` = 25 Ha + potential, neighbour
  `-1/(2 dx**2)` = -12.5 Ha. Spectrum of T in (0, 49.9926) Ha. `|V| <= 2 * 0.05 * 12.7 = 1.27` Ha at
  the box edge. The bump G peaks at 0.16 Ha. For a single well G_R + G_L (centres 1 bohr apart)
  has one peak, `0.32 exp(-0.25 / 0.605)` = 0.21 Ha at the well centre.
- Off-diagonals are negative, so the ground state of `T + diag(v0)` is unique and nodeless
  (Perron-Frobenius). It is real up to a global phase. `n[0]` is strictly positive.

## 2. Indexing of time-dependent inputs

- Row `u[k]` acts on `[t_k, t_{k+1})`. Frame k + 1 is the first frame it can affect. Frame 0 depends
  on no drive row. A row change at index k is first visible at frame k + 1.
- P: `u[A-1] = 0`, `u[A] = V`, `u[J-1] = V`, `u[J] = 0`. D: `u[A-1] = 0`, `u[A] = G_R`,
  `u[J-1] = G_R`, `u[J] = G_R + G_L`. Runs of identical rows: Z, C, L one run; P, D three runs.
- `A in {4, 6, ..., 30}`, `J in {40, 42, ..., 80}`, so A < J always, pulse length J - A from 10 to
  76 intervals, a in [0.4, 3.0], b in [4.0, 8.0] a.u.
- At h' = h/m (m = 2, 4) the switch indices are m A and m J, and K = 100 m. Use integer arithmetic.
  `0.05 * (2k) == 0.1 * k` and `0.025 * (4k) == 0.1 * k` hold bitwise for k = 0..100 (checked), so
  common physical times coincide exactly as doubles.
- The iDEA adapter (brief) keeps an unused row 0 and places interval k in solver row k + 1. Only the
  100 physical rows are archived.

## 3. Exact relations, true to rounding in exact-propagator routes

3.1 **Number.** `dx * sum(n[k]) = 1` for every frame. The propagator is unitary.

3.2 **Z stationarity.** Z frames are `e^{-i E0 t} psi0`: `n[k] = n[0]` and `j[k] = 0` for all k.

3.3 **Initial state.** `j[0] = 0` exactly (real state). Frame 0 is the same for all five drives of
a family. In a route that solves the ground state once per family, bitwise.

3.4 **Delay identities** (time-translation invariance, the state at rest acquires only a phase):

- P and D equal Z for frames 0..A (and so equal n[0], j = 0).
- `n_P[k] = n_C[k - A]` and `j_P[k] = j_C[k - A]` for **A <= k <= J only**. For k > J the field is
  off in P and on in C, and no exact relation remains.
- `n_D[k] = n_L[k - A]` and `j_D[k] = j_L[k - A]` for A <= k <= J.
- At J + 1 the identities fail at first order in h for j and second order for n (4.2). The size of
  the break at J + 1: `|dx sum (j_P - j_C(.-A))| = 2 F h (1 - dx^2 <T>_J)` in [3.9e-3, 1.0e-2].

3.5 **Refinement identity.** The drive is piecewise constant with switch times on every grid, and
`exp(-i h H) = exp(-i (h/m) H)^m`. Therefore the trajectory at h/m sampled every m frames equals the
trajectory at h: `n_{h/m}[m k] = n_h[k]`, `j_{h/m}[m k] = j_h[k]`. The physical reference does not
depend on h at common times. In a spectral route the elapsed times are bitwise equal, so the frames
agree to BLAS round-off, possibly bitwise.

3.6 **Mirror** (symmetric wells). With `x[127-i] = -x[i]` exact, a two-term v0 is exactly
symmetric in floating point, `G_L(x_i) = G_R(x_{127-i})` bitwise (because `c_L = -c_R` exactly), and
`V_s(x_{127-i}) = V_{-s}(x_i)` bitwise. For any drive u and its mirror `u^M[k][i] = u[k][127-i]`:
`n^M[k][i] = n[k][127-i]` and `j^M[k][l] = -j[k][126-l]`. The mirrors are Z -> Z, C_s -> C_{-s},
P_s -> P_{-s}, L -> (G_L every row), D -> (0, G_L, G_L + G_R). Only Z maps into the dataset. On
dataset arrays the mirror test is therefore: `n[0]` and every Z frame symmetric, Z current zero. The
drive-mirrored pairs test my route, or iDEA only if someone runs the mirrored drives. In D after J
the potential is symmetric for a symmetric well but the state is not.

3.7 **Time reversal.** H_k is real and psi(0) is real, so the conjugated trajectory (propagated with
`exp(+i h H)`) has the same n at every frame and the opposite j. No check that reads only n can tell
them apart.

3.8 **Continuity.** In continuous time `dn_i/dt = -(j_{i+1/2} - j_{i-1/2}) / dx` exactly on the
lattice, with zero flux through both walls. On frames the brief's residual
`c_k = (n[k+1] - n[k]) / h + D_x((j[k] + j[k+1]) / 2)` is the trapezoid error
`(h^2/12) D_x j''(xi) + O(h^4)`, finite and not round-off. Each interval lies under one Hamiltonian,
so the residual is O(h^2) at switch frames too.

3.9 **Ehrenfest.** `d/dt (dx sum x n) = dx sum_l j_l` exactly (summation by parts on the lattice).

3.10 **Feasibility.** `dx^2 j_l^2 = n_l n_{l+1} - Re(psi_l* psi_{l+1})^2 <= n_l n_{l+1}`.

3.11 **Inequalities** from `<H0> >= E0` and energy conservation on each constant run, with
`X = dx sum x n` and `<f> = dx sum f n`:

- G1, C: `s (X[k] - X[0]) <= 0` for every k. Strict after frame 0 in general. In a single well it can
  come close to zero near one classical period, 2 pi / omega in [3.5, 7] a.u.
- G2, P: `s (X[k] - X[0]) <= 0` for A <= k <= J. No constraint after J.
- G3, L: `<G_R>_k - <G_R>_0 <= 0` for every k.
- G4, D: `<G_R>_k - <G_R>_0 <= 0` for A <= k <= J, and
  `<G_R + G_L>_k <= <G_R>_0 + <G_L>_J` for k >= J.

## 4. First steps after a switch

4.1 **From rest** (C and L at frame 0, P and D at frame A). The state is real up to a phase, the new
H is real, so j is odd and n is even in the time since the switch. With
`b_l = sqrt(n_l n_{l+1})` from the frame at rest and `du_l = u_{l+1} - u_l` of the new row:

- `j_l(h) = -h (du_l / dx) b_l + O(h^3)`. Order h, no h^2 term.
- `n_i(h) - n_i(0) = (h^2 / (2 dx^2)) [du_i b_i - du_{i-1} b_{i-1}] + O(h^4)`. Order h^2, no h^3
  term.
- Summed: `dx sum_l j_l(h) = h X''(0) + (h^3/6) X''''(0) + O(h^5)` with `X''(0) = -<ad_H^2 X>` and
  `X''''(0) = <ad_H^4 X>` in the state at rest, both computable from v0, u and `sqrt(n)`. For a tilt
  `X''(0) = -2 s F (1 - dx^2 <T>)` and `X''''(0) = 2 s F Omega_L^2 + O(F^3 dx^2)`, with
  `Omega_L^2 = <[X, [H0, [H0, [T, X]]]]>`, the lattice form of `<v0''>`.
- Ratio `R1 = dx sum j(h) / (-h sum_l du_l b_l)`. Tilt: `R1 = 1 - Omega_L^2 h^2 / 6 + O(h^4)`.
  Single wells, `Omega^2 = (A/w^2)(1 + sigma^2/w^2)^(-3/2)` in [0.58, 2.2] by the harmonic estimate,
  widened to [0.3, 3]: R1 in [0.995, 0.9995]. Double wells, where the barrier curvature enters with
  the opposite sign, Omega^2 in [-0.5, 3]: R1 in [0.994, 1.001]. Local bump (continuum
  `1 - (h^2/6)(<u'v0''> + <u'u''>)/<u'>`): R1 in [0.98, 1.02].
- Odd moment: `<ad_H^3 X> = 0` in the state at rest (antisymmetric real operator, real state).
- Halving h at fixed switch times: summed first-step current ratio j(h)/j(h/2) in [1.99, 2.002] for
  a tilt (`2 (1 - Omega^2 h^2 / 8)`), in [1.97, 2.03] for a bump. The l1 norm of the first-step
  density change: ratio in [3.9, 4.1].
- Signs. C: every link with `b_l` above round-off carries current of sign -s at the first driven
  frame. Positive slope, current to the left. Summed current sign -s. L (and D at A + 1): links with
  both sites left of the bump centre c_R carry negative current, links with both sites right of it
  positive. The summed current is negative, because the density lies mostly left of c_R.

4.2 **From a moving state** (P and D at J). Two branches from the same state, potentials differing
by du: the instantaneous density rate is the same, so the density contrast is O(h^2); the current
contrast is `-(h/dx) (du_{l+1} - du_l) Re(psi_l* psi_{l+1}) + O(h^2)`, order h. On stored arrays,
`Re_l = sqrt(n_l n_{l+1} - dx^2 j_l^2)` (positive while the phase step per link is below pi/2,
true wherever the density matters). The continuing branch is in the dataset: C translated by A for
P, L translated by A for D (3.4). Ratio
`R2 = dx sum (j_new[J+1] - j_old) / (-h sum_l (du_{l+1} - du_l) Re_l[J])`:

- P (du = -V): for a tilt the O(h) correction vanishes up to O(dx^2) terms, because the Ehrenfest
  force of a uniform field does not depend on the state. R2 in [0.99, 1.01]. Positive slope: the
  removal kicks the current to the right.
- D (du = G_L): O(h) correction of relative size `(h/2) |<j G_L''>| / |<n G_L'>|`, about 1e-2. R2 in
  [0.95, 1.05]. The added left bump kicks the current to the right.

4.3 **Sizes** (hand, factor two unless stated otherwise).

| Quantity | Prediction | Set by |
| --- | --- | --- |
| C: `abs(dx sum j[1])` | `2 F h (1 - dx^2 <T>)` in [3.9e-3, 1.0e-2], to 1 % given F | sum rule, `<T>` in [0.1, 0.6] Ha |
| C: `max abs j[1]` | `2 F h n_max` in [8e-4, 8.5e-3] | n_max: single [0.4, 0.85], double [0.2, 0.6] |
| C: `max abs (n[1] - n[0])` | `F h^2 max abs n'`, in [3e-5, 1e-3] (single, harmonic [8.7e-5, 4.4e-4]) | Gaussian density width [0.52, 0.75] bohr |
| L: `dx sum j[1]` | negative; single wells abs in [3e-3, 9e-3]; all classes [1e-4, 1e-2] | `h abs(<G'>)`, times the right-well population for doubles |
| L: `max abs (n[1] - n[0])` | about `(h^2/2) G'' n`, in [1e-4, 3e-3] | G'' max 0.53 Ha/bohr^2 |
| P, D at A + 1 | equal to C, L at frame 1 | 3.4 |
| P at J + 1: `abs(dx sum (j_P - j_C(.-A)))` | in [3.9e-3, 1.0e-2] | 4.2 |

## 5. Continuity residual

- `rho_c = sum_k ||c_k||_1 / sum_k ||(n[k+1] - n[k]) / h||_1` per driven trajectory (C, P, L, D;
  Z is 0/0) is about `(h^2/12) omega^2` with omega the dominant angular frequency of j. Range
  [2e-4, 3e-2] for omega in [0.5, 6] Ha, point estimate 1e-3.
- Order: `h sum_k ||c_k||_1` at h/2 divided by its value at h is in [0.2, 0.3].
- With the current sign reversed, `rho_c` is in [1.9, 2.1].

## 6. Round-off floors and proposed tolerances

Floors for the candidate assume an ARPACK ground state at machine tolerance and a stepping
exponential with a relative error per step between 1e-16 and 2e-14, accumulated over 100 steps.
They are guesses of low weight; my earlier guesses of where round-off peaks missed. Every
tolerance is absolute and float64, applies at h = 0.1, 0.05 and 0.025, and is never to be loosened
to obtain a pass. A frame-0 discrepancy that dominates the maximum is a ground-state matter. Report
it beside the maximum.

| Check | Statistic | Proposed tolerance | Floor, candidate vs my route | Floor, my route alone |
| --- | --- | --- | --- | --- |
| Inputs x, t | max abs difference | 1e-12 bohr, a.u. | 0 to a few ulp | - |
| Inputs v0, u | max abs difference | 1e-12 Ha | 0 to 4e-15 (formula order) | - |
| n against my route | max over frames and sites | 1e-10 bohr^-1 | [1e-15, 2e-12] at h = 0.1, up to 4x at 0.025 | - |
| j against my route | max over frames and links | 1e-10 a.u. | [1e-15, 1e-11] | - |
| Number | `max_k abs(dx sum n[k] - 1)` | 1e-10 | [1e-16, 2e-12] | [1e-16, 1e-14] |
| Z drift | `max abs(n[k] - n[0])`, `max abs j[k]` | 1e-10 | [1e-16, 1e-12] | [0, 1e-15] |
| Initial current | `max abs j[0]` | 1e-14 | exactly 0 | exactly 0 |
| Common frame 0 | five drives of a family | 1e-14 | 0 | 0, bitwise |
| Delay identities on one route | max abs | 1e-10 | [1e-15, 2e-12] | [1e-16, 1e-14] |
| Refinement identity | common frames across h | 1e-10 | [1e-15, 5e-12] | [0, 1e-14] |
| Mirror (n[0], Z) | max abs | 1e-10 | [0, 1e-13] | [0, 1e-14] |
| Feasibility | `max(dx^2 j^2 - n_l n_{l+1})` | 1e-14 | <= 1e-16 | <= 1e-16 |
| R1 | `abs(R1 - 1)` | 0.01 tilt, 0.03 bump | 4.1 | 4.1 |
| R2 | `abs(R2 - 1)` | 0.01 P, 0.05 D | 4.2 | 4.2 |
| Continuity | `rho_c` | <= 0.1 | section 5 | section 5 |
| G1 to G4 | slack | 1e-10 | [1e-16, 1e-12] | [1e-16, 1e-14] |

Margins: 1e-10 sits at least 10x above the pessimistic floor for j and 50x for n, and at least four
decades below every planted fault in section 7 except the deliberately small charge loss.

## 7. Planted faults a correct checker must reject

C-labels: C1 file integrity (opens, keys, shapes, float64, finite, manifest); C2 stored inputs
against an independent rebuild from the family table and the drive draw; C3 n against my route; C4
j against my route; C5 number; C6 Z drift; C7 initial current and common frame 0; C8 delay
identities on the candidate's own arrays; C9 R1 at the first driven frame, after checking the frame
before it is at rest; C10 R2 at J for P and D; C11 `rho_c`; C12 inequalities G1 to G4 with stored n
and stored u; C13 mirror of n[0] and Z; C14 refinement identity.

| Fault | Fires | Silent | Size where it fires |
| --- | --- | --- | --- |
| F1 j reversed in every drive | C4, C9, C10, C11 | C1-C3, C5-C8, C12-C14 | C4 `2 max abs j` in [2e-3, 0.1]; R1 = -1; R2 = -1; rho_c ~ 2 |
| F1' j reversed in P only | C4, C8, C9, C10, C11 | rest | as F1 |
| F2a stored u one row late, trajectory right | C2, C9 (frame A+1 not at rest) | C3, C4 (reference built from the table), C5-C8, C11, C12 | C2 up to 1.27 Ha (V) or 0.16 Ha (G) |
| F2b trajectory propagated one row late, stored u right | C3, C4, C9 (R1 = 0), C10 (R2 = 0) | C5-C8 when every drive shares the shift, C11, C12 | first frame: n [3e-5, 1e-3], j [8e-4, 8.5e-3] |
| F2c propagated one row early | P, D: C3, C4, C8 (P[A] differs from Z[A]), C9, C10 | C and L cannot show it: their rows are constant | as F2b, at frame A |
| F3a charge loss 1e-3 from frame 50 | C3, C5; C8 if one member | C6, C7, C11 (the summed residual moves by about 2e-3) | n up to 8.5e-4; number 1e-3 |
| F3b charge loss 2e-10 uniform from frame 50, double well with n_max <= 0.4 | C5 alone | C3 (8e-11 < 1e-10), all others | number 2e-10 |
| F4 truncated archive, missing key, wrong shape, NaN, float32 | C1, failing the trajectory and the run, never skipped | - | float32 alone would also fire C3 (1.8e-8) and C4 (1.2e-9) |
| F5a G_R and G_L swapped in the propagation, stored u right | C3, C4, C9 (R1 about -1 single, negative double), C10 (D), C12 (G3 in single wells, where the left bump pushes density into G_R) | C5-C8, C11 | first frame as L sizes |
| F5b swapped in both stored u and propagation | C2, C3, C4 | every internal check | C2 0.16 Ha |
| F6a bump 0.18 Ha in the propagation, stored 0.16 | C3, C4, C9 (R1 = 1.125), C10 (D) | C5-C8, C11, C12 | j at frame 1 `0.125 abs j_L[1]` |
| F6b wrong height in both | C2, C3, C4 | every internal check | C2 0.02 Ha |
| F7 j stored one link off | C4, C11 | C9, C10 (summed currents barely change), C5-C8 | j about `0.3 max abs j` |
| F8 propagation with `exp(+i h H)` | as F1 | as F1 | as F1 |
| F9 a misreading of the brief shared by the generator and my route | none | all | - |

## 8. Errors no check sees

- F9: a convention or reading shared by both codes. Candidates in section 9. Only the text of the
  brief and a second reader (Athena) can see it.
- A global phase per frame, or a spatially constant potential added to a row, changes neither n
  nor j. C2 sees a constant only if it is stored. Physically harmless.
- A disagreement below 1e-10 that conserves number, for example a ground state converged to a
  residual near 1e-11 Ha. Passes by design. The frame-0 difference reports it.
- No internal check (C5 to C14) compares the drive with an independent reading of the table, and
  those that read u read the stored rows. A drive built wrongly but consistently passes them all.
  Only C2, C3 and C4 see it.
- The summed-current guards C9 and C10 cannot see a link offset. Only C4 and C11 can.

## 9. Readings of the brief I take

1. Single well: "use its centre for both offsets" read as `c_R = c + 0.5`, `c_L = c - 0.5`. The other
   reading, both bumps at c, would be a shared or a disputed convention.
2. Ordinals enumerate training, then validation, then test, each in file order (the file itself
   interleaves the splits).
3. `V = s * 2 * F * x`: positive s, slope to the right uphill, force and current to the left.
4. The drive table's `c_right_bohr, c_left_bohr` are the bump centres, `slope_ha_per_bohr = 2 s F`,
   and `a_au = A / 10`, `b_au = J / 10` (the double nearest the physical time; `0.1 * A` differs by
   one ulp for some A, for example 0.6000000000000001 for A = 6).
5. Refined grids keep the physical switch times: indices m A and m J with integer m.

## 10. Predictions about my own route

Scored when `test_v2_independent.py` runs, on training families only.

- Number within 1e-13, Z drift within 1e-13, `j[0] == 0` exactly, frame 0 bitwise common to the
  five drives.
- Delay identities within 1e-12. The break at J + 1 above 1e-6 in j.
- Mirror relations for drive-mirrored pairs within 1e-12. Input mirrors bitwise.
- Refinement identity within 1e-13 at h = 0.05 and 0.025.
- Agreement with my Chebyshev route and with a dense Pade exponential route within 1e-12 in n and j
  (floor [1e-16, 1e-13]).
- First step: the series to h^3 reproduces `dx sum j` at the first driven frame with a relative
  residual within 1e-4 (estimate [1e-8, 3e-5]); `<ad_H^3 X>` zero to rounding; R1, R2, ratios and
  signs as in section 4; `rho_c` and its h-ratio as in section 5.
- Feasibility within 1e-15. G1 to G4 hold with a slack of 1e-13, and each is non-trivial somewhere.
- Not tested in the file, scored separately: the energy
  `(1/dx^2)(dx sum n - dx sum_l sqrt(n_l n_{l+1} - dx^2 j_l^2)) + dx sum (v0 + u[k]) n`, from stored
  n and j alone, is constant on every constant run to within 1e-6 Ha (range [1e-14, 1e-7]). It
  assumes a phase step below pi/2 on every link that matters, which can fail at near-nodes of small
  density.
