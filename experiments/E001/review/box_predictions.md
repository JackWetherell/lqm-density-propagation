# E001 box study · predictions of the independent reviewer

Written by `claude-numerics` from `brief.md` (sections 2, 4, 5) and `box_protocol.md` (Revision 1)
alone, before any computation on these systems and before opening any result, report, run, test of
another agent, mailbox thread or state file. Hand derivations only. Hartree atomic units. Frozen by
the commit that adds this file; never edited afterwards. Scored in a separate file in part 2.

**What I already knew when writing (blindness caveats).** The protocol itself carries three hints
and I could not avoid reading them: (1) "the nominal box departed from the wider one late in the
run"; (2) the list of measurements names "D against the square root of the escaped mass"; (3) it
names "the front speed that the arrival times imply". I know no number from any run. Sections 5
and 6 below derive the square-root law and the timing from the equations, but they were written
knowing that someone expects a square root and a late departure, so they are not blind on those two
qualitative points. Everything else is.

Symbols: N electrons, `dx = 0.2`, `dt = 0.05`, hop `J = 1/(2 dx²) = 12.5 Ha`, box a inside box b,
wall of a at `w_a` (12.9, 16.9, 20.9, 40.9), `M_b(r,t)` the mass of run b beyond r, in electrons.
All three sentinels have `F = 0.05 Ha/bohr`, `m = 20`, `q = 120`, so B+ is `+F x` on intervals
0…19 (t in [0,1)), `−F x` on intervals 120…139 (t in [6,7)), zero elsewhere. Four runs of constant
rows. The first frame that can differ from frame 0 is frame 1; the reversal first shows at 121.

## 0. Route and coverage rule, fixed before computing

- `1e`: tridiagonal spectral route of `independent.py` (LAPACK `dstev` per distinct drive row), all
  3 families × 4 variants × {Z, B+} = 24 cases. Cross-check in tests: dense ground state plus
  Chebyshev steps.
- `2e`: hand-assembled Kronecker sum, inverse iteration with a sparse LU at a rigorous lower bound,
  Chebyshev exponentials (possibly several frames per expansion, validated against the
  one-interval stepper and the dense subspace route on small grids).
- **Coverage rule for `2e`.** Always all three sentinels together, never a choice among them.
  Priority groups: P1 B+ on `g208`; P2 B+ on `g408`; P3 B+ on `nom` and `wide`; P4a Z on `g208`;
  P4b Z on `g408`; P4c Z on `nom` and `wide`. Groups are added in that order while the projected
  single-thread time to recompute all of `CASES` (1e included) stays at or below 240 s, projected
  from a timing sample of S3 `2e` on each grid (ground state plus 40 intervals). The cap leaves a
  fifth of the five-minute limit as margin.
- Extra, outside `CASES`: a `1e` run in a box of 1008 points (walls ±100.9). Its round trip to
  ±20.9 is 180.9 bohr, longer than `5 × 32 = 160`, so nothing can return within the run. It is my
  test of any reference certificate in the `1e` sector.

## 1. Units, discretisation, kinematics

| Quantity | Unit | Note |
| --- | --- | --- |
| `D_ab` | dimensionless, in [0, 1] | L1 distance over 2N |
| `M_b(r,t)`, inward mass | electrons | divide by N for a probability |
| `j_link` | electrons per a.u. | `dn_i/dt = −(j_i − j_{i−1})/dx` for the brief's definition |
| first crossing | a.u., resolution 0.05 | strict "exceeds" |

- P1.1 Nested grids. With `x[i] = (i − (G−1)/2)·0.2` built as a half-integer times the spacing, the
  central block of a larger grid equals the smaller grid **bitwise**, and so do `v0` and each row of
  `u`. Offsets: 20 (nom in wide, wide in g208), 40 (nom in g208), 100 (g208 in g408), 120 (wide in
  g408), 140 (nom in g408). The Hamiltonian of a is exactly the central block of that of b; the two
  differ by one hop per side, and by the potential beyond the wall.
- P1.2 The wall of a **is a grid point of b** (12.9 = 64.5 × 0.2 and so on). So "points with
  `|x_i| > r`" at `r = w_a` is a floating-point comparison at a grid point. By hand: `fl(64.5·0.2)`
  equals the double `12.9`; `fl(84.5·0.2)` and `fl(104.5·0.2)` are one ulp **above** the doubles
  `16.9` and `20.9`. A literal strict comparison therefore excludes the wall point at 12.9 and
  includes it at 16.9 and 20.9. Either choice keeps the mandatory bound true, but they differ by one
  site per side, and only "every point of b outside the grid of a" (the wall point included) is
  consistent with the link-flux surface of the protocol.
- P1.3 Link indices of the surface of a in run b, with offset `o = (G_b − G_a)/2`: left link `o − 1`
  (inward is `+j`), right link `o + G_a − 1` (inward is `−j`). For g208 in g408: 99 and 307.
- P1.4 Lattice band `ε(k) = (1 − cos k dx)/dx²`, group velocity `sin(k dx)/dx`, maximum
  `1/dx = 5 bohr/a.u.` at 25 Ha (25 sites per a.u., 1.25 sites per interval). Beyond that front the
  free propagator falls super-exponentially (Bessel `J_d(25 t)`, Airy tail a few sites wide). A
  smooth state has almost no weight near that velocity, so the working front is far slower.
- P1.5 Lattice f-sum on every box: `X[1] − X[0] = −F (N − dx²⟨T⟩) dt²/2 · (1 − O(1%))`, that is
  −6.25e-5·N bohr reduced by 1 to 2 % (kinetic energy per electron 0.25 to 0.5 Ha) and by a further
  0.1 %. Sign negative on frames 1…20. It is the same number on all four boxes to round-off. It
  tests stencil, F and the interval length with no reference.

## 2. At rest: frame 0 and the undriven runs

Static tails. One electron: ground level about −1.7 Ha (S3, range −1.75…−1.6), −1.8 (D3, ±0.1),
−1.85 (A3, ±0.1); decay constant `κ = sqrt(2|ε|)` about 1.8 to 1.9 per bohr; density at the nominal
wall `exp(−2κ·11…12.4)`, of order 1e-19 to 1e-21 per bohr. Two electrons: ionisation energy 1.1 to
1.4 Ha plus the repulsive tail `1/(1+x)` of the other electron, density at the nominal wall of order
1e-15 to 1e-17. The exact frame-0 distance between two boxes is of the order of the mass beyond the
smaller wall, below 1e-15. It is under the solver's own noise.

- P2.1 `D_ab` at frame 0, every pair, both sectors: at most 1e-9 (what an eigenpair residual of
  1e-9 Ha over a gap of order 1 Ha allows), expected 1e-15 to 1e-11. In my own route at most 1e-12.
- P2.2 Z against its own frame 0, and every pair of Z runs at every frame: same sizes, plus a drift
  of about one ulp per step (1e-13 after 640 steps). Five or more orders inside the 1e-6 limit, so
  "Agreement at rest" only sees gross errors: a rigid shift of 2e-6 bohr already gives D ≈ 1e-6.
- P2.3 Ground energies agree between the four boxes to 1e-11 Ha. A singlet gap agrees to 1e-8 Ha
  if the excited level is bound by more than 0.1 Ha, and moves with the box if it is not.
- P2.4 On `g408` the ground vector beyond about ±20 bohr is solver noise with either sign. A strict
  positivity test fails there; a relative floor passes.
- P2.5 Minimum density is exactly ≥ 0 when it is a sum of squared moduli.

## 3. Exact relations between nested boxes

Write the sum over the grid of b as inside plus outside the grid of a.

**R1, decomposition.** `D_ab = D_in + Σ_out |n_b| dx/(2N)` with
`D_in = dx Σ_in |n_a − n_b|/(2N)`. Exact.

**R2, mass bound.** `Σ_in |n_a − n_b| ≥ |Σ_in (n_a − n_b)| = |N_a − N_b + M_b|/dx`, so
`D_ab ≥ [M_b + |M_b + N_a − N_b|]/(2N) ≥ M_b/N − |N_a − N_b|/(2N)`, with `M_b` summed over every
point of b outside a and `N_a`, `N_b` the stored particle numbers. Conditions: none on the physics.
It holds for **any** two real arrays; the only slack is the difference of their sums. Allow
`|N_a − N_b|/(2N) + 1e-12·D_ab + 1e-17`; the first term is expected below 1e-12 and is below 1e-8
by the output check.

**R3, triangle.** `ext` to the grid of c turns `D_ab` into an L1 distance on c, so
`|D_ab − D_bc| ≤ D_ac ≤ D_ab + D_bc`: all three orderings, not only the one in the protocol.
Conditions: none at all. It does not need number conservation. Slack: summation round-off,
`1e-12·(D_ab + D_bc) + 1e-17`.

- P3.1 Both mandatory relations hold at every frame with those slacks.
- P3.2 **Neither can fail because a trajectory is wrong.** R3 is a property of the norm and R2 of
  two arrays with equal sums. They test the analysis code (alignment of the outer pair, the same N
  and the same region in D and M), not the physics. A misaligned inner pair makes its D larger and
  passes.

Relations the protocol does not list:

- R4 `|D_ab − D_ac| ≤ D_bc`. While the two larger boxes agree, the two distances from the smaller
  box are equal, so their first crossings coincide.
- R5 `max_i |n_a − n_b| ≤ 2N D_ab/dx`, `|X_a − X_b| ≤ 2N L_b D_ab` and
  `|X2_a − X2_b| ≤ 2N L_b² D_ab` with `L_b` the largest `|x|` of b. Exact.
- R6 Continuity. In continuous time the mass of run b beyond a link changes by the time integral of
  the outward link flux. With stored frames the trapezoid rule reproduces `M_b(t) − M_b(0)` to a few
  percent. Consequence with no reference: the gross inward mass through a surface is at least the
  largest fall of the mass beyond it. **No mandatory check reads `j_link`**, so this is the guard for
  its sign, scale and link index.
- R7 Causality. `D_ab[k] − D_ab[0] ≤ 1e-10` for `k ≤ 31` (nom), 47 (wide), 63 (g208), that is until
  `(w_a − 5)/5` a.u. A departure in the first second is not physics.
- R8 A rigorous ceiling for one electron. `δ = ψ_a − ψ_b` on the grid of a obeys the Schrödinger
  equation of a with a source `J ψ_b(wall point)` on the edge site, so
  `‖δ(t)‖ ≤ ‖δ(0)‖ + J sqrt(dx) ∫ [sqrt(n_b(−w_a)) + sqrt(n_b(+w_a))] dt'` and
  `D_ab ≤ M_b/2 + ‖δ‖`. Loose (linear in the wall amplitude, about 5.6 ∫ sqrt(n) dt), but it bounds
  the earliest possible crossing from the larger run alone. Two electrons: same form with the source
  larger by sqrt(2); derived less carefully.

## 4. The reference certificate

Let R be the reference run, U the run on an unbounded lattice, S the points inside the surface.

**Step 1 (exact).** For any candidate b inside S, `|D_bR − D_bU| ≤ Λ/N` with
`Λ = dx Σ_S |n_R − n_U|`: the inside part moves by at most `Λ/(2N)`, and the outside part is the
mass outside b, which moves by the same amount through number conservation. The distance does not
depend on **where** the outside mass sits.

**Step 2 (exact).** `| |a|² − |b|² | ≤ |a − b| (|a| + |b|)` and Cauchy-Schwarz give
`Λ ≤ 2N sqrt(μ)`, where `μ` is the squared norm of the difference of the two wavefunctions with one
coordinate inside S.

**Step 3 (exact for one electron).** The difference field is sourced only at the walls of R, and
`dμ/dt` is its own inward flux through the surface. So `μ = μ(0) + M_δ/N`, with `M_δ` the mass
that the **reflected field** has carried in.

**My bound.** `|D_bR − D_bU| ≤ 2 sqrt(M_δ/N)`. If the measured inward mass `M_in` is taken for
`M_δ`: certified at level ℓ while `M_in < N ℓ²/4`, that is **2.5e-9·N electrons for 1e-4 and
2.5e-13·N for 1e-6**. The law is a square root because the returned amplitude interferes with the
bound amplitude of order one. **A bound linear in the inward mass is not a bound.** It is attained
within a factor of 3 to 10 only when the returned wave sits on the bulk density; before it reaches
the wells the shift is nearer `2 sqrt(M_δ · mass of the outgoing wave it overlaps)`, linear in mass.

What it assumes:

1. `M_in = M_δ`. False in general, in both directions. The protocol integrates the inward part of
   the **net** current. (a) Masking: at one time the surface carries outgoing components of speed
   `20/t` and returning ones of speed `60/t`. For two such waves with amplitude ratio r the net
   current is `k|a|²(1 − 3r)(1 + r)`, never inward while `r < 1/3`, although the returning wave
   then carries up to a third of the outgoing flux. The measured inward mass can be **zero while
   reflected mass enters**. (b) False alarm: see below.
2. Two electrons: one more term, linear in mass, at most `2 M_out/N` with `M_out` the mass that has
   left S. It is the changed repulsion of an electron that was reflected instead of lost. Estimated
   size 1e-2 of that ceiling.
3. `μ(0)` negligible (it is, section 2) and the flux resolved by the frames.

**Can the inward flux be nonzero with no reflection? Yes.** (i) Backflow: two outgoing components
of different speed give `j_min = (k₁|a| − k₂|b|)(|a| − |b|)`, negative when the amplitude ratio lies
between 1 and `k₂/k₁`. B+ emits at t ≈ 0…1 and again at 6…7, and the two trains overlap at the
surface with speed ratio `(t − 0.5)/(t − 6.5)`, so B+ is the drive most likely to show it. Up to a
few percent of the passing mass. (ii) A superposition of bound levels sloshes, and its tail current
alternates everywhere; negligible at 20.9 unless a populated level is bound by less than 0.05 Ha.
(iii) Round-off, of order 1e-20 electrons.

- P4.1 The inward-flux certificate is neither necessary nor sufficient. It can lapse with no
  reflection (backflow, from about 10 a.u. in B+) and it can hold while reflected mass enters.
- P4.2 What is rigorous: nothing emitted near the wells can re-enter the grid of candidate a before
  `[(40.9 − 3) + (40.9 − w_a)]/5` a.u., that is **13.2 (nom), 12.4 (wide), 11.6 (g208)**, less 0.5
  for the Airy tail. For candidate a the relevant surface is its own wall, by Step 1, so the single
  surface at ±20.9 is conservative for nom and wide.
- P4.3 By the square-root bound with the true returned mass, the 1e-6 certificate ends at 12 to 15
  a.u. and the 1e-4 certificate at 16 to 24 a.u. The actual error of `g408` inside the candidates is
  smaller: below 1e-6 until 16 to 22 a.u., and below 1e-4 for the whole run in `1e` (probability
  0.8), marginal in `2e`. So ±40.9 cannot be **certified** to 32 a.u. at 1e-4 by any rigorous bound
  on these estimates, although it is probably good enough in practice. A wall near ±91 bohr would be
  needed for a kinematic guarantee, ±55 to ±70 for a spectral one.
- P4.4 `M_R(20.9, t)` never falls before 11.6 a.u. A later fall is the direct sign of return.

## 5. How D scales with the escaped mass

Before the reflected wave meets anything but the outgoing train, the inside difference is the
reflected mass plus standing-wave fringes. A long train fully reflected gives
`Σ_in |n_a − n_b| ≈ 1.44 M`, so `D ≈ 1.2 M/N`; once separated, `D = M/N`.

After the reflected wave reaches the wells it interferes with the bound state:
`n_a − n_b ≈ 2 Re(ψ_b* δ)`, of L1 size up to `2 sqrt(mass of δ in the wells)`.

- P5.1 Early regime, once `M_b(w_a)` is above 1e-10: `1 ≤ N D_ab/M_b(w_a) ≤ 1.5`, and below 2 (the
  floor of 1 is exact, the ceilings are estimates). Slope one on a log-log plot.
- P5.2 Late regime: `D_ab = c sqrt(M/N)` with c from 0.1 to 1 against the total escaped mass.
  Slope one half. The crossover is the round trip from wells to wall and back.
- P5.3 Every point lies in the wedge `M/N ≤ D ≤ 1.5 sqrt(M/N)`. The lower edge is exact, the upper
  approximate.
- P5.4 Late in the run the largest pointwise difference sits in the wells (within 2.5 bohr of a well
  centre), not at the wall. Early it sits within about 2 bohr of the wall.

## 6. When the boxes first differ

**Source.** A linear tilt on a nearly harmonic well puts almost all its strength into bound
transitions (population of order 1e-3 in single wells, 5e-3 across double wells). Emission is the
anharmonic remainder, launched at the four pulse edges. By first-order perturbation theory with the
quartic term of the Gaussian well, S3 `1e` emits about 1e-6 per pulse. Speeds are mostly 0.6 to 2
bohr/a.u., with a tail that falls like `exp(−v²/ω)`, ω ≈ 1.1 (S3) to 1.6 (D3, A3). My notebook says
hand estimates of driven tails have been low before, so the ranges are wide.

- P6.1 Escaped mass (largest `M(12.9, t)` in the reference): `1e` 1e-7 to 1e-4, best guess 2e-6
  (S3) and 1e-5 (D3, A3). `2e` per electron 1e-6 to 1e-3, best guess 3e-5. Ordering: `2e` above
  `1e` per electron (weaker binding), D3 and A3 above S3. Confidence 0.7.
- P6.2 Nothing above 1e-10 before the frames of R7. The static tails contribute below 1e-15 at all
  times, tilted or not.
- P6.3 First crossings are linear in the wall distance: `t_ℓ(a) ≈ t_e + s_ℓ (w_a − x_e)` with
  `t_e` in [0, 1], `x_e` ≈ 1.5 to 3. `s_ℓ = 1/v` if set by the mass beyond the wall, `2/v` if set by
  the returned wave. Ratios of `(t − 0.5)`: wide/nom 1.3 to 1.4, g208/nom 1.6 to 1.8.

| Pair with smaller box | 1e-6 crossing (a.u.) | 1e-4 crossing (a.u.) |
| --- | --- | --- |
| `nom` | 3.5 to 12 | 7 to 29, or not crossed if `M/N` < 3e-7 |
| `wide` | 5 to 16 | 9.5 to 32, or not crossed |
| `g208` (against `g408`) | 6 to 20 | 12 to 32, or not crossed (probability 0.3 in `1e`) |

- P6.4 Order among the six pairs, at both levels and in every system:
  `nom|wide ≈ nom|g208 ≈ nom|g408 < wide|g208 ≈ wide|g408 < g208|g408`. Pairs sharing the smaller
  box cross within 4 frames at 1e-6 and within 1 a.u. at 1e-4 (R4), unless the crossing falls after
  the larger box's own reflection has returned.
- P6.5 `t(1e-4) ≥ 1.3 × t(1e-6)` for every pair. The 1e-4 crossing comes at about twice the time at
  which the mass beyond the wall in the reference first reaches N·1e-8 to N·1e-6 (a round trip).
- P6.6 Front speed implied by the arrival times across walls: 1 to 3.5 bohr/a.u. Never above 5.5.
- P6.7 `2e` crosses no later than `1e` in the same family; the earliest system is a double well in
  `2e`. Confidence 0.6.
- P6.8 Largest D: nom against the reference 3e-5 to 1e-2 in `1e` (guess 5e-4), 1e-4 to 3e-2 in `2e`
  (guess 2e-3), reached after 20 a.u. (probability 0.7). `wide` 0.3 to 1 of that, `g208` 0.1 to 1.
- P6.9 Induced-response ratio: nom|wide between 3e-4 and 0.3, guess 0.02, below 0.10 with
  probability 0.8. It falls by at least 1.5 per step along nom, wide, g208 against the reference.
- P6.10 Emission is left-right symmetric at leading order for S3 and D3, so `|X_a − X_b|` is far
  below its ceiling R5 there (under a tenth) and nearer it for A3.
- P6.11 Adequacy at 1e-4 with certification: no candidate is adequate for the whole 32 a.u.
  (probability 0.75), because `g208` crosses or because the reference is not certified that long.
- P6.12 A second mechanism with another signature: a populated level bound by under 0.05 Ha is
  squeezed by the smaller wall, its phase drifts, and D grows linearly in time from the first pulse
  with no front. I cannot rule it out by hand for D3.

**Edge populations by drive.** The tilt is the drive least able to ionise. The local bump L is
narrow (0.55 bohr), so `u ψ₀` has broad momentum content, and W excites even states that lie at
threshold.

- P6.13 **B+ is not the most demanding drive.** Expected order of edge population on the nominal
  box: `L > W > B± ≥ T± ≫ Z`, with L above B+ by one to two orders. Confidence 0.7 for `L > B+`.

## 7. Does the longer tilt change the physics inside?

Inside the smaller box the Hamiltonian is identical, so any effect must travel.

- P7.1 No, beyond exponentially small terms. A linear potential is a uniform force wherever it
  acts. During the first pulse nothing has reached 12.9 (it would need more than 5 bohr/a.u.).
  During the second, the mass already outside gets a kick of 0.05 a.u. of momentum against speeds
  above 1.7, so nothing turns round.
- P7.2 In `g408` the tilt reaches ±2.035 Ha at the end points, below the bound level, so a
  classically allowed corner exists beyond about 34 to 37 bohr (`1e`) or 22 to 27 bohr (`2e`). Only
  the reference has it. Tunnelling there goes like `exp(−2(2I)^{3/2}/(3F))`: 1e-36 for `1e`, at most
  1e-19 for `2e`. Negligible, and it is a reason not to make the reference a candidate.

## 8. Round-off floors

| Tolerance | Limit | Expected value |
| --- | --- | --- |
| Number, norm | 1e-8 | 1e-14 to 1e-12 |
| Minimum density | −1e-12 | ≥ 0 exactly |
| Undriven control | 1e-6 | 1e-14 to 1e-10 |
| Agreement at rest | 1e-6 | 1e-15 to 1e-11, at most 1e-9 |
| Independent route | 1e-6 | 1e-13 to 1e-9, flat in time |
| Triangle | round-off | violation below 1e-12 relative |
| Mass bound | round-off | slack below 1e-12 |
| Inward mass with nothing returning | none stated | 1e-20 electrons, plus any backflow |

## 9. Which mandatory check sees which error

| Error | Seen by |
| --- | --- |
| State written | Storage |
| Wrong or unconverged ground state on a new grid | Admission, Agreement at rest, Independent |
| Grid, offset or wall wrong on a new grid | Inputs (if its restatement shares no code with the generator), Agreement at rest, Independent |
| Static potential wrong on a new grid | Inputs, Agreement at rest, Independent |
| Drive array wrong (sign, F, m, q) | Inputs, Independent |
| Drive stored right, applied one interval off; wrong step | Independent only, covered cases only |
| Norm loss | Outputs |
| Interaction wrong on a new grid | Agreement at rest, Independent (covered `2e` cases) |
| Periodic instead of hard walls | Independent only, and on `g408` perhaps not within 32 a.u. |
| Error shared by the adapter on all four grids | Independent only |
| Misaligned or mis-extended comparison | Agreement at rest; Exact relations only for the outer pair |
| Different N or region in D and M | Exact relations |
| Altered pilot archive, missing run, mixed revisions | Reused evidence, Provenance |

**Missed by every mandatory check.**

1. `j_link` wrong in sign, scale, link or particle sum. The certificate rests on it. A sign error
   or a time-reversed state errs on the safe side (outward read as inward); a scale error does not.
2. Reflected mass returning under a net outward current (section 4).
3. Any trajectory error at all, as far as "Exact relations" goes (P3.2).
4. The reused `nom` and `wide` archives of the sentinels are compared with no independent density:
   the independent check is "on the new grids" only.
5. The first-crossing logic, the one-site ambiguity of P1.2, and the trapezoid rule.
6. A fault confined to a `2e` case outside my `CASES`.
7. A drive error in B+ on a new grid shows as an **early departure** in the pair measurements, which
   decide nothing. R7 and P1.5 are the guards that need no reference.
