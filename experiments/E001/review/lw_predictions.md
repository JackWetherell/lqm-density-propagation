# E001 · L and W on the production box · Reviewer's predictions

Written by `claude-numerics` on 15 December 2026 UTC, from `lw_protocol.md` (Revision 1) and
sections 2 to 4 of `brief.md`, at commit `02dd8e0`, before any L or W trajectory existed in any
code, mine included. Frozen by the commit that adds this file. It is never edited afterwards and is
scored in a separate file.

Hartree atomic units. N is the number of electrons, dx = 0.2 bohr, dt = 0.05 a.u., sample k is at
t_k = 0.05 k, m = 20. "g408" and "g808" are the boxes with walls at ±40.9 and ±80.9 bohr. D is the
protocol's distance with extension by zeros. M_out is the mass the g808 run holds outside the
central 408 points.

Every number in sections 3 to 5 is a hand estimate: closed-form Gaussian integrals, first-order
perturbation theory and ballistic transport, evaluated with a calculator. No eigenproblem was
solved and nothing was propagated.

## 0. What I had seen, and the compute rule

**Seen before writing this.**

- I reviewed `box-001` (drive B+) in earlier tasks. I carry no number from it. My notebook holds
  methods only, and four qualitative lessons that bear on this study: (a) the difference between two
  nested boxes goes like the square root of the returned mass; (b) my hand sizes for anything set by
  the fast tail of an emitted spectrum were too high by more than an order, and my times too early;
  (c) an "early regime" in which D is just the mass beyond the wall does not exist; (d) a tilt on a
  near-harmonic well emits little, a narrow bump or a change of depth emits more. Lesson (d) is a
  qualitative result about L and W. I did not predict from it, but section 3 agrees with it.
- `lw_protocol.md` itself states that g408 agreed with g808 under B+, that L and W put more density
  at the walls than B+ in the pilot, and that T+ and T− put less there than B+. The review is not
  blind on those three statements.
- The timings recorded in my own frozen `box_independent.py`, and its code and that of
  `independent.py`.
- The first 40 lines of `conftest.py` at `02dd8e0` (the docstring of the tiny-grid fixture: 32
  points, 28 intervals, pulse lengths divided by ten). No expected value.
- File names in `experiments/E001/` and `experiments/E001/review/`, and the five commit subjects
  shown at start-up. No file among them was opened.
- Not opened: `STATE.md`, the mailbox, any report, readout or scorecard, any run directory, the
  lead's working tree, any test file that is not mine.

**Compute rule, fixed here before any computation.** `CASES` is built from priority groups, added
in this order while the projected single-thread CPU time to recompute all of `CASES` stays at or
below 780 s:

1. all 18 one-electron cases;
2. two electrons, L and W, g408 (6 cases);
3. two electrons, L and W, g808, one case at a time in the order (S3, L), (D3, L), (A3, L), (D3, W),
   (A3, W), (S3, W);
4. two electrons, Z, g408 (3 cases);
5. two electrons, Z, g808, one case at a time in the order S3, D3, A3.

The projection uses one timing sample taken after this freeze: one full Z trajectory of S3 through
`lw_independent.reference` for each of the four (sector, box) classes, one thread. A Z case costs
the sample of its class. An L or W case costs 1.5 times the sample for one electron (three
tridiagonal decompositions instead of two) and 1.1 times for two (a second operator and Bessel
table). The rule is applied on the projection as frozen, whatever the full run then measures. The
order puts L and W on g808 ahead of every Z case because of row K10 of section 7: the independent
comparison of the g808 runs is the only guard against a comparison box that is not larger.

## 1. Set-up, as I read it

- H[k] = Σ_i (T + v0(x_i) + u[k](x_i)) + Σ_{i<j} 1/(1 + |x_i − x_j|). T is tridiagonal with diagonal
  1/dx² and neighbours −1/(2 dx²). Dirichlet walls one spacing beyond the end samples.
- x[i] = (i − (G − 1)/2) dx. g408 is the central block of g808, offset 200 points, bitwise.
- v0(x) = −Σ_r A_r exp(−(x − c_r)²/(2 w_r²)), evaluated on each grid.
- L: u[k](x) = +0.08 exp(−(x − c_R − 0.5)²/(2 · 0.55²)) for 0 ≤ k < 20, zero after. The bump is
  centred at 1.0 bohr for S3 and at 2.0 bohr for D3 and A3. It is repulsive.
- W: u[k](x) = +0.04 v0(x) for 0 ≤ k < 20, zero after. It is attractive: the wells deepen by 4 %.
- Row k acts on [t_k, t_{k+1}). The drive is on for t in [0, 1.0). Sample 1 is the first that
  differs from sample 0, sample 20 the last one reached under the drive.
- The lattice dispersion is E(k) = (1 − cos k dx)/dx², group velocity sin(k dx)/dx, at most
  1/dx = 5 bohr per a.u., reached at E = 25 hartree.
- Dimensions: n in bohr⁻¹, masses and D dimensionless, u in hartree per electron.

**Grid points that sit on a boundary.** ±40.9, ±12.9, ±54.9 and ±68.9 bohr are all grid points of
g808 (indices 199 and 608, 339 and 468, 129 and 678, 59 and 748). A mass "beyond r" defined by a
floating-point comparison of x with r keeps or drops those two points according to the rounding of
a half-integer times 0.2. Masses have to be defined by index. The exact relation E4 below holds
only if M_out includes the points at ±40.9. t_p = 18.8 a.u. is sample 376 and 16.0 a.u. is sample
320; `int(18.8 / 0.05)` can give 375.

## 2. Exact relations, whatever the physics

They test the comparison code or the propagation, as marked. A wrong trajectory passes E3 to E6.

| ID | Statement | Tests |
| --- | --- | --- |
| E1 | D(g408, g808) at sample 0 is at the round-off of two independent ground states: the static tail at ±40.9 is below 10⁻⁵⁰. Expected ≤ 10⁻⁸ for the candidate (set by its eigensolver), ≤ 10⁻¹⁰ for my route. A misaligned central block gives about 0.1. | alignment, ground states |
| E2 | Z runs: D to the own first sample and D(g408, g808) stay ≤ 10⁻⁸ at all 641 samples. | propagation, ground states |
| E3 | Restricted distances are nested: D_128 ≤ D_168 ≤ D_208 ≤ D_408 ≤ D, to one ulp of the sums. | comparison code only |
| E4 | D − D_408 = M_out/(2N), to round-off, with M_out summed by index over the 400 outer points. | comparison code only |
| E5 | D ≥ M_out/N − \|N_408 − N_808\|/(2N), and D_408 ≥ M_out/(2N) − \|N_408 − N_808\|/(2N). | comparison code only |
| E6 | Triangle inequality between a stored density, my density and the other box. | comparison code only |
| E7 | Sample 0 of the Z, L and W runs of one system on one box is the same ground state: identical if it is reused, equal to round-off otherwise. | bookkeeping |
| E8 | Causality. The drive and the bound density lie within ±12.9 bohr, so nothing differs between the boxes before (40.9 − 12.9)/5 = 5.6 a.u., and nothing differs inside the central 128 points before 11.2 a.u. Prediction: D ≤ 10⁻⁹ for samples 0 to 112, and D_128 ≤ 10⁻⁹ for samples 0 to 224, every system, L and W. The lattice front has a tail, so this is a prediction and not a theorem. | propagation, drive placement |
| E9 | D3 is mirror symmetric and W is even: under W and under Z the D3 density equals its mirror image at every sample, to 10⁻⁹. Under L it does not. | drive W, symmetry |
| E10 | Work and energy. While the pulse is on, ⟨H0 + U⟩ is conserved and the field-free energy cannot fall below the ground energy, so dx Σ_i u_i (n_i(t_k) − n_i(0)) < 0 for every sample 1 ≤ k ≤ 20: density leaves the bump under L and enters the wells under W. Needs no reference. | sign of the drive |
| E11 | First driven sample, from the lattice double commutator −⟨[[n_i, T], u]⟩: n_i(t_1) − n_i(0) = (dt²/(2 dx²)) [(u_{i+1} − u_i) b_i − (u_i − u_{i−1}) b_{i−1}] with b_i = √(n_i(0) n_{i+1}(0)) for one electron, exact up to a relative correction of order (ω dt)²/12 with ω a few hartree. Prediction: the two sides agree within 2 % in summed absolute value for one electron, and within 10 % for two electrons with the same b_i (the neighbour element of the one-body density matrix is close to it). Needs no reference. | amplitude, sign, shape and position of the drive, the stencil, dt, the first active interval |

Round-off floors to expect: particle number and norm error ≤ 10⁻¹⁰ (limit 10⁻⁸); smallest
density ≥ 0 exactly, since both routes square amplitudes (limit −10⁻¹²); `lw.independent`
D ≤ 10⁻⁷ at every sample of every frozen case (limit 10⁻⁶), set by the tolerances of the
candidate's eigensolver and exponential.

## 3. The mechanism and its size

**Emission.** For a rectangular pulse of length τ = 1 a.u., first-order theory gives the population
per unit asymptotic wavenumber k, per direction,

p(k) = S(q) (k/q) · 4 sin²(ω τ/2)/ω², ω = E(k) + I, q² = k² + 2 |v0| at the source,

with S(q) the squared Fourier transform of u times the bound orbital, and I the ionisation energy.
The time factor has no exponential cut-off: a sudden switch feeds every energy as 1/ω², with zeros
at ω = 2π and 4π. For a Gaussian orbital in the harmonic fit of each well, u times the orbital is a
Gaussian of variance σ_p², and S(q) is proportional to exp(−σ_p² q²):

| Source | σ_p² (bohr²) | I (hartree) | total emitted | p at k = 2.6 | p at k = 3.5 to 4 |
| --- | --- | --- | --- | --- | --- |
| L on S3, one electron | 0.23 | 1.7 | 2 · 10⁻⁴ | 3 · 10⁻⁶ | 3 to 4 · 10⁻⁷ |
| L on D3, one electron (half in the right well) | 0.20 | 1.7 | 1 · 10⁻⁴ | 2 · 10⁻⁶ | 2 to 3 · 10⁻⁷ |
| W on S3, one electron | 0.61 | 1.7 | below 8 · 10⁻⁵ | 1 · 10⁻⁷ | 0.5 to 2.5 · 10⁻⁹ |
| W on D3, one electron | 0.37 | 1.7 | below 2 · 10⁻⁴ | 1 · 10⁻⁶ | 0.5 to 1 · 10⁻⁷ |

L is narrow in space and wide in momentum. W is as narrow as the well it deepens: wide for S3
(w = 1.35), narrower for D3 and A3 (w = 0.95 and 1.05). So W is weak on S3 and about as strong as L
on D3 and A3 at the wavenumbers that matter. Two electrons bind the outgoing one less (I about 1.1
to 1.5), which moves the zeros and raises the time factor at k near 2.6 by 1.5 to 2.5.

**Three contributions to D(g408, g808).**

1. The mass beyond the wall. Exact floor: D ≥ M_out/N (E5).
2. Near the wall, the reflected wave in g408 interferes with slower outgoing density. This adds a
   comparable amount, so D is 1.5 to 2.5 times M_out/N while nothing has come back to the wells.
3. The reflected wave returns onto the bound density and interferes with it. With ρ the returned
   density at the wells, summed absolute change = (4/π) (∫ψ_b dx) √ρ, and ρ = p(k)/(t · cos k dx).
   This is the square-root term. A component must travel about 78 to 84 bohr, so only k ≥ 2.6
   (speed ≥ 2.5) is back by 32 a.u., and nothing at all before about 15 a.u.

Contribution 3 is the one that decides. To keep it below 10⁻⁴ for one electron the returned density
at the wells has to stay below about 4 to 7 · 10⁻⁹ bohr⁻¹, that is p(k) below about 1 to 2 · 10⁻⁷
per unit k for k above 2.6. The table has L above that by a factor 2 to 30 and W on D3 by 0.3 to 10.

## 4. Predictions the run can hold or miss

Ranges are a factor 5 either way in D unless stated, because the returned density depends on the
fast tail of S(q): one order in mass is a factor 3 in D, and lesson (b) of section 0 applies.

| ID | Prediction | Confidence |
| --- | --- | --- |
| P1 | **L is not accepted.** The largest D(g408, g808) over the six systems and 641 samples exceeds 10⁻⁴. Central value 3 · 10⁻⁴, range 6 · 10⁻⁵ to 1.5 · 10⁻³. | about 0.8 |
| P2 | **W is not accepted**, by less. Central value 2.5 · 10⁻⁴ (set by D3 or A3), range 5 · 10⁻⁵ to 10⁻³. The hand estimate cannot decide this one: the level is inside the range. | about 0.65 |
| P3 | No system exceeds 10⁻⁴ under either drive before 16 a.u. (sample 320). If the level is exceeded, the first sample above it lies between 20 and 31.5 a.u. for the limiting system: either while the second lobe returns (22 to 26 a.u.) or while the first lobe returns (29 to 32 a.u.). | 0.9 for the first sentence |
| P4 | First sample above 10⁻⁶: between 8 and 20 a.u. for every system under L (central 12 to 15) and for D3 and A3 under W (central 14 to 18); between 14 and 24 a.u. for S3 under W. | 0.7 |
| P5 | The largest D of the limiting system of each drive is reached in the last 4 a.u. (samples 560 to 640), because the first lobe is still arriving at 32 a.u. | 0.6 |
| P6 | Largest M_out over the run, per system: 10⁻⁵ to 3 · 10⁻⁴ under L (central 4 to 7 · 10⁻⁵ for S3 and D3 with one electron, up to twice that with two), 2 · 10⁻⁶ to 2 · 10⁻⁴ under W (central 6 · 10⁻⁶ for S3, 3 · 10⁻⁵ for D3). It is reached at or within 2 a.u. of the last sample, since M_out only grows until g808's own reflections come back across ±40.9, which needs a speed above 3.8. M_out/N at 32 a.u. is therefore itself within a factor 3 of the level under L. | 0.7 |
| P7 | Largest system. Under L: S3 with two electrons (two electrons under the bump and the lowest I); S3 and D3 with one electron, D3 and A3 with two within a factor 3 of it; A3 with one electron the smallest (about 13 % of its density is in the right well), central 1.5 · 10⁻⁴. Under W: D3 or A3, either sector, my single pick D3 with two electrons; S3 the smallest in both sectors, central 7 · 10⁻⁵ to 10⁻⁴. | 0.4 for the pick under L, 0.7 for "not S3" under W |
| P8 | **The allowance of protocol section 6 is far above the level.** For a = 40.9 the mass at \|x\| ≥ 54.9 bohr at 18.8 a.u. is everything faster than about 2.9 bohr per a.u.: central 5 to 7 · 10⁻⁷ under L and 1.5 · 10⁻⁷ for D3 under W, so 2 √(M/N) is about 1.5 · 10⁻³ under L (range 2 · 10⁻⁴ to 5 · 10⁻³) and 8 · 10⁻⁴ under W for the largest system (range 10⁻⁴ to 3 · 10⁻³; S3 alone about 10⁻⁴). "D plus the allowance within 10⁻⁴" is false for both drives whatever D is. For a = 12.9 (mass faster than about 4.4) the allowance is about 1.2 · 10⁻⁴ under L (range 2 · 10⁻⁵ to 6 · 10⁻⁴) and about 2 · 10⁻⁵ under W (range 2 · 10⁻⁶ to 10⁻⁴). | 0.9 for L, 0.75 for W |
| P9 | Size of the response itself: the largest D between a driven density and its own first sample is 2 · 10⁻³ to 6 · 10⁻² for every system and both drives (central 10⁻²). The level of the rule is about 1 % of the response. | 0.8 |
| P10 | `lw.initial`, `lw.undriven`, the Z stationarity check, number, norm and smallest density all pass with at least two orders to spare. `lw.independent` passes on every frozen case with largest D ≤ 10⁻⁷. | 0.9 |
| P11 | When contribution 3 dominates, most of D sits on the bound density: at the sample of largest D of the limiting system under L, D_128 ≥ 0.3 D. Before 16 a.u., D_128 ≤ 10⁻⁶ for every system and drive. | 0.6 and 0.85 |

If P1 or P2 is missed on the accepting side, the most likely reason is the one in lesson (b): S(q)
at q of 3.5 to 4.5 is smaller than a Gaussian orbital gives.

## 5. How the allowance compares with the level, and what it can certify

The allowance is a sound upper bound. With δ the difference of two normalised states on a region,
the summed absolute density difference is at most 2 ‖δ‖ for one electron and 4 ‖δ‖ for two
(Cauchy-Schwarz), and ‖δ‖² is at most the mass M that can have returned into the region, so the
restricted distance is at most √M for either N. The protocol's 2 √(M/N) is above that by a factor 2
for one electron and √2 for two. Its probe radius and time are derived correctly from the speed
limit: I reproduce t_e = 13.6, t_l = 24.0, t_p = 18.8 and r_p = 54.9 for a = 40.9, and 18.4, 16.0
and 68.9 for a = 12.9.

It is also loose by construction, in three ways that multiply. It counts all mass faster than about
2.9 bohr per a.u., though returning to ±40.9 by 32 a.u. needs a path of about 120 bohr and a speed
above 3.8. It places all of that mass on the bound density at once, though it is spread over tens
of bohr. And a square root turns a mass of 10⁻⁷ into 6 · 10⁻⁴. For the allowance to be below the
level, M would have to be below 2.5 · 10⁻⁹ N. So the line "D plus the allowance within 10⁻⁴" is
decided before the run: it will read no (P8). The allowance cannot show that g808 is good enough as
a comparison box at this level, even if it is.

My own estimate is that g808 is good enough: its own reflections need a speed of 5 bohr per a.u. to
reach the wells by 32 a.u., so only the front of the lattice tail does, and what re-enters ±40.9
(speed above 3.8) is a mass of 3 · 10⁻⁸ to 10⁻⁷ that meets only outgoing density of order 10⁻⁶ per
bohr. That puts the error of g808 inside ±40.9 at 10⁻⁷ to 3 · 10⁻⁶, well over an order under the
level. This is an estimate. A direct measurement is cheap for one electron: a box with walls at ±160.9 bohr (1,608
points) cannot return anything to ±40.9 within 32 a.u. at the lattice speed limit, and my
tridiagonal route handles it in seconds.

## 6. Which check can see which error

| Error | Number, norm | Smallest density | Recipe equality | Z stationarity | `lw.initial` | `lw.undriven` | `lw.independent` | Rule (measured D) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Drive one interval late or early in the propagation, both boxes | no | no | no | no | no | no | **yes**, at sample 1 | no |
| Sign or amplitude of L or W wrong in the propagation, both boxes | no | no | no | no | no | no | **yes** | barely |
| Stored u differs from the recipe | no | no | **yes** | no | no | no | only if it reads u | no |
| Central block misaligned by one point in the comparison | no | no | no | no | **yes** | yes | no | yes |
| g808 run secretly on the small box (zero-extended g408) | no | no | no | no | no | no | **yes, on the g808 case alone** | reads 0: accepts |
| g408 density is the central block of g808 | **yes** (M_out missing) | no | no | no | no | no | yes | reads M_out/(2N): too small |
| Norm loss of 10⁻⁸ to 10⁻⁶ | **yes** | no | no | no | no | no | above 2 · 10⁻⁶ only | no |
| Ground state of one box not converged | no | no | no | yes | **yes** | yes | yes | no |
| Wrong N in the divisor of D (two electrons) | no | no | no | no | no | no | no | wrong by 2 |
| Mass beyond r by a floating comparison of x | no | no | no | no | no | no | no | E4 fails |
| Reading of "c_R + 0.5", of 0.55 as the width w of g, or of the sign of W, shared by the recipe and my builder | no | no | no | no | no | no | **no** | no |

**Errors every mandatory check would miss.**

- A convention shared by the recipe and my drive builder (last row). The guards are E10 and E11
  from the stored arrays, and a hand reading of the brief's formula against stored u at a few points.
- Everything computed after the check: D(g408, g808) itself, the restricted distances, the masses,
  the first samples above each level, the allowance and the decision. Section 5 of the protocol
  says they decide nothing in the check, so no row can fail on them. Guards: E3 to E5 on the
  reported series, and my own recomputation from the stored densities in part 2.
- A fault common to both boxes that leaves the particle number alone is seen by `lw.independent`
  only. For a case I do not freeze it is seen by nothing. The compute rule of section 0 therefore
  drops Z cases first.
- The spacing and the time step are shared by construction. The study answers the question for
  this lattice, whose speed limit is 5 bohr per a.u. It says nothing about the continuum.

## 7. Planted corruptions intended for part 2, and what each must trip

Each is a corrupted copy of the run in scratch, checked with the protocol's check command. Sizes
will be fixed in RAM on the real arrays and the expectation hashed before the first check runs.
"Alone" means among the rows of the protocol's table; a rewritten archive also fails any hash or
manifest row, which is read separately.

| ID | Corruption | Must trip |
| --- | --- | --- |
| K0 | None (control) | nothing; row for row the official outcome |
| K1 | Stored u of one L trajectory moved one interval late, density untouched | recipe equality alone (`lw.independent` too if it compares u) |
| K2 | Density of S3, one electron, g408, L replaced by my route's with the drive on rows 1 to 20 | `lw.independent` alone, first at sample 1, D there 5 · 10⁻⁵ to 2 · 10⁻⁴ |
| K3 | Density of D3, one electron, g808, W replaced by my route's for −0.04 v0 | `lw.independent` alone, first at sample 1; E10 and E9-with-sign fail as reference-free guards |
| K4 | Density of one L trajectory replaced by my route's at amplitude 0.0808 | `lw.independent` alone (D about 1 % of the response, 10⁻⁵ to 10⁻³) |
| K5 | One sample of a two-electron density scaled by 1 − 0.75 · 10⁻⁸; a mate scaled by 1 − 0.25 · 10⁻⁸ | particle number alone; the mate nothing |
| K6 | δ moved between two neighbouring points of one late sample, D = dx δ/N = 2 · 10⁻⁶; a mate at 0.5 · 10⁻⁶ | `lw.independent` alone; the mate nothing. The measured D of the rule moves by at most the same amount |
| K7 | Sample 0 of both boxes of one L system moved by 0.6 · 10⁻⁶ each in opposite senses | `lw.initial` alone |
| K8 | One late sample of both boxes of one Z system moved by 0.6 · 10⁻⁶ each in opposite senses | `lw.undriven` alone |
| K9 | One late sample of one Z trajectory moved by 1.2 · 10⁻⁶ | Z stationarity, `lw.undriven` and `lw.independent` together |
| K10 | g808 density of one L system replaced by the zero-extended g408 density | `lw.independent` on the g808 case alone, first failing where the boxes depart (P4). The measured D reads zero and the rule accepts: this is the fault only the independent g808 cases can see |
| K11 | One trajectory removed from the record; separately, a 37th added | coverage alone |
| K12 | A file of random numbers with a state-like name in the run directory | storage audit alone |
| K13 | One density value set to −2 · 10⁻¹² | smallest density alone |
| K14 | Stored v0 changed by 2 · 10⁻¹² at one point; a mate by 0.5 · 10⁻¹² | recipe equality alone; the mate nothing |
| K15 | Source revision of one trajectory's record changed | one source revision alone |

No corruption can make a mandatory check fail on the rule's own arithmetic. That is a finding of
section 6, not something a planted error can show.
