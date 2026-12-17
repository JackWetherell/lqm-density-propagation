# E001c · Dataset v1, one-electron sector · predictions frozen before any trajectory

Author: `claude-numerics`, the independent numerical reviewer. Written on 16 December 2026 (UTC) at base commit `720d132`, before the reviewer's own route for Dataset v1 existed and before any trajectory of the full dataset existed. This file is committed alone, first. It is never edited afterwards. It is scored in a separate file in Part 2.

Hartree atomic units throughout. G = 408 points, dx = 0.2 bohr, K = 640 intervals, dt = 0.05 a.u., N = 1. `n[k]` is the density at sample k, `n0 = n[0]`, `X = dx Σ x n`, `D(a, b) = dx Σ |a − b| / 2`. "Train and validation" means the 204 families of `v1_families.csv` whose split is not `test`.

## 0. What this rests on, and where the review is not blind

**Read before this freeze.** The task; `.claude/subagents.md`; my own notebook; `brief.md` sections 2, 4 and 5; `v1_protocol.md` sections 2 to 6; `v1_families.csv` (inputs, SHA-256 `2ec30b4c…8a8d`, equal to the protocol's record); my own earlier modules `independent.py`, `box_independent.py`, `lw_independent.py`, the first 140 lines of `test_lw_independent.py` and the test names of both earlier test files. Directory listings of `experiments/E001/` and `experiments/E001/review/` (names only). Not opened: `STATE.md`, the mailbox, any report, `runs/`, the implementation, its tests, the sample run, my own earlier prediction files and scorecards.

**Computed before this freeze.** No eigenproblem and no propagation. Two scratch scripts evaluated closed forms and one-dimensional quadratures of the static potential over the train and validation rows of the table (harmonic frequencies, an anharmonic series, a WKB barrier integral, a Gaussian overlap integral). They are hand estimates made with a calculator. No row marked `test` was read by them.

**Not blind, and scored apart.**

- B1. The protocol (section 5, last paragraph) says the solver path was compared with independent routes on this grid in four earlier studies. That is a result. My confidence that the candidate agrees with my route (P7.5) leans on it.
- B2. My notebook carries one qualitative lesson of the earlier studies on the three pilot sentinels: a tilt on a near-harmonic well emits little, a narrow bump or a change of depth emits more, and my hand sizes for emitted mass were off by more than an order. Predictions P6.3 and P6.4 (ordering of the drives by emitted mass) agree with a first-order estimate I redid here, but they are not blind. Every emitted-mass size below carries two orders of range for that reason.
- B3. The task names two exact relations as examples (reflection for symmetric families, B equal to its T through sample q). I derive both below from the equations, but I was told them.
- B4. The same underlying model wrote the implementation. Independence is in the route and in what I was told.

## 1. Units, discretisation and indexing, as derived

1. **Grid.** `x[i] = (i − 203.5) × 0.2`. End samples ∓40.7 bohr, walls ∓40.9 bohr. No grid point at 0: `x[203] = −0.1`, `x[204] = +0.1`. `x[407 − i] = −x[i]` exactly in floating point when x is built as a half-integer index times dx. "Left" (x < 0) is indices 0…203.
2. **Central 128 points.** Indices 140…267, x from −12.7 to +12.7 bohr. The excess 280 is even, so the block is centred. The share outside is `dx (Σ_{i<140} n_i + Σ_{i≥268} n_i)`, by index.
3. **Within 1 bohr of a wall.** Ambiguous in the protocol (section 6). `x[403] = 39.9` is exactly 1.0 bohr from the wall, and 199.5 × 0.2 does not round to 39.9 exactly. By index, "the outermost 1 bohr" is 5 points at each end; a floating comparison `|x| > 39.9` may give 4 or 5. My definition is 5 points by index. Decides nothing, but a reported number depends on it by up to the density of one point.
4. **Kinetic operator.** Tridiagonal, diagonal 1/dx² = 25, neighbours −1/(2dx²) = −12.5 Ha. Band 0 to 2/dx² = 50 Ha. Largest group velocity 1/dx = 5 bohr per a.u.
5. **Time.** 641 samples, 640 rows. Row k acts on [t[k], t[k+1]), so `n[k+1]` is the first sample that can feel row k and `n[1] ≠ n[0]` for every driven case. All drives are piecewise constant, so the exact propagator is a product of exponentials with no time-ordering error.
6. **Pulses in the table.** m ∈ {8,…,40}, q ∈ {120,…,240}, so q ≥ 3m and q + m ≤ 280 < 640. P and Q never overlap and never run off the end. A driven trajectory has 2 runs of identical rows (T, L, W) or 4 (B).
7. **Ground state.** Off-diagonals of H are negative, so the ground vector is unique and nodeless (Perron–Frobenius). It is even under reflection whenever v₀ is.
8. **Dimensions.** n in bohr⁻¹, `dx Σ n = 1`. u in Ha. F in Ha/bohr. D dimensionless, between 0 and 1.

## 2. Exact relations (hold to round-off; the checker can hold each)

Each is exact for the lattice problem. "Floor" is what I expect from round-off; a residual far above the floor falsifies the relation or the code.

| # | Relation | Test | Falsified by | Confidence |
| --- | --- | --- | --- | --- |
| P2.1 | **Z is stationary.** `n[k] = n[0]` for all k. | max over k of D(n[k], n[0]) | above 10⁻⁶ (protocol limit); I expect ≤ 10⁻¹² from my route and ≤ 10⁻⁸ from the candidate | 97 % |
| P2.2 | **One start per family.** All seven drives share `n[0]`. | D between the seven `n[0]` | any difference above 10⁻¹² | 97 % |
| P2.3 | **B equals its T through sample q.** Rows k < q are equal, so samples 0…q are equal. Row q differs: T has zero there, B+ has −F x and B− has +F x. So sample q+1 differs. | D(n_B[k], n_T[k]) for k ≤ q; rows of u | D above 10⁻⁶ at any k ≤ q | 97 % |
| P2.4 | **B leaves its T at sample q+1 exactly**, by D between 7 × 10⁻⁶ and 5 × 10⁻⁵ (size from P4.2 with the same F). So the limit 10⁻⁶ resolves a one-interval error at q. | D(n_B[q+1], n_T[q+1]) | D[q+1] ≤ 10⁻⁶, or outside [4 × 10⁻⁶, 8 × 10⁻⁵] | 90 % |
| P2.5 | **Reflection, symmetric class.** `n_{T−}[k, i] = n_{T+}[k, 407 − i]` for all k. The same for B− against B+ (the protocol checks only T). | D of T− against reflected T+; of B− against reflected B+ | above 10⁻⁶ | 97 % |
| P2.6 | **Mirror symmetry kept.** Symmetric class under Z and W: `n[k, i] = n[k, 407 − i]`, X = 0 and N_left = ½ at every sample. | D(n[k], reflected n[k]); |X| | D above 10⁻⁶; |X| above 10⁻⁸ bohr | 97 % |
| P2.7 | **Mirror symmetry broken.** Symmetric class under L, T and B: D(n[k], reflected n[k]) > 10⁻⁴ at some k. Without this P2.6 could pass on a frozen trajectory. | max over k | never above 10⁻⁴ | 95 % |
| P2.8 | **Single class with c = 0.00** has the same reflection as P2.5 and P2.6. No train or validation family has c = 0.00, so nothing tests this there; the rule is stated for any family whose single well sits at exactly 0. | as P2.5 | — | not testable on train and validation |
| P2.9 | **Norm.** `dx Σ n[k] = 1` at every sample. | max over k of the error | above 10⁻⁸ (limit); I expect ≤ 10⁻¹² from my route | 97 % |
| P2.10 | **Positivity.** `n ≥ 0` everywhere, since n = |ψ|². | smallest value | below 0 in my route; below −10⁻¹² in the candidate | 99 % |
| P2.11 | **Energy by segments** (needs stored `E_kin`). `E_kin[k] + dx Σ (v₀ + u_seg) n[k]` is constant over the samples of each run of identical rows, ends included. | spread per segment | spread above 10⁻⁸ Ha | 90 % |
| P2.12 | **Work.** While a pulse that started from the ground state is on (samples 1…m): `dx Σ u_i (n_i[k] − n_i[0]) < 0` strictly, for T, B, L and W. Afterwards the field-free energy `E_kin + dx Σ v₀ n` exceeds its value at sample 0 by minus that sum taken at k = m. | sign at every k = 1…m; equality at k = m | any non-negative value; equality off by more than 10⁻⁸ Ha | 95 % |
| P2.13 | **Strict sign of the tilt response.** T+ and B+: X[k] < X[0] for k = 1…m. T− and B−: X[k] > X[0]. This is P2.12 for u = ±F x. | sign at every k = 1…m | one sample of the other sign | 97 % |
| P2.14 | **W on a single well changes X only through the walls.** v₀ and 0.04 v₀ are both even about the well centre c, and the lattice breaks that parity only by aliasing (negligible for Gaussians of width ≥ 0.5 bohr) and by the walls. | max over k ≤ 160 of |X[k] − X[0]|; the same over all k | above 10⁻⁸ bohr for k ≤ 160; above 10⁻⁴ bohr anywhere | 80 % |

## 3. Guards that need no reference (approximate, with stated tolerance)

| # | Relation | Tolerance and what sets it | Falsified by | Confidence |
| --- | --- | --- | --- | --- |
| P3.1 | **Lattice f-sum rule at the first driven sample.** With s = +1 for T+ and B+, −1 for T− and B−: `R = (X[1] − X[0]) / (−s F dt²/2)` equals `(1 − dx² E_kin[0]) (1 − ε)`. From [x,[T,x]] = 1 − dx² T on the three-point stencil. | ε between 5 × 10⁻⁵ and 8 × 10⁻⁴: it is Ω² dt²/12 with Ω² = ∫ n₀ v₀″ between 0.3 and 3 Ha². `E_kin[0]` between 0.18 and 0.48 Ha, so R between 0.979 and 0.993, always below 1. | `|R / (1 − dx² E_kin[0]) − 1| > 10⁻³`; R ≥ 1; R outside [0.975, 0.995] | 90 % |
| P3.2 | **First driven sample of any drive.** `n_i[1] − n_i[0] = dt²/(2dx²) [(u_{i+1} − u_i) b_i − (u_i − u_{i−1}) b_{i−1}]`, `b_i = √(n_i[0] n_{i+1}[0])`, u the row 0. Exact for one electron through order dt². | Summed absolute mismatch ≤ 5 % of the summed absolute change, for all six driven cases. The next order is (frequency × dt)²/12 with frequencies up to about 6 Ha for the narrow bump. The prediction with u reversed misses by ≥ 150 %. | mismatch above 5 %; the reversed prediction fitting better | 85 % |
| P3.3 | **A one-interval delay shows at sample 1.** If row 0 were applied one interval late, `n[1] = n[0]` and P3.1 gives R = 0. An early shift cannot show at sample 1; it shows at q (P2.4) and at the off edge (P3.4). | — | — | exact |
| P3.4 | **Pulse edges from X alone (tilts).** Let `a[k] = (X[k+1] − 2X[k] + X[k−1]) / dt²`, with `X[−1] = X[0]`. The centred jump `a[k+1] − a[k−1]` has its largest magnitudes exactly at k = 0 and k = m (T), and at k = 0, m, q, q+m (B). Its value there is `∓s F (1 − dx² E_kin)` with the sign of the switch. | The frame is exact. The value is within 25 %: the X‴·2dt term is up to about 0.15 F. At k = 0 it is within 1 %. | a largest jump at another frame; a value off by more than 25 % (1 % at k = 0) | 80 % |
| P3.5 | **Linear superposition, single class.** `n_B[k] ≈ n_T[k] − (n_T[k − q] − n0)` for k ≥ q: the second pulse is the first one delayed and reversed, and the response is nearly linear (displacement ≪ width). | Median over k ≥ q of D(n_B[k], n_T[k] − n_T[k−q] + n0) ≤ 0.25 × max over k of D(n_T[k], n0), in at least 80 % of train and validation single families. The error is second order, about displacement/width. | fewer than 80 % | 70 % |
| P3.6 | **Linear antisymmetry, single and asymmetric classes.** `n_{T−}[k] ≈ 2 n0 − n_{T+}[k]`. | max over k of D(n_{T−}[k], 2n0 − n_{T+}[k]) ≤ 0.3 × max over k of D(n_{T+}[k], n0), in at least 80 % of train and validation single families and at least 50 % of asymmetric ones (their inter-well response is less linear). | fewer | 65 % |

## 4. Signs and sizes of the responses

Hand formulas, so that Part 2 can recompute every number from the table.

- Harmonic frequency of a well: `ω_h = √A / w`. Single wells of train and validation: 1.00 to 1.80 Ha.
- Lowest excitation of a single well: `ω₁₀ = r ω_h` with `r = 1 − 3/(8 w √A) − 0.047/(w² A)` (quartic first order, then sextic first order and quartic second order together). r between 0.73 and 0.85, ω₁₀ between 0.83 and 1.35 Ha, period 4.6 to 7.6 a.u. The series is asymptotic, so r carries ± 0.08.

| # | Prediction | Range and what sets it | Falsified by | Confidence |
| --- | --- | --- | --- | --- |
| P4.1 | **Single wells, lowest gap.** `(E₁ − E₀) / ω_h` from my route | between 0.65 and 0.92 for every train and validation single family, smaller for smaller w √A | a family outside | 80 % |
| P4.2 | **Size of the first driven sample (tilts).** `D(n[1], n[0]) ≈ (F dt²/2) × ½∫|n₀′|`, and ½∫|n₀′| is the peak density of a single peak, 0.5 to 0.76 bohr⁻¹, or 0.3 to 0.8 for two peaks | D between 7 × 10⁻⁶ and 5 × 10⁻⁵ over all families; `D / (F dt²/2)` between 0.3 and 0.8 bohr⁻¹ | a family outside [0.25, 0.9] | 85 % |
| P4.3 | **Single wells under T±: amplitude of X after the pulse.** `A_X = (2F/ω₁₀²) |sin(ω₁₀ m dt / 2)|`. X then oscillates at ω₁₀ with nearly constant amplitude to the end of the run (two or three bound levels, the third hardly populated) | Hand values 0.008 to 0.073 bohr, median 0.035. Measured `max_k |X[k] − X[0]|` within a factor 1.6 of the hand value in at least 80 % of train and validation single families | fewer than 80 % | 75 % |
| P4.4 | **Single wells under B±: late amplitude** is `2 |sin(ω₁₀ q dt / 2)| × A_X`: between nearly 0 and 2 A_X, set by a phase ω₁₀ q dt of 5 to 16 rad that the hand frequency cannot place | only the bound: late `max |X − X0|` of B ≤ 2.3 × that of its T, in every train and validation single family | a family above 2.3 | 80 % |
| P4.5 | **Largest response of the dataset.** The largest `D(n[k], n0)` over all train and validation trajectories is in a double-well family (symmetric or asymmetric) under T or B, by transfer between the wells | between 0.06 and 0.35; the transferred population is about `sin(F (c₁ + c₂) m dt)`, at most 0.37, and D is about half of it plus the motion inside the wells | a single well, or L or W, holding the maximum; a value outside | 70 % |
| P4.6 | **Single class, largest response.** Largest `D(n[k], n0)` over train and validation single families and all drives | between 0.015 and 0.12 | outside | 75 % |
| P4.7 | **L pushes left.** X[1] < X[0] under L in every family: the bump sits right of the rightmost well, where the density falls with x. For single wells X[k] < X[0] for all k = 1…m, and L acts like T+ with `F_eff` of 0.022 to 0.033 Ha/bohr plus a breathing part | sign at sample 1, every family; for single wells `(X[1] − X[0]) / (−dt²/2)` between 0.015 and 0.04 Ha/bohr | a positive first step; a single family outside the range | 95 % (sign), 70 % (range) |
| P4.8 | **L and the wells.** In double wells L raises the right well by about 0.045 Ha for m dt, a phase kick of at most 0.09 rad against up to 0.37 for a tilt. So `max_k D(n[k], n0)` under L is below that under T+ in at least 70 % of train and validation double-well families | — | fewer | 65 % |
| P4.9 | **W is the gentlest in D and even.** `max_k D(n[k], n0)` under W between 0.002 and 0.04 in every train and validation family (a breathing motion, amplitude about 0.02 Ha coupling over a gap of 2 to 2.5 Ha) | — | a family outside | 65 % |
| P4.10 | **Kinetic energy of the ground state** | 0.18 to 0.48 Ha in every family (ω_h/4 with anharmonic lowering) | outside | 85 % |

## 5. Slow timescales

Hand formula for double wells, stated so it can be recomputed. For wells (A₁, c₁, w₁), (A₂, c₂, w₂): local level `E_r = −A_r − A_s g(c_r, c_s, w_s) + ½ √A_r / w_r − 3/(32 w_r²)`; barrier integral `S = ∫ √(2 (v₀(x) − Ē)) dx` over the part of [c₁, c₂] where v₀ > Ē = (E₁ + E₂)/2 (zero when there is no barrier); tunnel splitting `Δ = (0.85 ω̄_h / π) e^{−S}`; detuning `ε = E₂ − E₁`; slow frequency `Ω = √(ε² + Δ²)`; slow period 2π/Ω.

| # | Prediction | Range | Falsified by | Confidence |
| --- | --- | --- | --- | --- |
| P5.1 | **Fast scale, all classes.** Motion inside a well at 0.8 to 1.4 Ha, period 4.5 to 8 a.u.: 4 to 7 periods fit in the run, 90 to 160 samples a period | the dominant period of X under T in single families is in [4.2, 8.5] a.u. | outside in more than 10 % of train and validation single families | 80 % |
| P5.2 | **Symmetric class: the inter-well period often exceeds the run.** 2π/(E₁ − E₀) > 32 a.u. | in 45 % to 95 % of train and validation symmetric families (hand estimate 79 %); longest period between 100 and 1000 a.u. (hand 300), shortest between 10 and 30 a.u. (hand 18) | a fraction or an extreme outside | 65 % |
| P5.3 | **Ranking by the barrier integral.** Among train and validation symmetric families with S > 0, the Spearman correlation of S with ln(1/(E₁ − E₀)) | ≥ 0.85 | below | 75 % |
| P5.4 | **No one-electron gap near the flag.** Smallest E₁ − E₀ over all families | ≥ 2 × 10⁻³ Ha, an order above the brief's flag of 10⁻⁴; every one-electron ground state is admitted and none is quarantined on the gap | a gap below 2 × 10⁻³ Ha | 90 % |
| P5.5 | **Asymmetric class.** The detuning dominates. 2π/(E₁ − E₀) > 32 a.u. | in 15 % to 60 % of train and validation asymmetric families (hand 40 %); |ε| median near 0.18 Ha | fraction outside | 60 % |
| P5.6 | **Consequence for the dataset.** In symmetric families with a long slow period, X under T± drifts one way after the pulse, apart from the fast ripple, and has not turned by the end of the run. The second pulse of B comes after Δ·q·dt ≪ 1 and nearly cancels the drift | in the symmetric train and validation families whose 2π/(E₁ − E₀) exceeds 128 a.u.: `|X[640] − X[0]|` under B+ is below half of that under T+ in at least 70 % of them | fewer | 60 % |
| P5.7 | **Direction of the slow transfer.** Symmetric class under T+: N_left rises above ½ after the pulse and `X[640] < X[0]` when 2π/(E₁ − E₀) > 64 a.u. (the transfer follows the force for the first half period) | every such train and validation family | one family of the other sign | 75 % |

## 6. Outside the central 128 points, and at the walls

`s_out[k]` is the share outside (section 1, item 2). Emitted-mass sizes are first-order estimates with plane waves at the local momentum; they carry two orders of range (B2).

| # | Prediction | Range | Falsified by | Confidence |
| --- | --- | --- | --- | --- |
| P6.1 | **Z.** The static tail only | `s_out` ≤ 10⁻¹¹ at every sample of every Z trajectory (decay constant √(2|E₀|) ≥ 1.6 bohr⁻¹ over at least 9.5 bohr) | above | 90 % |
| P6.2 | **Nothing arrives early.** Every drive | `s_out[k]` ≤ 10⁻¹⁰ for k ≤ 20 (1 a.u.; the fastest lattice wave needs about 2 a.u.) | above | 85 % |
| P6.3 | **Drives, ordered (not blind, B2).** At the last sample the share under T± and B± is below the larger of the shares under L and W of the same family | in at least 80 % of train and validation families | fewer | 70 % |
| P6.4 | **Which drive leads.** L leads in single wells and in asymmetric families whose right well is the deeper one; W leads in asymmetric families whose left well is clearly deeper (the bump of L then sits on little density); symmetric families are close, within a factor 3 either way | L > W at the last sample in at least 60 % of train and validation single families; W > L in at least 60 % of the asymmetric families with hand detuning ε > 0.2 Ha | fewer in either group | 50 % |
| P6.5 | **Largest share of the dataset.** Over train and validation, the largest `s_out` at any sample | between 10⁻⁵ and 3 × 10⁻³, under L or W (90 %), in a double-well family (55 %) | outside the range; under a tilt | 60 % |
| P6.6 | **Tilts.** Largest `s_out` under T± or B± over train and validation | between 10⁻⁸ and 10⁻⁴; within a class it grows with F (Spearman of the final share under T+ with F above 0.4); B is 1 to 4 times its T at the last sample in at least 60 % of families (four switches against two) | outside | 55 % |
| P6.7 | **Which wells.** Under W in single wells, the final share falls as the well holds more bound levels: Spearman of the final share with √(2A) w | below −0.4 over train and validation single families. Named: the families with the smallest √(2A) w are V1S079, V1S034, V1S066, V1S033, V1S005, V1S047; at least three of them are in the upper half of the single class by final share under W | correlation above −0.4; fewer than three | 50 % |
| P6.8 | **Still leaving at the end.** `s_out` rises almost monotonically after arrival and is largest in the last tenth of the run: slow components (below 0.4 bohr per a.u.) have not yet crossed 12.7 bohr at 32 a.u. | in at least 90 % of driven train and validation trajectories the largest `s_out` is at k ≥ 576; `s_out[640] > s_out[600]` under L and W in at least 80 % of families | fewer | 75 % |
| P6.9 | **At the walls.** Largest population in the outermost 5 points of either end | Z: below 10⁻¹⁵. L: 10⁻⁹ to 10⁻⁵. W: 10⁻¹¹ to 10⁻⁶. Tilts: 10⁻¹² to 10⁻⁷. Only "above the static tail for every driven case, and L the largest in most single families" is held with confidence | a driven case at the static tail; a value above 10⁻⁴ | 60 % (ordering), 40 % (ranges) |
| P6.10 | **The box is not left.** Nothing emitted can return inside the central block before the end unless it moves faster than (40.9 + 28.2 − 3)/32 ≈ 2.1 bohr per a.u. So `s_out` measures emission, not a wall artefact, to within the mass faster than that | not testable from g408 alone; my earlier larger boxes are not part of this dataset | — | not testable here |

## 7. Round-off floors and agreement

| # | Quantity | My route (spectral) | Candidate, expected | Protocol limit |
| --- | --- | --- | --- | --- |
| P7.1 | Norm error, every sample | ≤ 10⁻¹² | ≤ 10⁻¹⁰ | 10⁻⁸ |
| P7.2 | Z drift, D(n[k], n[0]) | ≤ 10⁻¹² (the start is an eigenvector of the same matrix) | ≤ 10⁻⁸, set by the residual of its ground state over the gap; largest in the symmetric families with the smallest gap | 10⁻⁶ |
| P7.3 | Reflection residual (P2.5) | ≤ 10⁻¹¹ | ≤ 10⁻⁷, largest where the gap is smallest (an odd admixture of residual/gap) | 10⁻⁶ |
| P7.4 | B against T through q | ≤ 10⁻¹² (not necessarily bitwise: a matrix product of another shape) | 0 exactly if both come from one stepping path | 10⁻⁶ |
| P7.5 | **Candidate against my route**, D at every sample of every case | — | ≤ 10⁻⁸ everywhere, typically 10⁻¹³ to 10⁻¹⁰, not growing steadily with k, largest in small-gap double wells. Not blind (B1). Confidence 85 % | none in the protocol; 10⁻⁶ in the brief's other comparisons |
| P7.6 | Stored x, t, v₀, u against my builder | — | x and t ≤ 10⁻¹³, v₀ ≤ 10⁻¹⁴, u ≤ 10⁻¹⁵ | 10⁻¹² |
| P7.7 | SHA-256 of the density | bitwise equal on a repeated call on one thread (95 %) | **not** equal to mine for any driven or undriven case: two routes cannot agree bitwise. My hash list freezes my outputs; it is not an expected value for the candidate | — |
| P7.8 | Duplicate starts | no two train or validation families with D(n0, n0′) ≤ 10⁻⁶, direct or reflected (95 %); between 0 and 3 pairs from different splits with 10⁻⁶ < D ≤ 10⁻³ (70 %) | | 0 findings |

## 8. Which check can see which error

Checks of `v1_protocol.md`, section 5: **N** number and norm, **P** smallest density, **I** stored inputs equal the table's recipe, **Z** undriven drift, **R** reflection on symmetric families, **BT** B against T through q, **S** splits and duplicate starts, **C** coverage. **IND** is the comparison with this independent route, which the protocol does not list. "—" means blind by construction.

| Error | N | P | I | Z | R | BT | S | IND | Reference-free guard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Row 0 applied one interval late, all drives, stored u right | — | — | — | — | — | — | — | yes | P3.1, P3.2 at sample 1 |
| Second pulse of B one interval early in the propagation | — | — | — | — | — | yes (P2.4) | — | yes | P3.4 |
| Second pulse of B one interval late in the propagation | — | — | — | — | — | — | — | yes | P3.4, P2.4 lower bound |
| Tilt sign swapped in the propagation (T+ ↔ T−, B+ ↔ B−) | — | — | — | — | — (the pair swaps) | — | — | yes | P2.13, P3.1 |
| Stored u has the wrong sign, length or start | — | — | yes, if the checker's recipe is not the generator's | — | — | partly | — | yes | — |
| F or dt wrong in the propagation only | — | — | — | — | — | — | — | yes | P3.1 (dt², F) |
| Kinetic prefactor or stencil wrong, used for state and propagation alike | — | — | — | — | — | — | — | yes | P3.1 through the term dx² E_kin (1 to 2 %) |
| Wrong well (depth, centre, width) in state and propagation, stored v₀ right | — | — | — | — | — | — | only if it duplicates another family | yes | P2.11 with stored v₀ |
| Ground state of another potential, propagated with the right one | — | — | — | yes | partly | — | — | yes | — |
| An excited eigenstate as the start | — | — | — | — | — | — | — | yes | admission (nodeless) |
| L bump at the wrong centre or width, W from the wrong potential, shared by generator and checker recipe | — | — | — (common mode) | — | — | — | — | yes | P4.7 (sign only) |
| Each frame renormalised | — (hidden) | — | — | — | — | — | — | below its floor | stored `norm2` against dx Σ n |
| Uniform loss of norm | yes | — | — | yes if it grows | — | — | — | yes | — |
| Time reversed, or the state conjugated | — | — | — | — | — | — | — | — | continuity of stored `j_link` with n |
| Stored diagnostics wrong (X, X2, N_left, E_kin, j_link) | — | — | — | — | — | — | — | — (densities only) | recompute from n; P2.11 |
| Trajectories of two drives exchanged on disk with their u | — | — | — | — | — | partly | — | yes | P2.13 |
| A convention misread by this reviewer and the implementer alike | — | — | — | — | — | — | — | — | P3.1 and P3.2 fix dt, F, the stencil and the sign from the stored arrays alone |

**Errors every listed check of section 5 would miss.** A consistent shift of the drive by one interval late; a consistent sign swap of the tilts; a wrong amplitude, time step or stencil used only in the propagation; a wrong L or W shared by the generator and the checker's recipe; wrong stored diagnostics; a reversed time. All but the last two are seen by the independent comparison, and the first four also by P3.1 and P3.2, which need no reference. Section 5 of the protocol contains no check that would notice if every driven trajectory were propagated with twice the stated drive.

## 9. Where the protocol's sections 2 to 6 and the equations disagree

None of these changes a trajectory. They are observations for the lead.

1. Section 2 says the ranges are those the pilot families span. Two are wider: the single-well centre runs to +0.60 bohr (pilot: −0.6 to +0.5), and m starts at 8 intervals on a lattice of 4 (pilot: 10, 20, 40; 10 is not on the lattice). A centre of +0.6 is the mirror of −0.6 for v₀, but not for L, whose bump sits at cR + 0.5.
2. Section 4 counts 14 trajectories a family and 3,360 in all, 1,680 a shard. With the decision of 16 December the first phase is 7 a family, 1,680 in all, 840 a shard.
3. Section 5 of the brief gives 6.27 GiB for both sectors of Dataset v1. That fits 128 points. With 408 points and the brief's fields (n, u, j_link whole) one trajectory is about 6.0 MiB, so 1,680 are about 9.9 GiB and 3,360 about 19.8 GiB.
4. Section 6 measures a population "within 1 bohr of a wall" without saying whether the point at exactly 1.0 bohr counts (section 1, item 3).
5. Section 5 checks reflection for the symmetric class only. Any single-well family with c = 0.00 has the same symmetry (P2.8).
6. Section 5 says no trajectory of Dataset v1 has its own independent comparison. With this module every one-electron trajectory can have one.

## 10. Corruptions my own tests must reject

For `test_v1_independent.py`. Each is applied to a copy of the inputs or to the propagation, and compared with the uncorrupted route at the protocol's limits (inputs to 10⁻¹², D ≤ 10⁻⁶). Expected first failure:

| Corruption | Inputs check | Density check, first sample above 10⁻⁶ |
| --- | --- | --- |
| Pulse shifted by one interval late (rows 1…m) | fails at row 0 | sample 1 |
| One-interval misalignment in the propagation only (stored u right) | passes | sample 1 |
| Tilt sign swapped | fails | sample 1 |
| Second pulse of B one interval early | fails at row q − 1 | sample q |
| Second pulse of B one interval late | fails at row q | sample q + 1 |
| A wrong well: depth off by 0.01 Ha, or the wells of the next family | fails in v₀ | sample 0 |
| L centred at the rightmost centre minus 0.5, or at the leftmost centre plus 0.5 | fails in u | sample 1 or 2 |
| W built from another family's v₀, or from the first well only (a double-well family) | fails in u | within the pulse |

Smallest expected density signal: a 0.01 Ha change of depth moves n0 by D of about 10⁻³; the others are at least the first-step size of P4.2, 7 × 10⁻⁶, by sample 2.

## 11. Scoring rules, fixed now

- A floor range counts as held when the measured value is at or below its upper end. Values below the lower end are listed apart.
- A fraction "in at least p % of families" is counted over train and validation families of the named class only. No statistic is computed over test families.
- P7.5, P6.3 and P6.4 are scored in a separate "not blind" group.
- A prediction that needs something the candidate did not store is "not testable" against the candidate, and I say where my own route showed it.
- Loose phrases score as written.
