# E003 scorer review: frozen predictions and thresholds

Reviewer `claude-numerics-model`, thread `E003`, base `f109090`. Written before any dataset array, model output, `e3_score.py`, its tests, `STATE.md` or the mailbox was opened. Thresholds are in `e3_thresholds.json` beside this file. Every hand number below states its formula; the scratch script that evaluated them read the family table with the test rows skipped and solved no eigenproblem.

## 0. Blindness record

The review is **not blind** on these points, which I read before writing this file:

- The task gave: dataset agreement with an independent route "about 1e-12", Z drift "about 1e-14 per frame", the definitions of R, the score, the diagnostics and the four phase names.
- Plan section 2 gave: a proposed `resolved_min` of 1e-8, "driven training denominators are at least 9, Z's about 1e-12", input scales (n about 0.110, j about 6.2e-3, v about 0.88 Ha), the flag levels, R infinite "in both fields" for a non-finite prediction.
- A grep of the plan for definitions also printed three lines of its section 1: reference continuity residual RMS over s_n with a median and a maximum, "reference feasibility holds everywhere", and "switch rows are about 1 % of the loss".

I derived the switch share, the continuity-residual size and the feasibility expectation in my head before that grep but wrote nothing down, so those three predictions count as not blind. I did not predict from any of these values; each range below comes from its stated formula.

## 1. Conventions I adopt (where the definitions leave a choice)

| Item | My reading | Why |
| --- | --- | --- |
| One-norm | Plain sum of absolute values over the 128 sites (n) or 127 links (j), **no Δx factor** | Proposal p. 4: "sums absolute values over sites for n and interior links for j". R is invariant to a constant factor; the threshold, the absolute error and the drift are not (factor Δx = 0.2) |
| Frames in R, absolute error | k = 1..100; frame 0 is never in a numerator or denominator sum | Definition |
| Denominator | Reference only: Σ_k ‖q_k − q_0‖₁ | Definition; the prediction's own frame 0 never enters it |
| Drift | max over k = 1..100 of ‖q̂_k − q̂_0‖₁, using the prediction's frame 0 | Definition |
| Resolved | per field, denominator ≥ `resolved_min` (inclusive) | "at least" |
| Z | always reported by absolute error and drift, never in R̄ | Brief §5 and the score's "driven (C, P, L, D)" |
| Non-finite | any non-finite value in q̂ (frames 1..100) gives R_q = +inf, absolute error = +inf; drift = +inf if q̂ has any non-finite frame including 0. NaN is mapped to +inf before means and medians. In the field where it occurs only (task text); the plan says "both fields" | Task wording; flagged as an open question |
| Family mean | arithmetic mean of R_q over the family's resolved driven trajectories; +inf propagates. A family with no resolved driven trajectory in a field gets NaN for that field and max() uses the other field; if neither, the family is dropped from the median and counted | Edge rule, predicted never to occur on this dataset |
| Checkpoint score | median over the 36 families of max(R̄_n, R̄_j); for an even count the mean of the two middle values | NumPy median convention |
| Δx | taken from the grid as x[1] − x[0] = 0.20000000000000107 bohr unless the caller passes one | Differs from nominal 0.2 by 5.3e-15 relative |
| Phases (per interval k) | **switch interval**: u[k] ≠ u[k−1] in any component, u[−1] = 0. **onset**: the first switch interval of the trajectory. **switch**: every later switch interval. **quiet**: k before the onset (all of Z). **free**: every other interval | The task's four names with its switch rule; onset and switch are disjoint and their union is the u-rule set, so the share does not depend on the split |
| Phase loss | per phase and field, mean of (z − r/s)² over (trajectory, interval, component) pooled across trajectories; combined 0.5 L_n + 0.5 L_j | Brief §3 extended by phase |
| Share | per field: Σ of squared error over onset ∪ switch intervals / Σ over all intervals | Task |
| Tail sites | site i at frame k is tail when n_ref[k, i] < `tail_level` · max_i n_ref[k, i] | Task |
| Tail links | link i+1/2 at frame k is tail when site i or i+1 is tail at frame k | Task |
| Number error | global, not split: max over predicted frames k = 1..100 of abs(Δx Σ_i n̂_k,i − 1) | A conserved total has no bulk/tail meaning |
| Negative mass | per region: max over k = 1..100 of Δx Σ_{i in region} max(−n̂_k,i, 0) | Per-state flag |
| Feasibility | per region: count of (k, link), k = 1..100, with Δx² ĵ² > n̂_i n̂_{i+1} (strict), plus the largest excess | Plan's strict inequality |
| Continuity residual | c_k,i = (n_{k+1,i} − n_{k,i})/h + (J_{i+1/2} − J_{i−1/2})/Δx, J = (j_k + j_{k+1})/2, J at the two walls = 0, k = 0..99, on 128 sites. Region of c_k,i: tail if site i is tail at frame k **or** k+1. Aggregate: Σ_k Σ_{i in region} abs(c) for model and reference, ratio model/reference | The interval spans two frames; the union mirrors the link rule. Flagged as a convention |

## 2. Exact relations (round-off only)

1. **Exact prediction:** q̂ = q gives R_q = 0 exactly and absolute error 0 exactly in every field and trajectory.
2. **Frozen prediction:** q̂_k = q_0 gives R_q = 1 **bitwise**, because fl(a − b) = −fl(b − a) in IEEE arithmetic, so numerator and denominator are the same sum of the same terms in the same order. It holds for any frame range and any norm weighting, so it tests neither.
3. **Untrained model:** zero readout weight and bias give z = 0 exactly (no NaN in the input), so q̂_{k+1} = q̂_k + h s_q · 0 = q̂_k bitwise and the rollout is the frozen prediction: R_n = R_j = 1 exactly for every resolved driven trajectory, R̄ = 1 for every family, checkpoint score **1.0 exactly**.
4. **Copy model and the loss:** z = 0 gives L_q = mean(r_q²)/s_q². If s_q² is the mean of r_q² over the same training set (840 trajectories, 100 intervals, all components, Z included), the copy model's training loss is 1 per field and in total, to summation round-off.
5. **Phase identity:** N_all · L_all = Σ_phase N_phase · L_phase per field (N counts intervals), for any z. With the copy model on training and the quiet loss at round-off, L_free,q = (N_all/N_free)(1 − share_q).
6. **Phase counts from the draw law alone** (u-rule on the stored drive rows; Z all quiet; P and D quiet for k < A; onsets at 0 for C and L, at A for P and D; switches at J for P and D):
   - training: 168 families, 84000 intervals: quiet 22476, onset 672, switch 336, free 60516; N_all/N_free = 1.388062661114416.
   - validation: 36 families, 18000 intervals: quiet 4696, onset 144, switch 72, free 13088; N_all/N_free = 1.3753056234718826.
   (Mean A over training 16.893, over validation 15.222; A in 4..30, J in 40..80, J − A ≥ 10.)
7. **Copy model's continuity residual:** c_k = D_x(j_0), which is 0 exactly if j_0 = 0 exactly. So its ratio to the reference is 0 (or round-off over the reference).
8. **First driven rate guard (no reference needed):** for P and D, the first interval with abs(j_{k+1} − j_k) above round-off is k = A, the onset; for C and L it is k = 0. The j rate at the onset is first order in h (j̇(0) = −(Δu/Δx)·√(n_i n_{i+1}) for the real ground state), the n rate is second order (n is even in time about the switch-on, so n'''(0) = 0 and r_n = (h/2) n̈(0) + O(h³)).

## 3. Sizes, floors and the resolution threshold

**Floors (plain-sum norm).**
- Reference vs an independent route about 1e-12 per element: the summed error over 100 frames is at most 100 · 128 · 1e-12 = 1.28e-8 (a bound; most elements are far smaller).
- Z density denominator: drift about 1e-14 per frame per element. Pessimistic (linear growth, all 128 sites): 128 · 1e-14 · Σk = 6.5e-9. Realistic (about 15 occupied sites, √k growth): 1.0e-10. **Predicted D_n(Z) in [1e-13, 1e-8], typically 1e-12 to 1e-10.**
- Z current denominator: Σ_links |ψ_i||ψ_{i+1}|/Δx ≈ Σ n/Δx = 1/Δx² = 25, times a phase round-off of 1e-16 to 1e-14 per frame. **Predicted D_j(Z) in [1e-14, 1e-9].**

**Driven sizes (harmonic hand model, single well).** ω from v''(c) = A/w² over the training and validation rows: 1.0 to 1.8 Ha (harmonic, so the true level spacing is lower); σ = 1/√(2ω) = 0.53 to 0.71 bohr; F from 0.02 to 0.05 Ha/bohr; force 2F.
- Rigid shift d of a Gaussian density: ‖Δn‖₁ (plain) = |d| · 2 n_max/Δx = |d| · 2/(√(2π) σ Δx) = 5.6 to 7.6 |d|.
- C: d(t) = (2F/ω²)(1 − cos ωt), mean of (1 − cos) ≈ 1 over 10 a.u., so D_n ≈ 100 · (2F/ω²) · 2 n_max/Δx = 9 (F = 0.02, ω = 1.8) to 56 (F = 0.05, ω = 1.0).
- Current: Σ_links |j| = |v|/Δx with v = (2F/ω) sin ωt, so D_j ≈ 100 · 5 · (2/π)(2F/ω) = 7 to 32.
- P: no response before A (A ≤ 30), and the free amplitude after the pulse is (2F/ω²) · 2|sin(ωτ/2)|, which vanishes in the harmonic model when ωτ = 2π (τ = J − A intervals times h, possible here). The pulse still contributes its own frames: **P can sit several times below C, down to about 2 to 4 in either field.**
- L: bump 0.16 Ha at c + 0.5 bohr; its gradient smoothed over the density is 0.052 to 0.080 Ha/bohr (σ = 0.71 to 0.53), static shift 0.016 to 0.08 bohr, plus breathing from the sudden curvature change. D_n(L) of order 10 to 50. D lacks the first A intervals of L and then adds a symmetric push.
- Double wells add inter-well transfer (a mass p moved 3 to 4 bohr gives ‖Δn‖₁ ≈ 2p/Δx), so their denominators are larger, not smaller.
- **Predicted minimum over all 816 driven training and validation trajectories: D_n in [0.5, 20], D_j in [0.3, 15]**, most likely in a P trajectory of a stiff single well with small F. Factor-of-a-few uncertainty, set by the harmonic model.

**Threshold.** `resolved_min = 1e-4` in the plain-sum norm, the same for both fields (2e-5 if the norm carries Δx).
- It exceeds the pessimistic Z bound (6.5e-9 for n, 1e-9 for j) by more than 1e4, so a round-off response is never resolved even if the Z drift is a hundred times larger than stated.
- At the threshold the reference's own disagreement with an independent route (≤ 1.28e-8 summed) is at most 1.3e-4 of the denominator, so the exact solution scores R ≤ 1.3e-4 against the reference. At the plan's 1e-8 that bound is about 1: a trajectory just above 1e-8 would have an R set by the reference error.
- It is more than 5e3 below the lowest hand estimate of any driven denominator (0.3), so no driven trajectory is expected near it. **Prediction: every driven trajectory in training and validation is resolved in both fields, every Z is unresolved, and any threshold between 1e-7 and 1e-1 gives the same classification.**
- One value serves both fields because both floors are bounded by the same element count times the same per-element agreement.

## 4. Tail level

`tail_level = 1e-3` of each frame's reference peak.
- Reason: at the plan's "strong" level R ≈ 0.1 the per-frame density error is about a tenth of ‖n_k − n_0‖₁ (0.1 to 0.5), spread over 20 to 40 occupied sites: about 1e-3 bohr⁻¹ per site, that is 1e-3 to 2e-3 of a peak of 0.4 to 0.55 bohr⁻¹. Below 1e-3 of the peak such a model's error is as large as the density itself, so negative density and infeasible links are expected there without any failure of the dynamics. Above it they indicate one.
- Tail mass at this level: two-sided Gaussian tail beyond n = 1e-3 n_max is 2.0e-4; an exponential tail e^{−2κ|x|} with κ = 1.0 to 1.8 gives ℓ n_max/κ = 2.8e-4 to 5e-4. So the whole reference tail holds less than the negative-mass flag (1e-3) per lobe: a flag on the total cannot be tripped by tail errors no larger than the tail density.
- At 1e-2 the tail would hold 2.4e-3 (above the flag); at 1e-4 a strong model's ordinary error would already put negative density into the bulk.
- Expected split: a single well has about 20 to 25 bulk sites (|x − c| < 3.7 σ), a double well about 35 to 50, the remaining 80 to 105 sites are tail. A near-node at the barrier of a separated double well can fall into the tail, which is where feasibility is fragile anyway.

## 5. Physical flags

The plan's levels, unchanged: number error > 1e-2, negative mass > 1e-3, any feasibility violation (count > 0), continuity residual above 10 times the reference's.

Predictions about the reference itself:
- Number error at most 1e-13 at every frame (1e-16 to 1e-14 typical). Switching Δx between 0.2 and x[1] − x[0] moves it by 5.3e-15.
- Negative mass exactly 0 (n = |ψ|² ≥ 0 in floating point).
- Feasibility: Δx² j² ≤ n_i n_{i+1} is Cauchy-Schwarz and can fail in floating point only where Re(ψ_i* ψ_{i+1}) is below about √ε |ψ_i||ψ_{i+1}| (phase step within 1e-8 of ±π/2). Predicted 0 violations over train and validation; if any, relative excess below 1e-15 and in the tail.
- Continuity residual is the trapezoid error −(h²/12) n'''(ξ): for smooth motion RMS(c)/s_n ≈ h²ω²/12 = 8e-4 to 3e-3, raised after sudden switches by fast components. **Median over driven trajectories of RMS(c_ref)/s_n in [3e-4, 1e-2].** For Z it is round-off (1e-15 to 1e-12 per site), so the ratio flag is ill-posed on Z: any model that is not bitwise stationary exceeds 10 times the reference there.

## 6. The untrained model (zero readout, copy prediction)

| Quantity | Prediction | Basis |
| --- | --- | --- |
| R_n, R_j, every resolved driven trajectory | 1.0 exactly | §2.2, §2.3 |
| R̄_n, R̄_j per family; checkpoint score | 1.0 exactly | same |
| Z absolute error | n: D_n(Z)/100, in [1e-15, 1e-10]; j: D_j(Z)/100, in [1e-16, 1e-11] | §3 floors |
| Z drift | 0 exactly in both fields | q̂_k = q̂_0 |
| Branch tests (P at J, D at J, after 1, 4, 8 steps) | predicted branch difference 0 exactly; relative branch error 1.0 exactly; absolute error equals the reference branch difference | the copy ignores the potential |
| Reference branch difference after 1 step, P | n: ‖δn‖₁ ≈ h² F · 2 n_max/Δx = 1e-3 to 4e-3; j: ‖δj‖₁ ≈ h · 2F/Δx = F = 0.02 to 0.05 | δn̈ = 2F n′, δj̇ = −2F n |
| Training loss, each field and total | 1 within 1e-12 if s_q is the float64 RMS of the same set; within 1e-7 if s_q passed through float32 | §2.4 |
| Validation loss, each field | in [0.5, 2.0], most likely 0.8 to 1.25 | ratio of validation to training mean-square rate |
| Training quiet loss | below 1e-18 | (round-off rate 1e-15 to 1e-13 over s of order 5e-3)² |
| Training onset loss | n: [0.002, 0.1] (onset rate (h/2) n̈(0), ratio² to a typical rate h²ω²/2 = 0.005 to 0.016, times 1.39); j: [1, 5] (the onset rate is the peak force, ratio² about 2) | §2.8 |
| Training switch loss (P and D at J) | n: [0.2, 3]; j: [0.2, 4] | the system is moving; rates typical |
| Training free loss | (N_all/N_free)(1 − share_q) = 1.38806 (1 − share_q) exactly, about 1.37 to 1.39 | §2.5, §2.6 |
| Training share of onset ∪ switch | share = 0.008 L_onset + 0.004 L_switch: n in [0.001, 0.015] (about 0.004); j in [0.008, 0.06] (about 0.026) | §2.6 counts |
| Validation phase shares | same ranges as training (the onset and switch fractions of intervals are again 0.008 and 0.004) | §2.6 |
| Number error | the reference's frame-0 value, at most 1e-13 | q̂_k = n_0 |
| Negative mass | 0 exactly | n_0 ≥ 0 |
| Feasibility violations | 0 (j_0 = 0, or at most 1e-15 if the ground state carried a phase) | Δx²·0 > n_i n_{i+1} is false |
| Continuity residual and ratio | 0 exactly if j_0 = 0 exactly, otherwise round-off | §2.7 |
| Flags raised | none | all of the above |

## 7. Round-off floors of the agreement tests (tolerance 1e-12 relative, from the task)

- Sums of about 1e4 terms (R, absolute error, drift, negative mass): pairwise against sequential or exact summation differ by about log₂(N) ε ≈ 2e-15 relative. Expected disagreement 1e-16 to 1e-14.
- Phase losses over about 1e6 terms in float64: 1e-15 to 1e-14. If either side computes the loss in float32: about 1e-7, which fails 1e-12.
- Medians and means of 36 values: ε level.
- Number error is a difference from 1: its absolute round-off is about 1e-16 and a Δx spelling difference adds 5.3e-15 of the mass. Relative agreement at 1e-12 therefore needs number errors above about 5e-3. My tests use perturbations that change the particle number by at least 1e-2.
- Continuity residual of the reference: c is the small difference of (n_{k+1} − n_k)/h and −D_x J̄, about 1e-3 of either, so its round-off is about 1e3 ε relative: 1e-13, inside 1e-12 for driven trajectories. On Z the residual is round-off itself and two operation orders disagree by order one: not comparable at 1e-12, which says nothing about either code.
- Feasibility counts: exact integers unless a link sits within a few ε of equality. Perturbed copies avoid ties; a strict-versus-inclusive test needs a constructed exact tie with dyadic values.

## 8. Which check sees which fault

Checks: (a) exact prediction scores 0; (b) frozen scores 1; (c) non-finite gives +inf and stays counted; (d) closed forms in `fractions.Fraction` on dyadic arrays with an error linear in k and a response quadratic in k; (e) agreement with `e3_score` on synthetic predictions; (f) agreement on training and validation arrays with perturbed reference copies; (g) the phase counts of §2.6 from the stored u; (h) copy-model training loss = 1; (i) first-driven-rate guard §2.8; (j) reference continuity residual small against the rate scale.

| Fault | a | b | c | d | e/f | g | h | i | j |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frame 0 included in, or frame 100 dropped from, the sums | no | no | no | yes | if codes differ | no | no | no | no |
| Δx factor in the norm | no | no | no | only absolute values | absolute values only | no | no | no | no |
| Denominator from the prediction | no | yes (0/0) | no | yes | yes | no | no | no | no |
| Denominator uses q̂_0 for q_0 | no | no | no | yes, with a shifted frame 0 | if codes differ | no | no | no | no |
| max replaced by mean of fields, or median by lower median | no | no | no | yes | yes | no | no | no | no |
| NaN not mapped to inf (median NaN) | no | no | yes | no | yes | no | no | no | no |
| Onset and switch exchanged | no | no | no | yes | yes | yes | no | no | no |
| u read one row late by the shared reader | no | no | no | no | **no** (shared) | yes | no | yes | no |
| n and j of different trajectories (shared reader) | no | no | no | no | **no** | no | no | no | yes |
| s_n and s_j exchanged | no | no | no | no | if codes differ | no | yes | no | no |
| Loss in float32 | no | no | no | yes at 1e-12 | yes | no | no | no | no |
| Tail split by the predicted density | no | no | no | yes | yes, large perturbations | no | no | no | no |
| Strict > replaced by ≥ in feasibility | no | no | no | only with an exact tie | only with an exact tie | no | no | no | no |

Missed by every check: a convention that both codes and my closed forms share, such as the plain-sum reading of the norm (harmless for R, a factor 5 in the threshold and the absolute values); a family assignment that is wrong in the reader but self-consistent across n, j and u (only (g) per family sees it, through A and J); and any error in the dataset itself, which the scorer can only inherit.

## 9. Formulas behind the numbers (for recomputation)

- Draws: `rng = Generator(PCG64(20261218 + i))`, i over training then validation rows in file order; s, A = 2·integers(2, 16), J = 2·integers(20, 41). Quiet = 100 per family (Z) + 2A (P and D); onset 4, switch 2 per family; free = 500 − quiet − 6 per family.
- x = (i − 63.5)·0.2; x[1] − x[0] = 0.20000000000000107.
- Gaussian tail beyond level ℓ: z = √(2 ln(1/ℓ)), mass erfc(z/√2).
- Rigid shift: 2 n_max/Δx = 2/(√(2π) σ Δx); σ = 1/√(2ω); ω = √(A)/w.
- Smoothed bump gradient: W = √(0.55² + σ²), 0.16 (0.55/W)(0.5/W²) exp(−0.25/(2W²)).
- Z bounds: 128 · 1e-14 · 5050 and 15 · 1e-14 · Σ_{k=1}^{100} √k.
