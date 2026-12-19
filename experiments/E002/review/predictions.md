# E002b, part 1: predictions and required properties, frozen before any model exists

Author: `claude-numerics`, the independent numerical reviewer. Written from `experiments/E002/brief.md`
(revision 1, 17 December 2026), the family table `experiments/E001/v1_families.csv` and my own
route `experiments/E001/v1_independent.py`. This file is committed alone, before my score module,
before the floor is computed and before any model code or model result exists. It is not edited
after its commit. It is scored in a separate file in part 2.

Units: Hartree atomic units. `dx = 0.2` bohr, `dt = 0.05` a.u., densities in bohr^-1, D is
dimensionless and lies in [0, 1] for one electron.

## 0. What I knew and what I had opened

Opened before this freeze: the shared subagent rules, the brief, four of my own notebook notes
(methods only), `v1_independent.py`, and the family table. Not opened: `STATE.md`, the mailbox, any
run directory or archive, the E001 report, `metrics.py`, `rollout.py`, `baselines.py`,
`v1_analysis.py`, any test file, any other agent's work.

The review is not blind on these points, and I predict nothing from them:

1. The brief prints the parameter totals (3,169,032, then 45,056, then 3,214,088). My count in
   section 3 is a layer-by-layer derivation that could have disagreed, but I knew the target.
2. The brief quotes two E001 validation medians at step 8, for copy and for linear extrapolation
   with exact histories. I use neither number.
3. A `head` of the family table showed me the parameters of two test families (inputs, in two
   rows). Every number below comes from a script that drops test rows as it reads, and I computed
   nothing about a test family.

Method of the hand numbers: a scratch script of closed forms (harmonic well with the first-order
quartic shift), no eigenproblem and no archive. Each formula is stated where it is used, so every
hand number can be recomputed from the table. A session ended while I worked and emptied scratch;
the script was rewritten and reproduced the same numbers before this commit.

## 1. Readings taken where the brief leaves a choice

| # | Point | Reading I take |
| --- | --- | --- |
| R1 | Frames of a horizon | H in {1, 4, 8, 16, 32} a.u. means frames 1 to L inclusive with L = 20, 80, 160, 320, 640, as integers from the brief's table. L frames enter each mean. Frame 0 never enters. |
| R2 | "S exceeds ten times the floor" | Strict: resolved if and only if S(H) > 10 * floor, per trajectory and per horizon. |
| R3 | Driven | The caller's explicit mask if one is passed, otherwise drive ID other than "Z". The dataset's IDs are Z, T+, T-, B+, B-, L, W, so a family has six driven trajectories. |
| R4 | Family mean | Arithmetic mean of R over the resolved driven trajectories of that family at that horizon, however many there are (one is enough). |
| R5 | Median over an even count | Mean of the two central values. With 36 validation families every horizon median is such a mean. Open question for Athena: lower median, upper median or this. |
| R6 | A family with no resolved drive at a horizon | Left out of that horizon's median, listed by name, and the count of families in the median is reported. A horizon with no family at all gives no median, and the checkpoint has no score: the horizon is never dropped from the mean of five. |
| R7 | Non-finite | Any NaN or infinity anywhere in a predicted array (any trajectory, Z included, frame 0 included) invalidates the checkpoint. Its score is reported as +infinity and it can never be selected. |
| R8 | Tie | Exact equality of two floating-point scores. The earlier checkpoint is kept, so "improvement" means strictly lower. Open question: whether a tolerance is wanted. |
| R9 | Z and unresolved cases | Reported as E(H) in absolute units with their counts. They do not enter the selection score. |
| R10 | "The shared encoder sees u only through row k" | Up to and including row k: the token of history frame j carries y[j] and u[j] for j = k-7..k, and nothing later. |
| R11 | Floor | A largest per-frame D (same-grid disagreement, undriven drift of the solver), compared against S(H), which is a mean over frames. |

## 2. Exact invariants the pipeline must satisfy

Each is a property a correct implementation has for any weights. "Bitwise" assumes one device, one
batch layout and deterministic kernels; where a batch layout changes I expect FP32 round-off, a few
1e-7 relative to the output scale, and I say so.

**P1. Zero response reconstructs n0 at any window.** With the network output replaced by zeros, the
reconstructed density at every horizon of a late window (say k = 600) equals the stored frame 0 of
that trajectory on the crop, bitwise (n0 + 0.0 is exact). Test: call the reconstruction with zeros
at k = 0, 7, 119, 600, 632. Falsified by any difference, in particular by equality with n[k] or
with n[k-7], which would show the response is added to the wrong frame.

**P2. A frozen predictor gives zero overlap and R = 1.** A predictor that returns y[k] at all eight
horizons (or zero at all eight) gives overlap = 0 exactly, because B's input row equals A1 and
A(h+1) = B(h) element by element. From rest it stays at n0, so E(H) = S(H) bit for bit (|a - b| and
|b - a| are the same float) and R = 1.0 exactly on every resolved case; the family means, the five
medians and the score are then exactly 1.0. Falsified by R different from 1 in the last bit, which
would mean E and S are not computed by the same sum over the same frames.

**P3. Future drive rows.** Horizon h reads u[k-7..k] through the encoder and u[k+1..k+h-1] through
the conditioning, and nothing else. So a change of u[k+4] leaves outputs 1 to 4 bitwise unchanged
and may change 5 to 8. More generally a change of u[k+j], j = 1..7, leaves outputs 1..j unchanged.
Test all seven j, not only j = 4. Falsified by any change in a protected output: the mask was
applied after a mixing operation, or horizons were mixed after conditioning.

**P4. Horizon 1 does not depend on the conditioning network at all.** Its allowed prefix is empty,
the network is bias-free and GELU(0) = 0, so g = b = 0 exactly and the token is untouched. Three
consequences, all exact:
- re-drawing or zeroing the 45,056 conditioning weights leaves every horizon-1 output bitwise
  unchanged;
- the autonomous rollout feeds back only horizon 1, so every rollout frame, and therefore the
  selection score, is bitwise independent of the conditioning weights. The conditioning affects
  selection only through what it did to the encoder during training;
- whenever u[k+1..k+7] is all zero (every Z window, and every T, L and W window with k >= m-1)
  the conditioning is the identity at all eight horizons and its weights receive zero gradient
  from that window.
Falsified by any dependence: a bias, a different activation, or conditioning applied to the
wrong row.

**P5. No solver density after k enters either call.** Overwrite the solver frames k+1..640 with NaN
(and separately with large random numbers) before building the inputs of call A and call B: the
sixteen forecasts must be bitwise unchanged and finite. Targets may read those frames; inputs may
not. Call B's newest row must be A1, not y[k+1]. The same test on the rollout: with solver frames 1
to 640 overwritten, the 640 predicted frames are unchanged. Falsified by any NaN or any change.

**P6. T and its B partner.** The table gives q >= 120 and q - m >= 84 on training and validation,
so u[j] of T and of B agree for j <= q-1 and u[q-1] = 0 for both. Therefore:
- the solver densities of T+ and B+ (and T- and B-) agree for frames 0..q and can first differ at
  frame q+1. I expect bitwise equality if the solver is deterministic, and at worst 1e-13 in D;
- at k = q-1 the first forecasts A1 are equal (same inputs), and forecasts 2..8 may differ. At any
  k, forecast h is forced equal exactly when h <= q-k. At k = q the first forecasts may differ;
- in an autonomous rollout the predicted frames 1..q of T and B are equal, so E, S and R of B+
  equal those of T+ at H = 1 and H = 4 for every family (last frame 80 < 120 <= q), and at H = 8
  for the 25 of 36 validation families with q >= 160. At H = 1 and 4 a family mean therefore
  holds only four distinct values, with the tilts counted twice.
If the rollout is batched in FP32 the last two hold to round-off amplified by the rollout. That
amplification is itself worth reporting: the largest D between the T and B rollouts over frames
1..q measures the rollout's sensitivity to round-off, with no reference needed. Falsified by a
difference in A1 at k = q-1 above round-off (a future drive row leaked into horizon 1), or by
forecasts 2..8 that are equal for T and B at k = q-1 for every family (the reversal is not seen).

**P7. Gradient through A1 at lambda = 0.** The derivative of MSE(B, y[k+2..k+9]) with respect to A1
is non-zero, and the parameter gradient of the second fit term differs from the gradient obtained
with A1 detached. Falsified by a zero gradient at A1: the feedback was detached and the control
would not be the matched control the brief describes.

**P8. The seven overlap pairs.** A(h) targets frame k+h and B(h) targets frame k+1+h. The pairs
are (A2, B1), (A3, B2), ..., (A8, B7), targets k+2..k+8. A1 and B8 are in no pair. Test with a
stub network that returns the target frame index: every pair must hold two equal indices.
Falsified by (A1..A7, B1..B7) or (A2..A8, B2..B8), both of which have a non-zero overlap for an
exact predictor of a moving density.

**P9. Counts.** 641 frames and 640 drive rows. One call needs k+8 <= 640: k = 0..632, 633 starts.
A pair needs k+9 <= 640: k = 0..631, 632 starts, and its last drive row is u[639] = u[k+8].
1,176 training trajectories times 632 = 743,232 paired starts. An epoch is
168 * (6 * 128 + 16) = 168 * 784 = 131,712 pairs = 1,029 batches of 128 exactly. In a rollout,
call k has min(8, 640 - k) valid horizons, so calls 633..639 have 7 down to 1, and 640 calls are
made. The validation set scores 36 * 6 = 216 driven and 36 undriven trajectories.

**P10. Call B's fixed fields equal call A's.** Relative times are (j - k') dt with k' = k+1, so
they are again -0.35..0, and x, v0, dx and dt are unchanged. Only the y rows and the u rows shift
by one. Falsified by a relative time of +0.05 in B (times not recomputed).

**P11. Padding.** At k < 7 the rows with j < 0 carry y = 0 and u = 0 and keep v0, x and the
relative time. At k = 0 all eight y rows are zero and only the newest row has u[0]. In call B at
k = 0 six rows are padded, one holds y[0] = 0 with u[0], and the newest holds A1 with u[1].

**P12. Permutation equivariance of the encoder.** There is no position table; position enters only
through the x and relative-time fields of a token. So permuting the 128 input tokens (fields moved
with them) permutes the encoder outputs the same way, to FP32 round-off, before the row-specific
conditioning. A failure means a positional parameter exists that the brief excludes, and the
parameter count would also differ.

**P13. Token alignment at the onset.** At k = 0 the first forecast of a tilt must be able to differ
from that of Z in the same family (u[0] is in the newest row). If it cannot, y[j] was paired with
u[j-1] and the response is one frame late. Reference-free physics guard for a trained model, not
an invariant: for a tilt s F x the exact first step has
`sum_i x_i y_i[1] dx = -s F dt^2 / 2` to order dt^4, that is -s F * 1.25e-3 bohr, between
2.5e-5 and 6.25e-5 bohr in magnitude over the table. The sign is the sign of the response.

**P14. Mirror pairs in symmetric families.** The grid and the crop are symmetric about x = 0
(x[140] = -x[267] = -12.7 bohr), so in a symmetric family the solver's T- is the mirror image of
T+ and B- of B+: S(T+) = S(T-) and S(B+) = S(B-) to round-off (I expect below 1e-12 relative).
The model has no mirror symmetry built in, so its R differs between the two. That difference is
a replicate that costs nothing, used in section 7.

**P15. Weight decay groups.** "Weight matrices only" gives exactly 3,200,000 decayed parameters
and 14,088 undecayed (section 3). Falsified by any other split.

**P16. Evaluation.** Scales are read from the checkpoint and equal the training-only RMS values.
The density is n0 + s_y * yhat with no clipping and no renormalisation. The scored frame j of a
rollout is the first forecast of call k = j-1.

## 3. Parameter counts, derived by hand from section 2 of the brief

Linear maps carry biases unless stated ("Use linear biases"). Width d = 256.

| Part | Arithmetic | Parameters |
| --- | --- | --- |
| Token projection 28 -> 256 | 28 * 256 + 256 | 7,424 |
| One block: LayerNorm before attention | 2 * 256 | 512 |
| One block: attention, query, key and value maps | 3 * (256 * 256 + 256) | 197,376 |
| One block: attention output map | 256 * 256 + 256 | 65,792 |
| One block: LayerNorm before the MLP | 2 * 256 | 512 |
| One block: MLP 256 -> 1,024 | 256 * 1,024 + 1,024 | 263,168 |
| One block: MLP 1,024 -> 256 | 1,024 * 256 + 256 | 262,400 |
| One block, total | | 789,760 |
| Four blocks | 4 * 789,760 | 3,159,040 |
| Final LayerNorm | 2 * 256 | 512 |
| Readout 256 -> 8 | 256 * 8 + 8 | 2,056 |
| **Encoder with readout** | 7,424 + 3,159,040 + 512 + 2,056 | **3,169,032** |
| Conditioning 896 -> 32, no bias | 896 * 32 | 28,672 |
| Conditioning 32 -> 512, no bias | 32 * 512 | 16,384 |
| **Drive conditioning** | | **45,056** |
| **Total** | | **3,214,088** |

896 = 7 later rows * 128 points. 512 = 256 for the scale g plus 256 for the offset b. No position
table, no class token, no per-horizon parameters. Both totals agree with the brief.

Split for the optimiser: two-dimensional weights are 7,168 + 4 * (4 * 65,536 + 2 * 262,144) +
2,048 + 45,056 = 3,200,000. Everything else (biases and LayerNorm vectors) is
256 + 4 * 3,328 + 512 + 8 = 14,088. Sum 3,214,088.

What would change the count: no bias on the attention maps (minus 768 or 1,024 a block), a learned
position table (plus 128 * 256 or 8 * 256), a per-horizon readout (plus 7 * 2,056), a bias in the
conditioning (plus 32 and 512).

## 4. The score: properties of a correct implementation

**S1.** D(a, b) = (dx / 2) * sum over the 128 crop points of |a - b|, no renormalisation.
D(a, a) = 0 exactly, D(a, b) = D(b, a) bitwise.
**S2.** A perfect prediction gives E = 0 exactly, R = 0 on every resolved case and a score of 0.
**S3.** A frozen prediction gives R = 1 exactly (P2).
**S4.** A prediction equal to the solver plus a constant offset c at every crop point and frame
gives D = (dx / 2) * 128 * |c| = 12.8 |c| at every frame, so E(H) = 12.8 |c| at every horizon.
**S5.** The score is unchanged by a common factor in D (dx in place of dx/2, or the full-grid
spacing wrong) because R is a ratio. Only the resolved rule and the absolute scores see such a
factor. A test of D against a hand value is therefore necessary; comparing R alone is not enough.
**S6.** E and S of nested horizons share their early frames. Summed over the five horizons, each
of frames 1..20 carries weight 1/20 + 1/80 + 1/160 + 1/320 + 1/640 = 0.0734 and each of frames
321..640 carries 1/640 = 0.0016, a factor 47. The selection score is weighted towards the onset.
**S7.** Agreement I expect between my score and the implementation's on the same float64 arrays:
1e-12 relative or better on every E, S, R, family mean, median and on the score. If the
implementation sums in FP32, 1e-6 relative. Anything above 1e-5 relative is a difference of
definition, and the planted faults of my tests say which: frame 0 included, endpoint dropped, a
mean of per-frame ratios, a ratio of sums over drives, a median over trajectories.
**S8.** Round-off of my own module: the vectorised sums and an explicit loop with `math.fsum`
agree to 1e-13 relative.

## 5. The floor, predicted before it is computed

The stored densities are float64 (if they were float32 the disagreement would sit near 1e-8 and
everything below changes).

| Quantity | Predicted range | What sets it |
| --- | --- | --- |
| Undriven drift, largest D(n[t], n[0]) on the crop over the 204 Z trajectories | 1e-16 to 1e-10 | The excited-state content of the solver's ground state: a residual eps in the state gives a density ripple of order eps. |
| Same-grid disagreement, largest D on the crop over the 42 trajectories | 1e-14 to 1e-9 | The ground-state tolerance of the two eigensolvers plus the accumulated error of 640 exponential steps on the solver's side. My route does no stepping. |
| Floor | 1e-12 to 1e-9 | The larger of the two, or the 1e-12 minimum. |
| Ten times the floor | at most 1e-8 | |

I give 60% to the floor being set by the same-grid disagreement, 15% to the drift, 25% to the
1e-12 minimum. I expect the largest disagreement on a driven trajectory at a late frame, with low
confidence: my earlier guesses of where round-off residuals peak have been unreliable.

**F1.** With a floor in that range every one of the 216 driven validation trajectories is resolved
at all five horizons (90%). The smallest S I expect is 1e-7 to 1e-5, at H = 1, for drive L on an
asymmetric family whose left well is the deeper one (section 6). If the floor came out above 1e-8
some of those would be unresolved.

## 6. Expectations about the data, from the equations and the table

Formulas. One Gaussian well of depth A and width w has harmonic frequency sqrt(A)/w and level
`E_well = -A + sqrt(A)/(2w) - 3/(32 w^2)`. Its 0 -> 1 frequency is roughly
`om = sqrt(A)/w - 3/(8 w^2) + 0.04`. For a small rigid displacement d of a Gaussian density,
D = |d| * n_max with n_max = sqrt(om/pi). Under a tilt F lasting T = m dt the harmonic
displacement is `-(F/om^2)(1 - cos om t)` during the pulse and
`-(F/om^2)(cos om(t-T) - cos om t)` after it.

**D1. Single wells, tilts** (harmonic model, validation families): D at frame 1 is 1.7e-5 to
3.7e-5 (median 2.9e-5). S(1) is 2.2e-3 to 4.9e-3 (median 3.9e-3). S(4), S(8), S(16) and S(32) have
medians 1.3e-2, 1.4e-2, 1.5e-2 and 1.5e-2, with S(32) between 4.0e-3 and 2.5e-2. I expect the
measured class medians within a factor 1.5 of these (70%) and within a factor 2.5 (90%). The
0 -> 1 frequency is 1.0 to 1.3 a.u., so 32 a.u. holds five to seven periods.

**D2. Symmetric double wells, tilts.** A tilt biases the wells by 2 F c, and the pulse leaves a
relative phase 2 F c m dt between them: 0.045 to 0.37 rad on validation (median 0.19). After the
pulse charge moves between the wells with amplitude about half the sine of that phase, at the
tunnel frequency, which varies from family to family by more than a factor ten (barrier top minus
level from about 0 to 1.1 hartree on validation). So S(16) and S(32) of tilts are larger than in
single wells at the class median, by a factor 1.5 to 10 (70%), and S keeps growing from H = 8 to
H = 32 in the families with high barriers, unlike single wells where it saturates by H = 4.

**D3. W is the weakest long-horizon drive in single and symmetric families.** W = 0.04 v0 keeps the
parity of a symmetric potential, so it moves no charge between symmetric wells and excites only
breathing, at about twice the 0 -> 1 frequency. S_W(32) is below S_T(32) in at least 70% of single
and symmetric validation families, typically by a factor 2 to 10. At H = 1 the two are comparable.

**D4. L on an asymmetric family whose left well is deeper is a very weak drive.** The bump of L
sits at cR + 0.5, in the right well. With `eps = E_well(right) - E_well(left) > 0.1` hartree the
ground state sits in the left well and little density is under the bump. Validation families with
eps > 0.1: V1A008, V1A065, V1A066, V1A075 (4 of 12; training 21 of 56). For these I expect
S_L(H) below one tenth of the same family's S_T+(H) at every horizon (75% each, at least 3 of the
4), and S_L(32) between 1e-6 and 1e-3. For the six with eps < -0.1 (V1A001, V1A006, V1A007,
V1A029, V1A052, V1A073) L acts on the occupied well and S_L is ordinary. V1A022 and V1A049 are
near resonance (|eps| < 0.05) and I make no call.

**D5. Sampler facts from the table.** m takes the values 8, 12, ..., 40. Over training and
validation 23 families have m = 8 (20 training, 3 validation). For T, L and W a switch occurs only
at s = m, so the group "approaching a switch" (k >= 7, k < s <= k+8) has the starts
max(7, m-8)..m-1: one start (k = 7) when m = 8, five when m = 12, eight when m >= 16. The 16
draws of that group are therefore 16 copies of one pair for 20 training families and four of their
six driven trajectories (T+, T-, L and W). B has switches at m, q and q + m and is not affected in the same way.
Logged repeat rates should show this.

## 7. Expectations about the model

**M1. An untrained network.** With the default initialisation of a linear readout (uniform within
1/sqrt(256)) acting on a LayerNorm output of unit RMS, each scaled output has standard deviation
about 0.58, whatever the input, so the rollout neither decays nor diverges: it is noise of fixed
size. Then E is about (dx/2) * 128 * 0.80 * 0.58 * s_y = 5.9 s_y at every frame, where s_y is the
response RMS scale (I estimate 5e-3 bohr^-1, within 2e-3 to 1.2e-2, dominated by charge transfer
in double wells), so E is about 0.03 (0.01 to 0.07) and is the same at every horizon. R = E/S is
then far above 1 and falls with H, because S grows with H:
- median R(1) between 2 and 40, median R(32) between 0.8 and 12, score between 1.5 and 25 (70%);
- score above 1 (90%), and R(1) the largest of the five medians (85%).
The opposite ordering to a trained model is the signature. If the readout is initialised to zero
the untrained network is a frozen predictor and scores exactly 1.0 at every horizon. A smaller
initial readout scale lowers E in proportion.

**M2. A network that learned only to copy.** From rest it copies zeros: it is the frozen predictor,
R = 1 at every horizon and a score of 1 (exactly for an exact copy, 1 plus accumulated noise for a
learned one). Linear extrapolation from rest also stays at n0 and scores 1. So a score below 1 is
evidence that the model responds to u, and a score near 1 with a good exact-history step error is
the specific failure "predicts from the history and ignores the drive". The value 1 is a fixed
point of comparison that needs no baseline run.

**M3. Which horizon is hardest.** For a trained model the median R is largest at H = 32 (70%):
640 autonomous calls accumulate phase error over five to seven oscillation periods, and S has
saturated in single wells. The short end is the second risk: at H = 1 the true response is small
(S(1) about 4e-3, D at frame 1 about 3e-5, a response per point near 2e-5 bohr^-1, under 1% of s_y), so an absolute error that
is harmless later is a large fraction of S. The goal R(1) < 0.05 needs a mean D error under 2e-4,
a mean absolute error per point near 1.5e-5 or 0.3% of s_y. I give 35% to R(1) > R(4) at the
selected checkpoint, and I expect the goal most likely to be missed to be H = 32 (50%), then
H = 1 (30%), then one of the others (20%).

**M4. The family mean is fragile to its weakest drive.** A trained model has an absolute noise
level, visible as its E on Z trajectories. On a driven case with a very small S the ratio is about
E_Z / S and can be far above 1 while the other five drives are fine, and the arithmetic mean over
six drives then follows that one drive. I expect this for L on the four validation families of D4:
R_L the largest of the six R in each (75% each), and above 1 at H = 32 in at least two of the four
(60%). If the floor does not remove such cases, the "resolved" rule does not protect the mean from
them. This is a property of the definition, flagged for Athena, not a fault of an implementation.

**M5. Hardest class**, by the class median of the family means at H = 32: asymmetric 55%,
symmetric 30%, single 15%. Asymmetric families span six well parameters with the same 56 training
families, their dynamics depend on a detuning that ranges from below 0.05 to 0.4 hartree, and
they carry the weak-L cases of M4. Symmetric families have the slow tunnel mode, whose frequency
is exponentially sensitive to the barrier and must be inferred from v0. The worst single family is
asymmetric or symmetric (80%).

**M6. Hardest drive**, by the median over validation families of R(32) per drive: L or W (75%),
split as W 40% and L 35%; B 15%; T 10%. L and W each supply one sixth of the driven training
windows against four sixths for tilts, each comes with one sign only, and they have the smallest
S. B is harder than T only at H = 16 and 32, where every reversal has happened (q + m <= 276);
at H = 1 and 4 it is identical to T (P6).

**M7. Consistency, lambda = 0.1 against 0.** I expect a small effect: |difference| below 15% of
the score (65%), with help slightly more likely than harm (55 to 45) and, if present, at H = 16
and 32. Reason: in scaled units the overlap is the mean square of (error of A) - (error of B) on
seven shared frames, which is at most twice the sum of the two fit errors there, so lambda = 0.1
adds at most 40% to the weight of one error component that the fit already penalises. The control
keeps both calls and the gradient through A1, so the training on its own forecast, which I expect
to matter most for rollout, is common to both arms.

What counts as no evidence either way from one run each. Three yardsticks, all available from the
two runs alone: (a) the scatter of the selection score over the five validated checkpoints nearest
each run's best; (b) the mirror replicate of P14, the model's |R(T+) - R(T-)| in symmetric
families; (c) the sign of the difference at matched update counts over the last third of training.
The comparison is no evidence if any of these holds: the difference of the two scores is under
twice (a); the horizon medians do not move the same way at four of five horizons at least; the
sign under (c) changes; fewer than 25 of the 36 families move the same way (two-sided sign test
near 0.03); the per-family differences are no larger than (b). If none holds, the result is
suggestive for this seed and no more: a paired test over families shows that two checkpoints
differ, not that lambda caused it, because one seed gives no estimate of the run-to-run spread.

## 8. Ways a leak could produce a good score, and the test that exposes each

| # | Leak | Why it helps | Test |
| --- | --- | --- | --- |
| L1 | Rollout fed solver frames after the start (teacher forcing, or a warm start from eight exact frames) | Errors never accumulate | P5 on the rollout: overwrite solver frames 1..640 with NaN, predictions unchanged. The rollout entry point should take n0, v0 and u only. |
| L2 | Call B reads y[k+1] in place of A1 | Training looks better, rollout is untrained on its own output | P5 on the pair, and P7. |
| L3 | History window shifted by one, so the newest row is y[k+1] | The first forecast is a copy of its target | P5; a stub trajectory whose frame j holds the constant j, reading back which frames enter. |
| L4 | "n0" taken from a later frame, a time average or the solver's frame at the window start | Reconstruction carries future or exact density | P1 with a late window; n0 equal to stored frame 0 bitwise. |
| L5 | Predicted array aliases the solver array, or non-finite and missing frames are filled from the solver | E is zero where the model failed | My independent score on the saved arrays. E(H) below 1e-7 on a driven case, or any frame after 0 bitwise equal to the solver, is not reachable by a learned FP32 model and is a leak. |
| L6 | Non-finite trajectories or a whole family dropped by a NaN-skipping mean or median | The worst cases vanish | NaN invalidates; counts of resolved, unresolved and undriven cases sum to 252 at each horizon; 36 families named at each horizon. |
| L7 | Clipping negative density or renormalising before scoring | Lowers E without better physics | Score from the raw saved arrays; compare with the reported score; integrated negative mass reported. |
| L8 | Selection, early stopping or the choice of defaults made on test families | The reported test score is optimistic | The family list of every validation call equals the 36 validation IDs of the table; a log of every archive opened during training and validation holds no test trajectory (a wrapper around the loader, tested with synthetic data). |
| L9 | Scales (s_y, s_u, s_v0) fitted on all 240 families | Small, but a test-split read | Recompute the three RMS values from training crops only and compare with the checkpoint to FP32 precision. |
| L10 | Validation trajectories in the training sampler | Validation becomes a training score | The recorded sample indices map to training trajectories only; 168 families and 784 pairs each per epoch. |
| L11 | Horizon h reads a later drive row | No physical information, but the invariance the brief requires fails and a reversal can be anticipated | P3 for all seven rows; P6 at k = q-1. |
| L12 | Multi-horizon outputs used to skip ahead in the rollout | Fewer feedback steps than "autonomous for 640 calls" | Count the calls (640); P4: the score must not move when the conditioning weights are re-drawn. |
| L13 | The score is computed on training families | Every arithmetic check passes | Family IDs passed to the scorer against the table. |
| L14 | Family ID, drive label or absolute time reaches the tokens | The model can look up a memorised trajectory | Token width 28 with the fields of the brief; two windows of one trajectory with equal histories give equal outputs. |

A sign that should prompt a search even with every test green: validation R not worse than
training R, a selected score that is better at H = 32 than at H = 8, or E on a driven case below
the model's own E on Z.

## 9. Which check can see which error

| Error | Frozen = 1 | Perfect = 0 | Offset, hand E | Hand ratio case | NaN and counts | Independent score | Poison tests |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Frame 0 included | no | no | no (offset also at frame 0) | yes | no | yes | no |
| Endpoint dropped | no | no | no | yes | no | yes | no |
| Factor in D (dx for dx/2) | no | no | yes | no | only through the resolved rule | absolute scores only | no |
| Mean of per-frame ratios | no | no | no | yes | no | yes | no |
| Ratio of sums over drives | no | no | no | yes | no | yes | no |
| Median over trajectories | no | no | no | yes | no | yes | no |
| Renormalised prediction | yes, if the frozen density has lost norm | no | yes | no | no | yes | no |
| Wrong crop shared by both arrays | no | no | no | no | no | no | no |
| Teacher-forced rollout | no | no | no | no | no | no | yes |
| NaN skipped | no | no | no | no | yes | yes | no |

Errors that every check in that table would miss, and the guard I propose: a crop shifted the same
way in the prediction and the solver (compare the cropped n0 with columns 140..267 of the stored
frame 0, and check x[140] = -x[267]); a score computed on the wrong split (L13); a model's drift on
Z, which the selection score does not contain at all and which must be read from the absolute
table; and a convention shared by my score and the implementation's because both read the same
brief (the open readings of section 1 are listed so that Athena can rule on them).
