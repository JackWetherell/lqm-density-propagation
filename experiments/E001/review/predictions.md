# E001a calibration · predictions frozen before any computation or result

Author: `claude-numerics` (independent numerical reviewer). Written by hand from
`experiments/E001/brief.md` (Revision 1, SHA-256
`c6423f6f17973c915ec850af63e4773f7b006e666056a907f30a3af57d620fca`) and the file contract
`experiments/E001/schema.py`, at base commit `9c06eb0`. Nothing was computed for this file: every
number below is a hand estimate with a range, or an exact statement. The commit that adds this file
is the freeze. It is not edited afterwards and is scored in a separate file.

What I had read when writing: my definition, `.claude/subagents.md`, the brief, `schema.py`, the task
message, and my own notebook (methods only). Not opened: `STATE.md`, the mailbox, any implementation,
any run, any test file, `synthetic.py`, `experiments/E000/`.

Symbols. N electrons (1 or 2), G interior points, spacing dx, K intervals of length dt, frames
k = 0…K at t[k] = k·dt. F is the tilt slope in Ha/bohr (±0.05). `fa` and `la` are the first and last
active intervals of a pulse (0 and 19, or 5 and 24). T is the lattice kinetic matrix, X = Σᵢ xᵢ the
dipole operator, W the pair interaction, H0 = Σᵢ(Tᵢ + v0(xᵢ)) + W.

## 1. Units, discretisation and indexing I expect

| Item | Expectation |
| --- | --- |
| Units | Hartree atomic units. x in bohr, t in a.u., v0 and u in Ha, n in bohr⁻¹ (spin-summed, integrates to N), X in bohr, X2 in bohr², energies in Ha, j_link in a.u.⁻¹, D dimensionless. |
| `nom` grid | G = 128, dx = 0.2, x[i] = (i − 63.5)·0.2, ends ±12.7, walls ±12.9. No grid point at x = 0. 64 points each side. |
| `red` grid | G = 32, dx = 25.8/33 ≈ 0.78182, x[i] = (i − 15.5)·dx, ends ≈ ±12.118, same walls. |
| Kinetic matrix | Tridiagonal, diagonal 1/dx², neighbours −1/(2dx²), truncated at the ends (ψ = 0 at the wall points). Spectrum inside (0, 2/dx²): (0, 50) Ha on `nom`, (0, 3.27) Ha on `red`. |
| Two electrons | Product grid, ψ[i, j], H = T⊗1 + 1⊗T + diag(v(xᵢ) + v(xⱼ) + 1/(1 + abs(xᵢ − xⱼ))). The interaction is 1 Ha on the diagonal i = j. |
| Norm | 1e: dx Σ abs(ψᵢ)² = 1. 2e: dx² Σ abs(ψᵢⱼ)² = 1. |
| Density | 1e: nᵢ = abs(ψᵢ)². 2e: nᵢ = dx Σⱼ (abs(ψᵢⱼ)² + abs(ψⱼᵢ)²). dx Σ n = N. No renormalisation. |
| Static potential | v0(x) = −2[g(x, −1.5, 1.1) + g(x, +1.5, 1.1)], g = exp(−(x − c)²/(2w²)). Even in x. v0(0) ≈ −1.578, minima ≈ −2.05 near ±1.45. |
| Time | dt = 0.05, t[k] = k·0.05. `nom` and `red`: K = 640, 641 frames. `k40`: K = 40, 41 frames. |
| Drive indexing | Row u[k] acts on [t[k], t[k+1]) and is constant there. Frame k+1 is the first that can feel u[k]. |
| `T±` | u[k] = ±0.05·x for k = 0…19, zero for k = 20…639. Last driven interval ends at frame 20, t = 1. |
| `T+U` | u[k] = +0.05·x + 0.1 for k = 0…19, zero after. Per electron, so the total shift is 0.1·N Ha. |
| `D+` | u[k] = +0.05·x for k = 5…24, zero for k = 0…4 and 25…39. |
| Shapes | `nom`: x (128,), t (641,), u (640, 128), n (641, 128). `red`: (32,), (641,), (640, 32), (641, 32). `k40`: (128,), (41,), (40, 128), (41, 128). |

Because every drive is piecewise constant, the exact propagator is a product of exponentials of
constant Hamiltonians. There is no time-ordering error. Any route that evaluates each exponential to
round-off must agree with any other to round-off, whatever its internal substeps. A route that uses a
finite-order integrator in dt (Crank–Nicolson, Runge–Kutta at the interval length) would differ at
order (ω dt)² of the response, roughly 10⁻⁵ to 10⁻⁴ in D, and would fail the 10⁻⁶ bound.

## 2. Exact structure

**Ground state.** T has non-positive off-diagonal elements and the potential and interaction are
diagonal, so H0 on either grid is an irreducible matrix with non-positive off-diagonals. By
Perron–Frobenius its lowest eigenvector is unique and can be chosen strictly positive. It is
therefore invariant under every symmetry of H0: even under reflection for this anchor, and for two
electrons symmetric under exchange (the singlet). No projection is needed to obtain it. Conversely a
strictly positive eigenvector is the ground state. A sign change, an odd component or an
antisymmetric component is a bug or an excited state.

**Symmetries and exact relations between cases** (R is reflection i → G−1−i).

1. `Z`: every frame equals frame 0. n is even. X = 0, N_left = N/2, j_link = 0.
2. `T−` is the mirror image of `T+`: n₋[k, i] = n₊[k, G−1−i]. Also X₋ = −X₊, X2₋ = X2₊,
   N_left₋ = N − N_left₊, equal E_kin, E_int, P_same, and j₋[k, l] = −j₊[k, G−2−l]. The grid, v0 and
   the tilt are exactly reflection-symmetric in floating point, so the residual is algorithmic
   round-off only.
3. `T+U` equals `T+` in every observable. The constant adds a global phase exp(−i·0.1·N·dt) per
   active interval and nothing else.
4. `D+` is `T+` delayed by five frames: n_D[k] = n_Z[0] for k ≤ 5 and n_D[k] = n_T+[k − 5] for
   5 ≤ k ≤ 40. This is exact because the ground state only acquires a phase before the pulse. It
   needs no reference.
5. Within the first constant segment, n(t) is even in t about the switch-on (real H, real start).
   So odd time derivatives of every density functional vanish at switch-on. Not testable from stored
   frames, but it is why the short-time law below has no t³ term.
6. Reversing the propagation direction (exp(+iH dt), or a globally conjugated state) leaves every
   density unchanged for a real start and real H. Only the current changes sign.
7. Zero interaction: the 2e density is exactly twice the 1e density (the derived control).

**Conserved quantities.** Norm at every frame. On any run of intervals with the same u, the
expectation of that constant Hamiltonian. In `Z`, everything.

## 3. Initial tilt response from the lattice double commutator

For one coordinate, with x diagonal: [T, x]ᵢⱼ = Tᵢⱼ (xⱼ − xᵢ), which is −1/(2dx) on the upper
neighbour and +1/(2dx) on the lower. So [T, x] = −∂c, minus the centred difference, and
i[T, x] is the lattice momentum. Then [x, [T, x]]ᵢⱼ = −Tᵢⱼ (xᵢ − xⱼ)², which is +1/2 on both
neighbours and zero on the diagonal. Since T = (1 − S)/dx² with S the matrix with 1/2 on both
neighbours,

    [x, [T, x]] = 1 − dx² T        (continuum limit: 1).

For N electrons the cross terms vanish and v0, u and W commute with X, so
[X, [H, X]] = Σᵢ (1 − dx² Tᵢ), with expectation N − dx²·E_kin.

Take the field switched on at t_on with H = H0 + F·X and the state an eigenstate of H0 just before.
Then, with τ = t − t_on,

- X′(t_on) = i⟨[H0, X]⟩ = 0, an expectation of a commutator with H0 in its eigenstate.
- X″(t_on⁺) = −⟨[H, [H0, X]]⟩ = −F ⟨[X, [T, X]]⟩ = **−F (N − dx² E_kin(t_on))**.
- X‴(t_on) = 0 by item 5 above.
- X⁗(t_on) = F·Q + F³ dx² (N − dx² E_kin), with Q = ⟨[X, [H0, [H0, [T, X]]]]⟩. In the continuum
  Q = ∫ n0 v0″ dx = N Ω², and the interaction drops out by Newton's third law. The F³ term is the
  lattice Bloch correction, of relative size F² dx² τ²/12 < 10⁻⁵. Terms from [T, [T, X]] live on
  the two wall-adjacent points only and are below 10⁻¹⁰.

**Prediction.** With M = N − dx² E_kin(t_on) (unnormalised form: N·norm2 − dx² E_kin),

    X(t_on + τ) − X(t_on) = −F M τ²/2 + F Q τ⁴/24 + O(τ⁶)
                          = −(F M τ²/2) [1 − Ω_L² τ²/12 + …],   Ω_L² = Q/M.

- **Sign.** Opposite to F: `T+` and `D+` move the density to negative x, `T−` to positive x.
  This holds strictly for every frame of the active segment, fa < k ≤ la + 1, and not only at
  first: the field-free energy cannot fall below its ground value, and by section 4 its change is
  −F·[X(t) − X(t_on)] ≥ 0. After the pulse X oscillates and may change sign.
- **Leading magnitude, first driven frame (τ = dt).** abs(X[fa+1] − X[fa]) = abs(F)·M·dt²/2,
  with a relative correction Ω_L² dt²/12 that I bound by 10⁻⁴ (hand range of Ω_L² is −0.2 to
  +0.5 Ha/bohr²; my Gaussian estimate is ≈ +0.1). Two intervals give four times this, to the same
  accuracy.
- **Both sectors.** The same formula with N = 1 and N = 2. M is computable three independent
  ways: from the candidate's stored E_kin[fa] and norm2[fa], from my own ground state, and Q from
  either n0 and v0 (continuum form, second difference of v0) or the exact lattice commutator in RAM.

| Case | E_kin(0) hand range (Ha) | M | X[1] − X[0] for F = +0.05 (bohr) |
| --- | --- | --- | --- |
| 1e `nom` | 0.08 to 0.15 | 0.994 to 0.997 | −6.21·10⁻⁵ to −6.23·10⁻⁵ |
| 2e `nom` | 0.15 to 0.35 | 1.986 to 1.994 | −1.241·10⁻⁴ to −1.246·10⁻⁴ |
| 1e `red` (dx² ≈ 0.611) | 0.07 to 0.15 | 0.91 to 0.96 | −5.7·10⁻⁵ to −6.0·10⁻⁵ |
| 2e `red` | 0.14 to 0.35 | 1.79 to 1.91 | −1.12·10⁻⁴ to −1.19·10⁻⁴ |

The `red` grid makes the lattice term visible: the initial curvature there is 4 to 10 percent below
the continuum value −N·F. A candidate that shows the continuum value on `red` is not using the
three-point stencil. The ratio X_2e[fa+1]/X_1e[fa+1] equals M₂/M₁, which is 2 within 0.5 percent on
`nom`: the interaction does not enter the first step.

At the end of the pulse (τ = 1): X[la+1] − X[fa] = −(F M/2)(1 − Ω_L²/12), in the range −0.0238 to
−0.0254 bohr for 1e `nom` and −0.0476 to −0.0507 for 2e `nom`, for F = +0.05.

## 4. Work-energy relation on a constant tilt segment

On frames a…b spanning intervals with the same slope F_seg (and any spatial constant c), the
propagator of each interval commutes with H = H0 + F_seg X + c N, so ⟨H⟩ is constant and

    E0(k) − E0(a) = −F_seg [X(k) − X(a)]      for every frame a ≤ k ≤ b,

where E0 = ⟨H0⟩ is the field-free energy. This is exact on the lattice for an exact
piecewise-constant propagator. It carries no dx or dt discretisation error. It also holds for an
unnormalised state as long as the norm is constant, so it applies to the raw stored diagnostics:

    E0[k] = E_kin[k] + E_int[k] + dx Σᵢ v0[i] n[k, i],     X[k] as stored (= dx Σᵢ x[i] n[k, i]).

Segments: (0…fa, slope 0), (fa…la+1, slope F), (la+1…K, slope 0). The uniform term of `T+U`
contributes c·N·norm2, a constant, and drops out.

- Residual abs(E0[k] − E0[a] + F_seg (X[k] − X[a])): expected 10⁻¹³ to 10⁻¹⁰ Ha, set by the
  accuracy of the exponential and of the stored energies. The signal is ≈ 1.2·10⁻³ Ha (1e) and
  ≈ 2.5·10⁻³ Ha (2e), so the relative residual should be below 10⁻⁶. A residual near 10⁻⁵ Ha or
  above means an inexact propagator, a misindexed drive, or inconsistent energy diagnostics.
- Size and sign: E0[la+1] − E0[fa] = −F ΔX = +F² M/2·(1 − Ω_L²/12) > 0. Range
  1.19·10⁻³ to 1.27·10⁻³ Ha for 1e `nom`, 2.38·10⁻³ to 2.54·10⁻³ Ha for 2e `nom`. Same for both
  signs of F.
- After the pulse E0 is constant to the same residual. Before a delayed pulse it is constant too.
- A drive applied on the wrong intervals breaks the relation on the segment boundaries as defined
  from the stored u, by about F² M dt·τ ≈ 10⁻⁴ Ha for a one-interval shift. So this relation is a
  reference-free timing check with a margin of about six orders.
- It tests only the sum E_kin + E_int. A compensating error between the two is invisible to it.

## 5. Locating the pulse edges from the first moment

Stored quantities only. Let a[k] = (X[k+1] − 2X[k] + X[k−1])/dt², with X[−1] = X[0] (stationary
past). a[k] is the triangle-weighted mean of X″ over the two intervals that meet at frame k. X″ is
the field term −F·M(t) while the field is on, plus a static-force term that is continuous and small
(of order Ω_L² X, at most a few percent of F·M during the pulse).

- **Switch-on.** abs(X[k] − X[0]) is at round-off for k ≤ fa (expected below 10⁻¹⁰ bohr). The first
  departure is at frame **fa + 1**, with the value of section 3: frame 1 for `T±` and `T+U`, frame 6
  for `D+`. a[fa] is half the field term, a[fa+1] the full term.
- **Switch-off.** a[k] ≈ −F M for fa < k ≤ la, half of it at k = la + 1, and only the static-force
  term for k ≥ la + 2. The centred jump J[k] = a[k+1] − a[k−1] has its extremum of sign(−F) at
  k = fa, with value −F·M(1 ± 0.05), and its extremum of sign(+F) at **k = la + 1**, with value
  +F·M(1 ± 0.05): frame 20 for `T±`, frame 25 for `D+`. Everywhere else abs(J) ≈ 2dt·abs(X‴) is at
  least ten times smaller (my bound: below 0.1·abs(F)·M). I budget the X‴ term explicitly because
  leaving it out once made my own prediction miss.
- **Resolution.** Each edge is located to the frame, with no fitting. A drive applied one interval
  late moves both edges by +1 frame (first departure at fa + 2). One interval early moves them by −1
  (first departure at fa, off-edge at la). For a pulse that starts at interval 0, an early shift
  cannot move the on-edge, it shortens the pulse to 19 intervals and moves only the off-edge to
  frame 19. That is why the delayed `D+` diagnostic is needed: both directions are visible there.
- **Reading of "within one frame".** I read the brief's phrase as "at the resolution of one frame",
  that is the edge is found at exactly the predicted frame. If it were read as a tolerance of ±1
  frame, this check could not reject the brief's own one-interval-shift fault.

## 6. Signs and rough sizes

Exact or sum-rule quantities are given in sections 3 and 4. The following are shape-dependent hand
estimates, good to about a factor of two. What sets each is stated.

| Quantity | Estimate | Set by |
| --- | --- | --- |
| 1e ground energy | −1.80 to −1.68 Ha | Gaussian variational bound −1.68, potential minimum −2.05. Level is near the barrier top (−1.58), so one broad hump or a shallow double hump, not two isolated lobes. |
| 1e E_kin | 0.08 to 0.15 Ha | Density width ≈ 1.2 bohr. |
| 2e ground energy | −3.25 to −2.95 Ha | Twice the 1e level plus ⟨W⟩. |
| 2e E_int | 0.25 to 0.45 Ha | Typical separation 1.5 to 3 bohr in 1/(1 + r). |
| Excitation gaps (1e lowest, 2e singlet) | 0.15 to 0.45 Ha | Far above the 10⁻⁴ flag. |
| P_same(0), 2e | 0.2 to 0.45 | Below the uncorrelated 0.5 because of repulsion. |
| Peak of n0 | 0.25 to 0.45 bohr⁻¹ per electron | Width of the hump. |
| n at the end samples | below 10⁻⁸ bohr⁻¹ in every frame | Decay constant ≈ 1.2 to 1.8 bohr⁻¹ over ≈ 10 bohr. Pulse energy ≈ 10⁻³ Ha, no ionisation. |
| Post-pulse dipole amplitude | 0.1 to 0.35 bohr per electron | Impulse F·τ·M ≈ 0.05 divided by the dominant transition frequency. |
| Dipole period | 14 to 42 a.u., so 0.75 to 2.3 periods in 32 a.u. | Lowest dipole-allowed gap. |
| max D(n[k], n[0]) on `T±` | 0.02 to 0.15 | Shift times ∫abs(n′)/(2N). |
| D(n[1], n[0]) on `T±` | 1.5·10⁻⁵ to 4·10⁻⁵ | Rigid shift F M dt²/(2N) ≈ 6.2·10⁻⁵ bohr. Already above the 10⁻⁶ bound at the first driven frame. |
| N_left − N/2 on `T+` | Positive, up to ≈ 0.1·N | Density moves to negative x. |
| X2 change | Even in F, second order, both signs of tilt give the same | Breathing. |
| j_link during `T+` pulse | Negative (flow towards −x) | Force −F on each electron. |

## 7. Round-off floors under each tolerance

| Check | Limit | Floor I expect | What sets the floor |
| --- | --- | --- | --- |
| Particle number, abs(dx Σ n − N) | 10⁻⁸ | 10⁻¹⁴ to 10⁻¹¹ | Unitarity of each exponential times 640 steps, plus the normalisation of the start vector. |
| State norm error | 10⁻⁸ | same | same |
| Minimum density | ≥ −10⁻¹² | ≥ 0 exactly | abs(ψ)² cannot be negative. This check can only fire on post-processing. |
| Stationarity D | 10⁻⁶ | 10⁻¹⁵ to 10⁻⁹, typically 10⁻¹² | Eigenvector error ε of the start state gives D of order ε. An eigen-residual at the admission limit 10⁻⁹ over a gap ≈ 0.2 gives ≈ 10⁻⁸. In my spectral routes it is an identity (phase factors), so it tests only round-off there. |
| Reflection D | 10⁻⁶ | 10⁻¹⁵ to 10⁻⁹, typically 10⁻¹² | Odd-parity contamination of the start state (same ε), and non-symmetric round-off in the exponential. |
| Uniform potential D | 10⁻⁶ | 10⁻¹⁵ to 10⁻¹² | A constant shifts the spectrum by 0.1·N. A Taylor or Chebyshev exponential that centres the spectrum removes it up to rounding. |
| Independent density D, 1e | 10⁻⁶ | 10⁻¹⁴ to 10⁻¹¹ | Two exact-exponential routes from machine-precision ground states. |
| Independent density D, 2e | 10⁻⁶ | 10⁻¹³ to 10⁻⁸, typically 10⁻¹¹ | Candidate eigensolver tolerance (residual/gap), then accumulation over 640 exponentials of norm ≈ 5. |
| My two routes on `red` | (mine) | 10⁻¹⁵ to 10⁻¹¹ | Round-off only. |
| `D+` against delayed `T+` | (mine) | same as stationarity | Phase-only pre-pulse evolution. |
| Work-energy residual | (diagnostic) | 10⁻¹³ to 10⁻¹⁰ Ha | Section 4. |

A measured D between 10⁻⁹ and 10⁻⁶ passes the brief but is above my expected floor and I would
look for its cause (a loose eigensolver tolerance is the first suspect). Rounded tables cannot show
any of these floors. The arrays are needed.

## 8. The five planted faults: effect on each check

"Caught" means a mandatory check of section 3 of the brief fails. Sizes are hand estimates.

| Fault | Every output (number, norm, shape) | Independent density | Stationarity | Reflection | Uniform potential | Timing (array map, first-moment edges) | Writer boundary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Swapped signs (`T+` propagated with −F, or labels exchanged) | Misses | **Catches.** First failure at frame 1 with D ≈ 3·10⁻⁵ to 8·10⁻⁵, maximum ≈ 0.04 to 0.3 | Misses | Misses if both signs are swapped, since the pair is still a mirror pair. Catches only if one member is flipped | Misses if `T+U` carries the same fault | Array map catches only if the stored u is flipped. Edge frames unchanged. The sign of X[fa+1] − X[fa] catches it without a reference | Misses |
| Frozen driven density (n[k] = n[0]) | Misses | **Catches.** First failure at frame 1 (frame 6 for `D+`) with D ≈ 1.5·10⁻⁵ to 4·10⁻⁵, maximum 0.02 to 0.15 | Not applicable. It would pass | Misses if both signs are frozen (n0 is even) | Misses if both are frozen | **Catches**: no departure and no edge in the first moment | Misses |
| One-interval shift, late | Misses | **Catches.** n_cand[k] = n_ref[k−1] exactly. First failure at frame fa + 1 with D ≈ 2·10⁻⁵, maximum ≈ 3·10⁻⁴ to 1.5·10⁻³ (one frame of motion at peak velocity) | Misses | Misses | Misses | **Catches** if edges are required at the exact frame: departure at fa + 2, off-edge at la + 2 | Misses |
| One-interval shift, early (the likely real one: drive rows passed without the leading zero row) | Misses | **Catches.** For `T±` the pulse loses its last interval: frames 0…19 agree, first failure at frame 20 with D ≈ 2·10⁻⁵, later maximum ≈ 10⁻³ to 5·10⁻³ (5 percent of the impulse missing). For `D+`, n_cand[k] = n_ref[k+1], first failure at frame 5 | Misses | Misses | Misses | **Catches** on `D+` (departure at frame 5, off-edge at 24). On `T±` only the off-edge moves (frame 19). The `D+` = delayed `T+` identity of section 2 also breaks | Misses |
| 1 percent norm loss in RAM | **Catches**: number error 0.01·N and norm error 0.01, six orders above the limits | **Catches** with D = 0.005 exactly for a uniform scale (norm² = 0.99), from the frame where it starts | Catches only if the loss starts after frame 0 | Misses if both signs carry it | Misses if both carry it | Misses (edges are scale-free) | Misses |
| Unexpected state field in the payload | Only the key allowlist sees it | Misses | Misses | Misses | Misses | Misses | **Catches**: rejected before the first byte, no file created |

So the independent density comparison does the work for the first three faults, the number and norm
checks for the fourth, and only the writer's allowlist for the fifth. Stationarity, reflection and
the uniform-potential check are blind to all five when the fault is applied consistently, which is
how a real convention error would be applied. For the norm fault, if any path renormalises the
density, the number check and D both pass and only `norm2` (or the in-RAM norm check) can see it.
My own corruptions in part 2 must not contain a state: the "state field" corruption will be a
dummy real array under a forbidden key, not a wavefunction.

## 9. Blind-spot table: which check can see which kind of error

✓ sees it, ✗ cannot by construction, (✓) only in the circumstance named.

| Kind of error | Output checks | Independent D | Stationarity | Reflection | Uniform | Timing | Reference-free guard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sign of the tilt in the propagation | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ (✓ with the sign guard) | Sign of X during the pulse |
| Amplitude of the drive (factor, or per electron against total) | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | First-step sum rule, section 3 |
| Drive misindexed by an interval | ✗ | ✓ | ✗ | ✗ | ✗ | ✓ | Edges, work-energy, `D+` identity |
| Wrong dt in the propagation | ✗ | ✓ | ✗ | ✗ | ✗ | (✓) via first-step magnitude ∝ dt² | First-step sum rule |
| Inexact exponential (finite-order integrator) | (✓) norm drift | ✓ | (✓) | ✗ | (✓) | ✗ | Work-energy residual |
| Wrong stencil or dx | ✗ | ✓ | ✗ | ✗ | ✗ | ✗ | First-step sum rule on `red` |
| Wrong well shape or Gaussian convention | ✗ | ✓ (and the input comparison of v0) | ✗ | ✗ | ✗ | ✗ | None |
| Wrong interaction (2e) | ✗ | ✓ on 2e only | ✗ | ✗ | ✗ | ✗ | None. The first step is blind to W |
| Excited or mixed start state | ✗ | ✓ | ✗ if it is an eigenstate, ✓ if mixed | (✓) if parity is mixed | ✗ | ✗ | Nodeless test, energy inequality |
| Norm loss, raw | ✓ | ✓ | (✓) | ✗ | ✗ | ✗ | norm2 |
| Norm loss hidden by a renormalised density | ✗ on number, ✓ on norm2 only | ✗ | ✗ | ✗ | ✗ | ✗ | norm2 against dx Σ n / N |
| Arrays stored reversed in x | ✗ | ✓ on tilts, ✗ on `Z` | ✗ | ✗ | ✗ | (✓) sign guard | Sign of X |
| Spatial constant in u mishandled | ✗ | ✓ | ✗ | ✗ | ✓ | ✗ | — |
| Extra field in an archive | ✓ (allowlist) | ✗ | ✗ | ✗ | ✗ | ✗ | — |

**Errors that every check of section 3 would miss.**

1. Anything the candidate and my reference share because both follow the brief: the Gaussian
   convention, the interaction form, the meaning of u as a potential energy per electron, the grid
   formula, the interval convention. An error in the brief passes every comparison. The sign of X,
   the first-step sum rule and the work-energy relation are checks against physics, not against the
   brief, and cover the drive sign, amplitude, stencil and indexing. Nothing covers the well shape
   or the interaction form.
2. Spatial discretisation and box size. All checks are same-grid. The brief says so and leaves it
   to the pilot.
3. Reversed time direction or a globally conjugated state: every density is unchanged (section 2,
   item 6). Only `j_link` changes sign. The guard is continuity between `n` and `j_link`,
   (n[k+1, i] − n[k−1, i])/(2dt) ≈ −(j[k, i] − j[k, i−1])/dx to O(dt²), and the brief's
   phase-gradient test of the current sign.
4. Errors in diagnostics that no acceptance check reads: `j_link`, `E_kin`, `E_int`, `P_same`,
   and `X`, `X2`, `N_left` if stored inconsistently with `n`. Guards: recompute X, X2 and N_left
   from n; continuity for j_link; work-energy for E_kin + E_int. `P_same` and the split between
   E_kin and E_int have no guard from stored data and my frozen outputs (x, t, v0, u, n) do not
   cover them.
5. Any fault applied identically to both members of an internal pair (both tilt signs, `T+` and
   `T+U`) when the independent comparison is not run on that case.
6. Anything below 10⁻⁶ in D. A mislabelled static offset in v0, or a spatial constant in the
   stored u, changes no density. Only a direct comparison of the stored inputs sees it.
7. The uniform-potential check passes trivially for a code that strips constants, and stationarity
   passes for any eigenstate. Neither is evidence about the drive.
8. Shared kernels: IEEE arithmetic, NumPy, LAPACK/BLAS from one OpenBLAS build, and one underlying
   model behind both authors. Athena's review is the second author.

## 10. What I will do in part 2 with these predictions

Score each numbered statement above as held, missed or not testable, in a separate file. Evaluate
the reference-free guards on the candidate arrays: sign of X on the active segment, first-step
magnitude against −F M dt²/2 with the candidate's own E_kin and with mine, edges from J[k],
work-energy residual per segment, the `D+` delayed identity, and continuity. Size each corruption so
that one check alone catches it.

## 11. Ambiguities in the brief, noted before computing

1. "First-moment switch within one frame": read as exact at one-frame resolution (section 5).
2. "Segmented propagation": read as one exact exponential per constant-drive interval, grouped
   into runs of identical drive rows where a route can use that.
3. "1% norm loss": I take norm² → 0.99 (D = 0.005). If the amplitude is scaled by 0.99 instead,
   norm² = 0.9801 and D = 0.00995.
4. "Swapped signs": two variants (propagation sign, or exchanged labels with their u arrays). They
   are caught by different checks, see section 8.
5. The uniform-potential case: I take the constant as per electron, added to u on intervals 0…19
   only, with the tilt unchanged.
6. The brief gives no tolerance for comparing the stored inputs x, t, v0, u. The task sets 10⁻¹¹.
7. The reduced-grid formula is stated only through dx and the walls. I take
   x[i] = −12.9 + (i + 1)·dx = (i − 15.5)·dx.
