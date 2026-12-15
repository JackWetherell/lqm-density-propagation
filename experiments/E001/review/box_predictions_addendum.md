# E001 box study · addendum to the reviewer's predictions (protocol Revision 2)

Written by `claude-numerics` before any computation on the certifier box `g808`, from the lead's
summary of Revision 2 in the task (the revised file is not in my worktree). Hand derivations only.
`box_predictions.md` is not edited; this file adds to it and is frozen by its own commit.

**What I knew when writing.** No result of the study. From part 1: the round-off floors of my own
route (frame-0 and undriven distances between boxes below 1e-13, no departure before the causal
frames, flux continuity to 2e-5), and one response size seen in a log tail (the largest distance of
a driven density from its own frame 0 in one two-electron case, of order 0.05). I have **not** read
my own pairwise distances, crossings, escaped masses or the comparison of `g408` with my 1008-point
box; they sit unread in scratch. The lead told me only that my finding on the certificate was
accepted.

Symbols as before. R is the reference `g408`, C the certifier `g808` (808 points, walls ±80.9,
end samples ±80.7), a a candidate, U an unbounded lattice.
`ρ_a(t) = dx Σ_{i in a} |n_R − n_C| / (2N)` is the restricted distance and `2ρ_a` the certificate
bound. Offsets in C: 200 (g408), 300 (g208), 320 (wide), 340 (nom).

## A0. Coverage rule for `g808`, fixed before computing

- `1e` on `g808`: all six cases (three sentinels, Z and B+).
- `2e` on `g808`: B+ only, added in the order **A3, D3, S3** while the projected single-thread time
  to recompute all of `CASES` stays at or below 270 s. Projection: the 106 s measured for the 48
  existing cases, plus the six `1e` cases, plus k times one `2e` trajectory, the last two from a
  timing sample of A3 on `g808` (ground state plus 40 intervals).
- Why that order, decided without results: A3 has no mirror symmetry, so it is the one case in
  which a reflected grid or a swapped wall cannot hide; D3 is predicted to emit as much as A3; S3
  is predicted to emit least (P6.1).
- The code path of the 48 frozen cases is not touched. Only the tables grow.

## A1. Is `|D_aR − D_aC| ≤ 2ρ_a` true?

Yes. Split both distances into the grid of a and the rest.

- Inside: `| Σ_a |n_a − n_R| − Σ_a |n_a − n_C| | ≤ Σ_a |n_R − n_C|`.
- Outside: `ext(n_a)` is zero there, so each distance holds the mass outside a, which is the total
  minus the mass inside. The difference is `(N_R − N_C) + Σ_a (n_C − n_R)`.

So `|D_aR − D_aC| ≤ ρ_a + |dx Σ_a (n_R − n_C)|/(2N) + |N_R − N_C|/(2N) ≤ 2ρ_a + |N_R − N_C|/(2N)`.

- PA1.1 The inequality holds at every frame, for every candidate, sector and drive.
- PA1.2 **Conditions.** None on the physics: like the other two relations it is true for any
  arrays. Number conservation enters only as the slack `|N_R − N_C|/(2N)`, expected below 1e-12
  and below 1e-8 by the output check. A density that is negative somewhere outside a adds twice
  its negative mass over 2N; zero for sums of squared moduli. Allow in addition 1e-12 relative.
- PA1.3 It is this fact that makes it usable: the bound is a rigorous ceiling on what the
  reference's error **inside a** can do to the distance, and it does not depend on where the mass
  outside a sits. It is the first step of my part-1 derivation with the surface at the wall of a.
- PA1.4 The factor 2 is not attained in practice. The middle expression is the sharp form. Once
  the returned wave interferes with the bound density, the net mass change inside a is far smaller
  than the L1 change, so `|D_aR − D_aC|/(2ρ_a)` should be 0.1 to 0.6, and at most 1.
- PA1.5 Exact ordering at every frame: `ρ_nom ≤ ρ_wide ≤ ρ_g208` (nested sums of non-negative
  terms).

## A2. Is a tenth of the level a sound margin?

For the **level**, yes. While `2ρ_a ≤ ℓ/10`, the distance to the certifier is within ±10 % of the
distance to the reference, so a crossing of ℓ read from R means the distance to C lies between
0.9ℓ and 1.1ℓ. Thresholds: `ρ_a ≤ 5e-6` for 1e-4 and `ρ_a ≤ 5e-8` for 1e-6.

Three limits that the margin does not cover:

1. **A crossing time is not a level.** Ten percent in D is a shift of `0.1/(d ln D/dt)`. Where D
   grows steadily (about one e-fold per a.u. at a first arrival) that is 0.1 to 0.3 a.u., two to
   six frames. Where D oscillates about the level, the first crossing can move by an oscillation
   period, 0.5 to 2 a.u. The adequate duration should be quoted as a bracket: the first times the
   distance to R exceeds 0.9ℓ and 1.1ℓ.
2. **It certifies R against C, not against U.** What is needed is `ρ_a` between R and U, at most
   `ρ_a(R,C) + ρ_a(C,U)`. The margin is sound only while the certifier's own error inside a is far
   below `ℓ/20`. See A3.
3. **C is a better reference than R wherever both exist.** The distance of a candidate to C is
   available directly, and C is free of its walls about 16 a.u. longer than R. The detour through
   R keeps the registered reference but gains nothing in accuracy.

- PA2.1 The margin is adequate for the level at both 1e-6 and 1e-4. The adequate duration carries
  an uncertainty of 2 to 6 frames from it, more if D oscillates at the level.

## A3. When can the certifier's own walls be felt inside the candidates?

**Rigorously** (amplitude launched within 3 bohr of the origin at t ≥ 0, largest lattice group
velocity 5 bohr/a.u., round trip to ±80.9 and back to the wall of a):

| Inside | Round trip (bohr) | Earliest return (a.u.) | Speed needed to be back by 32 a.u. |
| --- | ---: | ---: | ---: |
| ±20.9 (`g208`) | 137.9 | 27.6 | 4.31 |
| ±16.9 (`wide`) | 141.9 | 28.4 | 4.43 |
| ±12.9 (`nom`) | 145.9 | 29.2 | 4.56 |
| the wells | 155.8 | 31.2 | 4.87 |

Less about 0.5 a.u. for the Airy tail of the lattice front. So **the certifier is not
kinematically protected for the last 4.4 a.u. (g208), 3.6 a.u. (wide) and 2.8 a.u. (nom) of the
run.** A kinematic guarantee to 32 a.u. inside ±20.9 needs walls near ±92.

**Realistically.** Returning within the run takes components faster than 4.3 bohr/a.u., that is
lattice energies above 12 Ha. The pulse reaches them only through the spectral tail of a smooth
ground state. My part-1 estimate of that tail (`exp(−v²/ω)`) puts their mass below 1e-12
electrons, most likely below 1e-15. They cannot reach the wells before 31.2 a.u., so they meet only
the outgoing train, and the effect is linear in mass, not a square root.

- PA3.1 The certifier's own error inside every candidate, as a restricted distance against an
  unbounded lattice: at round-off until 27 a.u.; below 1e-8 at 32 a.u., expected below 1e-10. That
  is 500 times under the 5e-6 needed at the 1e-4 level. In `1e` I can measure it against my
  1008-point box.
- PA3.2 Population within 1 bohr of the certifier's walls: at round-off (below 1e-25) until 15.4
  a.u.; above 1e-15 from 17 to 24 a.u.; largest at the last frames, 1e-11 to 1e-6 (`1e`) and 1e-10
  to 1e-5 (`2e`). Not small.
- PA3.3 Largest mass beyond ±60.9 in the certifier: at round-off until 11.6 a.u.; 3e-9 to 1e-5
  (`1e`), 5e-8 to 2e-4 (`2e`), still rising at 32 a.u.

**What the two supporting measurements can and cannot show.**

- Both are ceilings on what **could** have been reflected. Everything reflected has first been
  beyond ±60.9 and then within a bohr of the wall.
- They can prove the certifier clean only if they are tiny: by the square-root bound of part 1 the
  restricted distance is at most `sqrt(M/N)`, so 5e-6 needs `M ≤ 2.5e-11·N` and 5e-8 needs
  `M ≤ 2.5e-15·N`. By PA3.2 and PA3.3 they will be three to six orders above that.
- They cannot show that what was reflected came back. Both are dominated by components of 1.8 to
  3 bohr/a.u., which reach the far region but cannot return inside the candidates by 32 a.u. So a
  large value does **not** mean the certifier is spoiled, and as defined (largest over the run)
  neither number supports the claim.
- The measurement that does support it uses the same radius at one time: **the mass of the
  certifier beyond ±60.9 at t = 15 a.u.** Nothing has been reflected by then (15.4 a.u.), and
  everything able to be back inside ±20.9 by 32 a.u. is beyond ±62 at that moment. So that mass,
  M₁₅, bounds the mass that can return, and `sqrt(M₁₅/N)` bounds the certifier's restricted error.
  The second pulse cannot contribute: it would need more than 5 bohr/a.u.
- PA3.4 M₁₅ is 1e-17 to 1e-9 electrons, best guess 1e-13: below 2.5e-11·N with probability 0.8, so
  it certifies the certifier at the 1e-4 level but not at 1e-6. The kinematic window covers 1e-6,
  whose certificate has lapsed long before 27 a.u. (A4).

## A4. Size of the certificate bound against time

The bound is the reference's error inside a. The reference's reflection re-enters a no earlier
than 13.2 (nom), 12.4 (wide), 11.6 a.u. (g208), and reaches the wells no earlier than 15.2 a.u.

| Time | `2ρ_a`, all candidates | What sets it |
| --- | --- | --- |
| Frame 0, and Z at every frame | 1e-14 to 1e-11, at most 2e-9; mine below 1e-12 | solver noise |
| Until 11.6 / 12.4 / 13.2 a.u. | the same floor, no growth above 1e-10 | causality |
| Then until about 16 a.u. | 1e-10 to 1e-7, g208 > wide > nom | returned wave on the outgoing train, linear in mass |
| First above 1e-7 (1e-6 lapses) | 14 to 20 a.u. | returned wave reaches the wells; square root |
| First above 1e-5 (1e-4 lapses) | 19 to 30 a.u., never for the weakest emitter (S3 `1e`, probability 0.3) | components of 2.5 to 4 bohr/a.u. |
| At 32 a.u. | 1e-6 to 3e-3; guess 5e-5 (S3 `1e`), 3e-4 (D3, A3, and `2e`) | `c·sqrt(M/N)`, c 0.1 to 1 |

- PA4.1 Once the returned wave is in the wells the three candidates share the dominant term, so
  `ρ_g208/ρ_nom ≤ 1.5` from about 20 a.u. Earlier the ratio is large, and g208 lapses up to 1.5
  a.u. before nom.
- PA4.2 The reference is not certified to 32 a.u. at 1e-4 for at least one of the six systems
  (probability 0.8), and for none at 1e-6.
- PA4.3 The bound is larger in `2e` than in `1e` for the same family, and larger for D3 and A3
  than for S3 (same ordering as the escaped mass, P6.1). Confidence 0.6.
- PA4.4 First time a pair exceeds 1e-10: 2.5 to 5 a.u. (nom), 3.3 to 6.5 (wide), 4.2 to 8 (g208),
  the same for every larger partner (R4). It means nothing for a pair whose frame-0 distance is
  already above 1e-10, which the admission limits allow (up to 1e-9). Record `D − D[0]`, or say so.

## A5. Wrong or missing in Revision 2, as summarised to me

1. The supporting measurements for the certifier do not support it as defined (A3). Use the mass
   beyond ±60.9 at 15 a.u. with the square-root bound, state the kinematic window (27.6, 28.4, 29.2
   a.u.), and say what holds the certifier up after it.
2. The inequality is unconditional, with slack `|N_R − N_C|/(2N)`. "For densities that conserve
   number" should name that slack.
3. The margin fixes a level, not a time. Report the bracket of A2.
4. The certifier could simply be the reference (A2, item 3). A question for Jack.
5. The 1e-10 record needs a rule for pairs that start above it (PA4.4).
6. My independent route covers `2e` on `g808` only for the B+ cases the rule of A0 admits. A fault
   confined to an uncovered `2e` certifier run is seen by no independent density.
