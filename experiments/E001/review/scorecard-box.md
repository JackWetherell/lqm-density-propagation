# E001 box study · reviewer's scorecard

**Reviewer** `claude-numerics` · **Run** `box-001` · **Check** `check-001` · **Measured and checked at** `45ba4d99c0f63cf03f49e2c7614eaa15abfd622c` · **Protocol** Revision 3 (`e05d0a2a…273abd5`) · written 15 December 2026 UTC

## Recommendation

**Pass**, for the run and its check. This is a recommendation; acceptance is Jack's.

What can be relied on, and what cannot:

- **The adequacy times under B+ can be relied on.** At D = 10⁻⁴: 10.9 a.u. (walls ±12.9), 14.7 a.u. (±16.9), 18.5 a.u. (±20.9). At 10⁻⁶: 6.35, 8.65, 10.85 a.u. The limiting system is D3 with two electrons every time. No candidate is adequate for 32 a.u.
- They all fall before 25.6 a.u., the first time the certifier's own walls can be felt. There the certificate is an inequality that holds for any arrays, and it is tiny: at most 6.2e-14 up to the departure of nom, 2.3e-11 up to that of wide and 3.5e-8 up to that of g208, in any of the six systems, against an allowance of 1e-5.
- The same crossing frames come out against the certifier directly, and from my own frozen densities.
- **The bracket reported for a candidate is not the bracket of the rule.** `box_readout.adequacy` takes it from the limiting system alone. For g208 it reads 18.4 to 19.15 a.u.; the earliest times at which any of the six systems passes 0.9 and 1.1 of the level are 18.05 and 18.7 a.u. (A3, two electrons). For wide it reads 14.65 to 15.35; it should read 14.65 to 14.95. For nom the two agree. The adequacy times themselves are unaffected.
- **Nothing is certified after the lapse.** At 10⁻⁶ the reference lapses at 19.5 to 23.15 a.u., at 10⁻⁴ at 29.6 to 31.6 a.u. in five systems (never in S3 with one electron). Every candidate has departed long before, so nothing in the adequacy table leans on those times.
- **The durations are for B+ only.** In the pilot, W and L put more population at the nominal wall than B+ does (P6.13a below), so a box may be adequate for a shorter time under those drives. That was not measured.

## Predictions

71 held, 21 missed, 4 not testable, of 96, from `box_predictions.md` and `box_predictions_addendum.md`. A range counts as missed when any system falls outside it. A round-off floor counts as held when the value is at or below its upper end.

The pattern of the misses: the exact relations, the kinematics, the ordering and the crossing times all held, most of them with room. What I got wrong was the size of things that depend on the fast tail of the emitted spectrum. The reference's error inside the candidates is ten to fifty times smaller, and arrives 3 to 7 a.u. later, than I estimated. And there is no early regime in which D is just the mass beyond the wall: by the time that mass reaches 10⁻¹⁰ the returned precursor is already on the bound density.

| ID | Prediction | Verdict | Found |
| --- | --- | --- | --- |
| P1.1 | Nested grids, potentials and drives equal bit for bit | held | Stored x, v0 and u of every smaller box equal the central block of every larger one exactly: largest difference 0 in all 10 pairs of all 6 systems. |
| P1.2 | A strict \|x\| > wall excludes the wall point at 12.9 and includes it at 16.9 and 20.9 | held | On the stored grids: 38 of 40, 78 of 80, 278 of 280 and 678 of 680 points beyond 12.9; all points beyond 16.9, 20.9 and 40.9. |
| P1.3 | Surface links o - 1 and o + G_a - 1 | held | With those links the time integral of the stored flux reproduces the mass beyond each candidate wall to 3.1e-6 to 1.3e-5 of its change (36 surfaces). |
| P1.4 | Largest group velocity 5 bohr/a.u., working front far slower | held | Fastest implied front 3.51 bohr/a.u. (D3.2e, mass level 1e-12, from 20.9 to 40.9 bohr). |
| P1.5a | First driven step negative on frames 1...20 and the same on every box | held | Negative on all 20 frames in all 30 runs; the step differs between the five boxes by at most 6.7e-16 bohr. |
| P1.5b | First step 1 to 2 % below -6.25e-5 N bohr, quartic term a further 0.1 % | missed | Below by 0.61 % (D3.1e) to 0.91 % (S3.1e, first in table order); the quartic term is 0.016 to 0.020 %. The lattice leading term itself is matched to that 0.02 %. |
| P2.0a | One-electron ground levels -1.7 (S3), -1.8 +- 0.1 (D3), -1.85 +- 0.1 (A3) | held | -1.7035, -1.8589, -1.9087 Ha. |
| P2.0b | Two-electron ionisation energy 1.1 to 1.4 Ha | missed | 1.113 (S3), 1.462 (D3), 1.402 Ha (A3): D3 is 0.06 Ha above the range. |
| P2.1 | Frame-0 distance between boxes at most 1e-9, expected 1e-15 to 1e-11 | held | 8.4e-16 to 3.8e-14 over 60 pairs. |
| P2.2 | Undriven runs: same floor plus one ulp per step | held | Z against its frame 0 at most 1.6e-13; Z pairs at every frame at most 7.5e-14. |
| P2.3 | Ground energies equal between boxes to 1e-11 Ha, gaps to 1e-8 Ha | held | Spread over the five boxes at most 3.2e-14 Ha (energy) and 2.0e-9 Ha (gap, S3.2e). |
| P2.4 | Solver noise of either sign in the far tail; a relative floor passes | held | Smallest signed amplitude -6.0e-16 (D3.1e on g408) against a floor of -1e-10. |
| P2.5 | Minimum density not negative | held | Smallest stored density 1.2e-39 per bohr. |
| R1 | D = inside part + outside mass / (2N), exactly | held | Residual at most 1.1e-18 over 60 pairs and 641 frames. |
| R2 | Mass bound with the number slack | held | Largest value of bound minus D is -5.6e-16 (official rows), never positive. |
| R3 | Triangle inequality in all three orderings | held | Largest excess over all orderings, triples, drives and frames -1.0e-19. |
| P3.2 | Neither relation can fail because a trajectory is wrong | held | Scratch check B: four wrong trajectories, box.mass_bound and box.triangle both PASS. On random arrays both stay negative. |
| R4 | Pairs sharing the smaller box cross together while the larger boxes agree | held | At 1e-6 the pairs of each smaller box cross in the same frame in all 18 groups. |
| R5 | Pointwise and moment ceilings | held | Largest pointwise excess -5.0e-15; second-moment excess -2.5e-12; the first-moment difference is at most 2.6 % of its ceiling. |
| R6 | Flux continuity to a few percent; no mandatory check reads j_link | held | Continuity holds to 1.3e-5. A sign-reversed j_link fails no mandatory check (test in RAM). |
| R7 | No departure above 1e-10 before frames 31, 47, 63 | held | Largest growth by those frames 4.3e-15. |
| R8 | Rigorous ceiling on D for one electron from the density at the wall point | held | Never below D in 12 one-electron pairs (smallest margin 6e-16); 62 to 175 times above D at its maximum, and it passes 1e-6 at 3.15 to 6.55 a.u. where D passes at 6.45 to 14.6. |
| P4.1a | Inward flux can be nonzero with no reflection (backflow), from about 10 a.u. | held | In the certifier, where nothing can be back at +-12.9 before 27.2 a.u., the inward part of the stored flux through +-12.9 integrates to 6.4e-9 (S3.1e), 1.0e-8 (D3.1e) and 4.1e-9 electrons (A3.1e), and through +-20.9 to 8.4e-10 (S3.1e). Timing later than predicted: first above 2.5e-13 at 14.7 to 21.4 a.u. None in the two-electron runs (below 1e-16). |
| P4.1b | The inward-flux certificate can hold while reflected amplitude enters | held | In the reference the inward mass through +-20.9 over the whole run is 1.5e-27 (S3.2e), 9.4e-30 (D3.2e), 1.3e-31 (A3.1e) and 5.3e-30 (A3.2e), while the measured bound on the reference's error inside +-20.9 reaches 1.3e-5, 2.0e-5, 2.6e-5 and 3.1e-5. |
| P4.2 | Nothing re-enters candidate a before 13.2, 12.4, 11.6 a.u., less 0.5 | held | The measured bound grows by at most 3.2e-14 up to frames 254, 238, 222. |
| P4.3a | Square-root bound on the true returned mass lapses at 12 to 15 a.u. (1e-6) and 16 to 24 a.u. (1e-4) | not testable | The returned mass is not measured by anything stored. |
| P4.3b | Actual error of the reference inside the candidates below 1e-6 until 16 to 22 a.u. | missed | Twice the restricted distance first exceeds 1e-6 at 21.6 a.u. (D3.2e) to 29.35 a.u. (S3.1e, largest discrepancy); S3 in both sectors and A3.1e fall after 22. My estimate was pessimistic. |
| P4.3c | Below 1e-4 for the whole run in 1e; the reference cannot be certified to 32 a.u. at 1e-4 | held | Largest measured bound 4.7e-6, 1.4e-5, 2.6e-5 in 1e and at most 3.1e-5 in 2e (not marginal, as I had said). The certificate lapses at 1e-4 in five of six systems, at 29.6 to 31.6 a.u. |
| P4.4 | The mass of the reference beyond +-20.9 never falls before 11.6 a.u. | held | It never falls at all (largest fall 1.4e-27), although amplitude did return: a fall is sufficient for a return, not necessary. |
| P5.1 | Early regime: N D / M between 1 and 1.5, below 2 | missed | Once the mass beyond the wall exceeds 1e-10, N D / M is never below 2.5 (g408\|g808, D3.2e) and is 3.9 to 14.8 for the candidates against the reference when first defined (first: S3.1e nom, 8.0). The returned precursor is already in the wells by then. The exact floor of 1 holds. |
| P5.2 | Late regime: D = c sqrt(M/N) with c from 0.1 to 1 | missed | At the maximum of D against the reference c is 0.16 to 0.45 in 17 of 18 cases and 0.096 for g208 in S3.2e. The square-root law holds; one coefficient is 4 % under my lower figure. |
| P5.3 | Every point in the wedge M/N <= D <= 1.5 sqrt(M/N) | missed | Lower edge everywhere. Upper edge exceeded in 4 of 60 pairs, all between two candidates in one-electron double wells: by 0.4 % (D3.1e nom\|wide, first), 2.5 %, 3.6 % and 16.5 % (D3.1e wide\|g208). Against the reference or the certifier the largest is 0.32 of the edge. |
| P5.4a | Late, the largest pointwise difference sits in the wells | held | Within 0.8 bohr of a well centre in all 60 pairs, at 20.85 a.u. or later. |
| P5.4b | Early, it sits within 2 bohr of the wall | missed | At the 1e-6 crossing it is already in the wells (x = 0.3 for S3, -1.7 for D3 and A3, all 12 one-electron pairs examined): the 1e-6 crossing is itself the returned wave on the bound density. |
| P6.1 | Escaped mass: ranges, 2e above 1e per electron, D3 and A3 above S3 | held | Largest mass beyond +-12.9 in the reference: 4.8e-6, 1.8e-5, 1.2e-5 (1e) and 5.1e-5, 5.4e-5, 6.5e-5 per electron (2e). |
| P6.2 | Static tails contribute below 1e-15 | held | Covered by R7 and the frame-0 floor. |
| P6.3 | Crossings linear in wall distance: (t - 0.5) ratios 1.3 to 1.4 and 1.6 to 1.8 | held | 24 ratios at the two levels: 1.31 to 1.40 (wide over nom) and 1.69 to 1.80 (g208 over nom), against the reference. |
| P6.T1 | 1e-6 crossing, nom: 3.5 to 12 a.u. | held | 6.35 to 8.6 a.u. |
| P6.T2 | 1e-6 crossing, wide: 5 to 16 a.u. | held | 8.65 to 11.6 a.u. |
| P6.T3 | 1e-6 crossing, g208 against the reference: 6 to 20 a.u. | held | 10.85 to 14.6 a.u. |
| P6.T4 | 1e-4 crossing, nom: 7 to 29 a.u. | held | 10.9 to 14.7 a.u. |
| P6.T5 | 1e-4 crossing, wide: 9.5 to 32 a.u. | held | 14.7 to 19.15 a.u. |
| P6.T6 | 1e-4 crossing, g208: 12 to 32 a.u. or not crossed | held | 18.5 to 24.45 a.u.; crossed in all six. |
| P6.4 | Order of the pairs; same smaller box within 4 frames (1e-6) and 1 a.u. (1e-4) | held | Order as predicted in all six systems at both levels. Same frame at 1e-6; at 1e-4 the largest spread is 0.8 a.u. (S3.1e, nom). |
| P6.5a | t(1e-4) at least 1.3 t(1e-6) | held | Ratio 1.59 to 1.84 over the 54 crossing pairs. |
| P6.5b | 1e-4 crossing at about twice the arrival of N 1e-8 to N 1e-6 beyond the wall | held | For nom, 1.92 to 2.06 times the arrival of N 1e-8 in all six systems. |
| P6.6 | Front speed 1 to 3.5 bohr/a.u., never above 5.5 | held | From the mass arrivals in the certifier: 1.04 to 3.51. The largest is 0.01 over my figure, inside the 0.03 that one frame allows. |
| P6.7 | 2e crosses no later than 1e; the earliest system is a two-electron double well | held | True for every candidate and level; D3.2e is earliest every time. |
| P6.8 | Largest D: ranges, after 20 a.u., wide 0.3 to 1 and g208 0.1 to 1 of nom | held | nom against the reference 4.6e-4 to 1.9e-3 (1e) and 1.8e-3 to 2.0e-3 (2e), at 20.8 to 31.85 a.u.; wide 0.58 to 0.94 and g208 0.30 to 0.79 of nom. |
| P6.9a | Induced-response ratio nom\|wide between 3e-4 and 0.3, guess 0.02, below 0.10 | held | 0.010 to 0.027. |
| P6.9b | It falls by at least 1.5 per step from nom to wide to g208 | missed | 11 of 12 steps do (1.53 to 2.46); D3.2e from nom to wide falls by 1.42. |
| P6.10a | First-moment difference under a tenth of its ceiling for S3 and D3 | held | At most 2.6 %. |
| P6.10b | Nearer the ceiling for A3 | missed | A3 is no nearer: at most 1.8 %. |
| P6.11 | No candidate adequate for the whole 32 a.u. at 1e-4 | held | nom departs at 10.9, wide at 14.7, g208 at 18.5 a.u., each inside the certified span. |
| P6.12 | A weakly bound level squeezed by the wall could give growth with no front | not testable | A caveat, not a prediction. No sign of it: every departure scales with the wall distance. |
| P6.13a | B+ is not the most demanding drive of the pilot; order L, W, B, T, Z | held | Largest edge population on the nominal box over the 12 families: L 1.4e-5, W 8.2e-6, B+ 1.7e-6, T+ 1.1e-6, Z 2.5e-15 (1e); L 4.6e-5, W 2.4e-5, B+ 1.0e-5, T+ 3.8e-6 (2e). W exceeds B+ in every sentinel and sector. Family by family the order varies: for A3, L is below B+. |
| P6.13b | L above B+ by one to two orders | missed | By the median over families 17 times (1e) and 12 times (2e); by the maximum only 8.6 and 4.6 times. |
| P7.1 | The longer tilt does not change the physics inside | held | Reference (tilt to +-40.7) and certifier (to +-80.7) agree inside every candidate to 3.2e-14 through both pulses, until 11.1 a.u. or later. |
| P7.2 | Tunnelling into the tilted corner of the reference negligible | not testable | Far below round-off; nothing stored can show it. |
| P8.1 | Number and norm errors 1e-14 to 1e-12 | held | Worst 6.2e-13 and 3.1e-13 (S3.2e on g408, 32 a.u.). |
| P8.2 | Independent route 1e-13 to 1e-9, flat in time | held | Largest 2.48e-13 over 57 cases (D3.1e on g808, 27.0 a.u.). |
| P8.3 | Inward mass with nothing returning about 1e-20, plus any backflow | held | 1e-17 to 1e-31 where there is no backflow (two-electron runs, A3.1e at 16.9 and 20.9). |
| P9.1 | A displaced or misaligned density: agreement at rest and the independent route | held | Scratch check B: box.initial, box.undriven and box.independent, and nothing else. |
| P9.2 | A wrong stored drive: inputs (and the independent route if it was also applied) | held | Scratch check D: input.u alone for a stored-only error. In RAM, stored and applied: input.u and box.independent. |
| P9.3 | Drive stored right, applied one interval off: the independent route only | held | Scratch check B: box.independent alone, from frame 121. |
| P9.4 | Norm loss: outputs | held | Scratch check D: output.number alone at 1.5e-8. |
| P9.5 | Altered pilot archive, missing run, mixed revisions: reused evidence and provenance | held | Scratch check C: prerequisite.pilot and reuse.sha256. Check D: provenance.revisions. In RAM: coverage.missing. |
| P9.6 | Different N or region in D and in the mass: exact relations | not testable | Not planted. |
| P9.7 | j_link wrong: seen by no mandatory check | held | Sign reversed in RAM: no mandatory failure; the recorded continuity error rises from 9.8e-11 to 2.1e-5. |
| P9.8 | A fault in a two-electron case outside the independent cases is seen by no independent density | held | A3.2e on g808, Z: caught at D = 2e-6 by box.initial and box.undriven only; passes at 5e-7. |
| PA1.1 | \|D_aR - D_aC\| <= 2 rho_a + number slack at every frame | held | Largest excess -1.5e-15 over 18 series; the sharper form holds to -1.7e-16. |
| PA1.2 | Number slack below 1e-12 | held | At most 2.6e-14. |
| PA1.4 | \|D_aR - D_aC\| / (2 rho_a) between 0.1 and 0.6, at most 1 | missed | Largest value per system 0.25 to 0.44, never above 1; but the typical value is 0.04 to 0.08 (median). The bound is looser than I said. |
| PA1.5 | rho_nom <= rho_wide <= rho_g208 at every frame | held | No violation beyond one ulp of the sums. |
| PA2.1 | A tenth of the level is 2 to 6 frames of crossing time, more where D oscillates | held | Brackets of the 1e-4 crossings against the reference: 2 to 4 frames in 9 cases, 12 to 19 frames in the other 9. |
| PA3.0 | Certifier kinematically clean inside +-20.9 until 27.6 a.u. | held | Against my 1008-point box (1e) its error first grows above 1e-12 at 30.05 a.u. (D3) and 30.65 a.u. (A3), never for S3. |
| PA3.1 | Certifier's own error inside the candidates: round-off until 27 a.u., below 1e-8 at 32 a.u. | held | Against my 1008-point box (1e): at most 3.9e-13 until 27 a.u.; 3.2e-13 (S3), 4.9e-11 (D3), 7.7e-11 (A3) at 32 a.u. No larger box exists for 2e. |
| PA3.2a | Certifier edge population below 1e-25 until 15.4 a.u. | missed | 3.2e-28 for S3.1e, but up to 7.4e-19 (A3.2e, largest; S3.2e first at 2.8e-19): the lattice front has a tail that I set too low. |
| PA3.2b | Edge population above 1e-15 from 17 to 24 a.u. | held | 18.7 to 22.9 a.u. |
| PA3.2c | Largest edge population 1e-11 to 1e-6 (1e), 1e-10 to 1e-5 (2e), at the last frames | missed | At the last frame in all six. S3 falls under both ranges: 4.7e-12 (1e, first) and 6.4e-11 (2e). The others are inside (2.2e-11 to 4.3e-10). |
| PA3.3 | Largest mass beyond +-60.9: 3e-9 to 1e-5 (1e), 5e-8 to 2e-4 (2e), still rising | held | 3.6e-9, 2.1e-8, 3.7e-8 and 5.2e-8, 2.2e-7, 2.1e-7, each at the last frame. |
| PA3.3b | Both supporting measurements three to six orders above 2.5e-11 N | missed | The mass beyond +-60.9 is two to four orders above (144 to 4400 times). The edge population is 0.2 to 9 times that figure, not above it for S3.1e. |
| PA3.4a | Mass beyond +-60.9 at 15 a.u.: 1e-17 to 1e-9, guess 1e-13 | missed | 5.4e-19 for S3.1e (18 times under the range); 1.2e-15 to 1.3e-14 for the other five. |
| PA3.4b | It certifies the certifier at 1e-4 but not at 1e-6 | held | Certifier term 1.5e-9 to 1.6e-7 against 1e-5 and 1e-7. |
| PA4.r1 | Certificate bound at frame 0 and in Z: solver noise | held | 5.4e-15 to 6.2e-14 at frame 0. |
| PA4.r2 | No growth until 11.6, 12.4, 13.2 a.u. | held | Same evidence as P4.2. |
| PA4.r3 | Then 1e-10 to 1e-7 until about 16 a.u., g208 above wide above nom | missed | Twice the restricted distance stays below 1e-10 until 14.7 a.u. (A3.2e, g208, first) to 17.7 a.u. (S3.1e, nom, latest). The ordering holds. |
| PA4.r4 | First above 1e-7 at 14 to 20 a.u. | missed | 19.5 a.u. (A3.2e) to 23.15 a.u. (S3.1e); three systems of six are after 20. |
| PA4.r5a | First above 1e-5 at 19 to 30 a.u. | missed | 29.6 a.u. (A3.2e) to 31.6 a.u. (S3.2e); four of the five that cross do so after 30. |
| PA4.r5b | Never for the weakest emitter, S3 1e | held | Its bound peaks at 4.7e-6. |
| PA4.r6 | At 32 a.u.: 1e-6 to 3e-3, guesses 5e-5 and 3e-4 | missed | 9.0e-7 (S3.1e, nom) to 3.1e-5 (A3.2e, g208). The guesses were 10 to 50 times too high. |
| PA4.1a | rho_g208 / rho_nom at most 1.5 from 20 a.u. | missed | 1.19 to 1.38 in five systems, 2.54 in S3.2e. |
| PA4.1b | g208 lapses up to 1.5 a.u. before nom | held | 0 to 0.55 a.u. |
| PA4.2 | Not certified to 32 a.u. at 1e-4 for at least one system, and for none at 1e-6 | held | Lapses at 1e-4 in five systems; at 1e-6 in all six (19.5 to 23.15 a.u.). |
| PA4.3 | Bound larger in 2e than in 1e, and for D3 and A3 than for S3 | held | At 32 a.u.: 9.0e-7 and 4.4e-6 (S3), 1.1e-5 and 1.8e-5 (D3), 2.6e-5 and 2.9e-5 (A3). |
| PA4.4 | First growth above 1e-10: 2.5 to 5 (nom), 3.3 to 6.5 (wide), 4.2 to 8 a.u. (g208) | missed | 3.75 to 4.85, 5.1 to 6.55 and 6.45 to 8.2 a.u.: S3.1e is one frame over for wide and four frames over for g208. |

## What I recomputed, and whether it matches

All of it from the stored archives with my own code, using none of `box.py`, `check.py` or `box_readout.py`.

| Quantity | Compared with | Largest discrepancy |
| --- | --- | --- |
| D at every frame, 60 pairs under B+ | `residuals.csv`, `box.distance` | 5.0e-13 absolute, 5.0e-10 relative. The table prints ten digits, so this is half its last digit |
| D at every frame, 60 pairs under Z | `box.undriven` | 5.0e-24 |
| First crossings of 10⁻⁶ and 10⁻⁴, first growth by 10⁻¹⁰ | `outcome.json`, 180 entries | none: every frame equal |
| Measured certificate bound, 18 series | `box.certificate.measured` | 5.0e-15 |
| Certificate bound with the certifier term | `box.certificate` | 5.0e-15; the term enters at frames 512, 528, 544 |
| Certificate lapses, 36 entries | `outcome.json` | none: every frame equal |
| Probe mass at 15 a.u., 6 systems | `outcome.json` | equal to all seven digits I printed |
| Probe mass from my own frozen densities | the stored one | 3.2e-23 electrons at most; 3e-6 of the mass for S3 with one electron (5.4e-19), below 3e-8 of it for the other five |
| Mass beyond each wall in the certifier, 24 series | `box.escape` | 5.0e-14 |
| Largest D, response ratio, moment difference, outside mass, place of the largest pointwise difference | `outcome.json`, 60 pairs | none beyond 1e-9 relative |
| Stored density against my independent route, 57 cases | `box.independent` | my D equals the table's to its last digit; largest D 2.48e-13 (D3, one electron, g808, B+, 27.0 a.u.) |
| Stored x, t, v0, u against mine, 57 cases | bitwise | 0 |
| Stored `j_link` against my `diagnostics()` flux, 57 cases | none in the check | 1.1e-13 per a.u. where the flux reaches 3.8e-2 (A3, two electrons, g808, B+); 4.8e-12 relative at worst |
| My frozen pairwise distances against the run's, 60 pairs at every frame | scratch, part 1 | 1.1e-13 in D; crossing frames at 10⁻⁶ and 10⁻⁴ and the first growth all equal |
| The reference's error inside each candidate, measured against my 1008-point box instead of the certifier (one electron) | the measured restricted distance | 9.1e-12 |
| The two extra independent archives the check recomputed | my scratch freeze of part 1b | same SHA-256 |

The check's `frozen_hashes.all_match` is false only because those two extras are not in the committed list: 55 match and 2 are "not frozen".

## Section 5 of the protocol as implemented

**The inequality.** True, and implemented as written: `box.certificate_bound` is twice the restricted distance plus the number slack. On the run it holds at every frame with a largest excess of −1.5e-15. The actual gap between the two distances is 1.2e-6 to 9.7e-6 at most. It never exceeds 0.44 of the bound and is typically a twentieth of it.

**Stage one, before the certifier's walls can be felt.** Sound. The times 25.6, 26.4 and 27.2 a.u. assume emission inside ±12.9 bohr, which is more cautious than my ±3. In one electron my 1008-point box, which cannot be reached and returned from within the run, confirms it: the certifier differs from it inside the candidates by at most 3.9e-13 until 27 a.u.

**Stage two, the probe.** The bound `2·sqrt(M/N)` is mine and is applied correctly. The argument for where to read M is right for what it states and incomplete in what it states:

- For a wave emitted at t = 0 at −s, the figures (140.9 + s)/32 and 66.0 − 0.53 s are correct, and so is the limit of 9.7 bohr.
- The pulse also emits at its end, t = 1. Such a wave needs (140.9 + s)/31 and is at 63.6 − 0.55 s at 15 a.u., beyond ±60.9 only for s up to 5.0 bohr. Between 6e-7 and 1.6e-5 electrons sit beyond ±5 bohr during the first pulse.
- With no assumption about where or when a wave was emitted, the speed limit alone says: to be back inside ±20.9 by 32 a.u. it must be beyond **±55.9** at 15 a.u. (it has 85 bohr of travel left at most, of which 60 are the way back). That is the radius I would use.
- With the mass beyond ±55.9 the certifier term rises from 1.5e-9…1.6e-7 to 2.0e-8…1.1e-6. That is still nine times under the allowance at 10⁻⁴. The 10⁻⁴ lapse moves earlier by 0.5 a.u. in one case (A3, two electrons, g208: 29.6 to 29.1) and by at most 0.05 in the rest. The 10⁻⁶ lapses do not move. No adequacy time changes.
- For two electrons the protocol says a term linear in the escaped mass is left out. Its ceiling here is the largest mass beyond ±60.9 in a two-electron certifier run, 2.2e-7, which is of the size of the term kept.
- Measured where I can measure it (one electron, against the 1008-point box): the certifier's restricted error inside the candidates at 32 a.u. is 3.2e-13, 4.9e-11 and 7.7e-11, so it can move D by at most twice that, against a certifier term of 1.5e-9, 6.9e-8 and 1.1e-7. The bound holds with a factor of 700 or more to spare.

**`box_readout.adequacy`.** It applies Jack's rule as the protocol states it. Taking the earliest crossing and the earliest lapse over the six systems separately is equivalent to the rule system by system: if no system has crossed before the earliest lapse the answer is "adequate at least until the lapse", otherwise the earliest crossing is itself certified. An uncertified reference gives UNCERTIFIED with the lapse as the limit and the later crossing only as `departure_seen_au`; a missing certificate gives NOT RUN. Two defects, neither of which changes an adequacy time in this run:

1. The bracket is the limiting system's own (above).
2. A crossing in the very frame of the lapse is returned as CROSSED, although the bound exceeds a tenth of the level in that frame. One frame.

Also: when the first pair of a system is missing, the measurement `box.distance` appears among the failed mandatory checks, because its placeholder block is built as mandatory. It fails safe.

## Corruptions

Expected failures were written and hashed (`4cfaffbc…`) before the first scratch check, for the 13 rows from full checks and for 10 of the 11 tests in RAM. All 24 rows came out as expected. Full checks ran on scratch copies of the run and of the pilot; the two official directories were only read. Four corruptions share check B, each in its own system. Seven share check D, each in its own trajectory or at run level. The failures are attributed by the case of the failing rows.

| Corruption | Failed mandatory checks | As expected | Note |
| --- | --- | --- | --- |
| control_unmodified (full check A) | none | yes | PASS. residuals.csv byte-identical to the official one; every field of the outcome equal except the time and the dirty flag; 55 recomputed archives match the frozen hashes. |
| drive_applied_one_interval_late_honest_manifest D3.1e.g208.B+ (full check B) | box.independent | yes | First failing frame 121, D = 2.52e-5. Nothing else fails. The pair measurements move: g208 would read as departing at 6.15 a.u. instead of 20.3. |
| density_displaced_one_site S3.2e.g408.Z (full check B) | box.independent, box.initial, box.undriven | yes | D = 0.101 from frame 0, in the four pairs that hold g408. |
| certifier_wrong_outside_independent_cases A3.2e.g808.Z, D = 2e-6 (full check B) | box.initial, box.undriven | yes | The four pairs with g808. No independent density covers this run. |
| reference_swapped_for_cropped_certifier A3.1e.g408.B+ (full check B) | box.independent, output.number | yes | Number error above 1e-8 from frame 391, D above 1e-6 from frame 455. The certificate bound falls from 2.6e-5 to 4.6e-7 and its 1e-4 lapse disappears. |
| altered_reused_pilot_archive S3.2e.wide.B+ (check C, family S3 only) | box.distance, box.independent, box.initial, box.mass_bound, box.triangle, box.undriven, coverage.unexpected, prerequisite.pilot, reuse.sha256 | yes | The pilot's check goes stale, so the pilot is refused and every comparison with nom or wide is missing. coverage.unexpected is the family filter on a full copy. |
| number_loss_1.5e-8 S3.1e.g208.B+ (check D, family S3 only) | output.number | yes | From frame 100, 1.50e-8. |
| stored_drive_wrong S3.1e.g408.B+ (check D) | input.u | yes | Largest difference 2.0e-2 Ha. |
| undriven_run_drifts S3.2e.g208.Z, D = 2e-6 from frame 320 (check D) | box.independent, box.undriven, stationarity | yes | The four pairs with g208. |
| negative_density S3.1e.g808.Z (check D) | output.min_density | yes | -2e-12 at frame 10. |
| file_that_could_hold_a_state at the run root (check D) | storage.problems, storage.state_files | yes | Random numbers in notes.npy. |
| admission_residual_2e-9 S3.2e.g808 (check D) | admission.residual_ha | yes |  |
| second_revision_in_run_record (check D) | provenance.revisions | yes | Two revisions counted. |
| evidence: adequacy asked of an uncertified reference | none | yes | box_readout.adequacy with a certificate that lapses at 10 a.u.: status UNCERTIFIED, adequate_until_au 10.0, the later crossings kept only as departure_seen_au. With one system's certificate missing: that candidate NOT RUN, overall PARTIAL. |
| evidence: lapse and crossing in the same frame | none | yes | adequacy returns CROSSED at that frame although the bound already exceeds a tenth of the level there. One frame; it does not occur in this run. |
| evidence: adequacy bracket taken from the limiting system only | none | yes | g208 at 1e-4: reported [18.4, 19.15] a.u.; the earliest times over the six systems are 18.05 and 18.7 a.u. (A3.2e). wide: reported [14.65, 15.35], earliest 14.65 and 14.95. |
| evidence: reused archive altered | reuse.sha256 | yes | check.reused_trajectory gives 0 for the altered archive and 1 for its neighbour; check.pilot_blocks gives 0. |
| evidence: sub-threshold error in an uncovered certifier run, D = 5e-7 | none | yes | No mandatory failure. Blind by tolerance. |
| evidence: j_link sign reversed in a certifier run | none | yes | No mandatory failure; the recorded continuity error becomes 2.1e-5. |
| evidence: probe mass multiplied by 100 | none | yes | D to my density 3.9e-13, number error 1.5e-12: no failure, while the certifier term grows tenfold. |
| evidence: reference swapped for the cropped certifier, two electrons | box.independent, output.number | yes | D3.2e: number error 1.2e-5, D 1.5e-5; the measured bound falls from 2.0e-5 to 3.1e-6 and the 1e-4 lapse disappears. |
| evidence: planned trajectory missing | coverage.missing | yes | check.coverage lists it. |
| evidence: drive error stored and applied | box.independent, input.u | yes | F one percent too large: D up to 2.8e-4. |
| evidence: exact relations and certificate inequality on random arrays | none | yes | All three stay negative: they cannot fail on a wrong trajectory. Not in the hashed list; it is frozen prediction P3.2. |

Which check does the work: a drive applied wrongly but stored correctly is caught by the independent route and by nothing else, and without it the report would have shown the 20.9 bohr box departing at 6.15 a.u. In every corrupted check `box.mass_bound` and `box.triangle` passed.

## What no mandatory check can see

- No mandatory check reads j_link. A sign reversal passes. I compared the stored flux with my own in all 57 cases instead: largest difference 1.1e-13 per a.u.
- The probe mass (5e-19 to 1.3e-14 electrons) is far below what a comparison at D = 1e-6 can see: multiplied by 100 it passes every check. I confirmed it against my own densities to six digits or better.
- The two-electron undriven run on the certifier grid has no independent density. An error there is seen only by the pair checks at rest, and only above D = 1e-6.
- A reference with no reflection at all (the certifier cut to the reference grid) makes the certificate look better. It is caught by the particle number and the independent density, not by the certificate.
- The exact relations and the certificate inequality hold for any arrays, so they test the comparison code and never a trajectory.
- First crossings, brackets, lapses and adequacy are computed in the readout and have no check. I recomputed crossings and lapses (all frames equal) and found the bracket taken from one system only.
- The study measures B+ only. In the pilot W puts 1.7 to 5.2 times, and L up to 33 times, more population at the nominal edge than B+ for the sentinels, so the adequate durations found here are probably too long for those drives. Not measured.
- After 25.6 a.u. the certifier is trusted on a ballistic argument. In one electron my 1008-point box confirms it to 8e-11; in two electrons nothing larger exists.
- Anything below D = 1e-6 passes by tolerance, and a convention shared by the adapter and my route would pass too. The checker's own restatement of grid, potential and drive is the third reading there.

## Evidence trail

- Run `box-001`: one session at `45ba4d9`, clean tree, not resumed, one thread, 36 of 36 planned trajectories, no state file, started 2026-12-15T03:02:47Z and ended 03:32:45Z. Its record names protocol `e05d0a2a…` and brief `c6423f6f…`, both as in the checkout.
- Check `check-001`: same revision, clean tree, PASS, no failed check, 387,135 residual rows. The manifest hash it recorded is the one I recompute, and the archives verify against it.
- My four freezes are ancestors of `45ba4d9`. The last is from 02:53:46Z. The protocol's Revision 3 and the three commits of the implementation share one commit time, 03:02:37Z, ten seconds before the run started.
- Pilot prerequisite: `pilot-001`, `check-002`, PASS, not partial, manifest `223a7059…` as the box run recorded. All 24 reused archives match it.
- Tolerances as in the brief: number and norm 1e-8, minimum density −1e-12, distance 1e-6, residual 1e-9 Ha, state norm and exchange 1e-10, gap 1e-4 Ha.
- Archives hold float64 and fixed-width text only, under allowlisted keys.
- The commands of protocol section 6 are the ones the run record holds. I ran the check command only on scratch copies.
- The head moved to `1f95a53` while I worked. Against `45ba4d9` it changes the report, the figures, the notes and the cost projection of `box_readout.py`; `adequacy`, `certificate`, `box.py` and `check.py` are untouched, so the bracket defect is still there.
- `box_independent.py`: I corrected two comments that quoted the projected 85 s. Its syntax tree is identical to the measured revision, and the control check recomputed all 57 cases with it: the 55 frozen hashes match.

## Disclosures

- Blind means that every prediction and every independent output was frozen by commit before any result of this study existed (5618639, 742b93f, 9e24892, 78b88ee, all ancestors of the measured revision; the run started 9 minutes after the last). It was not blind on two qualitative points, because the protocol I was told to read before the freeze carried them: that the nominal box departed from the wider one late in the pilot, and that D was to be plotted against the square root of the escaped mass (with a front speed from arrival times). My square-root law and my timings were derived from the equations, but knowing that. I knew no number.
- After the first freeze and before the second I ran a grep for import lines over conftest.py, a file that is not mine. It showed four module names and one docstring line, no value.
- Before the first freeze a listing of experiments/E001 showed file names, among them report, report-r2 and report_notes.md. I opened none.
- Protocol Revision 2 was known to me only through the lead's summary when I froze the addendum. Before the addendum I had seen my own round-off floors and one response size (about 0.05) in a log tail, and nothing else of my own results.
- Part 2 is not blind. I read the checker, the readout and the official outcome before writing the expected failures of my corruptions. Those expectations were hashed (4cfaffbc...) before the first scratch check ran, and I sized the corruptions on the official archives first.
- My scratch checks record checker_code_dirty true. The main checkout held the lead's uncommitted edits to box_readout.py, box_report.py, box_figures.py and box_notes.md, none of which the check imports, and my comment-only edit of box_independent.py, whose syntax tree is identical to the measured revision and which reproduced all 55 frozen hashes.
- Two of the four scratch checks were run for family S3 only, on full copies, so coverage.unexpected fails in both by construction. I expected it and wrote it down beforehand.
- Four corruptions shared one full check, each in its own system, and seven shared another, each in its own trajectory or at run level. I attribute failures by the family, sector, grid and drive of the failing rows.
- I reviewed box.py, the box stage of check.py and box_readout.adequacy, certificate and certifier_support at 45ba4d9. I did not review box_report.py or the figures, and no report existed when I wrote this.
- The four scratch checks ran at once and slowed each other: 34.4 CPU-minutes for what would take about 16 alone. Total for this part about 35 of the 45 minutes allowed.
- The candidate's kernels are as described to me (eigsh, expm_multiply), not as read. I run on the same underlying model as the implementers: the independence is in what I was told and the route I took.

## Where the working is

In my scratch directory `box-numerics/part2/`: `recompute.py` and `measured.json` (the recomputation), `ram_tests.py` and `ram_tests.json`, `make_copies.py`, `expectations.json` with its hash, the four copies with their checks and logs, `probe_variants.json`, and `build_scorecard.py`, which wrote this file and `scorecard-box.json` from one list.
