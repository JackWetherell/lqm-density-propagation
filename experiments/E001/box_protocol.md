# E001 box study · protocol

**LQM · Revision 3 · 15 December 2026 UTC**
Jack Wetherell asked for this study and set its parameters. Claude Code wrote this protocol from his instruction and fixes it here before any new measurement. Revisions 2 and 3 were also made before any official run existed. Their changes are listed at the end. Athena reviews it. It adds to [brief.md](brief.md), Revision 1, and changes nothing in it. Hartree atomic units throughout.

**Question.** How large must the box be, and for how long can a trajectory run, before the hard walls change the density that Dataset v1 would store?

**Why now.** In the pilot, the nominal box (walls ±12.9 bohr) departed from the wider one (±16.9 bohr) late in the run. Jack decided on 14 December 2026 to settle the box before freezing Dataset v1.

> **No wavefunctions on disk.** Section 5 of the brief applies unchanged to every run, test, worker and reviewer of this study.

## 1. Systems and runs

| Quantity | Value |
| --- | --- |
| Systems | Sentinels S3, D3 and A3 of brief §4, sectors `1e` and `2e` |
| Drives | B+ (the case under study) and Z (the undriven control on each grid) |
| Spacing, time step, duration | dx = 0.2 bohr, dt = 0.05 a.u., 640 intervals, 32 a.u. |
| Grid | `x[i] = (i − (G − 1)/2) × 0.2` bohr, Dirichlet walls one spacing beyond each end sample |

| Variant | Interior points G | Walls (bohr) | Role | Source |
| --- | ---: | ---: | --- | --- |
| `nom` | 128 | ±12.9 | candidate | reused from `pilot-001` |
| `wide` | 168 | ±16.9 | candidate | reused from `pilot-001` |
| `g208` | 208 | ±20.9 | candidate | new, run `box-001` |
| `g408` | 408 | ±40.9 | reference only | new, run `box-001` |
| `g808` | 808 | ±80.9 | certifies the reference only | new, run `box-001` |

The grids are nested: each smaller grid is the central block of every larger one. The tilt `F x` and the static potential are evaluated on each grid from the same formulas, so a larger box differs from a smaller one only beyond the smaller walls. The reference box is never a candidate for Dataset v1. Jack added it on 14 December 2026 so that the largest candidate has something to be compared with. The certifier box is never a candidate and never the reference. Its one use is to measure how far the reference itself can be trusted (section 5).

The new run holds 36 trajectories (3 sentinels × 2 sectors × 3 new variants × 2 drives). The 24 reused trajectories are read from `pilot-001` and never rewritten. They count only while the pilot's latest check is a finished, current PASS and each archive has the SHA-256 in the pilot's manifest.

## 2. Definitions

For boxes a inside b, with N electrons, at every stored frame:

- **Distance.** `D_ab(t) = dx Σᵢ |ext(n_a)ᵢ − n_b,ᵢ| / (2N)`, summed over the grid of b, where `ext` extends `n_a` with zeros beyond its walls. Nothing is renormalised or interpolated. This is the comparison of brief §4.
- **First crossing.** The first stored time at which `D_ab` exceeds a level, for the levels 10⁻⁶ and 10⁻⁴. "Not crossed" if it never does within 32 a.u. The resolution is one frame, 0.05 a.u.
- **Induced-response ratio.** With `δn(t) = n(t) − n(0)` from each run's own initial density, `Σ |δn_b − ext(δn_a)| / Σ |δn_a|` over space and time. As in brief §4, with the smaller box in the denominator.
- **Mass beyond a wall.** The mass of b on every point that the grid of a does not have, which includes the point at the wall position of a. It is defined by index. A wall position is a grid point of every larger box, so a comparison of floating-point positions would count that point for some walls and not for others.
- **Restricted distance.** For boxes b and c that both contain box a: `dx Σ |n_b,ᵢ − n_c,ᵢ| / (2N)` over the points of the grid of a only.
- **Pairs.** The three among the candidates (`nom`|`wide`, `nom`|`g208`, `wide`|`g208`) and each candidate against the reference. The pairs with the certifier are measured too.

## 3. What is measured

For every pair, sentinel and sector, on B+: D at every frame, both first crossings, the maximum D and its time, the largest pointwise density difference with its position and time, the induced-response ratio, the largest difference in first moment X, and the largest mass beyond the smaller wall. On Z: D at every frame.

As evidence of reflection: the signed density difference in space and time, the mass beyond each candidate wall and beyond the reference wall against time in the certifier run, the front speed that the arrival times imply, and D against the square root of the escaped mass. For every pair, the first time D has grown by 10⁻¹⁰ from its value at frame 0 is recorded as the earliest sign of a departure. The edge populations of all 168 nominal pilot trajectories are compared by drive, to show whether B+ is the most demanding drive in the pilot.

For cost: wall time, CPU time, peak resident memory and bytes on disk per trajectory, for each box and sector, and the projection to the 3,360 trajectories of Dataset v1.

One further option is reported at no extra cost: the reference run restricted to the central 128 points. It has no reflection and keeps 128 tokens, and the particle number inside that window is no longer conserved. It would change the storage contract of brief §5, so it is offered to Jack and Athena as an alternative and is not a candidate under the rule below.

## 4. Mandatory checks

The limits are those of the brief. The check fails if any of these fails.

| Check | Condition |
| --- | --- |
| Storage | Every new archive passes its audit. No state file anywhere in the run. |
| Admission | Every new system passes the admission checks of brief §2, including the energy and imaginary-part checks added after Athena's review. |
| Outputs and inputs | Every new trajectory: number error ≤ 10⁻⁸, norm error ≤ 10⁻⁸, minimum density ≥ −10⁻¹² bohr⁻¹, and grid, static potential and drive equal to the checker's own restatement. |
| Undriven control | Z on every new grid against its own initial density, D ≤ 10⁻⁶ at every frame. |
| Provenance and coverage | One source revision. All 36 planned trajectories stored, none unplanned, none unreadable. |
| Reused evidence | The pilot's latest check is a finished, current PASS that covers S3, D3 and A3. Each reused archive matches the pilot manifest. |
| Agreement at rest | Every pair at frame 0, and every pair of Z runs at every frame, D ≤ 10⁻⁶. |
| Exact relations | For nested boxes a, b, c at every frame, `D_ac ≤ D_ab + D_bc`. For every pair, `D_ab ≥ (mass of b beyond the wall of a) / N − |N_a − N_b| / (2N)`. Both hold for any arrays, so they test the comparison code and not the trajectories. |
| Independent route | For every case the reviewer froze, on all five grids, D between the stored density and the reviewer's independent density ≤ 10⁻⁶ at every frame. This includes the reused pilot trajectories and every two-electron B+ run on the certifier grid. |

The first crossings, maxima, ratios and reflection measures are measurements. They decide nothing in the check.

## 5. The reference and the adequacy rule

**Reference certificate.** The reference stands in for an unbounded domain only while nothing that came back from its own walls has changed the density inside a candidate box. That is measured, not assumed. For a candidate a, the reference R and the certifier C,

`|D_aR(t) − D_aC(t)| ≤ 2 × (restricted distance of R and C on the grid of a) + |N_R − N_C| / (2N)`.

This holds for any non-negative arrays. The right-hand side, with the measured numbers, is the measured bound of candidate a. It compares the reference with the certifier, so the certifier's own walls have to be dealt with too, in two stages.

- **Before the certifier's walls can be felt.** No wave on this lattice travels faster than 1/dx = 5 bohr per a.u. To come back inside candidate a, a wave must start inside ±12.9 bohr, reach ±80.9 bohr and return, a path of `2 × 80.9 − (wall of a) − 12.9` bohr. That takes at least 25.6 a.u. for ±20.9, 26.4 a.u. for ±16.9 and 27.2 a.u. for ±12.9. Until then the certificate bound is the measured bound.
- **After it.** The certificate bound is the measured bound plus a bound on the certifier itself. At t = 15 a.u. nothing has come back from ±80.9 bohr, and whatever is fast enough to be back inside ±20.9 bohr by 32 a.u. is by then at or beyond ±60.9 bohr, half way between the reference wall and the certifier wall. That holds for anything emitted within 9.7 bohr of the centre, which is where the bound density is: a wave that starts at −s and returns inside +20.9 bohr by 32 a.u. needs a speed of at least (140.9 + s)/32, and is then at 66.0 − 0.53 s at 15 a.u. With M the mass of the certifier there at that time, the certifier's error inside is at most `2 √(M/N)`. This is the reviewer's bound. It is exact for one electron, and for two it leaves out a term linear in the escaped mass.

The reference is certified for candidate a at a level of D while the certificate bound is at most one tenth of the level. Times after that are reported as "reference not certified" for that candidate and level. Because the certificate fixes a level and not a time, each first crossing is reported with a bracket: the first times D exceeds 0.9 and 1.1 of the level. The first crossing against the certifier directly is reported beside the one against the reference.

**Adequacy rule,** chosen by Jack on 14 December 2026 before any new measurement. A candidate box is adequate up to the first time its density departs from the certified reference by D = 10⁻⁴, taking the earliest such time over the six sentinel systems. If the certificate lapses before a departure is seen, the box is reported as adequate at least until the lapse and nothing is claimed after it. The 10⁻⁶ crossing is reported beside it. The recommendation is the smallest adequate box with the longest adequate duration up to 32 a.u. If no candidate is adequate for the whole 32 a.u., the report gives the adequate duration of each box, and any weighing of duration against token count is labelled as the lead's judgement. Jack decides.

## 6. Commands and evidence

```bash
export OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1
PY=.venv/bin/python
E=experiments/E001
P=runs/E001/pilot-001
X=runs/E001/box-001
"$PY" -m pytest -q "$E" agent_connection
"$PY" "$E/run.py" --stage box --run-dir "$X" --pilot "$P"
"$PY" "$E/check.py" --stage box --run-dir "$X" --pilot "$P"
"$PY" "$E/box_report.py" --box "$X" --pilot "$P" --out "$X/readout"
```

The reviewer freezes its predictions and independent outputs before the official run exists. A clean-clone reproduction regenerates the calibration, the sentinel families of the pilot and the box run, and compares each with the recorded run at D ≤ 10⁻⁶ with identical verdicts and no state file. Existing run directories are read and never changed. Failed runs are kept and reported.

## 7. Out of scope

Dataset v1 generation, PyTorch, the GPU and any transformer code. Drives other than Z and B+, other families, other spacings and time steps. Any change to the brief, its tolerances or the archive schema.

## 8. Changes from Revision 1

Revision 1 (SHA-256 `17d53c7bbb2ff44804d7ad51ff6ed56408b3ee6c3fdf8d6829d23ea861dec784`, commit `ff96fcf`) was fixed on 14 December 2026. The independent reviewer derived its predictions from Revision 1 and the brief alone, before any implementation or result existed, and found the following. No official run existed when Revision 2 was written, and none was made under Revision 1.

1. **The reference certificate of Revision 1 was unsound.** It integrated the inward part of the stored link flux through ±20.9 bohr. The stored flux is a net current. A returning wave under a stronger outgoing one never shows as inward, and two outgoing waves of different speed can show as inward with no reflection at all. Revision 2 replaces it with a measured bound against a certifier box at ±80.9 bohr. This adds 12 trajectories and no candidate. The adequacy rule is unchanged.
2. **The independent route** was required on the new grids only. It is now required for every frozen case, which brings in the reused pilot trajectories.
3. **The exact relations** were described as holding for densities that conserve number. They hold for any arrays. The wording now says what they test.
4. **The mass beyond a wall** was defined by a comparison of positions that lands on a grid point. It is now defined by index.
5. **The first time D exceeds 10⁻¹⁰** is added as a measurement, since a wrong drive on a new grid would show as a departure before anything can have reached a wall.

## 9. Changes from Revision 2

Revision 2 (SHA-256 `802096171787673aa1be2ca97c805f22c6bc87c8e21c3ef5f2b5d8b0f29464fb`, commit `56374f5`) was summarised to the reviewer, which froze an addendum to its predictions before computing anything on the certifier box. It confirmed the inequality of section 5, showed that its factor of two cannot be reduced, and found the following. No official run existed when Revision 3 was written.

1. **The two measurements given for trusting the certifier did not support it.** The largest population at its walls and the largest mass beyond ±60.9 bohr over the whole run are dominated by slow components that can never return inside a candidate by 32 a.u. Revision 3 replaces them with the time before which the certifier's walls cannot be felt, and after it a bound from the mass beyond ±60.9 bohr at 15 a.u., which is added to the certificate bound.
2. **The number slack** of the inequality is now written out and included.
3. **The first departure at 10⁻¹⁰** is now measured from frame 0, since two ground states may already differ by more than that at rest.
4. **A bracket** is reported with each first crossing, because a tenth of a level in D is a range of times.
5. **The independent route** now also covers the two remaining two-electron B+ runs on the certifier grid, which the reviewer had computed and frozen but left out of its mandatory list.

Claude Code made the changes of Revisions 2 and 3 and reports them to Jack and Athena. Jack's decisions of 14 December 2026 (the reference box at ±40.9 bohr and the adequacy rule) are unchanged.
