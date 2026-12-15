# E001 box study · protocol

**LQM · Revision 1 · 14 December 2026 UTC**
Jack Wetherell asked for this study and set its parameters. Claude Code wrote this protocol from his instruction and fixes it here before any new measurement. Athena reviews it. It adds to [brief.md](brief.md), Revision 1, and changes nothing in it. Hartree atomic units throughout.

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

The grids are nested: each smaller grid is the central block of every larger one. The tilt `F x` and the static potential are evaluated on each grid from the same formulas, so a larger box differs from a smaller one only beyond the smaller walls. The reference box is never a candidate for Dataset v1. Jack added it on 14 December 2026 so that the largest candidate has something to be compared with.

The new run holds 24 trajectories (3 sentinels × 2 sectors × 2 new variants × 2 drives). The 24 reused trajectories are read from `pilot-001` and never rewritten. They count only while the pilot's latest check is a finished, current PASS and each archive has the SHA-256 in the pilot's manifest.

## 2. Definitions

For boxes a inside b, with N electrons, at every stored frame:

- **Distance.** `D_ab(t) = dx Σᵢ |ext(n_a)ᵢ − n_b,ᵢ| / (2N)`, summed over the grid of b, where `ext` extends `n_a` with zeros beyond its walls. Nothing is renormalised or interpolated. This is the comparison of brief §4.
- **First crossing.** The first stored time at which `D_ab` exceeds a level, for the levels 10⁻⁶ and 10⁻⁴. "Not crossed" if it never does within 32 a.u. The resolution is one frame, 0.05 a.u.
- **Induced-response ratio.** With `δn(t) = n(t) − n(0)` from each run's own initial density, `Σ |δn_b − ext(δn_a)| / Σ |δn_a|` over space and time. As in brief §4, with the smaller box in the denominator.
- **Mass beyond a radius.** `M_b(r, t) = dx Σ n_b,ᵢ(t)` over the points with `|xᵢ| > r`.
- **Inward mass through a surface.** From the stored link flux `j_link` of run b, at the two links that join the last interior point of box a to its wall position: the time integral of the inward part of the flux, summed over both sides. Trapezoid rule over the stored frames.
- **Pairs.** The three among the candidates (`nom`|`wide`, `nom`|`g208`, `wide`|`g208`) and each candidate against the reference.

## 3. What is measured

For every pair, sentinel and sector, on B+: D at every frame, both first crossings, the maximum D and its time, the largest pointwise density difference with its position and time, the induced-response ratio, the largest difference in first moment X, and the largest mass beyond the smaller wall. On Z: D at every frame.

As evidence of reflection: the signed density difference in space and time, the mass beyond each candidate wall radius against time in the reference run, the front speed that the arrival times imply, and D against the square root of the escaped mass. The edge populations of all 168 nominal pilot trajectories are compared by drive, to show whether B+ is the most demanding drive in the pilot.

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
| Provenance and coverage | One source revision. All 24 planned trajectories stored, none unplanned, none unreadable. |
| Reused evidence | The pilot's latest check is a finished, current PASS that covers S3, D3 and A3. Each reused archive matches the pilot manifest. |
| Agreement at rest | Every pair at frame 0, and every pair of Z runs at every frame, D ≤ 10⁻⁶. |
| Exact relations | For nested boxes a, b, c at every frame, `D_ac ≤ D_ab + D_bc`. For every pair, `D_ab ≥ M_b(wall of a) / N`. Both hold to round-off for densities that conserve number. |
| Independent route | For the cases the reviewer froze, D between the stored density and the reviewer's independent density ≤ 10⁻⁶ at every frame, on the new grids. |

The first crossings, maxima, ratios and reflection measures are measurements. They decide nothing in the check.

## 5. The reference and the adequacy rule

**Reference certificate.** The reference stands in for an unbounded domain only while nothing has come back from its own walls. It is trusted at a level of D only while the inward mass through ±20.9 bohr in the reference run is too small to move D by that level. The bound that turns inward mass into a limit on D is fixed in `box.py` before the official run and stated in the report. The independent reviewer derives its own bound before seeing it. Times after the certificate lapses are reported as "reference not certified" for that level.

**Adequacy rule,** chosen by Jack on 14 December 2026 before any new measurement. A candidate box is adequate up to the first time its density departs from the certified reference by D = 10⁻⁴, taking the earliest such time over the six sentinel systems. The 10⁻⁶ crossing is reported beside it. The recommendation is the smallest adequate box with the longest adequate duration up to 32 a.u. If no candidate is adequate for the whole 32 a.u., the report gives the adequate duration of each box, and any weighing of duration against token count is labelled as the lead's judgement. Jack decides.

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
