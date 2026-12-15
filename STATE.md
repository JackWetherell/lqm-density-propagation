# LQM project state

| Field | Value |
| --- | --- |
| Current experiment | E001 · Ground-truth electron density trajectories. Current work: the box study Jack asked for on 2026-12-14. |
| Issue | None linked |
| Brief | [experiments/E001/brief.md](experiments/E001/brief.md), Athena's Revision 1 of 14 December 2026 UTC. SHA-256 `c6423f6f17973c915ec850af63e4773f7b006e666056a907f30a3af57d620fca`. The box study follows [experiments/E001/box_protocol.md](experiments/E001/box_protocol.md), Revision 2, written by Claude from Jack's instruction and amended before any official run. Its SHA-256 is in the commit that adds it and in the run record. |
| Base commit | `db8a58f` on `main`, which holds E001a, E001b and both report revisions |
| Working branch | `claude/e001-box`, local. Jack authorised one push of this branch when the report is committed. `claude/e001-pilot` is merged as [PR #6](https://github.com/JackWetherell/lqm-density-propagation/pull/6) and [PR #8](https://github.com/JackWetherell/lqm-density-propagation/pull/8). |
| Merged evidence | E000: [PR #1](https://github.com/JackWetherell/lqm-density-propagation/pull/1) from `claude/e000-idea` merged at `a4ea7c7`. Jack accepted E000 on 2026-12-13. |
| Stage | E001a and E001b are complete, reviewed and merged. The box study is in progress: sentinels S3, D3 and A3, both sectors, drives Z and B+, walls ±12.9, ±16.9 and ±20.9 bohr, with ±40.9 bohr as a reference only and ±80.9 bohr to certify the reference. A review of the data pipeline against the proposed eight-frame training scheme runs beside it. E001c has not started. |
| Runs | Calibration `cal-001` at code `c5ddd86`. Pilot `pilot-001` at code `a2b5bce`. The two commits differ only in review and notebook files. Clean-clone reproductions `cal-r01` (at `c5ddd86`), `cal-r02` (at `a2b5bce`) and `pilot-r01` (partial: S1, D1, A1, at `a2b5bce`). Each run has `check-001` from the first checker and `check-002` from the corrected one. All under `runs/E001/`, local. |
| Subagents | Five workers are defined in [.claude/agents/](.claude/agents/), with shared rules in [.claude/subagents.md](.claude/subagents.md), merged in [PR #5](https://github.com/JackWetherell/lqm-density-propagation/pull/5) at `440d981`. |
| Latest result | E001 report, revision 2. Calibration: largest D to the independent route 2.5 × 10⁻¹³ against 10⁻⁶, all 14 planted faults rejected. Pilot: 204 of 204 trajectories stored, no family quarantined, 144 of 144 driven trajectories resolved, no state file written. Box and grid response ratios at most 0.027 and 0.028 against a proposed 0.10, with the nominal box differing from the wider box by D up to 2.6 × 10⁻³ late in the run. The rechecks with the corrected checker pass with the same values. See [experiments/E001/report-r2/report.md](experiments/E001/report-r2/report.md) and [report.pdf](experiments/E001/report-r2/report.pdf) for the verdict. The first report is kept at [experiments/E001/report/](experiments/E001/report/). Reviewer's scorecards: [check-001](experiments/E001/review/scorecard.md) and [check-002](experiments/E001/review/scorecard-check-002.md). |
| Pending decision | After the box report: Jack, with Athena, chooses the box and duration for Dataset v1, and whether to freeze it. Nothing is pending from Jack while the study runs. |
| Next owner | Claude Code completes the box study and its report, then stops. |

## Environment

Use the project-local virtual environment for all commands. It holds the reference dependencies and iDEA together.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

Holly uses Python 3.11.4. `requirements-lock.txt` records all 103 resolved packages. `requirements.txt` lists the five the project uses directly.

## Decisions

Append dated entries with the evidence SHA where one exists.

- **2026-12-12 · Jack.** Use one project-local `.venv` throughout, with `iDEA-latest` installed from PyPI, so that Athena can reproduce the same setup. No evidence SHA.
- **2026-12-12 · Jack.** The adapter computes the spin-summed density directly from iDEA's time-dependent wavefunction, without renormalising. iDEA's own density observable is recorded alongside as a cross-check, because it renormalises every frame. No evidence SHA.
- **2026-12-12 · Jack.** Local commits only on `claude/e000-idea`. No push, pull request or issue until authorised. No evidence SHA.
- **2026-12-12 · Jack.** Proceed with E000 as proposed, with Python 3.11.4, `iDEA-latest==1.1.0`, explicit `stencil=3` and the pulse in `v_ptrb` rows 1 to 20. Record all resolved dependencies. Add negative controls for incorrect pulse indexing and for artificial wavefunction norm drift. Athena has run the calibration separately, so Claude completes this implementation independently for comparison. Return the E000 report before any work on E001. No evidence SHA.
- **2026-12-13 · Jack.** Claude works with five subagents, one for each Claude-side function in the workflow: `claude-solver`, `claude-data`, `claude-model`, `claude-numerics` and `claude-repro`. Each uses its name as its mailbox address. The lead session keeps integration, commits, reports, official runs and the GPU queue. No evidence SHA.
- **2026-12-13 · Jack.** Every subagent keeps a persistent notebook. Claude had recommended none, to keep the reviewer and reproducer fresh. The notebooks are tracked under `.claude/agent-memory/` so that Jack and Athena can read them. They hold methods and pitfalls only, never an experiment's values or results, nor details of a reviewed implementation. No evidence SHA.
- **2026-12-13 · Jack.** E000 is accepted, with two errata to its report noted here. E000's files stay frozen. Evidence `a4ea7c7`.
  - Line 123 of the report quotes ‖Δt·H‖₁ ≈ 5.1 as the norm on which SciPy chooses its step. SciPy first subtracts the mean diagonal, and the norm it selects on is about 2.64 (2.635 free, 2.645 driven). The Taylor degrees of 26 and 27 stand.
  - The control named "Pulse one row early" puts the pulse in `v_ptrb` rows 0 to 19. iDEA never reads row 0, so the control applies a pulse one interval short and not a pulse shifted one interval early.
- **2026-12-13 · Jack.** E001 proceeds on Athena's brief, Revision 1, as planned with Claude: E001a, then E001b, then stop for the pilot report. The one-electron sector runs through `iDEA.methods.interacting` with `electrons="u"`, the same code path as the two-electron runs, with one test against `non_interacting`. No evidence SHA.
- **2026-12-13 · Jack.** For E001, `claude-numerics` works in its own worktree, created at a commit that holds the brief and the file schema and no implementation. Each freeze is a commit on the local branch `claude/e001-numerics`. No evidence SHA.
- **2026-12-13 · Jack.** All E001 code lives in `experiments/E001/` as flat modules. Reusable parts move to a shared package when the E002 brief shows what it needs. No evidence SHA.
- **2026-12-14 · Jack.** E001a and E001b are merged with both report revisions. Settle the simulation box before freezing Dataset v1. Run the box study on S3, D3 and A3 in both sectors under B+, with walls ±12.9, ±16.9 and ±20.9 bohr at 0.2 bohr spacing (128, 168 and 208 points), a time step of 0.05 a.u. and 32 a.u., reusing validated trajectories. Keep the validation standards and the ban on saved wavefunctions. Report in PDF and Markdown, on a new branch, then stop. Do not generate Dataset v1 or train until Jack has reviewed the findings with Athena. Evidence `db8a58f`.
- **2026-12-14 · Jack.** Add walls ±40.9 bohr (408 points) as a reference box only, never a candidate. Claude had pointed out that the largest of three boxes would have nothing to be compared with. No evidence SHA.
- **2026-12-14 · Jack.** Adequacy rule for the recommendation, fixed before measuring: a box is adequate up to the first time its density departs from the reference by D = 10⁻⁴. The 10⁻⁶ crossing is reported beside it. No evidence SHA.
- **2026-12-14 · Jack.** Claude pushes `claude/e001-box` to `origin` once, without force, when the report is committed. Jack opens the pull request. No evidence SHA.
- **2026-12-14 · Jack and Athena, proposed.** Training approach for the first transformer, of about 3.17 million parameters, described in [vizualisation/LQM-Architecture.pdf](vizualisation/LQM-Architecture.pdf): eight density frames in, eight future frames predicted at once, advance by one predicted frame at inference, paired forward passes in training with a consistency loss over the seven overlapping predictions, stationary ground-state starts in training, overlapping windows at stride one, a split by potential family before windows are made, and autonomous rollouts as the main test of generalisation. Claude reviews whether the data pipeline supports this and assesses the proposed dataset's diversity, repeated examples and overfitting risk. The transformer is not to be implemented yet. No evidence SHA.
- **2026-12-15 · Claude, lead developer. Not a decision of Jack's: reported to him and open to reversal.** Protocol Revision 2 of the box study, made before any official run. `claude-numerics`, working blind from the equations, showed that the reference certificate of Revision 1 was unsound: it integrated the inward part of a net current, which cannot see a returning wave under a stronger outgoing one. Revision 2 adds a certifier box with walls at ±80.9 bohr (808 points), which measures the reference's error inside each candidate box, and requires the independent route on every grid. The certifier is never a candidate and does not replace the ±40.9 bohr reference. The official run grows from about 7 to about 35 minutes of one-thread compute. Jack's reference box and adequacy rule are unchanged. Evidence: the reviewer's frozen predictions at `5618639` on `claude/e001-box-numerics`.
