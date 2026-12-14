# LQM project state

| Field | Value |
| --- | --- |
| Current experiment | E001 · Ground-truth electron density trajectories |
| Issue | None linked |
| Brief | [experiments/E001/brief.md](experiments/E001/brief.md), Athena's Revision 1 of 14 December 2026 UTC. SHA-256 `c6423f6f17973c915ec850af63e4773f7b006e666056a907f30a3af57d620fca`. |
| Base commit | `440d981` on `main`, the revision the brief was reviewed at |
| Working branch | `claude/e001-pilot`, pushed by Jack at `b1fb747` as [PR #6](https://github.com/JackWetherell/lqm-density-propagation/pull/6). Later commits are local until Jack pushes them. |
| Merged evidence | E000: [PR #1](https://github.com/JackWetherell/lqm-density-propagation/pull/1) from `claude/e000-idea` merged at `a4ea7c7`. Jack accepted E000 on 2026-12-13. |
| Stage | E001a (calibration) and E001b (pilot of twelve matched families) are complete and reported. Athena reviewed PR #6 at `b1fb747` and asked for changes. Her eight findings are fixed with regression tests, and the preserved runs were checked again. Work has stopped for Jack's decision. E001c has not started. |
| Runs | Calibration `cal-001` at code `c5ddd86`. Pilot `pilot-001` at code `a2b5bce`. The two commits differ only in review and notebook files. Clean-clone reproductions `cal-r01` (at `c5ddd86`), `cal-r02` (at `a2b5bce`) and `pilot-r01` (partial: S1, D1, A1, at `a2b5bce`). Each run has `check-001` from the first checker and `check-002` from the corrected one. All under `runs/E001/`, local. |
| Subagents | Five workers are defined in [.claude/agents/](.claude/agents/), with shared rules in [.claude/subagents.md](.claude/subagents.md), merged in [PR #5](https://github.com/JackWetherell/lqm-density-propagation/pull/5) at `440d981`. |
| Latest result | E001 report, revision 2. Calibration: largest D to the independent route 2.5 × 10⁻¹³ against 10⁻⁶, all 14 planted faults rejected. Pilot: 204 of 204 trajectories stored, no family quarantined, 144 of 144 driven trajectories resolved, no state file written. Box and grid response ratios at most 0.027 and 0.028 against a proposed 0.10, with the nominal box differing from the wider box by D up to 2.6 × 10⁻³ late in the run. The rechecks with the corrected checker pass with the same values. See [experiments/E001/report-r2/report.md](experiments/E001/report-r2/report.md) and [report.pdf](experiments/E001/report-r2/report.pdf) for the verdict. The first report is kept at [experiments/E001/report/](experiments/E001/report/). Reviewer's scorecards: [check-001](experiments/E001/review/scorecard.md) and [check-002](experiments/E001/review/scorecard-check-002.md). |
| Pending decision | Jack chooses whether to freeze Dataset v1, revise the physics or sampling, or stop. The lead recommends settling the box with one small study before freezing. |
| Next owner | Jack pushes the revision and decides on E001. Athena reviews the revision and settles the open points for a Revision 2 of the brief. |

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
