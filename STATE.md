# LQM project state

| Field | Value |
| --- | --- |
| Current experiment | E001 · Ground-truth electron density trajectories |
| Issue | None linked |
| Brief | [experiments/E001/brief.md](experiments/E001/brief.md), Athena's Revision 1 of 14 December 2026 UTC. SHA-256 `c6423f6f17973c915ec850af63e4773f7b006e666056a907f30a3af57d620fca`. |
| Base commit | `440d981` on `main`, the revision the brief was reviewed at |
| Working branch | `claude/e001-pilot`, local only |
| Merged evidence | E000: [PR #1](https://github.com/JackWetherell/lqm-density-propagation/pull/1) from `claude/e000-idea` merged at `a4ea7c7`. Jack accepted E000 on 2026-12-13. |
| Stage | E001 implementation and tests. No official E001 run exists yet. E001a (calibration) comes first, then E001b (twelve matched families). E001c is a proposal for later approval. |
| Subagents | Five workers are defined in [.claude/agents/](.claude/agents/), with shared rules in [.claude/subagents.md](.claude/subagents.md), merged in [PR #5](https://github.com/JackWetherell/lqm-density-propagation/pull/5) at `440d981`. |
| Latest result | E000 `run-001` at code `ec1ce20` passes every acceptance check. Largest D(iDEA, reference) is 6.0 × 10⁻¹⁴ at s = +1, t = 4.00 a.u., against a limit of 10⁻⁶. All five deliberate errors fail. See [experiments/E000/report.md](experiments/E000/report.md) and the errata under Decisions. |
| Pending decision | After the E001 pilot report, Jack chooses whether to freeze Dataset v1, revise the physics or sampling, or stop. |
| Next owner | Claude implements E001 with the five workers, runs E001a and E001b, and returns the lab report to Jack. |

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
