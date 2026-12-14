# LQM project state

| Field | Value |
| --- | --- |
| Current experiment | E000 · Validate the iDEA data path |
| Issue | None linked |
| Brief | [experiments/E000/brief.md](experiments/E000/brief.md), transcribed from `Project-Workflow.pdf` v1.0 page 5 |
| Base commit | `a782c90` on `main` |
| Merged evidence | [PR #1](https://github.com/JackWetherell/lqm-density-propagation/pull/1) from `claude/e000-idea` merged at `a4ea7c7`. |
| Stage | E000 evidence is on `main`. [PR #2](https://github.com/JackWetherell/lqm-density-propagation/pull/2) added [agent coordination](agent_connection/README.md). The scientific decision is separate. |
| Subagents | Five workers are defined in [.claude/agents/](.claude/agents/), with shared rules in [.claude/subagents.md](.claude/subagents.md), on branch `claude/subagents`. This is infrastructure and starts no experiment. |
| Latest result | `run-001` at code `ec1ce20` passes every acceptance check. Largest D(iDEA, reference) is 6.0 × 10⁻¹⁴ at s = +1, t = 4.00 a.u., against a limit of 10⁻⁶. All five deliberate errors fail. See [experiments/E000/report.md](experiments/E000/report.md). |
| Pending decision | Whether to accept, revise, rerun or stop E000. |
| Next owner | Jack decides on E000. Record the decision and agree a brief before E001. |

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
