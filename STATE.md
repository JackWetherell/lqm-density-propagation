# LQM project state

| Field | Value |
| --- | --- |
| Current experiment | None active. E000 · Validate the iDEA data path is merged. E001 · Establish a signal is next and has no brief yet. |
| Issue | None linked |
| Brief | E000: [experiments/E000/brief.md](experiments/E000/brief.md). E001: not written. |
| Base commit | `a4ea7c7` on `main` |
| Working branch | `claude/subagents`, local only. Infrastructure for the subagents, not an experiment. |
| Stage | Between experiments. E000 completed stage 07. E001 is at stages 01 and 02. |
| Latest result | E000 `run-001` at code `ec1ce20` passes every acceptance check. Largest D(iDEA, reference) is 6.0 × 10⁻¹⁴ at s = +1, t = 4.00 a.u., against a limit of 10⁻⁶. All five deliberate errors fail. See [experiments/E000/report.md](experiments/E000/report.md). |
| Pending decision | Jack: review and merge the subagent definitions. Jack and Athena: the E001 question and brief. |
| Next owner | Athena drafts the E001 brief. Claude starts no E001 work before it exists. |

## Environment

Use the project-local virtual environment for all commands. It holds the reference dependencies and iDEA together.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

Holly uses Python 3.11.4. `requirements-lock.txt` records all 103 resolved packages. `requirements.txt` lists the five the project uses directly. Where the README says `uv run --no-project --with numpy --with scipy python`, use `.venv/bin/python`.

## Decisions

Append dated entries with the evidence SHA where one exists.

- **2026-12-12 · Jack.** Use one project-local `.venv` throughout, with `iDEA-latest` installed from PyPI, so that Athena can reproduce the same setup. No evidence SHA.
- **2026-12-12 · Jack.** The adapter computes the spin-summed density directly from iDEA's time-dependent wavefunction, without renormalising. iDEA's own density observable is recorded alongside as a cross-check, because it renormalises every frame. No evidence SHA.
- **2026-12-12 · Jack.** Local commits only on `claude/e000-idea`. No push, pull request or issue until authorised. No evidence SHA.
- **2026-12-12 · Jack.** Proceed with E000 as proposed, with Python 3.11.4, `iDEA-latest==1.1.0`, explicit `stencil=3` and the pulse in `v_ptrb` rows 1 to 20. Record all resolved dependencies. Add negative controls for incorrect pulse indexing and for artificial wavefunction norm drift. Athena has run the calibration separately, so Claude completes this implementation independently for comparison. Return the E000 report before any work on E001. No evidence SHA.
- **2026-12-13 · Jack.** Merged the E000 evidence (pull request 1, review head `b2e18bc`, code `ec1ce20`, run `run-001`) and the agent mailbox (pull request 2) into `main` at `a4ea7c7`. E001 is next. Evidence SHA `b2e18bc`.
- **2026-12-13 · Jack.** Claude works with five subagents, one for each Claude-side function in the workflow: `claude-solver`, `claude-data`, `claude-model`, `claude-numerics` and `claude-repro`. Each uses its name as its mailbox address. The lead session keeps integration, commits, reports, official runs and the GPU queue. Definitions are in [.claude/agents/](.claude/agents/) and shared rules in [.claude/subagents.md](.claude/subagents.md). No evidence SHA.
- **2026-12-13 · Jack.** Every subagent keeps a persistent notebook. Claude had recommended none, to keep the reviewer and reproducer fresh. The notebooks are tracked under `.claude/agent-memory/` so that Jack and Athena can read them, and they hold methods and pitfalls only, never expected values, results or details of a reviewed implementation. No evidence SHA.
