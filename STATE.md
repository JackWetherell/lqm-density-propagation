# LQM project state

| Field | Value |
| --- | --- |
| Current experiment | E000 · Validate the iDEA data path |
| Issue | None linked |
| Brief | [experiments/E000/brief.md](experiments/E000/brief.md), transcribed from `Project-Workflow.pdf` v1.0 page 5 |
| Base commit | `a782c90` on `main` |
| Working branch | `claude/e000-idea`, local only |
| Stage | 04 · Claude implements and runs |
| Latest result | Independent CPU reference reproduced on Holly. iDEA comparison pending. |
| Pending decision | None yet |
| Next owner | Claude Code |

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
