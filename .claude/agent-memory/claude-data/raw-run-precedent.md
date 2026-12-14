---
name: raw-run-precedent
description: What an E000-style run directory gives a manifest and what it lacks
metadata:
  type: reference
---

# The E000-style raw run as a dataset source

2026-12-13. Read from `runs/E000/run-001/` (local, ignored) and `experiments/E000/idea_adapter.py`. Layout facts only, no values.

## What is there

- `idea.npz`: `x` (points,), `t` (intervals + 1,), `signs` (trajectories,), `n` (trajectory, frame, point). All float64 except `signs`, which is int64. This is the density computed directly from the wavefunction, the one STATE.md names as the candidate.
- `idea_observable.npz`: the same layout with iDEA's renormalised observable. `raw.npz`: wavefunctions, norms and the ground state. It is about 8 MB per trajectory at this grid, against about 50 kB for the density.
- `run.json` top-level keys: `command`, `started_utc`, `code_sha`, `code_dirty`, `solver`, `python`, `numpy`, `scipy`, `platform`, `cpu_count`, `thread_env`, `precision`, `seeds`, `config`, `ground_state`, `trajectories`, `timings_s`, `sha256`.
- `config` carries the grid, time step, interval counts, well and tilt parameters with units in the key names, the electron string, the stencil and the interaction as a display string.
- `sha256` covers the three `.npz` files. Recomputing them takes one line of `hashlib`.
- All trajectories in one run share one ground state, so frame 0 is the same array for each of them.

## What a manifest cannot take from it

- No `run_id` or experiment field. The ID exists only as the directory name and inside `command`.
- `command` holds the absolute path of the interpreter. Never copy it into a tracked manifest. Reference the run by ID and `code_sha`.
- No drive array and no `v0` array. Both have to be rebuilt from `config` plus the brief. An alignment test on a rebuilt drive is circular unless it also uses the densities (see [windows-and-alignment.md](windows-and-alignment.md)).
- The functional forms (Gaussian wells, linear tilt) are implied by key names and not recorded. The interaction is a string, not parameters.
- A trajectory is identified only by its position on axis 0 and its `signs` value. That does not generalise beyond one drive shape.
- Nothing says which `.npz` is the canonical density. The files carry no units, axis names or schema version.
- Three package versions are recorded, but no hash of the lock file.
- `ground_state` and `trajectories` are diagnostics. A builder can use them as quality gates. They are results, so they do not belong in this notebook.
