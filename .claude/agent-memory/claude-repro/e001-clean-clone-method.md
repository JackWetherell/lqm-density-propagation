---
name: e001-clean-clone-method
description: Method and pitfalls for repeating an E001 stage-a calibration from a clean clone (no results)
metadata:
  type: reference
---

# E001 stage-a clean-clone reproduction (2026-12-13)

- Same clone recipe as [[clean-clone-method]]. Commands: pytest on `experiments/E001 agent_connection` (about 1 min), `run.py --stage a`, `check.py --stage a`, `compare_runs.py <main>/runs/E001/<recorded> <run> --out runs/E001/<id>-compare`. Each run under 30 s except pytest. Run them with `OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1`.
- Every command writes only under `runs/` (ignored by git) plus `__pycache__` and `.pytest_cache`, so `git status --porcelain` stays empty after the run. Use `--ignored` and `find -newer .git/HEAD` to list what was created.
- `compare_runs.py` writes `comparison.json` with a per-trajectory `max_d`, `frame` and `max_abs_density_difference_per_bohr`; it is enough to cross-check a hand computation. The manifest hash differs between repeats (it hashes archives, which are not bitwise reproducible), so a different manifest hash is not a finding.
- `outcome.json["checks"]` rows have keys `id`, `status`, `worst`, `cases`...; `["faults"]` rows have `fault`, `sector`, `caught`. Diff them as dicts keyed on id.
- `validate.audit_run_tree(dir)` can be called by plain path on a run directory in the main checkout (read-only).
- Spot check by hand: dx from `x[1]-x[0]`, N from the `sector` scalar (`1e`/`2e`), D per frame is `dx*|a-b|.sum(axis=1)/(2N)`. Run helper scripts with `python -I`; pass paths as arguments.
- The environment's `OMP/MKL` thread variables are unset on this machine; only the two exported ones are set.

## Stage-b partial pilot (added 2026-12-13)

- Pilot commands add `--families S1,D1,A1` to `run.py --stage b` and `check.py --stage b`; `--calibration` points at a calibration run in the same clone (needs its own fresh `cal-<id>`, run and checked first). `compare_runs.py` takes no family flag and picks up `partial` from the runs. About 90 s for the partial run, about 1 s for its check.
- `bc` is not installed here. Time commands with `date +%s%N` arithmetic in bash. Wrap each command in a small script that logs to scratch and prints rc, wall and the log tail.
- `run.json`, the manifest `header` and `outcome.json` all carry `partial` and `family_filter`; `run.json` has `planned_trajectories`. The manifest `trajectories` list entries carry `family_id`, `drive_id`, `file`; sector is in the file name (`.1e.`/`.2e.`). Archive file names replace `+` with `p` and `-` with `m`.
- A filtered check drops the `resolution.*` rows (they need S3/D3/A3) and shrinks coverage, leak comparisons and window-count scope. Diff outcome `checks` as dicts keyed on `id` and list the unmatched ids separately; the "worst" case names differ because the scope differs.
- Archive keys for spot checks: `n` (density, frames x grid), `x`, `t`, `v0`, `u`, `sector`.
- Plain `python -I` with `sys.path.insert(0,'experiments/E001')` is enough to import `validate` in a clone.
