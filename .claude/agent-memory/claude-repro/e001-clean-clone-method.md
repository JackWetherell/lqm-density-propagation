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
