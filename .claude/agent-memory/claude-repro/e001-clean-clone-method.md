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
## Full box-study reproduction (added 2026-12-14)

- Chain: pytest, `run.py/check.py --stage a`, `--stage b --calibration <cal> --families S3,D3,A3`, `--stage box --pilot <pilot>`, then three `compare_runs.py` calls. Each needs the earlier run in the same clone, so a failure upstream breaks the later ones.
- Use one driver script (`seq.sh`) that runs each command with `step name cmd...`, logging to `<scratch>/logs/NN_name.log` and appending `rc` and wall time to `summary.txt`; start it with nohup in the background.
- Tool behaviour: a foreground bash wait is moved to the background after 180 s whatever the timeout, so wait with repeated loops of at most 170 s (`until grep DONE summary.txt`) and ignore the stale completion notices.
- Timings (one thread, machine shared): pytest 180 s (1100+ tests), stage a 23 s + check 20 s, pilot S3/D3/A3 450 s + check 3 s, box run 2340 s, box check 274 s, comparisons a few seconds. Total about 55 min. The box run holds 36 archives, about 260 MB.
- Quick storage audit: `validate.audit_run_tree(d)['state_files']` per run, a dtype scan of every npz for kind `c`, and `find runs -type f ! -name '*.npz'` (expect run.json, manifest.json, log.txt, outcome.json, residuals.csv, comparison.json).
- `comparison.json` carries `recorded_code_sha` and `reproduction_code_sha`, which show the revision difference for older recorded runs.
- Plain `python -I` with `sys.path.insert(0,'experiments/E001')` is enough to import `validate` in a clone.

## LW stage reproduction (added 2026-12-15)

- Commands: `run.py --stage lw --run-dir runs/E001/<id>`, `check.py --stage lw --run-dir ...`, `compare_runs.py <main>/runs/E001/<recorded> runs/E001/<id> --out runs/E001/<id>-compare`. Wrap in one nohup `seq.sh` as before.
- Timings (one thread, machine shared with a reviewer): run 3167 s (estimate was 42 min), check 574 s, compare 3 s. Peak RSS about 6.7 GiB. Run dir about 340 MB, check writes its own `checks/check-001/independent` npz files inside the run dir.
- Check prints one `PASS`/`REVIEW` line per row and a final overall verdict line; compare prints `PASS` as its last line.

## v1 one-electron stage reproduction (added 2026-12-16)

- Commands: pytest on the three `test_v1_*.py` files (14 s), `run.py --stage v1 --sectors 1e` (about 21.5 min, 1 thread, shared machine), `check.py --stage v1 --sectors 1e` (about 6.5 min), `compare_runs.py <main>/runs/E001/<recorded> runs/E001/<id> --out runs/E001/<id>-compare` (about 90 s). One nohup `seq.sh` again.
- Run dir about 10.6 GB (1680 npz of 6.3 MB); clone about 11 GB on the tmpfs. Peak RSS of the run about 118 MiB.
- Tool behaviour (2026-12-16): standalone `sleep N` and `sleep` chained before another command are blocked; use `timeout 100 bash -c "until grep -q DONE f; do sleep 5; done"` repeatedly.
- `run.json["disk"]` carries `wavefunction_files_written`. `compare_runs` writes only `comparison.json`; its stdout is 4 lines plus PASS.
- The main checkout may be dirty from other agents' work; that is not the clone's state.
