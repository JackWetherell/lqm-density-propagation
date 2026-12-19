---
name: e003-v2-clean-clone-method
description: Method and timings for repeating E003 Dataset v2 generation from a clean clone (no results)
metadata:
  type: reference
---

# E003 Dataset v2 repeat (2026-12-19)

- Clone recipe as in [[clean-clone-method]] (`git clone --no-local`). One nohup `seq.sh` with a `step name cmd` helper; run `--verify`, `--preflight --run-id <pre>`, generation, then `pytest experiments/E003 -q`.
- Timings (1 thread, 16 cpus): verify under 1 s, pre-flight 2 s, generation 106 s (1200 archives, 386 MB, RSS about 95 MiB), pytest 12 s (282 tests).
- Generation logs one `Ground state u on 128 points` line per system; filter it from logs and delete the raw log, since it carries test-family energies.
- Run dir holds `record.json`, `log.txt`, `trajectories/`; pre-flight dir holds only `preflight.json`. `record.json["sessions"][0]` has code_sha, wall_s, thread_env.
- Compare by file name; family split comes from `experiments/E001/v1_families.csv` (columns `id`, `split`). Run the script with `python3 -I`.
- Clone tree stays clean after the run (only ignored `runs/`, caches).
