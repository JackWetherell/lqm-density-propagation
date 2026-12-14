---
name: clean-clone-method
description: Setup, commands, pitfalls that bit the first run
metadata:
  type: reference
---

# Clean-clone reproduction method (2026-12-13)

- `git clone <main checkout> <scratch>/clone && git checkout --detach <sha>`; check `git status --porcelain` is empty and `git rev-parse HEAD` matches.
- Call the main checkout's `.venv/bin/python` by absolute path from inside the clone (it is a symlink to python3 and works; the clone has no .venv, runs/ or data/).
- Export `OPENBLAS_NUM_THREADS=1` before every command, as the report does.
- Order: adapter (fresh run ID), `reference.py --check`, `residuals.py`, then pytest with `E000_RUN_DIR=runs/E000/<id>`.
- Per-control verdicts are printed in the pytest log with `-rP`; grep for `REVIEW`/`PASS` lines.
- Compare with the recorded run: load both `idea.npz`, check `x`, `t`, `signs` equal, then D = dx * sum|a-b| / 4 over the last axis; `cmp` for bitwise identity. Run helper Python with `-I`.
- Timing: `bc` is not installed on this machine; use `python3 -c` or bash `SECONDS`/`time` instead.
