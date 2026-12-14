---
name: pitfalls
description: Verified quirks with dates
metadata:
  type: reference
---

# Pitfalls and tool behaviour

- 2026-12-13: `residuals.py` writes `residuals.csv` and a PNG into the tracked `experiments/E000/` unless `--out` is given. In a clone this dirties the tree after step 1 has already confirmed it clean. Do the clean-tree check before running it, and report the two modified files as expected output, not as a failure. (Consider `--out <scratch>`, but that departs from the documented command.)
- 2026-12-13: `agent_connection/mail.py inbox <name>` works with plain python3 and no arguments beyond the name; `thread <name>` reads a thread.
- 2026-12-13: adapter output is dominated by tqdm progress bars on stderr; pipe through `tail` or redirect to a log.
- 2026-12-13: iDEA's eigensolver start vector is unseeded, so repeat runs are never bitwise identical; compare with a tolerance.
