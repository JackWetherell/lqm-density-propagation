---
name: tools-verified
description: '`.npz` hash reproducibility under NumPy 2.4.6, mail helper, reading the PDFs, commands that worked'
metadata:
  type: reference
---

# Tools and library behaviour, verified

## 2026-12-13 · `.npz` file hashes (NumPy 2.4.6, Python 3.11.4)

- `np.savez` wrote zip members with a fixed 1980-01-01 timestamp and no compression. Saving the same arrays under the same keyword order twice, 2.5 s apart, gave byte-identical files and the same SHA-256. `np.save` (`.npy`) was byte-identical too.
- I had expected the zip to embed the wall-clock time and the hashes to differ. That was wrong for this version. Recheck after any NumPy upgrade. `np.savez_compressed` is untested, and its bytes would also depend on zlib.
- Member order follows keyword order, so build the dict in a fixed order.
- A container-independent content hash is cheap insurance: SHA-256 over, for each name in sorted order, `name|dtype.str|shape|` followed by the C-order bytes. It survives a change of container or NumPy version. The file hash stays the integrity check.
- Load with `np.load(path, allow_pickle=False)`. `.files` lists the names without reading the arrays.

## 2026-12-13 · Mail helper

- `python3 agent_connection/mail.py inbox claude-data` and `... thread <thread>` fetch first and exit non-zero if the fetch fails. A printed inbox is therefore current, not cached.
- An empty inbox prints `No messages for claude-data at <mailbox commit>`.

## 2026-12-13 · Reading the PDFs

- The Read tool with `pages` renders both PDFs as legible page images.
- Proposal page 3 carries data rules as well: scaling from training data only, the grid and patch sizes, and the fields of input designs A, B and C. The definition's reading list names only pages 2, 4 and 6.

## 2026-12-13 · Commands

- Environment check: `.venv/bin/python -c "import sys, numpy; print(sys.version, numpy.__version__)"`.
- Fast smoke test: `.venv/bin/python -m pytest experiments/E000/test_residuals.py -q`. It needs no run directory and takes well under a second.
- Scratch scripts that read run data: keep them in scratch, pass the run directory as an argument, and run them with `.venv/bin/python -I`.
- In a stand-in session the Grep and Glob tools may be absent. `grep -n` and `find` through Bash do the job.
