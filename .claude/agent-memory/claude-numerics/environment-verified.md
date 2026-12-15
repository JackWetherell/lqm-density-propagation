---
name: environment-verified
description: Interpreter and library versions, thread control and mailbox commands, each with the date verified
metadata:
  type: reference
---

# Environment and tools, as verified

## 2026-12-13

- `.venv/bin/python` in the main checkout reports Python 3.11.4, NumPy 2.4.6 and SciPy 1.17.1. Both library versions match their pins in `requirements-lock.txt`.
- NumPy's BLAS and LAPACK are the bundled scipy-openblas 0.3.31. The machine has 16 logical CPUs.
- `threadpoolctl` is not installed. Use `numpy.show_config(mode="dicts")` to see the BLAS build, and the `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` variables to set threads.
- Wrap a scratch computation in the shell's `time` and read the `user` line for CPU time. Inside Python, `time.process_time()` gives the same total across threads.
- Mailbox reads: `python3 agent_connection/mail.py inbox claude-numerics` and `python3 agent_connection/mail.py thread <thread>`. A read fetches only the mailbox branch, with `--no-write-fetch-head`, and left `git status` unchanged.
- In a stand-in run, where the definition is adopted by hand, the notebook directory is not created automatically and dedicated search tools may be absent. `find` and `grep` through the shell do the job.
- Other agents can be writing their notebooks in the same checkout during a task, so `git status` may show untracked files that are not mine. Leave them alone and do not read them.

## 2026-12-14

- Verified: the venv has no `ruff` and no `pyflakes`. For my own files I used `awk 'length > 100'` and a short `ast` walk for unused imports and locals.
- Verified: an experiment directory without `__init__.py` is put on `sys.path` by pytest's default import mode, so sibling modules import by bare name from its test files. `-p no:cacheprovider` keeps scratch runs from writing a cache.
- Verified with SciPy 1.17.1: `scipy.linalg.eigh_tridiagonal(..., lapack_driver="stev")` for all eigenpairs, `select="i"` for the lowest few, `scipy.sparse.linalg.splu`, `scipy.special.jv` on an integer order array, and CSR times an (n, 2) real array. On one thread every route built from these reproduced its arrays bitwise on a repeated call.
- From a worktree, run the main checkout's interpreter by absolute path. The worktree has its own ignored `runs/`. My notebook is read and written in the main checkout, not in the worktree.
- `git log -1 --date=format-local:'%Y-%m-%dT%H:%M:%SZ' --format='%cd'` with `TZ=UTC` prints a commit's time in UTC.
- Verified: `/usr/bin/time` is not installed. Use bash's `time` keyword with `TIMEFORMAT='cpu %U user %S sys %R wall'` inside a small wrapper script.
- Verified: `ls -d <copies>/* | xargs -P 4 -I{} bash run_one.sh {}` runs one single-threaded check per copy, four at a time. A full calibration check took a little over 20 CPU-seconds, so sixteen corrupted copies cost about six CPU-minutes. Count that against the compute limit before choosing how many to plant.
- Verified: `git merge-base --is-ancestor <freeze> <measurement>` shows that a freeze commit is in the history of the measured code.
- `/tmp` is a tmpfs with tens of gigabytes free (checked with `df -h /tmp`). Sixteen copies of a 20 MB run plus the checker's own outputs came to about 600 MB.

## 2026-12-15

- Verified: four single-thread, memory-bound jobs run at once each took about twice the CPU time they take alone (the large sparse products compete for memory bandwidth). A compute allowance counted in CPU time is spent faster in parallel. Run such jobs one at a time, or budget double.
- Verified again: an uncompressed `numpy.savez` archive is byte-deterministic on one machine. A full recomputation after a tables-only change reproduced every frozen SHA-256.
- Verified: `ast.dump(ast.parse(a)) == ast.dump(ast.parse(b))` shows that two versions of a module differ in comments only.
- Verified: a checker run from the main checkout records a dirty tree when another agent has uncommitted edits there. Diff the modules the check imports against the reviewed commit before and after.
- The head of the working branch can move during a review. Record the revision reviewed and diff the reviewed functions against the new head before returning.
