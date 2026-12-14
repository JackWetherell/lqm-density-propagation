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
