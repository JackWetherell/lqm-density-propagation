---
name: environment-and-torch
description: Holly's Python and GPU as queried on 2026-12-13, what installing PyTorch would change, and the read-only commands that showed it
metadata:
  type: reference
---

# Environment and PyTorch

Entries are dated. Re-run the queries before relying on any of them, because drivers and package indexes move.

## 2026-12-13 · What the machine reported

- `.venv/bin/python` is CPython 3.11.4 on Linux x86_64 with glibc 2.44. `import torch` fails with `ModuleNotFoundError`. JAX, TensorFlow, CuPy, einops and h5py are absent too. NumPy 2.4.6, SciPy 1.17.1 and pytest 9.2.0 are present.
- One NVIDIA GeForce RTX 4090, driver 610.57.04 (open kernel module), which reports CUDA 13.3 as the newest runtime it supports. Total memory is 24,564 MiB. The desktop session holds about 1.5 GiB of it, so plan against the free figure, not the total.
- A system CUDA toolkit is installed and `nvcc` is on `PATH` (release 13.3). PyTorch wheels from PyPI carry their own CUDA runtime and do not use it.

## 2026-12-13 · What the package index reported for PyTorch

Nothing was installed. These come from index metadata only.

- The newest `torch` that pip offers this interpreter is 2.15.0, uploaded 2026-10-28. It requires Python 3.11 or newer, so 3.11 is now the oldest supported version and a later release may drop it.
- Its Linux x86_64 wheel (`cp311`, `manylinux_2_28`) is 514 MiB and depends on the CUDA 13.2.2 runtime wheels, cuDNN 9.26 and Triton 3.9. A 13.2 runtime is within what driver 610.57.04 supports.
- It requires `setuptools>=77.0.3`. The environment has 65.5.0, so installing `torch` also upgrades `setuptools`. `pip freeze` leaves `setuptools` out, which is why `requirements-lock.txt` does not show it.
- A walk of the dependency metadata reached 25 new packages plus that upgrade, about 2.8 GiB of wheels. NumPy, SciPy and iDEA were not touched by it. This approximates pip's resolver and is not a resolver run.
- Not verified without an install: that `torch` 2.15.0 works with NumPy 2.4.6 at run time, and that `torch.cuda.is_available()` is true here.

## Read-only commands that worked

```bash
.venv/bin/python -c "import importlib.util as u; print(u.find_spec('torch') is not None)"
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
command -v nvcc && nvcc --version
.venv/bin/python -m pip index versions torch --no-cache-dir --disable-pip-version-check
```

- `pip index versions` lists releases without downloading a wheel. `--no-cache-dir` stops it writing to the user's pip cache.
- The PyPI JSON page for one release (`/pypi/<name>/<version>/json`) gives `requires_python`, `requires_dist` and the size of every wheel. Evaluate the markers with `packaging.requirements.Requirement`, which is already in the environment. A hand-written marker test dropped every requirement whose marker contained an `or`.
- Avoid `pip install --dry-run` for sizing until someone has checked that it fetches metadata only. With a 514 MiB wheel a mistake there is a large download.
