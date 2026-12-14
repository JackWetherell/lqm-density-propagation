# claude-solver notebook

Methods and pitfalls only. No expected values, results or residuals.

- [iDEA 1.1.0 source map](idea-1.1.0-source-map.md) — file and line for each convention, one electron through `interacting`, and singlet-triplet mixing (2026-12-13)
- [SciPy 1.17.1 behaviour that iDEA inherits](scipy-1.17-behaviour.md) — `eigsh` start vector and shift-invert, `eigh_tridiagonal`, `expm_multiply` step selection (2026-12-13)
- [Estimating trajectory cost](cost-estimation.md) — timing a few trajectories, peak memory per process, scaling a short run (2026-12-13)
- [Testing the solver boundary](testing-the-solver-boundary.md) — tests that pinned an adapter, a reduction and a strict writer, and their pitfalls (2026-12-13)
- [NPZ archives](npz-archives.md) — `np.savez` is byte-reproducible, exclusive creation, type checks before writing (2026-12-13)
