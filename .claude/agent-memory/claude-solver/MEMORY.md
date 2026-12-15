# claude-solver notebook

Methods and pitfalls only. No expected values, results or residuals.

- [iDEA 1.1.0 source map](idea-1.1.0-source-map.md) — file and line for each convention, one electron through `interacting`, and singlet-triplet mixing (2026-12-13)
- [SciPy 1.17.1 behaviour that iDEA inherits](scipy-1.17-behaviour.md) — `eigsh` start vector and shift-invert, `eigh_tridiagonal`, `expm_multiply` step selection (2026-12-13)
- [Estimating trajectory cost](cost-estimation.md) — timing a few trajectories, peak memory per phase, scatter, linearity, exact archive size (2026-12-14)
- [Testing the solver boundary](testing-the-solver-boundary.md) — tests that pinned an adapter, a reduction, a strict writer and a recipe table, and their pitfalls (2026-12-14)
- [Tilts, boxes and interference](tilts-boxes-and-interference.md) — a tilt as a hopping phase, ionisation estimates, D is first order in a small amplitude, nested grids (2026-12-14)
- [NPZ archives](npz-archives.md) — `np.savez` is byte-reproducible, exclusive creation, type checks before writing (2026-12-13)
