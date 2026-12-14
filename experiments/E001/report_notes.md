# Interpretation for the E001 lab report

The report generator inserts each section below under its heading. A section may quote a measured value only by name, in braces, and the generator refuses a name it did not measure. Sections not yet written appear in the report as NOT WRITTEN.

## aim_and_method

Aim. E001 asks whether the project can generate density trajectories that are reproducible and numerically resolved, across one-dimensional potentials, and how hard those trajectories are to forecast from a ground-state start. It supplies trajectories and simple baselines. It trains nothing.

Hypotheses. First, the iDEA adapter reproduces an independently written solution of the same finite-grid problem to within D = 10⁻⁶ at every frame. Second, the pilot's drives produce responses that stand clear of the numerical floor. Third, the nominal grid, box and time step resolve those responses, judged by repeating three sentinel families with a wider box, a finer grid and half the time step.

Equations. Hartree atomic units throughout. For N electrons the Hamiltonian on interval k is the sum over electrons of T + v₀(x) + u[k](x), plus 1 / (1 + |x₁ − x₂|) for two electrons. T is the three-point lattice operator, 1/dx² on the diagonal and −1/(2 dx²) beside it, with the wavefunction zero one spacing beyond each end of the grid. The static potential is v₀(x) = −Σ A exp(−(x − c)² / (2 w²)). The drive u[k] is constant on the interval from t[k] to t[k+1], and the state starts in the ground state of the undriven Hamiltonian. The distance between two densities is D(a, b) = dx Σ |a − b| / (2N).

Grids. The nominal grid has 128 interior points at dx = 0.2 bohr with walls at ±12.9 bohr, and 640 intervals of 0.05 a.u., ending at 32 a.u. The calibration also uses a reduced grid of 32 points between the same walls. The resolution study uses a wider box (168 points, walls at ±16.9 bohr), a finer grid (257 points at dx = 0.1 bohr) and half the time step (1,280 intervals, each drive row repeated).

Solver. Both sectors run through iDEA-latest 1.1.0, `iDEA.methods.interacting`, with `stencil=3`: `electrons="u"` for one electron and `"ud"` for two. iDEA steps from frame j−1 to frame j with row j of its perturbation array and never reads row 0, so interval k of the drive goes in row k+1. The density is computed directly from the state, summing both marginals for two electrons, and nothing is renormalised. Every state stays in RAM. Each trajectory is reduced to the density and a few diagnostics, then written through a writer that refuses any field outside the file contract.

Admission. A ground state is admitted when its eigenpair residual is at most 10⁻⁹ Ha on a Euclidean-unit vector, its norm error at most 10⁻¹⁰, no entry is below −10⁻¹⁰ once the global sign is fixed at the largest entry, and, for two electrons, the exchange asymmetry is at most 10⁻¹⁰. The lowest two energies are found again without iDEA's eigensolver or Hamiltonian: a tridiagonal solve for one electron, and the exchange-symmetric subspace for two, which gives the singlet gap. A gap below 10⁻⁴ Ha, or an iDEA energy more than 10⁻⁹ Ha from the independent lowest energy, fails admission. A family that fails in either sector on the nominal grid is withheld whole and its ID kept.

Independent route. The reviewer wrote the reference from the brief alone, in a separate worktree that held no implementation, and froze its predictions and then the hashes of its outputs in two commits before the adapter existed there. One electron: a tridiagonal spectral solve. Two electrons: a Kronecker sum assembled by hand, a ground state by inverse iteration, and a Chebyshev expansion of each interval's exponential. On the reduced grid a second route, dense spectral on the exchange-symmetric subspace, checks the first. No route uses `eigsh` or `expm_multiply`, the two kernels iDEA relies on. What the routes still share with iDEA is NumPy, the sparse matrix-vector product of SciPy, the OpenBLAS build and IEEE arithmetic.

Checker. The checker reads the stored archives only. It restates what each case should contain from the brief: grids as literals, and the pilot table parsed from the brief's own csv block. It never takes an expected array from the module that generated the run. Every check produces one residual row per case and frame, and the verdict, the worst case and the first failure are derived from those rows.

## commands

Run from the repository root with one BLAS thread. The official runs used these commands with the run IDs shown on page 1.

    export OPENBLAS_NUM_THREADS=1 TQDM_DISABLE=1
    PY=.venv/bin/python; E=experiments/E001; A=runs/E001/cal-001; B=runs/E001/pilot-001
    "$PY" -m pytest -q "$E" agent_connection
    "$PY" "$E/run.py" --stage a --run-dir "$A"
    "$PY" "$E/check.py" --stage a --run-dir "$A"
    "$PY" "$E/run.py" --stage b --run-dir "$B" --calibration "$A"
    "$PY" "$E/check.py" --stage b --run-dir "$B" --calibration "$A"
    "$PY" "$E/report.py" --calibration "$A" --pilot "$B" --out "$B/readout"

A reproduction from a clean clone repeats the run and check commands with fresh run IDs, adding `--families S1,D1,A1` for the pilot, and then compares with `"$PY" "$E/compare_runs.py" RECORDED REPRODUCTION --out DIR`.
