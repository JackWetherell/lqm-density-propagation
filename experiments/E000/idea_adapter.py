"""iDEA adapter for E000: one two-electron singlet ground state, three linear-tilt drives.

Run from the project root with a fresh run ID:

    python experiments/E000/idea_adapter.py --run-id run-001

Implements the fixed physics of brief.md with iDEA alone and writes runs/E000/<run-id>/.
Hartree atomic units and double precision throughout: positions in bohr, times in a.u.,
potentials in hartree, densities in bohr^-1.

This module must stay independent of reference.py. Everything is derived from the brief.
Nothing here imports the reference or reads its output.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import iDEA
import numpy as np
import scipy

log = logging.getLogger("e000.idea_adapter")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"

# Fixed physics from brief.md.
N_POINTS = 79
X_FIRST_BOHR = -7.8
X_LAST_BOHR = 7.8
DT_AU = 0.05
N_INTERVALS = 80
N_DRIVEN_INTERVALS = 20
WELL_DEPTH_HA = 2.0
WELL_WIDTH_BOHR = 1.1
WELL_CENTRES_BOHR = (-1.5, 1.5)
TILT_HA_PER_BOHR = 0.05
SIGNS = (0, 1, -1)

# Guards on the ground state. These are internal sanity limits, not the acceptance tolerances.
MAX_GROUND_RESIDUAL = 1e-9
MAX_EXCHANGE_ASYMMETRY = 1e-9


def grid() -> np.ndarray:
    """Return the 79 interior grid points in bohr.

    iDEA truncates its finite-difference matrix at the ends of the grid. That is a Dirichlet
    zero one spacing beyond each end, so points from -7.8 to +7.8 at 0.2 put the walls at +-8.
    """
    return np.linspace(X_FIRST_BOHR, X_LAST_BOHR, N_POINTS)


def times() -> np.ndarray:
    """Return the 81 sample times in a.u., from 0 to 4 inclusive."""
    return np.arange(N_INTERVALS + 1) * DT_AU


def static_potential(x_bohr: np.ndarray) -> np.ndarray:
    """Return the double-well potential v0(x) in hartree."""
    wells = sum(np.exp(-((x_bohr - a) ** 2) / (2 * WELL_WIDTH_BOHR**2)) for a in WELL_CENTRES_BOHR)
    return -WELL_DEPTH_HA * wells


def build_system() -> iDEA.system.System:
    """Build the E000 system: one up and one down electron, W = 1 / (1 + |x - y|).

    stencil=3 selects the three-point kinetic matrix of the brief. iDEA's default is 13.
    """
    x = grid()
    v_int = iDEA.interactions.softened_interaction(x, strength=1.0, softening=1.0)
    return iDEA.system.System(x, static_potential(x), v_int, electrons="ud", stencil=3)


def interval_drive(x_bohr: np.ndarray, sign: int) -> np.ndarray:
    """Return the drive per interval, shape (80, 79), in hartree.

    Row k is the one-body potential u = sign * 0.05 * x applied to each electron during the
    interval from t[k] to t[k + 1]. The pulse 0 <= t < 1 covers intervals 0 to 19.
    """
    u = np.zeros((N_INTERVALS, x_bohr.size))
    u[:N_DRIVEN_INTERVALS] = sign * TILT_HA_PER_BOHR * x_bohr
    return u


def to_idea_perturbation(u: np.ndarray) -> np.ndarray:
    """Map a per-interval drive to iDEA's v_ptrb array, shape (intervals + 1, points).

    iDEA's interacting propagator steps from t[j - 1] to t[j] using v_ptrb[j] and never reads
    v_ptrb[0]. Interval k therefore belongs in row k + 1.
    """
    v_ptrb = np.zeros((u.shape[0] + 1, u.shape[1]))
    v_ptrb[1:] = u
    return v_ptrb


def spin_summed_density(psi: np.ndarray, dx_bohr: float) -> np.ndarray:
    r"""Return the spin-summed density in bohr^-1, without renormalising.

    psi has shape (..., N, N) and is the spatial factor psi(x_up, x_down) of an up-down pair,
    normalised by iDEA so that sum |psi|^2 dx^2 = 1. The density is the sum of both marginals,

        n(x) = \int |psi(x, x')|^2 dx' + \int |psi(x', x)|^2 dx',

    which equals 2 \int |psi(x, x')|^2 dx' when psi is symmetric. Any loss of norm in psi shows
    up as a particle number different from two.
    """
    p = np.abs(psi) ** 2
    return dx_bohr * (p.sum(axis=-1) + p.sum(axis=-2))


def solve_ground_state(s: iDEA.system.System) -> tuple[iDEA.state.ManyBodyState, dict]:
    """Solve for the interacting ground state with iDEA and check it is the symmetric singlet.

    Returns the iDEA state and its diagnostics. Raises RuntimeError if the eigenpair residual
    or the exchange asymmetry of the spatial factor is too large to be the state in the brief.
    """
    state = iDEA.methods.interacting.solve(s, k=0)
    psi = state.space
    unit = psi.ravel() / np.linalg.norm(psi)
    hamiltonian = iDEA.methods.interacting.hamiltonian(s)
    diagnostics = {
        "energy_ha": float(state.energy),
        "residual_norm": float(np.linalg.norm(hamiltonian @ unit - state.energy * unit)),
        "exchange_asymmetry": float(np.abs(psi - psi.T).max()),
        "norm_error": float(np.sum(np.abs(psi) ** 2) * s.dx**2 - 1),
    }
    if diagnostics["residual_norm"] > MAX_GROUND_RESIDUAL:
        raise RuntimeError(f"Ground-state residual {diagnostics['residual_norm']:.3e} is too large")
    if diagnostics["exchange_asymmetry"] > MAX_EXCHANGE_ASYMMETRY:
        raise RuntimeError("Ground-state spatial factor is not symmetric under exchange")
    return state, diagnostics


def simulate() -> dict:
    """Solve the ground state once and propagate it under the three drives.

    Returns a dict with the grids, the raw wavefunctions, both densities and diagnostics.
    """
    s = build_system()
    t = times()

    start = time.perf_counter()
    state, ground = solve_ground_state(s)
    timings = {"ground_state_s": time.perf_counter() - start}
    log.info("Ground state: E = %.12f Ha, residual %.2e, exchange asymmetry %.2e",
             ground["energy_ha"], ground["residual_norm"], ground["exchange_asymmetry"])

    psi = np.empty((len(SIGNS), t.size, s.x.size, s.x.size), dtype=np.complex128)
    n_observable = np.empty((len(SIGNS), t.size, s.x.size))
    for i, sign in enumerate(SIGNS):
        v_ptrb = to_idea_perturbation(interval_drive(s.x, sign))
        start = time.perf_counter()
        evolution = iDEA.methods.interacting.propagate(s, state, v_ptrb, t)
        timings[f"propagate_sign_{sign}_s"] = time.perf_counter() - start
        psi[i] = evolution.td_space
        # iDEA's own observable renormalises every frame. Kept only as a cross-check.
        n_observable[i] = iDEA.observables.density(s, evolution=evolution)

    n = spin_summed_density(psi, s.dx)
    norm = s.dx**2 * np.sum(np.abs(psi) ** 2, axis=(-2, -1))

    trajectories = {}
    for i, sign in enumerate(SIGNS):
        trajectories[str(sign)] = {
            "max_norm_error": float(np.abs(norm[i] - 1).max()),
            "max_number_error": float(np.abs(s.dx * n[i].sum(axis=-1) - 2).max()),
            "min_density_per_bohr": float(n[i].min()),
            "max_direct_minus_observable_per_bohr": float(np.abs(n[i] - n_observable[i]).max()),
            "final_first_moment_bohr": float(s.dx * (s.x @ n[i, -1])),
        }
        log.info("Sign %+d: %s", sign, trajectories[str(sign)])

    return {
        "x": s.x, "t": t, "signs": np.array(SIGNS), "n": n, "n_observable": n_observable,
        "psi": psi, "norm": norm, "ground_space": state.space,
        "ground": ground, "trajectories": trajectories, "timings_s": timings,
    }


def provenance() -> dict:
    """Describe the code, solver and environment that produced a run."""

    def git(*args: str) -> str | None:
        try:
            result = subprocess.run(("git", *args), cwd=PROJECT_ROOT, capture_output=True,
                                    text=True, check=True)
        except (OSError, subprocess.CalledProcessError):
            return None  # for example an archive handoff without a Git directory
        return result.stdout.strip()

    status = git("status", "--porcelain")
    thread_variables = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    return {
        "command": shlex.join([sys.executable, *sys.argv]),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_sha": git("rev-parse", "HEAD"),
        "code_dirty": None if status is None else bool(status),
        "solver": f"iDEA-latest {importlib.metadata.version('iDEA-latest')} from PyPI",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "thread_env": {name: os.environ.get(name) for name in thread_variables},
        "precision": "float64 and complex128",
        "seeds": "none set; iDEA does not expose the start vector of its eigensolver",
    }


def sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(run_dir: Path) -> dict:
    """Run E000 with iDEA and write the run directory. Refuses to reuse an existing one.

    Writes idea.npz (direct density, the candidate for the check), idea_observable.npz (iDEA's
    own renormalised observable in the same layout), raw.npz (wavefunctions and norms),
    run.json (provenance, configuration, diagnostics and timings) and log.txt.
    """
    run_dir.mkdir(parents=True, exist_ok=False)
    file_handler = logging.FileHandler(run_dir / "log.txt", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    log.addHandler(file_handler)
    try:
        record = provenance()
        log.info("Run directory %s, code %s, dirty %s", run_dir, record["code_sha"],
                 record["code_dirty"])
        result = simulate()

        grids = {"x": result["x"], "t": result["t"], "signs": result["signs"]}
        np.savez(run_dir / "idea.npz", n=result["n"], **grids)
        np.savez(run_dir / "idea_observable.npz", n=result["n_observable"], **grids)
        np.savez(run_dir / "raw.npz", td_space=result["psi"], norm=result["norm"],
                 ground_space=result["ground_space"],
                 ground_energy=result["ground"]["energy_ha"], **grids)

        record["config"] = {
            "n_points": N_POINTS, "x_first_bohr": X_FIRST_BOHR, "x_last_bohr": X_LAST_BOHR,
            "dt_au": DT_AU, "n_intervals": N_INTERVALS, "n_driven_intervals": N_DRIVEN_INTERVALS,
            "well_depth_ha": WELL_DEPTH_HA, "well_width_bohr": WELL_WIDTH_BOHR,
            "well_centres_bohr": WELL_CENTRES_BOHR, "tilt_ha_per_bohr": TILT_HA_PER_BOHR,
            "signs": SIGNS, "electrons": "ud", "stencil": 3,
            "interaction": "1 / (1 + |x - y|)",
        }
        record["ground_state"] = result["ground"]
        record["trajectories"] = result["trajectories"]
        record["timings_s"] = result["timings_s"]
        record["sha256"] = {name: sha256(run_dir / name)
                            for name in ("idea.npz", "idea_observable.npz", "raw.npz")}
        (run_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        log.info("Wrote %s", run_dir / "idea.npz")
        return record
    finally:
        log.removeHandler(file_handler)
        file_handler.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="Fresh run ID, for example run-001")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    run(PROJECT_ROOT / "runs" / "E000" / args.run_id)


if __name__ == "__main__":
    main()
