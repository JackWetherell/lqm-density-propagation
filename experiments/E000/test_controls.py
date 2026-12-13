"""Controls for the E000 acceptance check, applied to a completed adapter run.

The unmodified run must pass `reference.py --check`. Each deliberate error must fail it. The
check runs in a subprocess so the frozen reference is used exactly as the README documents.

    E000_RUN_DIR=runs/E000/run-001 python -m pytest experiments/E000 -rP
"""

import subprocess
import sys
from pathlib import Path

import iDEA
import numpy as np
import pytest

import idea_adapter as ad

REFERENCE = Path(__file__).with_name("reference.py")

# Relative loss of wavefunction norm squared by the final time in the drift control. It is
# chosen so the particle number fails (2e-6 against 1e-8) while the distance to the reference
# stays near 5e-7, inside its 1e-6 limit. Only the number check can catch it.
NORM_DRIFT = 1e-6


def check(candidate: Path) -> subprocess.CompletedProcess:
    """Run the frozen reference check on a candidate file and echo its verdict."""
    result = subprocess.run([sys.executable, str(REFERENCE), "--check", str(candidate)],
                            capture_output=True, text=True)
    print(result.stdout + result.stderr)
    return result


def assert_passes(result: subprocess.CompletedProcess) -> None:
    assert result.returncode == 0 and "PASS" in result.stdout


def assert_fails(result: subprocess.CompletedProcess) -> None:
    assert result.returncode == 1 and "REVIEW" in result.stdout


@pytest.fixture
def candidate(run_dir, tmp_path):
    """Return a function that writes a corrupted copy of the run's density and checks it."""
    with np.load(run_dir / "idea.npz", allow_pickle=False) as f:
        arrays = {key: f[key] for key in ("x", "t", "signs", "n")}

    def write_and_check(corrupt) -> subprocess.CompletedProcess:
        path = tmp_path / "candidate.npz"
        np.savez(path, **{**arrays, "n": corrupt(arrays["n"].copy())})
        return check(path)

    return write_and_check


def test_genuine_output_passes(run_dir):
    assert_passes(check(run_dir / "idea.npz"))


def test_idea_observable_output_passes(run_dir):
    assert_passes(check(run_dir / "idea_observable.npz"))


def test_swapped_pulse_signs_fail(candidate):
    def swap(n):
        n[[1, 2]] = n[[2, 1]]
        return n

    assert_fails(candidate(swap))


def test_frozen_trajectory_fails(candidate):
    def freeze(n):
        n[:] = n[:, :1]
        return n

    assert_fails(candidate(freeze))


@pytest.mark.parametrize("rows", [slice(0, 20), slice(2, 22)],
                         ids=["one row early (t < 1 mask)", "one row late"])
def test_incorrect_pulse_indexing_fails(candidate, rows):
    """The pulse belongs in v_ptrb rows 1 to 20. Either neighbouring placement must fail.

    Rows 0 to 19 are what the mask `t < 1` selects. iDEA never reads row 0, so that choice
    drives only 19 intervals.
    """
    s = ad.build_system()
    state, _ = ad.solve_ground_state(s)
    v_ptrb = np.zeros((81, 79))
    v_ptrb[rows] = 0.05 * s.x
    evolution = iDEA.methods.interacting.propagate(s, state, v_ptrb, ad.times())

    def replace_positive_drive(n):
        n[1] = ad.spin_summed_density(evolution.td_space, s.dx)
        return n

    assert_fails(candidate(replace_positive_drive))


def drifted_wavefunctions(run_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the run's wavefunctions with an artificial, linear loss of norm, and the times."""
    with np.load(run_dir / "raw.npz", allow_pickle=False) as f:
        psi, t = f["td_space"], f["t"]
    scale = np.sqrt(1 - NORM_DRIFT * t / t[-1])
    return psi * scale[None, :, None, None], t


def test_artificial_norm_drift_fails_with_the_direct_density(run_dir, candidate):
    psi, _ = drifted_wavefunctions(run_dir)
    assert_fails(candidate(lambda n: ad.spin_summed_density(psi, ad.build_system().dx)))


def test_artificial_norm_drift_is_hidden_by_the_idea_observable(run_dir, candidate):
    """Why the adapter does not use iDEA's density observable: it renormalises every frame."""
    psi, t = drifted_wavefunctions(run_dir)
    s = ad.build_system()
    state, _ = ad.solve_ground_state(s)

    def observable_density(n):
        for i in range(psi.shape[0]):
            evolution = iDEA.state.ManyBodyEvolution(initial_state=state)
            evolution.td_space = psi[i]
            evolution.t = t
            n[i] = iDEA.observables.density(s, evolution=evolution)
        return n

    assert_passes(candidate(observable_density))
