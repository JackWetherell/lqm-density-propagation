"""Tests that the iDEA adapter implements the physics of brief.md.

Expected values are written out from the brief, not taken from the adapter or the reference.
"""

import ast
import json
from pathlib import Path

import iDEA
import numpy as np
import pytest
import scipy.sparse as sps

import idea_adapter as ad

DX = 0.2


def test_grid_and_times_match_the_brief():
    x = ad.grid()
    assert x.shape == (79,) and x.dtype == np.float64
    np.testing.assert_allclose(x[[0, 39, -1]], [-7.8, 0.0, 7.8], rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.diff(x), DX, rtol=0, atol=1e-13)
    t = ad.times()
    assert t.shape == (81,)
    np.testing.assert_allclose(t[[0, 1, 20, 80]], [0.0, 0.05, 1.0, 4.0], rtol=0, atol=1e-13)


def test_kinetic_matrix_is_the_three_point_stencil_with_walls_at_8_bohr():
    kinetic = iDEA.methods.non_interacting.kinetic_energy_operator(ad.build_system())
    expected = (np.diag(np.full(79, 1 / DX**2))
                + np.diag(np.full(78, -0.5 / DX**2), 1)
                + np.diag(np.full(78, -0.5 / DX**2), -1))
    # The first and last rows carry no extra term: the wavefunction is zero one spacing beyond.
    np.testing.assert_allclose(kinetic, expected, rtol=0, atol=1e-11)


def test_static_potential_and_interaction_match_the_brief():
    s = ad.build_system()
    assert s.electrons == "ud" and s.stencil == 3
    # v0(0) = -4 exp(-1.5^2 / (2 * 1.1^2)) by hand.
    assert s.v_ext[39] == pytest.approx(-4 * np.exp(-2.25 / 2.42), rel=1e-13)
    np.testing.assert_allclose(s.v_ext, s.v_ext[::-1], rtol=0, atol=1e-13)
    assert s.v_int[10, 10] == pytest.approx(1.0, rel=1e-14)
    assert s.v_int[10, 15] == pytest.approx(0.5, rel=1e-13)  # separation of 1 bohr
    separation = np.abs(s.x[:, None] - s.x[None, :])
    np.testing.assert_allclose(s.v_int, 1 / (1 + separation), rtol=1e-14, atol=0)


def test_many_body_hamiltonian_matches_the_brief():
    s = ad.build_system()
    x = s.x
    v0 = -2 * (np.exp(-((x + 1.5) ** 2) / 2.42) + np.exp(-((x - 1.5) ** 2) / 2.42))
    off = np.full(x.size - 1, -0.5 / DX**2)
    h = sps.diags([off, 1 / DX**2 + v0, off], [-1, 0, 1])
    eye = sps.identity(x.size)
    w = 1 / (1 + np.abs(x[:, None] - x[None, :]))
    expected = sps.kron(h, eye) + sps.kron(eye, h) + sps.diags(w.ravel())
    difference = abs(sps.csr_matrix(iDEA.methods.interacting.hamiltonian(s)) - expected.tocsr())
    assert difference.max() < 1e-11


def test_ground_state_is_a_converged_symmetric_singlet():
    s = ad.build_system()
    state, diagnostics = ad.solve_ground_state(s)
    assert diagnostics["residual_norm"] < 1e-10
    assert diagnostics["exchange_asymmetry"] < 1e-10
    assert abs(diagnostics["norm_error"]) < 1e-12
    # The full wavefunction changes sign when both position and spin are exchanged.
    full = state.full
    assert np.abs(full + full.transpose(2, 3, 0, 1)).max() < 1e-10
    # It is the lowest state: the antisymmetric (triplet) spatial state lies above it.
    lowest = iDEA.methods.interacting.solve(s, k=-1, level=2)
    assert lowest.energies[0] == pytest.approx(diagnostics["energy_ha"], abs=1e-10)
    assert lowest.energies[1] - lowest.energies[0] > 1e-3


def test_interval_drive_is_twenty_tilted_intervals_then_zero():
    x = ad.grid()
    u = ad.interval_drive(x, 1)
    assert u.shape == (80, 79)
    np.testing.assert_allclose(u[:20], np.broadcast_to(0.05 * x, (20, 79)), rtol=0, atol=1e-15)
    assert not u[20:].any()
    np.testing.assert_allclose(ad.interval_drive(x, -1), -u, rtol=0, atol=0)
    assert not ad.interval_drive(x, 0).any()
    # The driven intervals start at t = 0 and the last one ends at t = 1.
    t = ad.times()
    driven = np.flatnonzero(u.any(axis=1))
    assert t[driven[0]] == pytest.approx(0.0, abs=1e-13)
    assert t[driven[-1] + 1] == pytest.approx(1.0, abs=1e-13)


def test_idea_perturbation_puts_the_pulse_in_rows_1_to_20():
    u = ad.interval_drive(ad.grid(), 1)
    v_ptrb = ad.to_idea_perturbation(u)
    assert v_ptrb.shape == (81, 79)
    assert list(np.flatnonzero(v_ptrb.any(axis=1))) == list(range(1, 21))
    np.testing.assert_allclose(v_ptrb[1:], u, rtol=0, atol=0)


def test_idea_uses_row_j_for_the_interval_ending_at_t_j():
    """Pin the solver convention that to_idea_perturbation relies on, using a small system."""
    x = np.linspace(-3.0, 3.0, 13)
    s = iDEA.system.System(x, 0.5 * x**2, iDEA.interactions.softened_interaction(x), "ud", stencil=3)
    state = iDEA.methods.interacting.solve(s, k=0)
    t = np.arange(4) * 0.05

    def wavefunctions(kicked_row):
        v_ptrb = np.zeros((t.size, x.size))
        if kicked_row is not None:
            v_ptrb[kicked_row] = 0.5 * x
        return iDEA.methods.interacting.propagate(s, state, v_ptrb, t).td_space

    free = wavefunctions(None)
    # Row 0 is never read.
    np.testing.assert_allclose(wavefunctions(0), free, rtol=0, atol=1e-13)
    # Row 2 acts between t[1] and t[2]: earlier frames are untouched, frame 2 is not.
    kicked = wavefunctions(2)
    np.testing.assert_allclose(kicked[:2], free[:2], rtol=0, atol=1e-13)
    assert np.abs(kicked[2] - free[2]).max() > 1e-3


def test_spin_summed_density_adds_both_marginals_without_renormalising():
    x = ad.grid()
    up = np.exp(-((x + 1.0) ** 2))
    down = np.exp(-0.5 * (x - 2.0) ** 2)
    up /= np.sqrt(DX * np.sum(up**2))
    down /= np.sqrt(DX * np.sum(down**2))
    psi = np.outer(up, down)  # deliberately not symmetric
    n = ad.spin_summed_density(psi, DX)
    np.testing.assert_allclose(n, up**2 + down**2, rtol=0, atol=1e-13)
    assert DX * n.sum() == pytest.approx(2.0, abs=1e-12)
    # A wavefunction that has lost 1% of its norm must report 1.98 electrons.
    lossy = ad.spin_summed_density(np.sqrt(0.99) * psi, DX)
    assert DX * lossy.sum() == pytest.approx(1.98, abs=1e-12)
    assert ad.spin_summed_density(np.stack([psi, psi, psi]), DX).shape == (3, 79)


def test_adapter_never_imports_the_reference():
    tree = ast.parse(Path(ad.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "reference" not in imported


def test_run_writes_the_layout_required_by_the_brief(run_dir):
    for name in ("idea.npz", "idea_observable.npz"):
        with np.load(run_dir / name, allow_pickle=False) as f:
            shapes = {key: f[key].shape for key in ("x", "t", "signs", "n")}
            assert shapes == {"x": (79,), "t": (81,), "signs": (3,), "n": (3, 81, 79)}
            assert list(f["signs"]) == [0, 1, -1]
            assert f["n"].dtype == np.float64 and np.isfinite(f["n"]).all()
    with np.load(run_dir / "raw.npz", allow_pickle=False) as f:
        assert f["td_space"].shape == (3, 81, 79, 79) and f["td_space"].dtype == np.complex128
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["config"]["stencil"] == 3 and record["config"]["n_driven_intervals"] == 20
    assert record["solver"].startswith("iDEA-latest")


def test_direct_density_agrees_with_idea_observable_on_a_healthy_run(run_dir):
    with np.load(run_dir / "idea.npz") as direct, np.load(run_dir / "idea_observable.npz") as observable:
        np.testing.assert_allclose(direct["n"], observable["n"], rtol=0, atol=1e-12)


def test_run_refuses_to_reuse_a_run_directory(tmp_path):
    with pytest.raises(FileExistsError):
        ad.run(tmp_path)
