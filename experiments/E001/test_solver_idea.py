"""Tests that solver_idea.py makes iDEA compute what sections 2 to 5 of brief.md specify.

Expected values are written out from the brief: explicit matrices, dense exponentials and
dense diagonalisations built here, never taken from the adapter. Every state stays in RAM. The
only files written are reduced archives, through the writer, into pytest's temporary directory.
"""

import ast
import copy
import json
import os
import sys
from pathlib import Path

import iDEA
import numpy as np
import pytest
import scipy.linalg as spla
import scipy.sparse as sps

import observables
import recipes
import schema
import solver_idea
import writer

HERE = Path(__file__).resolve().parent

# Opens for writing seen while `_watch_writes` is on. An audit hook cannot be removed, so it
# is installed once and does nothing unless a test switches it on.
_write_opens: list[tuple] = []
_watch_writes = False


def _audit(event: str, args: tuple) -> None:
    if not _watch_writes or event != "open":
        return
    path, mode, flags = args
    writes_by_mode = isinstance(mode, str) and any(letter in mode for letter in "wax+")
    writes_by_flags = isinstance(flags, int) and bool(
        flags & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC))
    if writes_by_mode or writes_by_flags:
        _write_opens.append((path, mode, flags))


sys.addaudithook(_audit)


def one_body(x: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """The brief's one-electron Hamiltonian as a dense matrix, written out here."""
    dx = x[1] - x[0]
    beside = np.full(x.size - 1, -0.5 / dx**2)
    return np.diag(1 / dx**2 + v0) + np.diag(beside, 1) + np.diag(beside, -1)


def two_body(x: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """The brief's two-electron Hamiltonian, dense, with psi[i, k] at index i * G + k."""
    h = one_body(x, v0)
    eye = np.eye(x.size)
    pair = 1 / (1 + np.abs(x[:, None] - x[None, :]))
    return np.kron(h, eye) + np.kron(eye, h) + np.diag(pair.ravel())


def small_system(electrons: str, n_points: int = 10, dx: float = 0.7,
                 wells=((2.0, -1.0, 0.8), (1.6, 1.2, 0.9))) -> iDEA.system.System:
    """A small system with the brief's stencil and interaction, asymmetric by default."""
    x = (np.arange(n_points) - (n_points - 1) / 2) * dx
    v0 = -sum(a * np.exp(-((x - c) ** 2) / (2 * w**2)) for a, c, w in wells)
    pair = 1 / (1 + np.abs(x[:, None] - x[None, :]))
    return iDEA.system.System(x, v0, pair, electrons=electrons, stencil=3)


def distinct_drive(x: np.ndarray, n_intervals: int, seed: int = 0) -> np.ndarray:
    """A drive whose every row is different, so that any misplaced row shows."""
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-0.3, 0.3, (2, n_intervals))
    return a[:, None] * x[None, :] + b[:, None] * x[None, :] ** 2


def failed_checks(record: dict) -> list[str]:
    return [reason.split(":")[0] for reason in record["reasons"]]


@pytest.fixture
def tiny(monkeypatch):
    """Register a 12-point, 8-interval variant with one asymmetric and one symmetric family."""
    monkeypatch.setitem(recipes.VARIANTS, "tiny", recipes.Variant(12, 0.6, 3.9, 0.05, 8))
    monkeypatch.setitem(recipes.FAMILIES, "T1", recipes.Family(
        "T1", "asymmetric", ((2.0, -1.0, 0.8), (1.6, 1.2, 0.9)), 0.05, 2, 4))
    monkeypatch.setitem(recipes.FAMILIES, "T2", recipes.Family(
        "T2", "symmetric", ((2.0, -1.1, 0.8), (2.0, 1.1, 0.8)), 0.05, 2, 4))


# --- The system iDEA is given -------------------------------------------------------------


@pytest.mark.parametrize("variant, n_points, dx, wall", [
    ("nom", 128, 0.2, 12.9), ("red", 32, 25.8 / 33, 12.9), ("wide", 168, 0.2, 16.9),
    ("fine", 257, 0.1, 12.9)])
def test_kinetic_matrix_is_the_brief_stencil_with_walls_where_the_brief_puts_them(
        variant, n_points, dx, wall):
    system = solver_idea.build_system("CAL", "1e", variant)
    assert system.stencil == 3 and system.electrons == "u"
    assert system.dx == pytest.approx(dx, rel=1e-13)
    kinetic = iDEA.methods.non_interacting.kinetic_energy_operator(system)
    expected = (np.diag(np.full(n_points, 1 / dx**2))
                + np.diag(np.full(n_points - 1, -0.5 / dx**2), 1)
                + np.diag(np.full(n_points - 1, -0.5 / dx**2), -1))
    # The first and last rows carry no extra term: the wavefunction is zero one spacing beyond.
    np.testing.assert_allclose(kinetic, expected, rtol=1e-12, atol=1e-12)

    # Standing waves that vanish at +-wall are exact eigenvectors of this matrix, with the
    # lattice energy (1 - cos(j pi dx / (2 wall))) / dx^2. That fixes where the walls are.
    x = (np.arange(n_points) - (n_points - 1) / 2) * dx
    for j in (1, 2, 5):
        wave = np.sin(j * np.pi * (x + wall) / (2 * wall))
        energy = (1 - np.cos(j * np.pi * dx / (2 * wall))) / dx**2
        np.testing.assert_allclose(kinetic @ wave, energy * wave, rtol=0, atol=1e-10)
    # Walls at the end points themselves would not do.
    inside = x[-1]
    wave = np.sin(np.pi * (x + inside) / (2 * inside))
    energy = (1 - np.cos(np.pi * dx / (2 * inside))) / dx**2
    assert np.abs(kinetic @ wave - energy * wave).max() > 1e-4


@pytest.mark.parametrize("variant, n_points, dx, i, k, expected", [
    ("nom", 128, 0.2, 10, 15, 0.5),  # one bohr apart
    ("fine", 257, 0.1, 10, 20, 0.5),
    ("wide", 168, 0.2, 0, 167, 1 / (1 + 33.4)),
    ("red", 32, 25.8 / 33, 0, 1, 1 / (1 + 25.8 / 33))])
def test_potential_and_interaction_are_re_evaluated_on_each_grid(variant, n_points, dx, i, k,
                                                                expected):
    system = solver_idea.build_system("D3", "2e", variant)
    assert system.electrons == "ud" and system.stencil == 3 and system.count == 2
    x = (np.arange(n_points) - (n_points - 1) / 2) * dx
    np.testing.assert_allclose(system.x, x, rtol=0, atol=1e-13)
    assert system.v_int.shape == (n_points, n_points)
    assert system.v_int[i, k] == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(system.v_int, 1 / (1 + np.abs(x[:, None] - x[None, :])),
                               rtol=1e-13, atol=0)
    # D3: two wells of depth 2.4 and width 0.95 at +-1.5.
    v0 = -2.4 * (np.exp(-((x + 1.5) ** 2) / (2 * 0.95**2))
                 + np.exp(-((x - 1.5) ** 2) / (2 * 0.95**2)))
    np.testing.assert_allclose(system.v_ext, v0, rtol=0, atol=1e-13)


def test_build_system_refuses_what_the_brief_does_not_define():
    for arguments in (("CAL", "3e", "nom"), ("CAL", "2e", "huge"), ("XX", "2e", "nom")):
        with pytest.raises(ValueError):
            solver_idea.build_system(*arguments)


def test_two_electron_hamiltonian_is_the_explicit_kronecker_sum():
    system = solver_idea.build_system("A3", "2e", "red")
    dx = 25.8 / 33
    x = (np.arange(32) - 15.5) * dx
    v0 = (-2.5 * np.exp(-((x + 1.5) ** 2) / (2 * 0.95**2))
          - 2.1 * np.exp(-((x - 1.5) ** 2) / (2 * 1.05**2)))
    expected = two_body(x, v0)
    from_idea = iDEA.methods.interacting.hamiltonian(system).toarray()
    np.testing.assert_allclose(from_idea, expected, rtol=0, atol=1e-11)
    np.testing.assert_allclose(solver_idea._hamiltonian(system).toarray(), expected, rtol=0,
                               atol=1e-11)
    # On a state stored as psi[i, k] it acts as h psi + psi h^T + W psi.
    psi = np.random.default_rng(0).standard_normal((32, 32))
    h = one_body(x, v0)
    pair = 1 / (1 + np.abs(x[:, None] - x[None, :]))
    np.testing.assert_allclose((from_idea @ psi.ravel()).reshape(32, 32),
                               h @ psi + psi @ h.T + pair * psi, rtol=0, atol=1e-10)
    # Without the interaction, or with one kinetic term only, the matrices differ.
    assert np.abs(from_idea - (expected - np.diag(pair.ravel()))).max() > 0.01
    assert np.abs(from_idea - np.kron(h, np.eye(32)) - np.diag(pair.ravel())).max() > 0.01

    one = solver_idea.build_system("A3", "1e", "red")
    np.testing.assert_allclose(iDEA.methods.interacting.hamiltonian(one).toarray(), h, rtol=0,
                               atol=1e-11)
    np.testing.assert_allclose(solver_idea._hamiltonian(one).toarray(), h, rtol=0, atol=1e-11)


def test_two_electron_kinetic_operator_is_the_sum_over_both_coordinates():
    system = solver_idea.build_system("CAL", "2e", "red")
    dx = 25.8 / 33
    kinetic = (np.diag(np.full(32, 1 / dx**2)) + np.diag(np.full(31, -0.5 / dx**2), 1)
               + np.diag(np.full(31, -0.5 / dx**2), -1))
    expected = sps.kron(kinetic, np.eye(32)) + sps.kron(np.eye(32), kinetic)
    difference = abs(sps.csr_matrix(iDEA.methods.interacting.kinetic_energy_operator(system))
                     - sps.csr_matrix(expected))
    assert difference.max() < 1e-11


# --- Array mapping: which row of the drive acts on which interval --------------------------


@pytest.mark.parametrize("electrons", ["u", "ud"])
def test_interval_k_of_the_drive_takes_frame_k_to_frame_k_plus_1_exactly(electrons):
    system = small_system(electrons, n_points=14 if electrons == "u" else 10)
    x, n_points, dt = system.x, system.x.size, 0.05
    state, _ = solver_idea.ground_state(system)
    u = distinct_drive(x, 6)
    psi_t = solver_idea.evolve(system, state, u, dt)

    shape = (n_points,) * len(electrons)
    assert psi_t.shape == (7,) + shape and psi_t.dtype == np.complex128
    assert type(psi_t) is np.ndarray
    np.testing.assert_array_equal(psi_t[0], state.space)

    static = one_body(x, system.v_ext) if electrons == "u" else two_body(x, system.v_ext)
    for k in range(6):
        if electrons == "u":
            applied = np.diag(u[k])
        else:
            applied = np.diag((u[k][:, None] + u[k][None, :]).ravel())  # u(x1) + u(x2)
        step = spla.expm(-1j * dt * (static + applied))
        np.testing.assert_allclose(psi_t[k + 1].ravel(), step @ psi_t[k].ravel(), rtol=0,
                                   atol=1e-12, err_msg=f"interval {k}")
    # The neighbouring row would not reproduce the step: the test can tell rows apart.
    wrong = np.diag(u[1]) if electrons == "u" else np.diag((u[1][:, None] + u[1][None, :]).ravel())
    assert np.abs(psi_t[1].ravel() - spla.expm(-1j * dt * (static + wrong))
                  @ psi_t[0].ravel()).max() > 1e-4


@pytest.mark.parametrize("electrons", ["u", "ud"])
def test_a_drive_on_one_interval_changes_the_next_frame_and_no_earlier_one(electrons):
    system = small_system(electrons, n_points=14 if electrons == "u" else 10)
    state, _ = solver_idea.ground_state(system)
    free = solver_idea.evolve(system, state, np.zeros((5, system.x.size)), 0.05)
    for k in range(5):
        u = np.zeros((5, system.x.size))
        u[k] = 0.5 * system.x
        kicked = solver_idea.evolve(system, state, u, 0.05)
        # Frames 0 to k are bit for bit those of the free run. Frame k + 1 is not.
        np.testing.assert_array_equal(kicked[:k + 1], free[:k + 1])
        assert np.abs(kicked[k + 1] - free[k + 1]).max() > 1e-3


def test_rows_that_end_in_exact_zeros_are_made_full_width_and_no_other_row_is_touched():
    u = np.array([[0.0, 0.0, 0.0, 0.0],        # undriven: stays without a diagonal
                  [0.0, 0.3, 0.1, 0.0],        # ends in an exact zero
                  [0.0, 0.3, 0.1, 0.2],        # zero at the first point only
                  [0.5, 0.0, 0.0, 0.0]])       # ends in several
    before = u.copy()
    safe = solver_idea.idea_safe_rows(u)
    np.testing.assert_array_equal(u, before)                      # the caller's drive is not modified
    smallest = np.nextafter(0.0, 1.0)
    np.testing.assert_array_equal(safe[[0, 2]], u[[0, 2]])
    np.testing.assert_array_equal(safe[:, :-1], u[:, :-1])
    assert safe[1, -1] == safe[3, -1] == smallest and smallest > 0.0
    assert np.abs(safe - u).max() == smallest


@pytest.mark.parametrize("electrons", ["u", "ud"])
def test_a_drive_that_is_exactly_zero_at_the_last_grid_points_is_propagated_exactly(electrons):
    """L and W are Gaussians and underflow to exact zeros on a wide grid. For two electrons
    iDEA 1.1.0 cannot sum such a perturbation (SciPy's DIA addition raises ValueError on
    diagonals of unequal stored width), which the first tiny run of the L and W stage met.
    The adapter must propagate the drive as it is defined, zeros included."""
    system = small_system(electrons, n_points=14 if electrons == "u" else 10)
    x, dt = system.x, 0.05
    state, _ = solver_idea.ground_state(system)
    bump = np.exp(-((x - x[2]) ** 2) / 0.05)
    bump[-4:] = 0.0
    u = np.zeros((4, x.size))
    u[:2] = 0.3 * bump
    assert u[0].any() and not u[0, -4:].any() and not u[2].any()
    psi_t = solver_idea.evolve(system, state, u, dt)

    static = one_body(x, system.v_ext) if electrons == "u" else two_body(x, system.v_ext)
    for k in range(4):
        applied = (np.diag(u[k]) if electrons == "u"
                   else np.diag((u[k][:, None] + u[k][None, :]).ravel()))
        step = spla.expm(-1j * dt * (static + applied))
        np.testing.assert_allclose(psi_t[k + 1].ravel(), step @ psi_t[k].ravel(), rtol=0,
                                   atol=1e-12, err_msg=f"interval {k}")
    # Values far below the rounding of the Hamiltonian at those points change nothing, bit for
    # bit, so what the adapter puts at the last point cannot have changed the trajectory.
    padded = u.copy()
    padded[:2, -4:] = 1e-200
    np.testing.assert_array_equal(solver_idea.evolve(system, state, padded, dt), psi_t)


@pytest.mark.parametrize("electrons", ["u", "ud"])
def test_row_zero_of_v_ptrb_is_zero_and_idea_never_applies_it(electrons, monkeypatch):
    system = small_system(electrons, n_points=14 if electrons == "u" else 10)
    state, _ = solver_idea.ground_state(system)
    u = distinct_drive(system.x, 4, seed=1)
    seen = {}
    real_propagate = iDEA.methods.interacting.propagate

    def recording_propagate(s, initial, v_ptrb, t, **kwargs):
        seen.update(v_ptrb=v_ptrb.copy(), t=t.copy(), initial=initial, kwargs=kwargs)
        return real_propagate(s, initial, v_ptrb, t, **kwargs)

    monkeypatch.setattr(iDEA.methods.interacting, "propagate", recording_propagate)
    through_adapter = solver_idea.evolve(system, state, u, 0.05)
    assert seen["v_ptrb"].shape == (5, system.x.size)
    assert not seen["v_ptrb"][0].any()
    np.testing.assert_array_equal(seen["v_ptrb"][1:], u)
    np.testing.assert_allclose(seen["t"], [0.0, 0.05, 0.10, 0.15, 0.20], rtol=0, atol=1e-15)
    assert seen["initial"] is not state  # a fresh copy goes in
    assert not seen["kwargs"].get("GPU", False)

    # iDEA itself: whatever sits in row 0 has no effect at all.
    loud = seen["v_ptrb"].copy()
    loud[0] = 5.0 * system.x
    direct = real_propagate(system, copy.deepcopy(state), loud, seen["t"]).td_space
    np.testing.assert_array_equal(direct, through_adapter)
    # Moving the drive one row down, as a mask on t would, is a different trajectory.
    shifted = np.zeros_like(loud)
    shifted[:-1] = u
    late = real_propagate(system, copy.deepcopy(state), shifted, seen["t"]).td_space
    assert np.abs(late[-1] - through_adapter[-1]).max() > 1e-3


def test_one_electron_interacting_path_agrees_with_the_non_interacting_solver():
    system = small_system("u", n_points=16, dx=0.5)
    state, _ = solver_idea.ground_state(system)
    u = distinct_drive(system.x, 8, seed=2)
    n = observables.reduce(solver_idea.evolve(system, state, u, 0.05), system.x, "1e")["n"]

    v_ptrb = np.zeros((9, 16))
    v_ptrb[1:] = u
    t = np.arange(9) * 0.05
    orbital_state = iDEA.methods.non_interacting.solve(system, k=0, silent=True)
    orbitals = iDEA.methods.non_interacting.propagate(system, orbital_state, v_ptrb, t)
    assert orbitals.up.td_orbitals.shape == (9, 16, 1)
    n_orbital = np.abs(orbitals.up.td_orbitals[:, :, 0]) ** 2
    np.testing.assert_allclose(n, n_orbital, rtol=0, atol=1e-11)
    assert np.abs(n[-1] - n[0]).max() > 1e-4  # the drive does something
    # The same drive one row late is told apart at this tolerance.
    late = np.zeros((9, 16))
    late[2:] = u[:-1]
    late_orbitals = iDEA.methods.non_interacting.propagate(system, orbital_state, late, t)
    assert np.abs(np.abs(late_orbitals.up.td_orbitals[:, :, 0]) ** 2 - n).max() > 1e-5


@pytest.mark.parametrize("electrons", ["u", "ud"])
def test_evolve_leaves_the_ground_state_alone_and_repeats_bit_for_bit(electrons):
    system = small_system(electrons)
    state, _ = solver_idea.ground_state(system)
    before = {name: np.array(getattr(state, name), copy=True)
              for name in ("space", "spin", "full", "energy")}
    u = distinct_drive(system.x, 6, seed=3)
    first = solver_idea.evolve(system, state, u, 0.05)
    second = solver_idea.evolve(system, state, u, 0.05)
    np.testing.assert_array_equal(first, second)
    for name, saved in before.items():
        np.testing.assert_array_equal(np.asarray(getattr(state, name)), saved)
    # The result shares no memory with the state, so corrupting it leaves the state intact.
    assert not np.shares_memory(first, state.space)
    first *= 0.5
    np.testing.assert_array_equal(state.space, before["space"])
    np.testing.assert_array_equal(solver_idea.evolve(system, state, u, 0.05), second)


def test_evolve_refuses_a_drive_it_cannot_map():
    system = small_system("u")
    state, _ = solver_idea.ground_state(system)
    good = np.zeros((3, system.x.size))
    solver_idea.evolve(system, state, good, 0.05)
    bad_value = good.copy()
    bad_value[1, 2] = np.nan
    for u, dt in ((np.zeros((3, system.x.size + 1)), 0.05), (np.zeros(system.x.size), 0.05),
                  (np.zeros((0, system.x.size)), 0.05), (bad_value, 0.05), (good, 0.0),
                  (good, -0.05)):
        with pytest.raises(ValueError):
            solver_idea.evolve(system, state, u, dt)
    two = small_system("ud")
    with pytest.raises(ValueError, match="state has shape"):
        solver_idea.evolve(two, state, good, 0.05)


# --- Admission -----------------------------------------------------------------------------


def test_admission_limits_are_those_of_section_2():
    assert solver_idea.MAX_RESIDUAL_HA == 1e-9
    assert solver_idea.MAX_NORM_ERROR == 1e-10
    assert solver_idea.MAX_NEGATIVE_AMPLITUDE == 1e-10
    assert solver_idea.MAX_EXCHANGE_ASYMMETRY == 1e-10
    assert solver_idea.MIN_GAP_HA == 1e-4


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_the_anchor_ground_state_is_admitted(sector, capsys):
    system = solver_idea.build_system("CAL", sector, "nom")
    state, record = solver_idea.ground_state(system)
    assert capsys.readouterr().out == ""  # iDEA's console line is kept out of stdout
    assert record["admitted"] is True and record["reasons"] == []
    assert json.loads(json.dumps(record, allow_nan=False)) == record
    assert state.space.shape == (128,) * system.count
    assert record["energy_ha"] == float(state.energy)
    assert record["residual_ha"] <= 1e-9
    assert record["norm_error"] <= 1e-10
    assert record["min_signed_amplitude"] >= -1e-10
    assert record["energy_error_ha"] <= 1e-9
    assert record["e0_independent_ha"] < record["e1_independent_ha"]
    assert record["gap_ha"] == record["e1_independent_ha"] - record["e0_independent_ha"] > 1e-4
    assert record["limits"] == {
        "max_residual_ha": 1e-9, "max_norm_error": 1e-10, "max_negative_amplitude": 1e-10,
        "max_exchange_asymmetry": 1e-10, "min_gap_ha": 1e-4, "max_energy_error_ha": 1e-9}
    if sector == "2e":
        assert record["exchange_asymmetry"] <= 1e-10
        assert record["singlet_triplet_gap_ha"] > 1e-4
        # Both electrons in the lower orbital, pushed up by a positive interaction.
        one = solver_idea.lowest_two_energies(solver_idea.build_system("CAL", "1e", "nom"))
        assert 2 * one[0] < record["energy_ha"] < 2 * one[0] + 1.0
    else:
        assert record["exchange_asymmetry"] is None
        assert record["singlet_triplet_gap_ha"] is None
    # The overall sign is arbitrary, and the opposite sign is admitted just the same.
    flipped = copy.deepcopy(state)
    flipped.space = -state.space
    assert solver_idea.admission(system, flipped)["admitted"] is True


def test_doctored_two_electron_states_fail_for_the_right_reason():
    system = solver_idea.build_system("CAL", "2e", "red")
    state, record = solver_idea.ground_state(system)
    assert record["admitted"] is True
    dx = system.dx

    def doctored(space, energy=None):
        other = copy.deepcopy(state)
        other.space = space
        if energy is not None:
            other.energy = energy
        return solver_idea.admission(system, other)

    # A bad norm, and nothing else wrong: one part in a million, and a loss of 1%.
    for factor in (1 + 1e-6, np.sqrt(0.99)):
        norm = doctored(factor * state.space)
        assert norm["admitted"] is False and failed_checks(norm) == ["norm"]
        assert norm["norm_error"] == pytest.approx(abs(factor**2 - 1), rel=1e-6)

    # Exact eigenstates of the brief's Hamiltonian, by dense diagonalisation.
    energies, vectors = np.linalg.eigh(two_body(system.x, system.v_ext))
    spaces = [vectors[:, index].reshape(32, 32) / dx for index in range(6)]
    exchange = [float(np.sum(space * space.T) * dx**2) for space in spaces]
    assert exchange[0] == pytest.approx(1.0, abs=1e-9)
    excited_singlet = next(i for i in range(1, 6) if exchange[i] > 0.5)
    triplet = next(i for i in range(1, 6) if exchange[i] < -0.5)

    # A node: the first excited singlet is a perfect eigenpair of the right symmetry and
    # norm, but it changes sign and it is not the lowest state.
    node = doctored(spaces[excited_singlet], energies[excited_singlet])
    assert node["admitted"] is False and failed_checks(node) == ["node", "ordering"]
    assert node["min_signed_amplitude"] < -1e-3 and node["residual_ha"] < 1e-9

    # Broken exchange symmetry: one part in a million of the lowest triplet mixed in.
    mixed = state.space * np.sign(np.sum(state.space * spaces[0])) + 1e-6 * spaces[triplet]
    mixed = mixed / np.sqrt(np.sum(mixed**2) * dx**2)
    broken = doctored(mixed)
    assert broken["admitted"] is False and "exchange" in failed_checks(broken)
    assert "norm" not in failed_checks(broken)
    assert broken["exchange_asymmetry"] > 1e-7
    # The triplet itself fails exchange, has a node and is not the lowest singlet.
    assert set(failed_checks(doctored(spaces[triplet], energies[triplet]))) == {
        "exchange", "node", "ordering"}

    # The right state under the wrong energy.
    mislabelled = doctored(state.space, float(state.energy) + 1e-6)
    assert failed_checks(mislabelled) == ["residual", "ordering"]

    # Never raises, whatever it is given.
    assert failed_checks(doctored(state.space[:-1])) == ["shape"]
    broken_value = state.space.copy()
    broken_value[3, 4] = np.nan
    assert failed_checks(doctored(broken_value)) == ["finite"]
    assert failed_checks(doctored(np.zeros_like(state.space))) == ["finite"]
    rotated = doctored(state.space * np.exp(0.3j))  # a global phase is not a defect
    assert rotated["admitted"] is True
    twisted = doctored(state.space * np.exp(0.01j * system.x)[:, None])  # a phase gradient is
    assert "phase" in failed_checks(twisted)
    for result in (norm, node, broken, mislabelled, twisted):
        json.dumps(result, allow_nan=False)


def test_a_doctored_one_electron_state_fails_for_the_right_reason():
    system = solver_idea.build_system("CAL", "1e", "red")
    state, record = solver_idea.ground_state(system)
    assert record["admitted"] is True
    energies, vectors = np.linalg.eigh(one_body(system.x, system.v_ext))
    first_excited = copy.deepcopy(state)
    first_excited.space = vectors[:, 1] / np.sqrt(system.dx)
    first_excited.energy = energies[1]
    node = solver_idea.admission(system, first_excited)
    assert node["admitted"] is False and failed_checks(node) == ["node", "ordering"]
    scaled = copy.deepcopy(state)
    scaled.space = state.space * (1 - 1e-6)
    assert failed_checks(solver_idea.admission(system, scaled)) == ["norm"]


def test_nearly_degenerate_wells_are_flagged_and_never_raise():
    far_apart = ((2.0, -8.0, 1.0), (2.0, 8.0, 1.0))
    # One electron: the tunnel splitting between the two wells is far below 1e-4 Ha.
    one = small_system("u", n_points=48, dx=0.5, wells=far_apart)
    _, record = solver_idea.ground_state(one)
    assert record["admitted"] is False and "gap" in failed_checks(record)
    assert 0.0 <= record["gap_ha"] < 1e-4

    # Two electrons: the singlet gap is healthy, but the singlet and the triplet are
    # degenerate to rounding, and iDEA's eigensolver returns a mixture of the two. Its
    # residual and its sign pattern look fine. Exchange symmetry is what catches it.
    two = small_system("ud", n_points=48, dx=0.5, wells=far_apart)
    _, record = solver_idea.ground_state(two)
    assert record["admitted"] is False and "exchange" in failed_checks(record)
    assert record["gap_ha"] > 1e-4
    assert abs(record["singlet_triplet_gap_ha"]) < 1e-8
    assert record["residual_ha"] < 1e-9
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("wells", [((2.0, -1.5, 1.1), (2.0, 1.5, 1.1)),  # symmetric
                                   ((2.0, -1.0, 0.8), (1.6, 1.2, 0.9))])
def test_lowest_two_energies_agree_with_dense_diagonalisation(wells):
    one = small_system("u", n_points=14, dx=0.8, wells=wells)
    dense_one = np.linalg.eigvalsh(one_body(one.x, one.v_ext))
    assert solver_idea.lowest_two_energies(one) == pytest.approx(dense_one[:2], abs=1e-11)

    two = small_system("ud", n_points=14, dx=0.8, wells=wells)
    energies, vectors = np.linalg.eigh(two_body(two.x, two.v_ext))
    spaces = vectors.T.reshape(-1, 14, 14)
    exchange = np.einsum("nik,nki->n", spaces, spaces)  # +1 for a singlet, -1 for a triplet
    np.testing.assert_allclose(np.abs(exchange[:8]), 1.0, rtol=0, atol=1e-8)
    singlets = energies[exchange > 0.5]
    triplets = energies[exchange < -0.5]
    assert solver_idea.lowest_two_energies(two) == pytest.approx(singlets[:2], abs=1e-10)
    assert solver_idea._lowest_exchange_energies(two, -1, 1) == pytest.approx(triplets[:1],
                                                                              abs=1e-10)
    # The second-lowest state overall is a triplet, so the ordering of all states would
    # give a different and smaller gap.
    assert exchange[1] < -0.5
    assert energies[1] < singlets[1] - 0.05
    if wells[0][0] == wells[1][0]:
        # In the symmetric well the first excited singlet is odd under reflection. A start
        # vector that is even would have to find it through rounding alone.
        index = np.flatnonzero(exchange > 0.5)[1]
        reflection = np.sum(spaces[index] * spaces[index][::-1, ::-1])
        assert reflection == pytest.approx(-1.0, abs=1e-8)


# --- The solver boundary: reduce, drop the state, hand on reduced arrays ------------------


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_trajectory_returns_reduced_arrays_only_and_payload_fills_the_schema(sector, tiny,
                                                                           tmp_path):
    n_electrons = schema.N_ELECTRONS[sector]
    system = solver_idea.build_system("T1", sector, "tiny")
    state, record = solver_idea.ground_state(system)
    assert record["admitted"] is True
    case = recipes.Case("T1", sector, "tiny", "B+", "pilot")
    u = recipes.drive("T1", "B+", "tiny")
    reduced = solver_idea.trajectory(system, state, u, 0.05)

    shapes = schema.expected_shapes(sector, 12, 8)
    assert set(reduced) == set(shapes) - {"x", "v0", "t", "u"}
    for name, values in reduced.items():
        assert type(values) is np.ndarray and values.dtype == np.float64, name
        assert values.shape == shapes[name] and np.isfinite(values).all(), name
    # Nothing of configuration-space size comes back.
    assert max(values.size for values in reduced.values()) == 9 * 12
    again = observables.reduce(solver_idea.evolve(system, state, u, 0.05), system.x, sector)
    for name in reduced:
        np.testing.assert_array_equal(reduced[name], again[name])

    # Conserved quantities on the raw output.
    np.testing.assert_allclose(reduced["norm2"], 1.0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(system.dx * reduced["n"].sum(axis=1), n_electrons, rtol=0,
                               atol=1e-10)
    assert reduced["n"].min() > -1e-12
    if sector == "1e":
        assert not reduced["E_int"].any()
    else:
        assert reduced["E_int"].min() > 0.0

    payload = solver_idea.payload(case, "test-001", reduced)
    assert tuple(payload) == schema.expected_keys(sector)
    assert str(payload["trajectory_id"]) == f"T1.{sector}.tiny.B+"
    assert str(payload["system_id"]) == f"T1.{sector}.tiny"
    assert str(payload["run_id"]) == "test-001" and str(payload["drive_id"]) == "B+"
    np.testing.assert_array_equal(payload["u"], u)
    np.testing.assert_array_equal(payload["x"], system.x)
    np.testing.assert_array_equal(payload["v0"], system.v_ext)
    np.testing.assert_allclose(payload["t"], np.arange(9) * 0.05, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(payload["n"], reduced["n"])
    writer.check_payload(payload)
    written = writer.write_trajectory(tmp_path, payload)
    assert written["file"] == f"T1.{sector}.tiny.Bp.npz"
    assert [path.name for path in tmp_path.iterdir()] == [written["file"]]

    # A field the schema does not know, or one that is missing, stops the payload.
    with pytest.raises(ValueError, match="unexpected"):
        solver_idea.payload(case, "test-001", {**reduced, "psi": np.zeros((9, 12, 12), complex)})
    with pytest.raises(ValueError, match="missing"):
        solver_idea.payload(case, "test-001", {k: v for k, v in reduced.items() if k != "n"})


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_undriven_run_is_stationary_and_opposite_tilts_mirror_each_other(sector, tiny):
    n_electrons = schema.N_ELECTRONS[sector]
    system = solver_idea.build_system("T2", sector, "tiny")
    state, _ = solver_idea.ground_state(system)
    runs = {drive_id: solver_idea.trajectory(system, state, recipes.drive("T2", drive_id, "tiny"),
                                             0.05) for drive_id in ("Z", "T+", "T-")}
    # Zero drive: the density stays where it started.
    np.testing.assert_allclose(runs["Z"]["n"], np.broadcast_to(runs["Z"]["n"][0], (9, 12)),
                               rtol=0, atol=1e-11)
    np.testing.assert_allclose(runs["Z"]["j_link"], 0.0, rtol=0, atol=1e-11)
    # Symmetric wells: the positive tilt is the mirror image of the negative one.
    np.testing.assert_allclose(runs["T+"]["n"], runs["T-"]["n"][:, ::-1], rtol=0, atol=1e-11)
    np.testing.assert_allclose(runs["T+"]["X"], -runs["T-"]["X"], rtol=0, atol=1e-11)
    assert np.abs(runs["T+"]["n"] - runs["T-"]["n"]).max() > 1e-5

    # +F x pushes the electrons towards smaller x. To leading order in time the lattice
    # double commutator gives X(t) - X(0) = -F (N - dx^2 E_kin(0)) t^2 / 2 while the tilt is on.
    moved = runs["T+"]["X"][2] - runs["T+"]["X"][0]
    predicted = -0.05 * (n_electrons - system.dx**2 * runs["T+"]["E_kin"][0]) * 0.1**2 / 2
    assert moved < 0.0
    assert moved == pytest.approx(predicted, rel=0.02)
    # While the tilt is on, the field-free energy changes by -F (X(b) - X(a)).
    v0 = recipes.static_potential("T2", system.x)
    field_free = (runs["T+"]["E_kin"] + runs["T+"]["E_int"]
                  + system.dx * (runs["T+"]["n"] @ v0))
    assert field_free[2] - field_free[0] == pytest.approx(-0.05 * moved, rel=1e-6)
    # After the pulse the field-free energy is conserved.
    np.testing.assert_allclose(field_free[2:], field_free[2], rtol=0, atol=1e-11)


def test_the_solver_boundary_opens_no_file_for_writing(tiny, tmp_path, monkeypatch):
    global _watch_writes
    monkeypatch.chdir(tmp_path)
    system = solver_idea.build_system("T1", "2e", "tiny")
    u = recipes.drive("T1", "B+", "tiny")
    case = recipes.Case("T1", "2e", "tiny", "B+", "pilot")
    solver_idea.trajectory(system, solver_idea.ground_state(system)[0], u, 0.05)  # warm imports
    _write_opens.clear()
    _watch_writes = True
    try:
        state, _ = solver_idea.ground_state(system)
        solver_idea.lowest_two_energies(system)
        psi_t = solver_idea.evolve(system, state, u, 0.05)
        reduced = solver_idea.trajectory(system, state, u, 0.05)
        payload = solver_idea.payload(case, "test-001", reduced)
        after_solver = list(_write_opens)
        # The hook does see a write when there is one: the writer's reduced archive.
        writer.write_trajectory(tmp_path, payload)
        after_writer = list(_write_opens)
    finally:
        _watch_writes = False
    del psi_t
    assert after_solver == []
    assert len(after_writer) >= 1
    assert [path.name for path in tmp_path.iterdir()] == ["T1.2e.tiny.Bp.npz"]


def test_solver_module_imports_no_reference_and_calls_nothing_that_writes():
    tree = ast.parse((HERE / "solver_idea.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported == {"__future__", "contextlib", "copy", "io", "logging", "iDEA", "numpy",
                        "scipy", "observables", "recipes", "schema"}
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"open", "save", "savez", "savez_compressed", "savetxt", "tofile", "memmap",
                        "dump", "pickle", "write_text", "write_bytes", "save_many_body_state",
                        "save_system"}
