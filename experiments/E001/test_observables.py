"""Tests that observables.py reduces a state to the fields of section 5 of brief.md.

Expected values are direct sums, explicit matrices or closed forms written out here from the
brief. The states are small synthetic arrays in RAM. Nothing is written.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

import observables
import schema

HERE = Path(__file__).resolve().parent


def grid(n_points: int, dx_bohr: float) -> np.ndarray:
    return (np.arange(n_points) - (n_points - 1) / 2) * dx_bohr


def random_state(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def kinetic_matrix(n_points: int, dx_bohr: float) -> np.ndarray:
    """The brief's kinetic matrix: 1/dx^2 on the diagonal and -1/(2 dx^2) beside it."""
    beside = np.full(n_points - 1, -0.5 / dx_bohr**2)
    return np.diag(np.full(n_points, 1 / dx_bohr**2)) + np.diag(beside, 1) + np.diag(beside, -1)


def test_fields_shapes_and_dtypes_follow_the_schema():
    x = grid(6, 0.4)
    for sector, shape in (("1e", (5, 6)), ("2e", (5, 6, 6))):
        out = observables.reduce(random_state(shape, 1), x, sector)
        expected = schema.expected_shapes(sector, 6, 4)
        assert set(out) == set(expected) - {"x", "v0", "t", "u"}
        for name, values in out.items():
            assert values.shape == expected[name], name
            assert values.dtype == np.float64, name
    assert "P_same" not in observables.reduce(random_state((5, 6), 1), x, "1e")


def test_one_electron_density_is_the_squared_modulus():
    x = grid(7, 0.3)
    psi = random_state((4, 7), 2)
    out = observables.reduce(psi, x, "1e")
    np.testing.assert_allclose(out["n"], np.abs(psi) ** 2, rtol=1e-14, atol=0)
    np.testing.assert_allclose(out["norm2"], 0.3 * (np.abs(psi) ** 2).sum(axis=1), rtol=1e-14)
    np.testing.assert_allclose(out["X"], [0.3 * sum(x[i] * abs(f[i]) ** 2 for i in range(7))
                                          for f in psi], rtol=0, atol=1e-13)
    np.testing.assert_allclose(out["X2"], [0.3 * sum(x[i] ** 2 * abs(f[i]) ** 2 for i in range(7))
                                           for f in psi], rtol=0, atol=1e-13)
    assert not out["E_int"].any()  # zero for one electron


def test_two_electron_density_is_dx_times_the_sum_of_both_marginals():
    dx = 0.4
    x = grid(6, dx)
    psi = random_state((3, 6, 6), 3)  # deliberately not symmetric under exchange
    out = observables.reduce(psi, x, "2e")
    for f in range(3):
        for i in range(6):
            direct = dx * sum(abs(psi[f, i, k]) ** 2 + abs(psi[f, k, i]) ** 2 for k in range(6))
            assert out["n"][f, i] == pytest.approx(direct, rel=1e-13)
        assert out["norm2"][f] == pytest.approx(dx**2 * (np.abs(psi[f]) ** 2).sum(), rel=1e-13)
        # The particle number is twice the squared norm, with nothing renormalised.
        assert dx * out["n"][f].sum() == pytest.approx(2 * out["norm2"][f], rel=1e-13)
    # Twice one marginal is a different thing for a state that is not symmetric.
    one_marginal = 2 * dx * (np.abs(psi) ** 2).sum(axis=2)
    assert np.abs(out["n"] - one_marginal).max() > 0.1

    # A product state a(x1) b(x2), each factor normalised, has density |a|^2 + |b|^2.
    a = np.exp(-((x + 0.5) ** 2))
    b = np.exp(-0.5 * (x - 0.3) ** 2) * np.exp(0.4j * x)
    a = a / np.sqrt(dx * np.sum(np.abs(a) ** 2))
    b = b / np.sqrt(dx * np.sum(np.abs(b) ** 2))
    product = observables.reduce(np.outer(a, b)[None], x, "2e")
    np.testing.assert_allclose(product["n"][0], np.abs(a) ** 2 + np.abs(b) ** 2, rtol=0, atol=1e-13)
    assert product["X"][0] == pytest.approx(dx * np.sum(x * (np.abs(a) ** 2 + np.abs(b) ** 2)),
                                            abs=1e-13)
    assert product["X2"][0] == pytest.approx(dx * np.sum(x**2 * (np.abs(a) ** 2 + np.abs(b) ** 2)),
                                             abs=1e-13)


def test_current_is_positive_for_a_phase_that_grows_with_x():
    dx, wavenumber = 0.3, 0.7
    x = grid(11, dx)
    envelope = np.exp(-0.2 * x**2)
    # psi = a(x) exp(i k x) carries flux a[i] a[i+1] sin(k dx) / dx on the link i -> i+1.
    expected = envelope[:-1] * envelope[1:] * np.sin(wavenumber * dx) / dx
    psi = np.stack([envelope * np.exp(1j * wavenumber * x),
                    envelope * np.exp(-1j * wavenumber * x),
                    envelope.astype(complex)])
    j = observables.reduce(psi, x, "1e")["j_link"]
    np.testing.assert_allclose(j[0], expected, rtol=1e-13, atol=0)
    assert j[0].min() > 0.0  # towards increasing x
    np.testing.assert_allclose(j[1], -expected, rtol=1e-13, atol=0)
    np.testing.assert_allclose(j[2], 0.0, rtol=0, atol=1e-16)  # a real state carries none


def test_two_electron_current_sums_both_particles_over_their_spectators():
    dx = 0.3
    x = grid(8, dx)
    a = np.exp(-0.3 * (x + 0.2) ** 2)
    b = np.exp(-0.4 * (x - 0.4) ** 2)
    flux_a = a[:-1] * a[1:] * np.sin(0.6 * dx) / dx
    flux_b = b[:-1] * b[1:] * np.sin(-0.9 * dx) / dx
    weight_a, weight_b = dx * np.sum(a**2), dx * np.sum(b**2)
    # Electron 1 moves right, electron 2 moves left. Each flux is weighted by the other's norm.
    psi = np.outer(a * np.exp(0.6j * x), b * np.exp(-0.9j * x))[None]
    j = observables.reduce(psi, x, "2e")["j_link"][0]
    np.testing.assert_allclose(j, flux_a * weight_b + flux_b * weight_a, rtol=0, atol=1e-13)
    # Only the first coordinate moving: the flux is positive everywhere.
    only_first = observables.reduce(np.outer(a * np.exp(0.6j * x), b)[None], x, "2e")["j_link"][0]
    np.testing.assert_allclose(only_first, flux_a * weight_b, rtol=0, atol=1e-13)
    assert only_first.min() > 0.0
    # The transposed state moves the second coordinate instead, with the same total flux.
    swapped = observables.reduce(np.outer(b, a * np.exp(0.6j * x))[None], x, "2e")["j_link"][0]
    np.testing.assert_allclose(swapped, only_first, rtol=0, atol=1e-13)


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_density_and_link_current_obey_the_lattice_continuity_relation(sector):
    """n[i](T) - n[i](0) = -(1/dx) * integral of (j[i] - j[i-1]) dt, with no flux at the walls."""
    dx = 1.0
    n_points = 9 if sector == "1e" else 6
    x = grid(n_points, dx)
    h = kinetic_matrix(n_points, dx) + np.diag(0.05 * x**2 + 0.03 * x)
    packet = np.exp(-0.3 * (x + 0.8) ** 2) * np.exp(0.5j * x)
    if sector == "1e":
        hamiltonian, psi0 = h, packet
    else:
        eye = np.eye(n_points)
        pair = 1 / (1 + np.abs(x[:, None] - x[None, :]))
        hamiltonian = np.kron(h, eye) + np.kron(eye, h) + np.diag(pair.ravel())
        psi0 = np.outer(packet, np.exp(-0.2 * (x - 1.0) ** 2) * np.exp(-0.3j * x)).ravel()
    psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0) ** 2) * dx ** (1 if sector == "1e" else 2))

    # Exact evolution by diagonalisation, sampled finely enough for Simpson's rule.
    energies, vectors = np.linalg.eigh(hamiltonian)
    step_au, n_steps = 0.005, 400
    tau = np.arange(n_steps + 1) * step_au
    coefficients = vectors.conj().T @ psi0
    psi_t = (vectors @ (np.exp(-1j * np.outer(energies, tau)) * coefficients[:, None])).T
    psi_t = psi_t.reshape((n_steps + 1,) + (n_points,) * (1 if sector == "1e" else 2))

    out = observables.reduce(psi_t, x, sector)
    simpson = np.full(n_steps + 1, 2.0)
    simpson[1::2] = 4.0
    simpson[[0, -1]] = 1.0
    transported = (simpson * step_au / 3) @ out["j_link"]  # particles through each link
    through = np.concatenate([[0.0], transported, [0.0]])  # nothing crosses a wall
    change = out["n"][-1] - out["n"][0]
    assert np.abs(change).max() > 0.01  # the packet really moves
    np.testing.assert_allclose(change, -np.diff(through) / dx, rtol=0, atol=1e-9)
    # The opposite sign convention, or links shifted by one site, would break the relation.
    assert np.abs(change - np.diff(through) / dx).max() > 0.01
    shifted = np.concatenate([[0.0, 0.0], transported])
    assert np.abs(change + np.diff(shifted) / dx).max() > 0.01
    # The norm is conserved by the exact evolution and reported without renormalising.
    np.testing.assert_allclose(out["norm2"], 1.0, rtol=0, atol=1e-12)


def test_left_population_counts_x_below_zero_and_puts_zero_on_the_right():
    dx = 0.5
    x = grid(7, dx)  # -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5
    assert x[3] == 0.0
    psi = np.zeros((3, 7), dtype=complex)
    psi[0, 2] = 1.0  # at x = -0.5
    psi[1, 3] = 1.0  # at x = 0, which belongs to the right
    psi[2, :] = 1.0  # three of seven points are on the left
    n_left = observables.reduce(psi, x, "1e")["N_left"]
    np.testing.assert_allclose(n_left, [dx, 0.0, 3 * dx], rtol=0, atol=1e-15)

    rng = np.random.default_rng(4)
    general = rng.standard_normal((2, 7, 7)) + 1j * rng.standard_normal((2, 7, 7))
    out = observables.reduce(general, x, "2e")
    np.testing.assert_allclose(out["N_left"], dx * out["n"][:, :3].sum(axis=1), rtol=1e-14)
    # Including the point at zero would give a different number.
    assert np.abs(out["N_left"] - dx * out["n"][:, :4].sum(axis=1)).min() > 1e-3


def test_p_same_is_the_weight_with_both_electrons_on_one_side_of_zero():
    dx = 0.5
    x = grid(7, dx)
    psi = np.zeros((4, 7, 7), dtype=complex)
    psi[0, 1, 2] = 1.0  # both left
    psi[1, 3, 5] = 1.0  # x = 0 and x = 1: both right
    psi[2, 2, 3] = 1.0  # x = -0.5 and x = 0: opposite sides
    psi[3, 5, 0] = 1.0  # opposite sides
    out = observables.reduce(psi, x, "2e")
    np.testing.assert_allclose(out["P_same"], [dx**2, dx**2, 0.0, 0.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(out["N_left"], [2 * dx**2, 0.0, dx**2, dx**2], rtol=0, atol=1e-15)

    general = random_state((2, 7, 7), 5)
    out = observables.reduce(general, x, "2e")
    for f in range(2):
        direct = dx**2 * sum(abs(general[f, i, k]) ** 2 for i in range(7) for k in range(7)
                             if (x[i] < 0) == (x[k] < 0))
        opposite = dx**2 * sum(abs(general[f, i, k]) ** 2 for i in range(7) for k in range(7)
                               if (x[i] < 0) != (x[k] < 0))
        assert out["P_same"][f] == pytest.approx(direct, rel=1e-13)
        assert out["norm2"][f] - out["P_same"][f] == pytest.approx(opposite, rel=1e-12)

    # Independent electrons: P_same = L_a L_b + R_a R_b from each factor's side populations.
    a, b = random_state((7,), 6), random_state((7,), 7)
    left_a, right_a = dx * np.sum(np.abs(a[:3]) ** 2), dx * np.sum(np.abs(a[3:]) ** 2)
    left_b, right_b = dx * np.sum(np.abs(b[:3]) ** 2), dx * np.sum(np.abs(b[3:]) ** 2)
    product = observables.reduce(np.outer(a, b)[None], x, "2e")
    assert product["P_same"][0] == pytest.approx(left_a * left_b + right_a * right_b, rel=1e-13)


def test_kinetic_energy_is_the_three_point_matrix_with_zero_beyond_each_end():
    dx, n_points = 0.4, 7
    x = grid(n_points, dx)
    kinetic = kinetic_matrix(n_points, dx)

    psi1 = random_state((3, n_points), 8)
    expected1 = [dx * np.real(np.vdot(f, kinetic @ f)) for f in psi1]
    np.testing.assert_allclose(observables.reduce(psi1, x, "1e")["E_kin"], expected1, rtol=1e-12)

    psi2 = random_state((3, n_points, n_points), 9)
    eye = np.eye(n_points)
    both = np.kron(kinetic, eye) + np.kron(eye, kinetic)
    expected2 = [dx**2 * np.real(np.vdot(f.ravel(), both @ f.ravel())) for f in psi2]
    np.testing.assert_allclose(observables.reduce(psi2, x, "2e")["E_kin"], expected2, rtol=1e-12)

    # The lowest standing wave between the walls, which sit one spacing beyond each end, has
    # the lattice energy (1 - cos(pi / (G + 1))) / dx^2 per unit norm.
    mode = np.sin(np.pi * (np.arange(n_points) + 1) / (n_points + 1)).astype(complex)
    out = observables.reduce(mode[None], x, "1e")
    assert out["E_kin"][0] == pytest.approx(
        (1 - np.cos(np.pi / (n_points + 1))) / dx**2 * out["norm2"][0], rel=1e-12)

    # A constant state costs energy only on the two links to the walls: by hand,
    # dx * (G - (G - 1)) / dx^2 = 1 / dx for one electron and 2 G for two. An operator with no
    # walls would give zero.
    flat1 = observables.reduce(np.ones((1, n_points), dtype=complex), x, "1e")
    assert flat1["E_kin"][0] == pytest.approx(1 / dx, rel=1e-13)
    flat2 = observables.reduce(np.ones((1, n_points, n_points), dtype=complex), x, "2e")
    assert flat2["E_kin"][0] == pytest.approx(2 * n_points, rel=1e-13)


def test_interaction_energy_weights_the_pair_density_by_one_over_one_plus_separation():
    dx = 0.5
    x = grid(6, dx)
    psi = random_state((2, 6, 6), 10)
    out = observables.reduce(psi, x, "2e")
    for f in range(2):
        direct = dx**2 * sum(abs(psi[f, i, k]) ** 2 / (1 + abs(x[i] - x[k]))
                             for i in range(6) for k in range(6))
        assert out["E_int"][f] == pytest.approx(direct, rel=1e-13)
    # Both electrons on one point: weight 1. Two bohr apart: weight 1/3.
    placed = np.zeros((2, 6, 6), dtype=complex)
    placed[0, 2, 2] = 1.0
    placed[1, 0, 4] = 1.0
    np.testing.assert_allclose(observables.reduce(placed, x, "2e")["E_int"],
                               [dx**2, dx**2 / 3], rtol=1e-14)
    assert not observables.reduce(random_state((2, 6), 11), x, "1e")["E_int"].any()


@pytest.mark.parametrize("sector, shape", [("1e", (3, 8)), ("2e", (3, 8, 8))])
def test_scaling_the_state_scales_every_output_by_the_square(sector, shape):
    x = grid(8, 0.25)
    psi = random_state(shape, 12)
    base = observables.reduce(psi, x, sector)
    scaled = observables.reduce((0.6 - 0.3j) * psi, x, sector)  # |c|^2 = 0.45
    for name in base:
        np.testing.assert_allclose(scaled[name], 0.45 * base[name], rtol=1e-12, atol=1e-15,
                                   err_msg=name)
    # A 1% loss of norm is reported, not hidden: 0.99 in norm2 and in the particle number.
    lossy = observables.reduce(np.sqrt(0.99) * psi, x, sector)
    np.testing.assert_allclose(lossy["norm2"], 0.99 * base["norm2"], rtol=1e-13)
    np.testing.assert_allclose(lossy["n"].sum(axis=1), 0.99 * base["n"].sum(axis=1), rtol=1e-13)


@pytest.mark.parametrize("sector, shape", [("1e", (7, 6)), ("2e", (7, 6, 6))])
def test_result_does_not_depend_on_the_chunking_and_the_input_is_untouched(monkeypatch, sector,
                                                                         shape):
    x = grid(6, 0.4)
    psi = random_state(shape, 13)
    before = psi.copy()
    whole = observables.reduce(psi, x, sector)
    # Chunks of three frames, so seven frames end on a ragged chunk of one.
    monkeypatch.setattr(observables, "CHUNK_ELEMENTS", 3 * int(np.prod(shape[1:])))
    chunked = observables.reduce(psi, x, sector)
    for name in whole:
        np.testing.assert_allclose(chunked[name], whole[name], rtol=1e-13, atol=1e-15,
                                   err_msg=name)
    np.testing.assert_array_equal(psi, before)
    # One frame at a time gives the same again.
    frames = [observables.reduce(psi[f:f + 1], x, sector) for f in range(7)]
    np.testing.assert_allclose(np.concatenate([f["E_kin"] for f in frames]), whole["E_kin"],
                               rtol=1e-13)


def test_reduce_refuses_inputs_it_would_compute_wrongly():
    x = grid(6, 0.4)
    with pytest.raises(ValueError, match="Unknown sector"):
        observables.reduce(random_state((2, 6), 14), x, "3e")
    with pytest.raises(ValueError, match="shape"):
        observables.reduce(random_state((2, 6), 14), x, "2e")
    with pytest.raises(ValueError, match="shape"):
        observables.reduce(random_state((2, 6, 5), 14), x, "2e")
    with pytest.raises(ValueError, match="shape"):
        observables.reduce(random_state((2, 7), 14), x, "1e")
    uneven = x.copy()
    uneven[2] += 1e-6
    with pytest.raises(ValueError, match="uniform"):
        observables.reduce(random_state((2, 6), 14), uneven, "1e")
    with pytest.raises(ValueError, match="uniform"):
        observables.reduce(random_state((2, 6), 14), x[::-1], "1e")
    observables.reduce(random_state((2, 6), 14), x, "1e")  # the same call on a good grid passes


def test_observables_imports_neither_idea_nor_anything_that_writes():
    source = (HERE / "observables.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported == {"__future__", "numpy", "schema"}
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert not names & {"open", "save", "savez", "savez_compressed", "savetxt", "tofile", "memmap",
                        "dump", "write_text", "write_bytes"}
