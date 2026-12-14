"""Tests of the independent reference routes against limits that need no candidate.

Every expected value is written out from the equations of brief.md: the grid and pulse layout,
the kinetic stencil, exact stationarity, reflection, the uniform-potential invariance, norm
conservation, the non-interacting limit, the lattice f-sum rule, the work-energy relation, and
agreement between routes that share no propagation kernel. Small grids are used wherever a state
is propagated. Hartree atomic units throughout.
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg

import independent as ind

# A small box for propagation tests: 12 points of spacing 0.5 bohr (walls at +-3.25 bohr), twelve
# intervals of 0.05 a.u., and a tilt of 0.05 Ha/bohr on intervals 0...4.
SMALL_POINTS = 12
SMALL_DX = 0.5
SMALL_INTERVALS = 12
DT = 0.05
SLOPE = 0.05
ROUND_OFF = 1e-12  # own bound on D for identities that hold to round-off on these small boxes


def distance(a: np.ndarray, b: np.ndarray, dx: float, n_electrons: int) -> np.ndarray:
    """D of brief section 3, written out here so the test does not lean on calibration.py."""
    return dx * np.abs(a - b).sum(axis=-1) / (2 * n_electrons)


def small_inputs(slope: float = SLOPE, uniform: float = 0.0, first: int = 0, last: int = 4,
                 n_points: int = SMALL_POINTS, dx: float = SMALL_DX,
                 n_intervals: int = SMALL_INTERVALS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = ind.grid(n_points, dx)
    v0 = ind.gaussian_wells(x)
    u = ind.drive_rows(x, n_intervals, ind.Drive(slope, uniform, first, last))
    return x, v0, u


def dense_two_electron_hamiltonian(x: np.ndarray, v: np.ndarray, interacting: bool) -> np.ndarray:
    """Third assembly of the two-electron matrix, by numpy.kron, straight from the brief."""
    dx = x[1] - x[0]
    g = x.size
    kinetic = (np.eye(g) / dx**2
               - np.eye(g, k=1) / (2 * dx**2) - np.eye(g, k=-1) / (2 * dx**2))
    one_body = kinetic + np.diag(v)
    dense = np.kron(one_body, np.eye(g)) + np.kron(np.eye(g), one_body)
    if interacting:
        dense = dense + np.diag((1.0 / (1.0 + np.abs(x[:, None] - x[None, :]))).ravel())
    return dense


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------


def test_the_sixteen_cases():
    expected_per_sector = [("nom", "Z"), ("nom", "T+"), ("nom", "T-"), ("nom", "T+U"),
                           ("red", "Z"), ("red", "T+"), ("red", "T-"), ("k40", "D+")]
    expected = tuple((s, v, d) for s in ("1e", "2e") for v, d in expected_per_sector)
    assert ind.CASES == expected
    assert len(set(ind.CASES)) == 16
    assert set(ind.KERNELS) == {"1e.reference", "1e.cross_check", "2e.reference",
                                "2e.cross_check"}


def test_grids_match_the_brief():
    nom = ind.case_inputs("nom", "Z")["x"]
    assert nom.shape == (128,)
    assert nom[0] == pytest.approx(-12.7, abs=1e-13)
    assert nom[127] == pytest.approx(12.7, abs=1e-13)
    assert nom[63] == pytest.approx(-0.1, abs=1e-13)
    assert nom[64] == pytest.approx(0.1, abs=1e-13)
    assert np.allclose(np.diff(nom), 0.2, atol=1e-13)
    assert np.array_equal(nom[::-1], -nom)  # exactly antisymmetric

    red = ind.case_inputs("red", "Z")["x"]
    dx = 25.8 / 33.0
    assert red.shape == (32,)
    assert np.allclose(np.diff(red), dx, atol=1e-13)
    assert red[0] - dx == pytest.approx(-12.9, abs=1e-12)  # wall one spacing beyond the end
    assert red[-1] + dx == pytest.approx(12.9, abs=1e-12)
    assert np.array_equal(red[::-1], -red)


def test_anchor_potential_by_hand():
    values = ind.gaussian_wells(np.array([0.0, 1.5, -1.5, 2.6]))
    assert values[0] == pytest.approx(-4.0 * np.exp(-2.25 / 2.42), rel=1e-14)
    assert values[1] == pytest.approx(-2.0 * (1.0 + np.exp(-9.0 / 2.42)), rel=1e-14)
    assert values[2] == values[1]
    assert values[3] == pytest.approx(
        -2.0 * (np.exp(-(1.1**2) / 2.42) + np.exp(-(4.1**2) / 2.42)), rel=1e-14)
    v0 = ind.case_inputs("nom", "Z")["v0"]
    assert np.array_equal(v0[::-1], v0)  # exactly even on the grid


def test_soft_coulomb_by_hand():
    w = ind.soft_coulomb(np.array([-1.0, 0.0, 2.5]))
    assert np.allclose(w, [[1.0, 0.5, 1 / 4.5], [0.5, 1.0, 1 / 3.5], [1 / 4.5, 1 / 3.5, 1.0]],
                       rtol=1e-15)


@pytest.mark.parametrize("variant, drive_id, shape", [
    ("nom", "Z", (640, 128)), ("nom", "T+", (640, 128)), ("nom", "T-", (640, 128)),
    ("nom", "T+U", (640, 128)), ("red", "T+", (640, 32)), ("k40", "D+", (40, 128)),
])
def test_drive_rows_and_times(variant, drive_id, shape):
    inputs = ind.case_inputs(variant, drive_id)
    x, t, u = inputs["x"], inputs["t"], inputs["u"]
    assert u.shape == shape
    assert t.shape == (shape[0] + 1,)
    assert np.array_equal(t, np.arange(shape[0] + 1) * 0.05)
    slope = {"Z": 0.0, "T+": 0.05, "T-": -0.05, "T+U": 0.05, "D+": 0.05}[drive_id]
    constant = 0.1 if drive_id == "T+U" else 0.0
    first, last = (5, 24) if drive_id == "D+" else (0, 19)
    expected = np.zeros(shape)
    if drive_id != "Z":
        expected[first:last + 1] = slope * x + constant
    assert np.array_equal(u, expected)
    tilted = np.flatnonzero(np.abs(u).max(axis=1) > 0.0)
    if drive_id == "Z":
        assert tilted.size == 0
    else:  # first nonzero row, last nonzero row, and nothing missing in between
        assert (tilted[0], tilted[-1], tilted.size) == (first, last, last - first + 1)


def test_constant_runs():
    u = np.zeros((7, 3))
    u[2:5] = 1.0
    assert ind.constant_runs(u) == [(0, 2), (2, 5), (5, 7)]
    assert ind.constant_runs(np.zeros((4, 3))) == [(0, 4)]


# ---------------------------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------------------------


def test_kronecker_sum_matches_stencil_and_numpy_kron():
    rng = np.random.default_rng(20261214)
    g, dx = 7, 0.3
    x = ind.grid(g, dx)
    v = rng.normal(size=g)
    pair = ind.soft_coulomb(x)
    sparse = ind.kronecker_sum_hamiltonian(dx, v, pair)
    assert np.allclose(sparse.toarray(), dense_two_electron_hamiltonian(x, v, True), atol=1e-13)

    # Matrix-free: T psi + psi T^T + V psi with T written from the brief's stencil.
    psi = rng.normal(size=(g, g)) + 1j * rng.normal(size=(g, g))
    kinetic = (np.eye(g) / dx**2
               - np.eye(g, k=1) / (2 * dx**2) - np.eye(g, k=-1) / (2 * dx**2))
    stencil = kinetic @ psi + psi @ kinetic.T + (v[:, None] + v[None, :] + pair) * psi
    assert np.allclose((sparse @ psi.ravel()).reshape(g, g), stencil, atol=1e-12)

    lowest, highest = ind.gershgorin_bounds(sparse)
    eigenvalues = np.linalg.eigvalsh(sparse.toarray())
    assert lowest <= eigenvalues[0] and eigenvalues[-1] <= highest


def test_symmetric_subspace_matrix_matches_full_grid_operator():
    rng = np.random.default_rng(7)
    g, dx = 6, 0.4
    x = ind.grid(g, dx)
    v = rng.normal(size=g)
    matrix, first, second = ind.symmetric_subspace_matrix(dx, v, ind.soft_coulomb(x))
    assert matrix.shape == (21, 21)  # 6 * 7 / 2 pairs
    assert np.array_equal(matrix, matrix.T)

    def unfold(c: np.ndarray) -> np.ndarray:
        full = np.zeros((g, g))
        scale = np.where(first == second, 1.0, 1.0 / np.sqrt(2.0))
        full[first, second] = c * scale
        full[second, first] = c * scale
        return full

    c = rng.normal(size=21)
    full_h = dense_two_electron_hamiltonian(x, v, True)
    assert np.allclose(unfold(matrix @ c).ravel(), full_h @ unfold(c).ravel(), atol=1e-12)


def test_chebyshev_coefficients_reproduce_the_exponential():
    alpha = 2.7
    coefficients = ind.chebyshev_coefficients(alpha)
    y = np.linspace(-1.0, 1.0, 9)
    series = sum(c * np.cos(m * np.arccos(y)) for m, c in enumerate(coefficients))
    assert np.allclose(series, np.exp(-1j * alpha * y), atol=1e-15)
    assert np.array_equal(ind.chebyshev_coefficients(0.0), [1.0, 0.0])


def test_current_sign_with_a_known_phase_gradient():
    # psi_i = a exp(i p x_i): the link current is a**2 sin(p dx) / dx, positive for p > 0.
    x = ind.grid(10, 0.25)
    amplitude, momentum = 0.7, 0.9
    frames = (amplitude * np.exp(1j * momentum * x))[None, :]
    reduced = ind._reduce_one_electron(frames, x)
    assert np.allclose(reduced["j_link"], amplitude**2 * np.sin(momentum * 0.25) / 0.25,
                       rtol=1e-13)
    assert (reduced["j_link"] > 0).all()
    assert np.allclose(reduced["n"], amplitude**2, rtol=1e-14)


# ---------------------------------------------------------------------------------------------
# One electron
# ---------------------------------------------------------------------------------------------


def test_one_electron_routes_agree_with_each_other_and_with_dense_expm():
    rng = np.random.default_rng(3)
    x, v0, u = small_inputs()
    u[7:9] = rng.normal(scale=0.1, size=x.size)  # a second, irregular constant run
    dx = SMALL_DX
    spectral = ind.one_electron_spectral(x, v0, u, DT)
    chebyshev = ind.one_electron_chebyshev(x, v0, u, DT)

    g = x.size
    h0 = (np.diag(1 / dx**2 + v0)
          - np.eye(g, k=1) / (2 * dx**2) - np.eye(g, k=-1) / (2 * dx**2))
    psi = np.linalg.eigh(h0)[1][:, 0] / np.sqrt(dx)
    expected = [np.abs(psi) ** 2]
    for k in range(u.shape[0]):
        psi = scipy.linalg.expm(-1j * DT * (h0 + np.diag(u[k]))) @ psi
        expected.append(np.abs(psi) ** 2)
    expected = np.array(expected)

    assert distance(spectral["n"], expected, dx, 1).max() < ROUND_OFF
    assert distance(chebyshev["n"], expected, dx, 1).max() < ROUND_OFF
    for key in ("norm2", "X", "X2", "N_left", "E_kin", "j_link"):
        assert np.allclose(spectral[key], chebyshev[key], atol=1e-11), key


def test_one_electron_zero_drive_is_stationary_in_the_stepping_route():
    x, v0, u = small_inputs(slope=0.0, last=-1)
    reduced = ind.one_electron_chebyshev(x, v0, u, DT)
    assert distance(reduced["n"], reduced["n"][0], SMALL_DX, 1).max() < ROUND_OFF
    assert np.abs(reduced["j_link"]).max() < 1e-12
    assert (reduced["n"][0] > 0).all()  # nodeless ground state
    assert np.allclose(reduced["n"][0], reduced["n"][0][::-1], atol=1e-13)  # even


# ---------------------------------------------------------------------------------------------
# Two electrons
# ---------------------------------------------------------------------------------------------


def test_two_electron_routes_agree_with_each_other_and_with_dense_expm():
    x, v0, u = small_inputs(n_points=6, dx=0.9, n_intervals=8, last=3)
    dx = 0.9
    primary = ind.two_electron_kronecker_chebyshev(x, v0, u, DT)
    second = ind.two_electron_dense_spectral(x, v0, u, DT)

    g = x.size
    h0 = dense_two_electron_hamiltonian(x, v0, True)
    psi = np.linalg.eigh(h0)[1][:, 0] / dx
    expected, norms = [], []
    for k in range(u.shape[0] + 1):
        if k:
            drive = np.diag((u[k - 1][:, None] + u[k - 1][None, :]).ravel())
            psi = scipy.linalg.expm(-1j * DT * (h0 + drive)) @ psi
        probability = np.abs(psi.reshape(g, g)) ** 2
        expected.append(dx * (probability.sum(axis=1) + probability.sum(axis=0)))
        norms.append(dx**2 * probability.sum())
    expected = np.array(expected)

    assert distance(primary["n"], expected, dx, 2).max() < ROUND_OFF
    assert distance(second["n"], expected, dx, 2).max() < ROUND_OFF
    assert np.allclose(primary["norm2"], norms, atol=1e-13)
    assert np.allclose(second["norm2"], 1.0, atol=1e-13)


def test_two_electron_routes_agree_on_a_twelve_point_box():
    x, v0, u = small_inputs()
    primary = ind.two_electron_kronecker_chebyshev(x, v0, u, DT)
    second = ind.two_electron_dense_spectral(x, v0, u, DT)
    assert distance(primary["n"], second["n"], SMALL_DX, 2).max() < ROUND_OFF
    assert np.abs(SMALL_DX * primary["n"].sum(axis=1) - 2.0).max() < 1e-12
    assert np.abs(primary["norm2"] - 1.0).max() < 1e-12
    assert primary["n"].min() >= 0.0


def test_two_electron_ground_state_is_nodeless_symmetric_and_converged():
    x, v0, _ = small_inputs()
    _, energy, vector, residual = ind._two_electron_ground(x, v0, ind.soft_coulomb(x))
    square = vector.reshape(x.size, x.size)
    assert residual < 1e-11  # hartree, on a Euclidean-unit vector; the brief admits 1e-9
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-14)
    assert vector.min() > 0.0
    assert np.abs(square - square.T).max() < 1e-13  # exchange
    assert np.abs(square - square[::-1, ::-1]).max() < 1e-13  # reflection
    dense_lowest = np.linalg.eigvalsh(dense_two_electron_hamiltonian(x, v0, True))[0]
    assert energy == pytest.approx(dense_lowest, abs=1e-11)


def test_singlet_energies_match_the_dense_subspace():
    x, v0, _ = small_inputs()
    iterative = ind.two_electron_singlet_energies(x, v0)
    dense = ind.symmetric_subspace_energies(x, v0, count=2)
    assert iterative["E0"] == pytest.approx(dense[0], abs=1e-10)
    assert iterative["E1"] == pytest.approx(dense[1], abs=1e-9)
    assert iterative["gap"] > 1e-4


def test_noninteracting_pair_has_twice_the_one_electron_density():
    # Nominal spacing 0.2 bohr, so the stepping kernel sees the nominal kinetic bandwidth.
    x, v0, u = small_inputs(n_points=20, dx=0.2, n_intervals=10, last=5)
    pair = ind.two_electron_kronecker_chebyshev(x, v0, u, DT, interacting=False)
    single = ind.one_electron_spectral(x, v0, u, DT)
    assert distance(pair["n"], 2.0 * single["n"], 0.2, 2).max() < ROUND_OFF
    assert np.allclose(pair["E_kin"], 2.0 * single["E_kin"], atol=1e-11)
    assert np.abs(pair["E_int"]).max() == 0.0
    # Uncorrelated: P_same = N_left**2 + (1 - N_left)**2 per pair, with N_left per electron.
    left = single["N_left"]
    assert np.allclose(pair["P_same"], left**2 + (1.0 - left) ** 2, atol=1e-12)


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_zero_drive_reflection_uniform_shift_and_delay(sector):
    n_el = ind.N_ELECTRONS[sector]
    if sector == "1e":
        def route(x, v0, u):
            return ind.one_electron_chebyshev(x, v0, u, DT)
    else:
        def route(x, v0, u):
            return ind.two_electron_kronecker_chebyshev(x, v0, u, DT)

    x, v0, u_zero = small_inputs(slope=0.0, last=-1)
    still = route(x, v0, u_zero)["n"]
    assert distance(still, still[0], SMALL_DX, n_el).max() < ROUND_OFF  # stationarity

    plus = route(*small_inputs(slope=+SLOPE))["n"]
    minus = route(*small_inputs(slope=-SLOPE))["n"]
    assert distance(plus, minus[:, ::-1], SMALL_DX, n_el).max() < ROUND_OFF  # reflection
    assert distance(plus, still, SMALL_DX, n_el).max() > 1e-4  # and the tilt does something

    shifted = route(*small_inputs(slope=+SLOPE, uniform=0.1))["n"]
    assert distance(shifted, plus, SMALL_DX, n_el).max() < ROUND_OFF  # uniform potential

    delayed = route(*small_inputs(slope=+SLOPE, first=3, last=7))["n"]
    assert distance(delayed[:4], still[0], SMALL_DX, n_el).max() < ROUND_OFF
    assert distance(delayed[3:], plus[:-3], SMALL_DX, n_el).max() < ROUND_OFF  # same, delayed


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_first_step_obeys_the_lattice_sum_rule(sector):
    # X[1] - X[0] = -F (N - dx**2 E_kin) dt**2 / 2 up to a relative term Omega2 dt**2 / 12 < 1e-3.
    # On this coarse box dx**2 E_kin is far from negligible, so the continuum value -N F dt**2 / 2
    # must be visibly wrong.
    n_el = ind.N_ELECTRONS[sector]
    x, v0, u = small_inputs(n_points=10, dx=0.9, n_intervals=4, last=3)
    if sector == "1e":
        reduced = ind.one_electron_spectral(x, v0, u, DT)
    else:
        reduced = ind.two_electron_kronecker_chebyshev(x, v0, u, DT)
    step = reduced["X"][1] - reduced["X"][0]
    lattice = -SLOPE * (n_el - 0.81 * reduced["E_kin"][0]) * DT**2 / 2
    continuum = -SLOPE * n_el * DT**2 / 2
    assert step < 0.0  # a positive slope pushes the electrons to negative x
    assert step == pytest.approx(lattice, rel=1e-3)
    assert abs(step / continuum - 1.0) > 0.02
    assert abs(reduced["X"][0]) < 1e-12  # symmetric preparation


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_work_energy_relation_on_each_constant_segment(sector):
    x, v0, u = small_inputs(first=2, last=6)
    if sector == "1e":
        reduced = ind.one_electron_chebyshev(x, v0, u, DT)
    else:
        reduced = ind.two_electron_kronecker_chebyshev(x, v0, u, DT)
    field_free = reduced["E_kin"] + reduced["E_int"] + SMALL_DX * reduced["n"] @ v0
    moment = reduced["X"]
    for a, b, slope in ((0, 2, 0.0), (2, 7, SLOPE), (7, SMALL_INTERVALS, 0.0)):
        residual = field_free[a:b + 1] - field_free[a] + slope * (moment[a:b + 1] - moment[a])
        assert np.abs(residual).max() < 1e-12
    assert field_free[7] - field_free[2] > 1e-6  # the pulse does positive work on a ground state


def test_lattice_continuity_between_density_and_current():
    # d n_i / dt = -(j_i - j_{i-1}) / dx exactly on the lattice. The centred difference of stored
    # frames approximates the left side to O(dt**2) wherever the three frames lie in one constant
    # segment, so frame 5 (the switch-off, where d2n/dt2 jumps) is left out. Own bound: 2 percent
    # of the largest rate, against an expected (omega dt)**2 / 6 of a few 1e-3.
    x, v0, u = small_inputs()
    reduced = ind.one_electron_spectral(x, v0, u, DT)
    n, j = reduced["n"], reduced["j_link"]
    frames = np.array([2, 3, 4, 6, 7, 8, 9, 10, 11])
    rate = (n[frames + 1] - n[frames - 1]) / (2 * DT)
    divergence = (j[frames, 1:] - j[frames, :-1]) / SMALL_DX
    assert np.abs(rate[:, 1:-1] + divergence).max() < 2e-2 * np.abs(rate).max()
    assert j[3].sum() < 0.0  # during a positive tilt the flow is towards negative x


# ---------------------------------------------------------------------------------------------
# Public interface on real calibration cases (cheap ones only)
# ---------------------------------------------------------------------------------------------


def test_one_electron_reference_on_the_nominal_grid():
    zero = ind.reference("1e", "nom", "Z")
    plus = ind.reference("1e", "nom", "T+")
    minus = ind.reference("1e", "nom", "T-")
    shifted = ind.reference("1e", "nom", "T+U")
    second = ind.cross_check("1e", "nom", "T+")
    for case in (zero, plus, minus, shifted):
        assert set(case) == {"x", "t", "v0", "u", "n"}
        assert case["n"].shape == (641, 128) and case["n"].dtype == np.float64
        assert np.abs(0.2 * case["n"].sum(axis=1) - 1.0).max() < 1e-11
        assert case["n"].min() >= 0.0
    assert distance(zero["n"], zero["n"][0], 0.2, 1).max() < 1e-11
    assert distance(plus["n"], minus["n"][:, ::-1], 0.2, 1).max() < 1e-11
    assert distance(shifted["n"], plus["n"], 0.2, 1).max() < 1e-11
    assert distance(second["n"], plus["n"], 0.2, 1).max() < 1e-10  # two routes, nominal grid
    assert np.array_equal(ind.reference("1e", "nom", "T+")["n"], plus["n"])  # deterministic


def test_two_electron_reference_against_cross_check_on_the_reduced_grid():
    dx = 25.8 / 33.0
    primary = ind.reference("2e", "red", "T+")
    second = ind.cross_check("2e", "red", "T+")
    assert primary["n"].shape == (641, 32)
    assert distance(primary["n"], second["n"], dx, 2).max() < 1e-10
    assert np.abs(dx * primary["n"].sum(axis=1) - 2.0).max() < 1e-11
    assert np.array_equal(ind.reference("2e", "red", "T+")["n"], primary["n"])  # deterministic


def test_observables_has_the_contract_diagnostics():
    case = ind.observables("2e", "k40", "D+")
    assert case["n"].shape == (41, 128)
    assert case["j_link"].shape == (41, 127)
    for key in ("norm2", "X", "X2", "N_left", "E_kin", "E_int", "P_same"):
        assert case[key].shape == (41,) and np.isfinite(case[key]).all()
    assert np.abs(case["norm2"] - 1.0).max() < 1e-11
    assert np.abs(case["X"][:6]).max() < 1e-11  # nothing moves before interval 5
    assert case["X"][6] < 0.0  # frame 6 is the first to feel the drive
    assert "P_same" not in ind.observables("1e", "k40", "D+")


def test_no_second_route_for_two_electrons_on_the_full_grid():
    with pytest.raises(NotImplementedError):
        ind.cross_check("2e", "nom", "T+")
    with pytest.raises(ValueError):
        ind.reference("2e", "red", "D+")  # not one of the sixteen
