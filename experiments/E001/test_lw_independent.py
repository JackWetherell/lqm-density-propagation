"""Tests of the reviewer's independent route for the L and W validation (``lw_independent``).

None of them reads a candidate, a run directory or an expected density. The inputs are rebuilt here
from the formulas of brief.md with the standard library, the propagation is repeated with kernels
the route does not use, and two relations need no reference at all. Hartree atomic units.

The cross-checks run on grids of a few dozen points. The checks of the inputs and the two
reference-free relations run on the real grids for one electron, which costs about a second.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import scipy.linalg

import box_independent as bi
import independent as ind
import lw_independent as lw

# Restated by hand from the csv block of brief.md, section 4: (depth, centre, width) per well.
PILOT_WELLS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "S3": ((2.2, 0.5, 1.35),),
    "D3": ((2.4, -1.5, 0.95), (2.4, 1.5, 0.95)),
    "A3": ((2.5, -1.5, 0.95), (2.1, 1.5, 1.05)),
}
# Centre of the bump of drive L, the rightmost well centre plus 0.5 bohr, worked out by hand.
BUMP_CENTRE_BOHR: dict[str, float] = {"S3": 1.0, "D3": 2.0, "A3": 2.0}

TINY = {"g408": ind.Variant(n_points=24, dx_bohr=0.5, n_intervals=12),
        "g808": ind.Variant(n_points=32, dx_bohr=0.5, n_intervals=12)}
TINY_PULSE = 4


def hand_inputs(family_id: str, n_points: int, dx: float, n_intervals: int, pulse: int,
                drive_id: str) -> dict[str, np.ndarray]:
    """Rebuild x, v0 and u from the brief's formulas with math.exp, point by point."""
    x = [(i - (n_points - 1) / 2) * dx for i in range(n_points)]
    v0 = [-sum(a * math.exp(-((xi - c) ** 2) / (2 * w * w)) for a, c, w in PILOT_WELLS[family_id])
          for xi in x]
    if drive_id == "Z":
        shape = [0.0] * n_points
    elif drive_id == "L":
        centre = BUMP_CENTRE_BOHR[family_id]
        shape = [0.08 * math.exp(-((xi - centre) ** 2) / (2 * 0.55 * 0.55)) for xi in x]
    elif drive_id == "W":
        shape = [0.04 * vi for vi in v0]
    else:
        raise AssertionError(drive_id)
    u = [shape if k < pulse else [0.0] * n_points for k in range(n_intervals)]
    return {"x": np.array(x), "v0": np.array(v0), "u": np.array(u)}


def distance(a: np.ndarray, b: np.ndarray, dx: float, n_electrons: int) -> np.ndarray:
    return dx * np.abs(a - b).sum(axis=-1) / (2 * n_electrons)


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the two boxes and the pulse the way a test fixture of the pipeline would."""
    for variant, layout in TINY.items():
        monkeypatch.setitem(bi.VARIANTS, variant, layout)
    monkeypatch.setattr(bi, "FAMILIES", {
        family_id: dataclasses.replace(family, pulse_intervals=TINY_PULSE)
        for family_id, family in bi.FAMILIES.items()
    })


@pytest.fixture(scope="module")
def one_electron_g408() -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """One-electron trajectories on the real 408-point grid, with the reviewer's diagnostics."""
    return {(family_id, drive_id): lw.diagnostics(family_id, "1e", "g408", drive_id)
            for family_id in PILOT_WELLS for drive_id in ("L", "W")}


# --------------------------------------------------------------------------------------------
# Cases and interface
# --------------------------------------------------------------------------------------------


def test_cases_are_the_36_of_the_protocol() -> None:
    planned = {(family_id, sector, variant, drive_id)
               for family_id in ("S3", "D3", "A3") for sector in ("1e", "2e")
               for variant in ("g408", "g808") for drive_id in ("Z", "L", "W")}
    assert len(lw.CASES) == 36
    assert set(lw.CASES) == planned
    assert lw.LEFT_OUT == ()
    assert set(lw.PRIORITY_ORDER) == planned and len(lw.PRIORITY_ORDER) == 36
    assert {"1e.reference", "2e.reference", "shared_by_all_reviewer_routes"} <= set(lw.KERNELS)


@pytest.mark.parametrize("case", [
    ("S3", "1e", "g408", "B+"), ("S3", "1e", "nom", "L"), ("S1", "1e", "g408", "L"),
    ("S3", "3e", "g408", "W"), ("S3", "2e", "g208", "Z"),
])
def test_reference_refuses_a_case_outside_cases(case: tuple[str, str, str, str]) -> None:
    with pytest.raises(ValueError):
        lw.reference(*case)
    with pytest.raises(ValueError):
        lw.diagnostics(*case)


def test_the_boxes_and_pulses_are_those_of_the_protocol() -> None:
    for variant, points, wall in (("g408", 408, 40.9), ("g808", 808, 80.9)):
        layout = bi.VARIANTS[variant]
        assert (layout.n_points, layout.n_intervals) == (points, 640)
        assert layout.dx_bohr == 0.2
        assert 0.5 * (layout.n_points + 1) * layout.dx_bohr == pytest.approx(wall, abs=1e-12)
    for family_id, wells in PILOT_WELLS.items():
        assert bi.FAMILIES[family_id].wells == wells
        assert bi.FAMILIES[family_id].pulse_intervals == 20
        assert lw.rightmost_centre_bohr(wells) + 0.5 == BUMP_CENTRE_BOHR[family_id]
    assert bi.DT_AU == 0.05


# --------------------------------------------------------------------------------------------
# Inputs against the brief, rebuilt by hand
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
@pytest.mark.parametrize("variant", ["g408", "g808"])
def test_inputs_equal_the_formulas_of_the_brief(family_id: str, variant: str) -> None:
    points = {"g408": 408, "g808": 808}[variant]
    for drive_id in ("Z", "L", "W"):
        mine = lw.case_inputs(family_id, variant, drive_id)
        hand = hand_inputs(family_id, points, 0.2, 640, 20, drive_id)
        assert mine["x"].shape == (points,) and mine["u"].shape == (640, points)
        assert mine["t"].shape == (641,)
        assert np.array_equal(mine["t"], np.arange(641) * 0.05)
        assert np.abs(mine["x"] - hand["x"]).max() <= 1e-13
        assert np.abs(mine["v0"] - hand["v0"]).max() <= 1e-15
        assert np.abs(mine["u"] - hand["u"]).max() <= 1e-16
        for key in ("x", "t", "v0", "u"):
            assert mine[key].dtype == np.float64
        active = np.abs(mine["u"]).sum(axis=1) > 0
        if drive_id == "Z":
            assert not active.any()
        else:
            # P[k] = 1 for 0 <= k < 20: rows 0...19 carry the drive, row 20 is the first zero row.
            assert active[:20].all() and not active[20:].any()
            assert all(np.array_equal(mine["u"][k], mine["u"][0]) for k in range(1, 20))


def test_drive_values_at_points_worked_out_by_hand() -> None:
    """Spot values that involve neither builder: signs, peak position and a few numbers."""
    for family_id, centre in BUMP_CENTRE_BOHR.items():
        inputs = lw.case_inputs(family_id, "g408", "L")
        x, bump = inputs["x"], inputs["u"][0]
        # The grid points are odd multiples of 0.1 bohr, so the centre lies midway between two of
        # them and the largest values are 0.08 exp(-0.1**2 / (2 * 0.55**2)) = 0.0786886 hartree.
        nearest = np.argsort(np.abs(x - centre))[:2]
        assert np.allclose(np.abs(x[nearest] - centre), 0.1, atol=1e-12)
        assert np.allclose(bump[nearest], 0.0786886, atol=5e-8)
        assert bump.max() == pytest.approx(0.0786886, abs=5e-8)
        assert (bump >= 0).all() and (bump[np.abs(x - centre) < 5.0] > 0).all()
        # One width away, at centre + 0.55, g is exp(-1/2); the grid has no point there, so test
        # the nearest: centre + 0.5 gives 0.08 exp(-0.25 / 0.605) = 0.0529212.
        index = int(np.argmin(np.abs(x - (centre + 0.5))))
        assert bump[index] == pytest.approx(0.0529212, abs=5e-8)
        index = int(np.argmin(np.abs(x - (centre - 0.5))))
        assert bump[index] == pytest.approx(0.0529212, abs=5e-8)

    deepen = lw.case_inputs("S3", "g408", "W")
    x, well = deepen["x"], deepen["u"][0]
    assert (well <= 0).all() and (well[np.abs(x) < 5.0] < 0).all()
    # S3 has its one well of depth 2.2 at 0.5 bohr, a grid point: W is -0.04 * 2.2 there.
    assert well[int(np.argmin(np.abs(x - 0.5)))] == pytest.approx(-0.088, abs=1e-15)
    assert np.array_equal(well, 0.04 * deepen["v0"])
    # D3 at +-1.5 bohr: 2.4 from the well under the point plus 2.4 exp(-9 / (2 * 0.9025)) from
    # the other one, times 0.04: -0.04 * (2.4 + 0.0163966) = -0.0966559.
    deepen = lw.case_inputs("D3", "g808", "W")
    for centre in (-1.5, 1.5):
        index = int(np.argmin(np.abs(deepen["x"] - centre)))
        assert deepen["u"][0][index] == pytest.approx(-0.0966559, abs=5e-8)


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_the_small_grid_is_the_central_block_of_the_large_one_bitwise(family_id: str) -> None:
    block = lw.central_slice(808, 408)
    assert (block.start, block.stop) == (200, 608)
    for drive_id in ("Z", "L", "W"):
        small = lw.case_inputs(family_id, "g408", drive_id)
        large = lw.case_inputs(family_id, "g808", drive_id)
        assert np.array_equal(small["x"], large["x"][block])
        assert np.array_equal(small["v0"], large["v0"][block])
        assert np.array_equal(small["u"], large["u"][:, block])
        assert np.array_equal(small["t"], large["t"])
    # The walls of the small box and the probe radii of the allowance are points of the large grid.
    x = lw.case_inputs("S3", "g808", "Z")["x"]
    for index, position in ((199, -40.9), (608, 40.9), (339, -12.9), (468, 12.9),
                            (129, -54.9), (678, 54.9), (59, -68.9), (748, 68.9)):
        assert x[index] == pytest.approx(position, abs=1e-12)


def test_reference_follows_replaced_tables(tiny: None, monkeypatch: pytest.MonkeyPatch) -> None:
    out = lw.reference("D3", "1e", "g408", "L")
    assert out["x"].shape == (24,) and out["n"].shape == (13, 24) and out["u"].shape == (12, 24)
    assert out["x"][1] - out["x"][0] == pytest.approx(0.5)
    active = np.abs(out["u"]).sum(axis=1) > 0
    assert active[:TINY_PULSE].all() and not active[TINY_PULSE:].any()
    assert lw.reference("D3", "2e", "g808", "W")["n"].shape == (13, 32)

    # Nothing is cached: a second replacement is followed at the next call.
    monkeypatch.setitem(bi.VARIANTS, "g408", ind.Variant(n_points=20, dx_bohr=0.5, n_intervals=6))
    shallow = dataclasses.replace(bi.FAMILIES["D3"], wells=((1.0, -1.0, 0.9), (1.0, 2.0, 0.9)),
                                  pulse_intervals=2)
    monkeypatch.setattr(bi, "FAMILIES", {**bi.FAMILIES, "D3": shallow})
    again = lw.reference("D3", "1e", "g408", "L")
    assert again["n"].shape == (7, 20)
    assert again["v0"].min() == pytest.approx(-1.0, abs=0.05)
    active = np.abs(again["u"]).sum(axis=1) > 0
    assert active[:2].all() and not active[2:].any()
    # The bump follows the new rightmost centre: 2.0 + 0.5 bohr.
    assert again["x"][int(np.argmax(again["u"][0]))] == pytest.approx(2.5, abs=0.26)


def test_a_pulse_longer_than_the_run_is_refused(tiny: None,
                                                monkeypatch: pytest.MonkeyPatch) -> None:
    long_pulse = dataclasses.replace(bi.FAMILIES["S3"], pulse_intervals=13)
    monkeypatch.setattr(bi, "FAMILIES", {**bi.FAMILIES, "S3": long_pulse})
    with pytest.raises(ValueError):
        lw.reference("S3", "1e", "g408", "L")
    assert lw.reference("S3", "1e", "g408", "Z")["n"].shape == (13, 24)


# --------------------------------------------------------------------------------------------
# Propagation against kernels the route does not use
# --------------------------------------------------------------------------------------------


def dense_expm_one_electron(hand: dict[str, np.ndarray], dx: float, dt: float) -> np.ndarray:
    """One electron by a dense matrix exponential per interval, the row index made explicit."""
    n_points = hand["x"].size
    kinetic = (np.eye(n_points) / dx**2
               - (np.eye(n_points, k=1) + np.eye(n_points, k=-1)) / (2 * dx**2))
    h0 = kinetic + np.diag(hand["v0"])
    _, vectors = np.linalg.eigh(h0)
    psi = vectors[:, 0].astype(np.complex128) / math.sqrt(dx)
    density = [np.abs(psi) ** 2]
    for k in range(hand["u"].shape[0]):  # row k acts on [t_k, t_{k+1})
        psi = scipy.linalg.expm(-1j * dt * (h0 + np.diag(hand["u"][k]))) @ psi
        density.append(np.abs(psi) ** 2)
    return np.array(density)


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
@pytest.mark.parametrize("variant", ["g408", "g808"])
def test_one_electron_against_a_dense_exponential(tiny: None, family_id: str,
                                                  variant: str) -> None:
    layout = TINY[variant]
    undriven = lw.reference(family_id, "1e", variant, "Z")["n"]
    for drive_id in ("Z", "L", "W"):
        mine = lw.reference(family_id, "1e", variant, drive_id)["n"]
        hand = hand_inputs(family_id, layout.n_points, layout.dx_bohr, layout.n_intervals,
                           TINY_PULSE, drive_id)
        other = dense_expm_one_electron(hand, layout.dx_bohr, 0.05)
        assert distance(mine, other, layout.dx_bohr, 1).max() <= 1e-11
        assert np.abs(layout.dx_bohr * mine.sum(axis=1) - 1.0).max() <= 1e-12
        if drive_id != "Z":
            # Guard against a vacuous comparison: the drive moves the density, from sample 1 on.
            moved = distance(mine, undriven, layout.dx_bohr, 1)
            assert moved[0] <= 1e-13 and moved[1] > 1e-6 and moved.max() > 1e-4


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
@pytest.mark.parametrize("drive_id", ["Z", "L", "W"])
def test_two_electrons_against_the_dense_subspace_route(tiny: None, family_id: str,
                                                        drive_id: str) -> None:
    layout = TINY["g408"]
    mine = lw.reference(family_id, "2e", "g408", drive_id)["n"]
    hand = hand_inputs(family_id, layout.n_points, layout.dx_bohr, layout.n_intervals,
                       TINY_PULSE, drive_id)
    other = ind.two_electron_dense_spectral(hand["x"], hand["v0"], hand["u"], 0.05)["n"]
    assert distance(mine, other, layout.dx_bohr, 2).max() <= 1e-10
    assert np.abs(layout.dx_bohr * mine.sum(axis=1) - 2.0).max() <= 1e-11
    if drive_id != "Z":
        moved = distance(mine, lw.reference(family_id, "2e", "g408", "Z")["n"], layout.dx_bohr, 2)
        assert moved[0] <= 1e-12 and moved[1] > 1e-6 and moved.max() > 1e-4


@pytest.mark.parametrize("drive_id", ["L", "W"])
def test_without_interaction_two_electrons_are_twice_one(tiny: None, drive_id: str) -> None:
    for family_id in ("S3", "A3"):
        inputs = lw.case_inputs(family_id, "g808", drive_id)
        pair = bi.two_electron_block_chebyshev(inputs["x"], inputs["v0"], inputs["u"], 0.05,
                                               interacting=False)["n"]
        single = ind.one_electron_spectral(inputs["x"], inputs["v0"], inputs["u"], 0.05)["n"]
        assert distance(pair, 2.0 * single, 0.5, 2).max() <= 1e-11
        # With the interaction the density is a different one.
        with_pair = lw.reference(family_id, "2e", "g808", drive_id)["n"]
        assert distance(with_pair, 2.0 * single, 0.5, 2).max() > 1e-3


@pytest.mark.parametrize("drive_id", ["L", "W"])
def test_halving_the_interval_changes_nothing(tiny: None, drive_id: str) -> None:
    inputs = lw.case_inputs("A3", "g408", drive_id)
    whole = lw.reference("A3", "2e", "g408", drive_id)["n"]
    halved = bi.two_electron_block_chebyshev(inputs["x"], inputs["v0"],
                                             np.repeat(inputs["u"], 2, axis=0), 0.025)["n"]
    assert distance(whole, halved[::2], 0.5, 2).max() <= 1e-11


def test_the_three_drives_share_sample_zero_and_calls_repeat_bitwise(tiny: None) -> None:
    for sector in ("1e", "2e"):
        runs = {drive_id: lw.reference("A3", sector, "g808", drive_id) for drive_id in lw.DRIVE_IDS}
        assert np.array_equal(runs["Z"]["n"][0], runs["L"]["n"][0])
        assert np.array_equal(runs["Z"]["n"][0], runs["W"]["n"][0])
        again = lw.reference("A3", sector, "g808", "L")
        for key in ("x", "t", "v0", "u", "n"):
            assert np.array_equal(again[key], runs["L"][key])
            assert again[key].dtype == np.float64
        assert set(again) == {"x", "t", "v0", "u", "n"}
        detail = lw.diagnostics("A3", sector, "g808", "L")
        assert np.array_equal(detail["n"], runs["L"]["n"])
        assert np.abs(detail["norm2"] - 1.0).max() <= 1e-12


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_w_keeps_the_mirror_symmetry_of_d3_and_l_breaks_it(tiny: None, sector: str) -> None:
    n_electrons = ind.N_ELECTRONS[sector]
    for drive_id, symmetric in (("Z", True), ("W", True), ("L", False)):
        n = lw.reference("D3", sector, "g408", drive_id)["n"]
        asymmetry = distance(n, n[:, ::-1], 0.5, n_electrons).max()
        if symmetric:
            assert asymmetry <= 1e-9
        else:
            assert asymmetry > 1e-4


# --------------------------------------------------------------------------------------------
# Two relations that need no reference
# --------------------------------------------------------------------------------------------


def first_sample_rule(n0: np.ndarray, u_row: np.ndarray, dx: float, dt: float) -> np.ndarray:
    """Lattice double commutator: the change of the density over the first driven interval.

    ``n_i(dt) - n_i(0) = dt**2 / (2 dx**2) [(u_{i+1} - u_i) b_i - (u_i - u_{i-1}) b_{i-1}]`` with
    the bond density ``b_i = sqrt(n_i n_{i+1})``, exact for one electron up to O(dt**4).
    """
    bond_flow = (u_row[1:] - u_row[:-1]) * np.sqrt(n0[1:] * n0[:-1])
    change = np.zeros_like(n0)
    change[:-1] += bond_flow
    change[1:] -= bond_flow
    return dt**2 / (2 * dx**2) * change


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
@pytest.mark.parametrize("drive_id", ["L", "W"])
def test_first_driven_sample_obeys_the_double_commutator(
    one_electron_g408: dict, family_id: str, drive_id: str
) -> None:
    run = one_electron_g408[(family_id, drive_id)]
    measured = run["n"][1] - run["n"][0]
    predicted = first_sample_rule(run["n"][0], run["u"][0], 0.2, 0.05)
    size = np.abs(measured).sum()
    assert 0.2 * size / 2 > 1e-6  # the first driven sample has moved: the pulse starts at row 0
    assert np.abs(measured - predicted).sum() <= 0.02 * size
    # A reversed sign, a doubled amplitude or a pulse one interval late would all miss by 100 %.
    assert np.abs(measured + predicted).sum() > 1.9 * size


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
@pytest.mark.parametrize("drive_id", ["L", "W"])
def test_first_driven_sample_with_two_electrons(family_id: str, drive_id: str) -> None:
    """Same relation for two electrons on 64 points at the real spacing, two intervals.

    The bond density sqrt(n_i n_{i+1}) stands in for the neighbour element of the one-body density
    matrix, which a correlated pair does not saturate. Ten percent is the tolerance predicted in
    lw_predictions.md (E11).
    """
    x = ind.grid(64, 0.2)
    v0 = ind.gaussian_wells(x, PILOT_WELLS[family_id])
    u = lw.drive_rows(x, v0, 2, PILOT_WELLS[family_id], 1, drive_id)
    n = bi.two_electron_block_chebyshev(x, v0, u, 0.05)["n"]
    measured = n[1] - n[0]
    predicted = first_sample_rule(n[0], u[0], 0.2, 0.05)
    size = np.abs(measured).sum()
    assert 0.2 * size / 4 > 1e-6
    assert np.abs(measured - predicted).sum() <= 0.10 * size


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
@pytest.mark.parametrize("drive_id", ["L", "W"])
def test_work_has_the_sign_and_size_the_energy_requires(
    one_electron_g408: dict, family_id: str, drive_id: str
) -> None:
    run = one_electron_g408[(family_id, drive_id)]
    # <U> at every sample of the pulse, minus its value in the ground state. <H0 + U> is conserved
    # while the pulse is on and <H0> cannot fall below the ground energy, so it is negative.
    work = 0.2 * (run["n"][:21] - run["n"][0]) @ run["u"][0]
    assert work[0] == 0.0 and (work[1:] < -1e-9).all()
    assert list(run["energy_frames"]) == [0, 20, 640]
    start, switch_off, end = run["field_free_energy_ha"]
    assert switch_off - start == pytest.approx(-work[20], abs=1e-11)
    assert switch_off - start > 1e-6
    assert end == pytest.approx(switch_off, abs=1e-11)  # nothing acts after row 19
    assert np.abs(run["norm2"] - 1.0).max() <= 1e-12


@pytest.mark.parametrize("drive_id", ["L", "W"])
def test_work_and_energy_with_two_electrons(tiny: None, drive_id: str) -> None:
    run = lw.diagnostics("D3", "2e", "g408", drive_id)
    work = 0.5 * (run["n"][: TINY_PULSE + 1] - run["n"][0]) @ run["u"][0]
    assert (work[1:] < -1e-9).all()
    assert list(run["energy_frames"]) == [0, TINY_PULSE, 12]
    start, switch_off, end = run["field_free_energy_ha"]
    assert switch_off - start == pytest.approx(-work[TINY_PULSE], abs=1e-10)
    assert end == pytest.approx(switch_off, abs=1e-10)


# --------------------------------------------------------------------------------------------
# The reviewer's measures
# --------------------------------------------------------------------------------------------


def test_central_slice() -> None:
    assert lw.central_slice(808, 408) == slice(200, 608)
    assert lw.central_slice(408, 128) == slice(140, 268)
    assert lw.central_slice(408, 408) == slice(0, 408)
    with pytest.raises(ValueError):
        lw.central_slice(808, 407)
    with pytest.raises(ValueError):
        lw.central_slice(128, 408)


def test_nested_measures_against_a_padded_sum_and_the_exact_relations() -> None:
    rng = np.random.default_rng(20261215)
    dx, n_electrons = 0.2, 2
    small = rng.random((7, 408))
    large = rng.random((7, 808)) * 1e-3
    large[:, 200:608] += small + 1e-2 * rng.standard_normal((7, 408))
    measures = lw.nested_measures(small, large, dx, n_electrons)

    padded = np.zeros_like(large)
    padded[:, 200:608] = small
    brute = dx * np.abs(padded - large).sum(axis=1) / (2 * n_electrons)
    assert np.abs(measures["D"] - brute).max() <= 1e-15 * brute.max() * 10

    restricted, outside = measures["restricted"], measures["mass_outside"]
    # Nested sums of non-negative terms, to one ulp of the sums.
    chain = [restricted[128], restricted[168], restricted[208], restricted[408], measures["D"]]
    for inner, outer in zip(chain[:-1], chain[1:]):
        assert (inner <= outer * (1 + 1e-15)).all()
        assert (outer - inner).min() > 1e-6  # each step adds something here
    # D = restricted on the whole small grid + (mass outside it) / (2 N).
    gap = measures["D"] - restricted[408] - outside[408] / (2 * n_electrons)
    assert np.abs(gap).max() <= 1e-15
    assert outside[408].min() > 1e-3
    assert np.array_equal(outside[408], measures["mass_outside_small_grid"])
    assert np.allclose(outside[408], dx * (large[:, :200].sum(axis=1) + large[:, 608:].sum(axis=1)),
                       rtol=1e-14)
    assert np.allclose(outside[128], dx * (large[:, :340].sum(axis=1) + large[:, 468:].sum(axis=1)),
                       rtol=1e-14)
    # D >= mass outside / N - |N_small - N_large| / (2 N), for any arrays.
    numbers = np.abs(dx * small.sum(axis=1) - dx * large.sum(axis=1))
    assert (measures["D"] >= outside[408] / n_electrons - numbers / (2 * n_electrons) - 1e-15).all()


def test_nested_measures_on_planted_differences() -> None:
    dx = 0.2
    small = np.full((3, 408), 0.01)
    large = np.zeros((3, 808))
    large[:, 200:608] = small
    assert lw.nested_measures(small, large, dx, 1)["D"].max() == 0.0

    moved = small.copy()
    moved[1, 100] += 3e-5
    moved[1, 101] -= 3e-5  # particle number kept: D = dx * delta / N
    measures = lw.nested_measures(moved, large, dx, 2)
    assert measures["D"][1] == pytest.approx(dx * 3e-5 / 2, rel=1e-9)
    assert measures["D"][0] == 0.0 and measures["D"][2] == 0.0
    assert measures["restricted"][128][1] == 0.0  # points 100 and 101 are outside the central 128
    assert measures["restricted"][408][1] == pytest.approx(dx * 3e-5 / 2, rel=1e-9)

    # A point on the wall of the small box (index 199 of the large grid) counts as outside.
    wall = large.copy()
    wall[2, 199] = 5e-4
    measures = lw.nested_measures(small, wall, dx, 1)
    assert measures["mass_outside"][408][2] == pytest.approx(dx * 5e-4, rel=1e-12)
    assert measures["D"][2] == pytest.approx(dx * 5e-4 / 2, rel=1e-12)
    assert measures["restricted"][408][2] == 0.0
    with pytest.raises(ValueError):
        lw.nested_measures(small, large[:2], dx, 1)


def test_first_above_and_edge_population() -> None:
    assert lw.first_above(np.array([0.0, 0.5, 2.0, 0.1, 3.0]), 1.0) == 2
    assert lw.first_above(np.array([0.0, 1.0, 1.0]), 1.0) is None  # at the level is inside it
    assert lw.first_above(np.array([2.0]), 1.0) == 0
    n = np.zeros((2, 408))
    n[0, :5] = 1.0
    n[0, 5] = 7.0  # the sixth point from the wall is 1.1 bohr away and is not counted
    n[1, -5:] = 2.0
    edges = lw.edge_population(n, 0.2)
    assert edges.shape == (2, 2)
    assert np.allclose(edges, [[1.0, 0.0], [0.0, 2.0]])


def test_allowance_probe_reproduces_the_protocol() -> None:
    whole = lw.allowance_probe(80.9, 40.9, 12.9, 32.0, 5.0)
    assert [whole[key] for key in ("t_e", "t_l", "t_p", "r_p")] == pytest.approx(
        [13.6, 24.0, 18.8, 54.9], abs=1e-12)
    centre = lw.allowance_probe(80.9, 12.9, 12.9, 32.0, 5.0)
    assert [centre[key] for key in ("t_e", "t_l", "t_p", "r_p")] == pytest.approx(
        [13.6, 18.4, 16.0, 68.9], abs=1e-12)
    # The probe times are stored samples 376 and 320.
    assert round(whole["t_p"] / 0.05) == 376 and round(centre["t_p"] / 0.05) == 320


def test_mass_at_or_beyond_counts_the_point_on_the_radius() -> None:
    dx = 0.2
    for radius, first_kept in ((54.9, 129), (68.9, 59), (40.9, 199), (12.9, 339)):
        sample = np.zeros(808)
        sample[first_kept] = 1.0  # the point at -radius
        sample[807 - first_kept] = 2.0  # the point at +radius
        sample[first_kept + 1] = 50.0  # one point inside the radius
        assert lw.mass_at_or_beyond(sample, dx, radius) == pytest.approx(3.0 * dx, rel=1e-14)
    # Every grid point taken as the radius, from its own floating-point position: the point is
    # kept and its inner neighbour is not. Truncating the count instead of rounding it fails here.
    # (Index 403 is left out: its inner neighbour is its own mirror image, at the same radius.)
    x = ind.grid(808, dx)
    for j in range(403):
        sample = np.zeros(808)
        sample[j], sample[j + 1] = 1.0, 50.0
        assert lw.mass_at_or_beyond(sample, dx, abs(float(x[j]))) == pytest.approx(dx, rel=1e-14)
    rng = np.random.default_rng(7)
    large = rng.random((1, 808))
    small = np.zeros((1, 408))
    outside = lw.nested_measures(small, large, dx, 1)["mass_outside"]
    assert lw.mass_at_or_beyond(large[0], dx, 40.9) == pytest.approx(outside[408][0], rel=1e-14)
    assert lw.mass_at_or_beyond(large[0], dx, 12.9) == pytest.approx(outside[128][0], rel=1e-14)
    assert lw.mass_at_or_beyond(large[0], dx, 80.9) == 0.0
    with pytest.raises(ValueError):
        lw.mass_at_or_beyond(large[0], dx, 81.5)
