"""Tests of the independent reference route of the E001 box study (box_independent.py).

Written by the independent numerical reviewer. Every expected value here comes from the equations
of brief.md and box_protocol.md or from a second route of the reviewer's own, never from the solver
adapter or a run. The full-size two-electron cases are too slow for a unit test, so the
two-electron route is tested on small grids through the same tables that a caller may patch, and
the full-size runs carry their own candidate-free checks in the reviewer's freeze log.
"""

from __future__ import annotations

import csv
import dataclasses
import io
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

import box_independent as box
import independent as ind

BRIEF = Path(__file__).resolve().parent / "brief.md"

TINY_DX = 25.8 / 33.0  # the reduced spacing of the calibration, bohr
TINY_INTERVALS = 28
TINY_POINTS = {"nom": 12, "wide": 16, "g208": 20, "g408": 24, "g808": 28}


def distance(a: np.ndarray, b: np.ndarray, dx: float, n_electrons: int) -> np.ndarray:
    """D(a, b) = dx sum |a - b| / (2 N) along the last axis."""
    return dx * np.abs(a - b).sum(axis=-1) / (2 * n_electrons)


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shrink the grids and the pulses the way a caller's end-to-end test would."""
    monkeypatch.setattr(box, "VARIANTS", {
        name: ind.Variant(n_points=points, dx_bohr=TINY_DX, n_intervals=TINY_INTERVALS)
        for name, points in TINY_POINTS.items()
    })
    monkeypatch.setattr(box, "FAMILIES", {
        name: dataclasses.replace(family, pulse_intervals=family.pulse_intervals // 10,
                                  second_pulse_start=family.second_pulse_start // 10)
        for name, family in box.FAMILIES.items()
    })


# --------------------------------------------------------------------------------------------
# Tables against the brief and the protocol
# --------------------------------------------------------------------------------------------


def brief_rows() -> dict[str, dict[str, str]]:
    """Parse the csv block of brief.md, section 4."""
    text = BRIEF.read_text(encoding="utf-8")
    start = text.index("id,class,A1,c1,w1,A2,c2,w2,F,m,q")
    block = text[start : text.index("```", start)]
    return {row["id"]: row for row in csv.DictReader(io.StringIO(block))}


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_families_restate_the_brief(family_id):
    row = brief_rows()[family_id]
    family = box.FAMILIES[family_id]
    wells = [(float(row["A1"]), float(row["c1"]), float(row["w1"]))]
    if row["A2"]:
        wells.append((float(row["A2"]), float(row["c2"]), float(row["w2"])))
    assert list(family.wells) == wells
    assert family.tilt_ha_per_bohr == float(row["F"])
    assert family.pulse_intervals == int(row["m"])
    assert family.second_pulse_start == int(row["q"])


def test_only_the_three_sentinels():
    assert sorted(box.FAMILIES) == ["A3", "D3", "S3"]
    assert [len(box.FAMILIES[name].wells) for name in ("S3", "D3", "A3")] == [1, 2, 2]


@pytest.mark.parametrize("variant, points, wall", [
    ("nom", 128, 12.9), ("wide", 168, 16.9), ("g208", 208, 20.9), ("g408", 408, 40.9),
    ("g808", 808, 80.9),
])
def test_variants_match_the_protocol(variant, points, wall):
    layout = box.VARIANTS[variant]
    assert (layout.n_points, layout.dx_bohr, layout.n_intervals) == (points, 0.2, 640)
    assert box.wall_bohr(layout) == pytest.approx(wall, abs=1e-12)
    inputs = box.case_inputs("S3", variant, "Z")
    x = inputs["x"]
    assert x.shape == (points,)
    assert np.array_equal(x, -x[::-1])
    assert x[-1] == pytest.approx(wall - 0.2, abs=1e-12)
    assert np.allclose(np.diff(x), 0.2, atol=1e-13)
    assert np.array_equal(inputs["t"], np.arange(641) * 0.05)
    assert inputs["t"][-1] == pytest.approx(32.0, abs=1e-12)


def test_unbounded_box_cannot_return_anything():
    layout = box.UNBOUNDED_VARIANT
    largest_group_velocity = 1.0 / layout.dx_bohr
    round_trip = 2.0 * box.wall_bohr(layout) - 20.9  # from x = 0 to the wall and back to 20.9
    assert round_trip > largest_group_velocity * layout.n_intervals * box.DT_AU + 10.0


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_grids_are_nested_bitwise(family_id):
    names = ["nom", "wide", "g208", "g408", "g808"]
    assert list(box.VARIANTS) == names
    cases = {name: box.case_inputs(family_id, name, "B+") for name in names}
    for i, small in enumerate(names):
        for large in names[i + 1 :]:
            a, b = cases[small], cases[large]
            offset = (b["x"].size - a["x"].size) // 2
            block = slice(offset, offset + a["x"].size)
            assert np.array_equal(b["x"][block], a["x"])
            assert np.array_equal(b["v0"][block], a["v0"])
            assert np.array_equal(b["u"][:, block], a["u"])


def test_static_potential_by_hand():
    x = np.array([-1.5, 0.0, 0.5, 1.5])
    s3 = ind.gaussian_wells(x, box.FAMILIES["S3"].wells)
    assert s3[2] == pytest.approx(-2.2)
    assert s3[1] == pytest.approx(-2.2 * np.exp(-0.25 / (2 * 1.35**2)))
    a3 = ind.gaussian_wells(x, box.FAMILIES["A3"].wells)
    assert a3[0] == pytest.approx(-2.5 - 2.1 * np.exp(-9.0 / (2 * 1.05**2)))
    assert a3[3] == pytest.approx(-2.1 - 2.5 * np.exp(-9.0 / (2 * 0.95**2)))
    d3 = ind.gaussian_wells(x, box.FAMILIES["D3"].wells)
    assert d3[0] == pytest.approx(d3[3])
    assert d3[1] == pytest.approx(-4.8 * np.exp(-2.25 / (2 * 0.95**2)))


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_drive_rows_follow_the_pulse_indices(family_id):
    inputs = box.case_inputs(family_id, "g208", "B+")
    x, u = inputs["x"], inputs["u"]
    assert u.shape == (640, 208) and u.dtype == np.float64
    tilt = 0.05 * x
    assert np.array_equal(u[:20], np.broadcast_to(tilt, (20, 208)))
    assert np.array_equal(u[120:140], np.broadcast_to(-tilt, (20, 208)))
    assert not u[20:120].any() and not u[140:].any()
    assert ind.constant_runs(u) == [(0, 20), (20, 120), (120, 140), (140, 640)]
    assert not box.case_inputs(family_id, "g208", "Z")["u"].any()


def test_drive_rows_reject_what_does_not_fit():
    x = ind.grid(8, 0.2)
    family = box.FAMILIES["S3"]
    with pytest.raises(ValueError):
        box.drive_rows(x, 139, family, "B+")
    with pytest.raises(ValueError):
        box.drive_rows(x, 640, family, "T+")
    assert box.drive_rows(x, 140, family, "B+").shape == (140, 8)


def test_cases_are_the_frozen_set():
    cases = box.CASES
    assert len(cases) == len(set(cases)) == 55
    for family_id, sector, variant, drive_id in cases + box.EXTRA_CASES:
        assert family_id in box.FAMILIES and variant in box.VARIANTS
        assert sector in box.SECTORS and drive_id in box.DRIVE_IDS
    # The 48 cases of Revision 1 stay at the front, in their first order.
    first = [(family_id, sector, variant, drive_id)
             for family_id in ("S3", "D3", "A3")
             for sector in ("1e", "2e")
             for variant in ("nom", "wide", "g208", "g408")
             for drive_id in ("Z", "B+")]
    assert list(cases[:48]) == first
    # Then the certifier box: every one-electron case, and the admitted two-electron B+ cases.
    assert list(cases[48:54]) == [(family_id, "1e", "g808", drive_id)
                                  for family_id in ("S3", "D3", "A3") for drive_id in ("Z", "B+")]
    assert list(cases[54:]) == [("A3", "2e", "g808", "B+")]
    assert list(box.EXTRA_CASES) == [("D3", "2e", "g808", "B+"), ("S3", "2e", "g808", "B+")]
    assert not set(cases) & set(box.EXTRA_CASES)
    assert set(box.KERNELS) >= {"1e.reference", "2e.reference"}


def test_reference_rejects_a_case_outside_the_frozen_set():
    with pytest.raises(ValueError):
        box.reference("S1", "1e", "nom", "B+")
    with pytest.raises(ValueError):
        box.reference("S3", "1e", "nom", "T+")
    with pytest.raises(ValueError):
        box.reference("S3", "3e", "nom", "Z")
    with pytest.raises(ValueError):
        box.reference("S3", "2e", "g808", "Z")


# --------------------------------------------------------------------------------------------
# One electron, full size
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_one_electron_reference_on_the_nominal_grid(family_id):
    ref = box.reference(family_id, "1e", "nom", "B+")
    assert list(ref) == ["x", "t", "v0", "u", "n"]
    assert all(ref[key].dtype == np.float64 for key in ref)
    assert ref["n"].shape == (641, 128) and ref["u"].shape == (640, 128)
    assert ref["n"].min() >= 0.0
    assert np.abs(0.2 * ref["n"].sum(axis=1) - 1.0).max() < 1e-12

    again = box.reference(family_id, "1e", "nom", "B+")
    assert all(np.array_equal(ref[key], again[key]) for key in ref)

    undriven = box.reference(family_id, "1e", "nom", "Z")
    assert np.array_equal(undriven["n"][0], ref["n"][0])
    assert distance(undriven["n"], undriven["n"][0], 0.2, 1).max() < 1e-12

    # Second route: dense ground state and one Chebyshev expansion per interval.
    stepped = ind.one_electron_chebyshev(ref["x"], ref["v0"], ref["u"], box.DT_AU)
    assert distance(stepped["n"], ref["n"], 0.2, 1).max() < 1e-11

    # Same past until the reversal: frames 0...120 do not know about the second pulse.
    family = box.FAMILIES[family_id]
    first_only = ref["u"].copy()
    first_only[family.second_pulse_start :] = 0.0
    tilt_only = ind.one_electron_spectral(ref["x"], ref["v0"], first_only, box.DT_AU)
    q = family.second_pulse_start
    assert distance(tilt_only["n"][: q + 1], ref["n"][: q + 1], 0.2, 1).max() < 1e-12
    assert distance(tilt_only["n"][q + 1], ref["n"][q + 1], 0.2, 1) > 1e-6


def test_one_electron_first_step_obeys_the_lattice_sum_rule():
    """X[1] - X[0] = -F (norm2 - dx**2 E_kin) dt**2 / 2 to a fraction of a percent, on every box."""
    steps = []
    for variant in ("nom", "g208"):
        inputs = box.case_inputs("D3", variant, "B+")
        out = ind.one_electron_spectral(inputs["x"], inputs["v0"], inputs["u"][:2], box.DT_AU)
        mass = out["norm2"][0] - 0.2**2 * out["E_kin"][0]
        leading = -0.05 * mass * box.DT_AU**2 / 2.0
        step = out["X"][1] - out["X"][0]
        assert step < 0.0
        assert step == pytest.approx(leading, rel=5e-3)
        steps.append(step)
    assert steps[0] == pytest.approx(steps[1], abs=1e-13)


def test_one_electron_flux_obeys_lattice_continuity():
    """The mass beyond a link changes by the time integral of the outward flux through it."""
    out = box.diagnostics("A3", "1e", "nom", "B+")
    dx = 0.2
    link = 70  # between x[70] and x[71]
    mass_right = dx * out["n"][:, link + 1 :].sum(axis=1)
    flux = out["j_link"][:, link]
    integral = np.concatenate([[0.0], np.cumsum(0.5 * (flux[1:] + flux[:-1]) * box.DT_AU)])
    change = mass_right - mass_right[0]
    assert np.abs(change).max() > 1e-4
    assert np.abs(change - integral).max() < 0.02 * np.abs(change).max()
    assert np.array_equal(out["n"], box.reference("A3", "1e", "nom", "B+")["n"])


# --------------------------------------------------------------------------------------------
# The block Chebyshev expansion
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("alpha_one, count", [(0.3, 1), (2.8, 10), (7.5, 4), (40.0, 3)])
def test_block_coefficients_reproduce_the_exponential(alpha_one, count):
    coefficients = box.chebyshev_block_coefficients(alpha_one, count)
    assert coefficients.shape[0] == count and coefficients.dtype == np.float64
    y = np.linspace(-1.0, 1.0, 41)
    orders = np.arange(coefficients.shape[1])
    w = np.array([1.0, -1.0j, -1.0, 1.0j])[orders % 4][:, None] * np.cos(
        orders[:, None] * np.arccos(y)[None, :]
    )
    series = coefficients @ w
    exact = np.exp(-1j * alpha_one * np.arange(1, count + 1)[:, None] * y[None, :])
    # cos(m arccos y) is itself good to about m ulp only, so the tolerance grows with the order.
    # A dropped or mis-scaled term is of order 1e-1, and a series cut ten terms early of order 1e-9.
    assert np.abs(series - exact).max() < 1e-15 * orders.size


def test_block_states_against_a_dense_exponential():
    rng = np.random.default_rng(20261214)
    size = 30
    dense = rng.normal(size=(size, size))
    dense = 0.5 * (dense + dense.T)
    energies, vectors = np.linalg.eigh(dense)
    centre = 0.5 * (energies[-1] + energies[0])
    half_width = 0.505 * (energies[-1] - energies[0])
    scaled = scipy.sparse.csr_matrix((dense - centre * np.eye(size)) / half_width)
    psi = rng.normal(size=size) + 1j * rng.normal(size=size)
    dt, count = 0.4, 5
    coefficients = box.chebyshev_block_coefficients(half_width * dt, count)
    phases = np.exp(-1j * centre * dt * np.arange(1, count + 1))
    basis = np.empty((coefficients.shape[1], 2 * size))
    states = box.chebyshev_block_states(scaled, coefficients, phases, psi, basis)
    for j in range(count):
        exact = vectors @ (np.exp(-1j * energies * dt * (j + 1)) * (vectors.T @ psi))
        assert np.abs(states[j] - exact).max() < 1e-12


# --------------------------------------------------------------------------------------------
# Two electrons on small grids, through the patched tables
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_two_electron_reference_against_both_second_routes(tiny, family_id):
    ref = box.diagnostics(family_id, "2e", "g208", "B+")
    points = TINY_POINTS["g208"]
    assert ref["n"].shape == (TINY_INTERVALS + 1, points)
    assert ref["u"].shape == (TINY_INTERVALS, points)
    assert ind.constant_runs(ref["u"]) == [(0, 2), (2, 12), (12, 14), (14, 28)]
    x, v0, u = ref["x"], ref["v0"], ref["u"]

    stepped = ind.two_electron_kronecker_chebyshev(x, v0, u, box.DT_AU)
    assert distance(stepped["n"], ref["n"], TINY_DX, 2).max() < 1e-12
    assert np.abs(stepped["j_link"] - ref["j_link"]).max() < 1e-12
    assert np.abs(stepped["norm2"] - ref["norm2"]).max() < 1e-12

    dense = ind.two_electron_dense_spectral(x, v0, u, box.DT_AU)
    assert distance(dense["n"], ref["n"], TINY_DX, 2).max() < 1e-11

    plain = box.reference(family_id, "2e", "g208", "B+")
    assert list(plain) == ["x", "t", "v0", "u", "n"]
    assert np.array_equal(plain["n"], ref["n"])
    assert all(plain[key].dtype == np.float64 for key in plain)


def test_two_electron_block_size_does_not_matter(tiny):
    inputs = box.case_inputs("A3", "wide", "B+")
    x, v0, u = inputs["x"], inputs["v0"], inputs["u"]
    base = box.two_electron_block_chebyshev(x, v0, u, box.DT_AU)
    for block in (1, 3, 28):
        other = box.two_electron_block_chebyshev(x, v0, u, box.DT_AU, block=block)
        assert distance(other["n"], base["n"], TINY_DX, 2).max() < 1e-13
    with pytest.raises(ValueError):
        box.two_electron_block_chebyshev(x, v0, u, box.DT_AU, block=0)


def test_two_electron_zero_interaction_is_twice_the_one_electron_density(tiny):
    inputs = box.case_inputs("A3", "g208", "B+")
    x, v0, u = inputs["x"], inputs["v0"], inputs["u"]
    pair = box.two_electron_block_chebyshev(x, v0, u, box.DT_AU, interacting=False)
    single = ind.one_electron_spectral(x, v0, u, box.DT_AU)
    assert distance(pair["n"], 2.0 * single["n"], TINY_DX, 2).max() < 1e-11
    interacting = box.two_electron_block_chebyshev(x, v0, u, box.DT_AU)
    assert distance(interacting["n"], 2.0 * single["n"], TINY_DX, 2).max() > 1e-3


@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_two_electron_conservation_sign_and_work_energy(tiny, family_id):
    out = box.diagnostics(family_id, "2e", "g408", "B+")
    family = box.FAMILIES[family_id]
    m, q, slope = family.pulse_intervals, family.second_pulse_start, family.tilt_ha_per_bohr
    x, n = out["x"], out["n"]
    assert n.min() >= 0.0
    assert np.abs(out["norm2"] - 1.0).max() < 1e-12
    assert np.abs(TINY_DX * n.sum(axis=1) - 2.0).max() < 1e-12
    assert out["ground_residual_ha"] < 1e-10

    moment = TINY_DX * (n @ x)
    assert (moment[1 : m + 1] < moment[0]).all()  # +F x pushes the electrons towards -x
    assert list(out["energy_frames"]) == [0, m, q, q + m, TINY_INTERVALS]
    energy = out["field_free_energy_ha"]
    assert energy[0] == pytest.approx(out["ground_energy_ha"], abs=1e-11)
    assert energy[1] - energy[0] == pytest.approx(-slope * (moment[m] - moment[0]), abs=1e-11)
    assert energy[2] == pytest.approx(energy[1], abs=1e-11)
    assert energy[3] - energy[2] == pytest.approx(slope * (moment[q + m] - moment[q]), abs=1e-11)
    assert energy[4] == pytest.approx(energy[3], abs=1e-11)
    assert energy[1] > energy[0]

    undriven = box.reference(family_id, "2e", "g408", "Z")
    assert distance(undriven["n"], undriven["n"][0], TINY_DX, 2).max() < 1e-12
    assert distance(undriven["n"][0], n[0], TINY_DX, 2) < 1e-13


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_reference_reads_the_tables_at_call_time(tiny, monkeypatch, sector):
    first = box.reference("D3", sector, "wide", "B+")
    assert first["n"].shape == (TINY_INTERVALS + 1, TINY_POINTS["wide"])
    assert first["x"][-1] == pytest.approx(0.5 * (TINY_POINTS["wide"] - 1) * TINY_DX)

    doubled = dict(box.FAMILIES)
    doubled["D3"] = dataclasses.replace(doubled["D3"], tilt_ha_per_bohr=0.1)
    with monkeypatch.context() as patch:
        patch.setattr(box, "FAMILIES", doubled)
        stronger = box.reference("D3", sector, "wide", "B+")
    assert np.array_equal(stronger["u"], 2.0 * first["u"])
    assert np.array_equal(stronger["n"][0], first["n"][0])
    n_electrons = ind.N_ELECTRONS[sector]
    assert distance(stronger["n"][5], first["n"][5], TINY_DX, n_electrons) > 1e-5

    longer = dict(box.VARIANTS)
    longer["wide"] = ind.Variant(n_points=TINY_POINTS["wide"], dx_bohr=TINY_DX, n_intervals=40)
    with monkeypatch.context() as patch:
        patch.setattr(box, "VARIANTS", longer)
        extended = box.reference("D3", sector, "wide", "B+")
    assert extended["n"].shape[0] == 41
    assert distance(extended["n"][: TINY_INTERVALS + 1], first["n"], TINY_DX,
                    n_electrons).max() < 1e-12

    again = box.reference("D3", sector, "wide", "B+")
    assert all(np.array_equal(first[key], again[key]) for key in first)


# --------------------------------------------------------------------------------------------
# The certifier box of protocol Revision 2, on small grids
# --------------------------------------------------------------------------------------------


def test_certifier_cases_run_through_the_patched_tables(tiny):
    for case in box.CASES[48:] + box.EXTRA_CASES:
        ref = box.reference(*case)
        n_electrons = ind.N_ELECTRONS[case[1]]
        assert ref["n"].shape == (TINY_INTERVALS + 1, TINY_POINTS["g808"])
        assert np.abs(TINY_DX * ref["n"].sum(axis=1) - n_electrons).max() < 1e-12
    extra = box.diagnostics(*box.EXTRA_CASES[0])
    assert np.array_equal(extra["n"], box.reference(*box.EXTRA_CASES[0])["n"])


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_certificate_inequality_on_squeezed_grids(monkeypatch, sector):
    """|D_aR - D_aC| <= rho_a + |mass difference inside a| / (2 N) <= 2 rho_a, up to round-off.

    Derived in review/box_predictions_addendum.md, section A1. The boxes here are so small (walls
    between 2.7 and 6.7 bohr) that all five differ strongly from the first frame, so the inequality
    is not satisfied trivially: for the smallest candidate the factor 2 is attained within a few
    percent, which also shows that no smaller constant would do.
    """
    points = {"nom": 6, "wide": 8, "g208": 10, "g408": 12, "g808": 16}
    monkeypatch.setattr(box, "VARIANTS", {
        name: ind.Variant(n_points=count, dx_bohr=TINY_DX, n_intervals=120)
        for name, count in points.items()
    })
    monkeypatch.setattr(box, "FAMILIES", {
        name: dataclasses.replace(family, pulse_intervals=4, second_pulse_start=24)
        for name, family in box.FAMILIES.items()
    })
    n_electrons = ind.N_ELECTRONS[sector]

    def extended(density: np.ndarray, count: int) -> np.ndarray:
        offset = (count - density.shape[1]) // 2
        full = np.zeros((density.shape[0], count))
        full[:, offset : offset + density.shape[1]] = density
        return full

    reference = box.reference("A3", sector, "g408", "B+")["n"]
    certifier = box.reference("A3", sector, "g808", "B+")["n"]
    previous = np.zeros(reference.shape[0])
    sharpness = {}
    for name in ("nom", "wide", "g208"):
        candidate = box.reference("A3", sector, name, "B+")["n"]
        count = candidate.shape[1]
        d_reference = distance(extended(candidate, reference.shape[1]), reference, TINY_DX,
                               n_electrons)
        d_certifier = distance(extended(candidate, certifier.shape[1]), certifier, TINY_DX,
                               n_electrons)
        inner_r = (reference.shape[1] - count) // 2
        inner_c = (certifier.shape[1] - count) // 2
        difference = (reference[:, inner_r : inner_r + count]
                      - certifier[:, inner_c : inner_c + count])
        restricted = TINY_DX * np.abs(difference).sum(axis=1) / (2 * n_electrons)
        net = np.abs(TINY_DX * difference.sum(axis=1)) / (2 * n_electrons)
        gap = np.abs(d_reference - d_certifier)
        assert (gap <= restricted + net + 1e-13).all()
        assert (restricted + net <= 2.0 * restricted + 1e-15).all()
        assert restricted.max() > 1e-5 and gap.max() > 1e-5
        assert (restricted >= previous).all()  # nested sums: nom <= wide <= g208 at every frame
        previous = restricted
        sharpness[name] = float((gap / (2.0 * restricted)).max())
    assert 0.9 < sharpness["nom"] <= 1.0 + 1e-9
