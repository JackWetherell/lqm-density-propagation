"""Tests that recipes.py states the grids, potentials, drives and case lists of brief.md.

Expected values are written out from sections 2 to 4 of the brief, or parsed from the brief's
own table, never taken from recipes.py.
"""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest

import recipes
import schema

HERE = Path(__file__).resolve().parent

# name: (G, first point, last point, dx, wall, dt, K), by hand from sections 2 to 4.
EXPECTED_VARIANTS = {
    "nom": (128, -12.7, 12.7, 0.2, 12.9, 0.05, 640),
    "red": (32, -12.9 + 25.8 / 33, 12.9 - 25.8 / 33, 25.8 / 33, 12.9, 0.05, 640),
    "wide": (168, -16.7, 16.7, 0.2, 16.9, 0.05, 640),
    "fine": (257, -12.8, 12.8, 0.1, 12.9, 0.05, 640),
    "hdt": (128, -12.7, 12.7, 0.2, 12.9, 0.025, 1280),
    "k40": (128, -12.7, 12.7, 0.2, 12.9, 0.05, 40),
}

# id: (F in Ha/bohr, m, q) from the table of section 4.
EXPECTED_PULSES = {
    "S1": (0.020, 20, 160), "S2": (0.035, 10, 240), "S3": (0.050, 20, 120), "S4": (0.025, 40, 200),
    "D1": (0.020, 20, 160), "D2": (0.035, 10, 240), "D3": (0.050, 20, 120), "D4": (0.025, 40, 200),
    "A1": (0.020, 20, 160), "A2": (0.035, 10, 240), "A3": (0.050, 20, 120), "A4": (0.025, 40, 200),
}
# id: centre of the rightmost well in bohr.
EXPECTED_RIGHTMOST = {"S1": 0.0, "S2": -0.6, "S3": 0.5, "S4": 0.0, "D1": 1.6, "D2": 1.9, "D3": 1.5,
                      "D4": 2.1, "A1": 1.6, "A2": 1.9, "A3": 1.5, "A4": 2.1}


def brief_table() -> list[dict[str, str]]:
    """Parse the pilot table out of brief.md, so the brief itself is the expected value."""
    text = (HERE / "brief.md").read_text(encoding="utf-8")
    block = text.split("```csv\n")[1].split("```")[0].strip().splitlines()
    header = block[0].split(",")
    return [dict(zip(header, line.split(","))) for line in block[1:]]


@pytest.mark.parametrize("variant", sorted(EXPECTED_VARIANTS))
def test_grid_and_times_of_every_variant_match_the_brief(variant):
    n_points, first, last, dx, wall, dt, n_intervals = EXPECTED_VARIANTS[variant]
    x = recipes.grid(variant)
    assert x.shape == (n_points,) and x.dtype == np.float64
    np.testing.assert_allclose(x[[0, -1]], [first, last], rtol=0, atol=1e-13)
    np.testing.assert_allclose(np.diff(x), dx, rtol=0, atol=1e-13)
    np.testing.assert_allclose(x, -x[::-1], rtol=0, atol=1e-13)
    # The walls are one spacing beyond each end.
    assert x[0] - dx == pytest.approx(-wall, abs=1e-13)
    assert x[-1] + dx == pytest.approx(wall, abs=1e-13)
    t = recipes.times(variant)
    assert t.shape == (n_intervals + 1,) and t.dtype == np.float64
    np.testing.assert_allclose(t, np.arange(n_intervals + 1) * dt, rtol=0, atol=1e-13)
    assert t[0] == 0.0
    assert recipes.VARIANTS[variant] == (n_points, pytest.approx(dx, abs=1e-15), wall, dt,
                                         n_intervals)


def test_nominal_grid_is_the_formula_of_section_2_and_ends_at_32_au():
    x = recipes.grid("nom")
    for i in (0, 1, 63, 64, 127):
        assert x[i] == pytest.approx((i - 63.5) * 0.2, abs=1e-13)
    assert recipes.times("nom")[[1, 20, 640]] == pytest.approx([0.05, 1.0, 32.0], abs=1e-13)
    assert recipes.times("hdt")[[1, 40, 1280]] == pytest.approx([0.025, 1.0, 32.0], abs=1e-13)
    assert recipes.times("k40")[-1] == pytest.approx(2.0, abs=1e-13)


def test_comparison_grids_line_up_with_the_nominal_grid():
    nom = recipes.grid("nom")
    # Finer grid at fixed walls: every second point, starting at the second, is nominal.
    np.testing.assert_allclose(recipes.grid("fine")[1::2], nom, rtol=0, atol=1e-13)
    # Wider box at fixed spacing: the nominal grid with 20 more sites at each end.
    wide = recipes.grid("wide")
    np.testing.assert_allclose(wide[20:148], nom, rtol=0, atol=1e-13)
    np.testing.assert_allclose(wide[:20], nom[0] - 0.2 * np.arange(20, 0, -1), rtol=0, atol=1e-13)
    np.testing.assert_allclose(wide[148:], nom[-1] + 0.2 * np.arange(1, 21), rtol=0, atol=1e-13)
    # The offsets matter: the neighbouring alignments do not coincide.
    assert np.abs(recipes.grid("fine")[0::2][:128] - nom).max() > 0.09
    assert np.abs(wide[19:147] - nom).max() > 0.19


def test_a_variant_whose_walls_disagree_with_its_grid_is_refused(monkeypatch):
    monkeypatch.setitem(recipes.VARIANTS, "bad", recipes.Variant(128, 0.2, 12.8, 0.05, 640))
    with pytest.raises(ValueError, match="walls"):
        recipes.grid("bad")
    with pytest.raises(ValueError, match="Unknown variant"):
        recipes.grid("nominal")


def test_gaussian_convention_of_section_4():
    # g(x, c, w) = exp(-(x - c)^2 / (2 w^2)): one at the centre, exp(-1/2) one width away.
    assert recipes.gaussian(np.array([0.7]), 0.7, 1.3)[0] == pytest.approx(1.0, abs=1e-15)
    assert recipes.gaussian(np.array([2.0]), 0.7, 1.3)[0] == pytest.approx(np.exp(-0.5), rel=1e-14)
    assert recipes.gaussian(np.array([-1.9]), 0.7, 1.3)[0] == pytest.approx(np.exp(-2.0), rel=1e-14)
    # Not the convention exp(-(x - c)^2 / w^2).
    assert abs(recipes.gaussian(np.array([2.0]), 0.7, 1.3)[0] - np.exp(-1.0)) > 0.2


def test_static_potentials_by_hand():
    x = np.array([-1.5, 0.0, 0.5, 1.1, 1.5])
    # Anchor: depth 2, width 1.1, centres +-1.5. At 0 both wells give exp(-2.25 / 2.42).
    cal = recipes.static_potential("CAL", x)
    assert cal[1] == pytest.approx(-4 * np.exp(-2.25 / 2.42), rel=1e-14)
    assert cal[0] == pytest.approx(-2 * (1 + np.exp(-9 / 2.42)), rel=1e-14)
    assert cal[0] == pytest.approx(cal[4], rel=1e-14)
    # S1: one well of depth 2.4 and width 1.10 at 0.
    s1 = recipes.static_potential("S1", x)
    assert s1[1] == pytest.approx(-2.4, rel=1e-14)
    assert s1[3] == pytest.approx(-2.4 * np.exp(-0.5), rel=1e-14)
    # S3: depth 2.2, centre 0.5, width 1.35.
    assert recipes.static_potential("S3", x)[2] == pytest.approx(-2.2, rel=1e-14)
    # A3: 2.5 at -1.5 with width 0.95, and 2.1 at +1.5 with width 1.05.
    a3 = recipes.static_potential("A3", x)
    assert a3[0] == pytest.approx(-2.5 - 2.1 * np.exp(-9 / (2 * 1.05**2)), rel=1e-14)
    assert a3[4] == pytest.approx(-2.1 - 2.5 * np.exp(-9 / (2 * 0.95**2)), rel=1e-14)
    assert a3[0] < a3[4]  # the left well is the deeper one
    with pytest.raises(ValueError, match="Unknown family"):
        recipes.static_potential("S5", x)


def test_families_are_the_rows_of_the_brief_table():
    rows = brief_table()
    assert [row["id"] for row in rows] == ["S1", "S2", "S3", "S4", "D1", "D2", "D3", "D4",
                                           "A1", "A2", "A3", "A4"]
    assert list(recipes.FAMILIES) == ["CAL"] + [row["id"] for row in rows]
    assert recipes.PILOT_FAMILIES == tuple(row["id"] for row in rows)
    for row in rows:
        family = recipes.FAMILIES[row["id"]]
        wells = [(float(row["A1"]), float(row["c1"]), float(row["w1"]))]
        if row["A2"]:
            wells.append((float(row["A2"]), float(row["c2"]), float(row["w2"])))
        assert family.family_id == row["id"] and family.cls == row["class"]
        assert family.wells == tuple(wells)
        assert family.tilt_ha_per_bohr == float(row["F"])
        assert family.pulse_intervals == int(row["m"])
        assert family.second_pulse_start == int(row["q"])
        assert (family.tilt_ha_per_bohr, family.pulse_intervals,
                family.second_pulse_start) == EXPECTED_PULSES[row["id"]]


def test_several_families_by_hand_and_the_anchor():
    assert recipes.FAMILIES["S2"] == ("S2", "single", ((2.8, -0.6, 0.95),), 0.035, 10, 240)
    assert recipes.FAMILIES["D4"] == ("D4", "symmetric", ((2.1, -2.1, 1.20), (2.1, 2.1, 1.20)),
                                      0.025, 40, 200)
    assert recipes.FAMILIES["A2"] == ("A2", "asymmetric", ((2.0, -1.9, 1.20), (2.3, 1.9, 1.00)),
                                      0.035, 10, 240)
    # Section 3: two wells of depth 2, width 1.1 at +-1.5, slope 0.05 on [0, 1), no second pulse.
    assert recipes.FAMILIES["CAL"] == ("CAL", "calibration",
                                       ((2.0, -1.5, 1.1), (2.0, 1.5, 1.1)), 0.05, 20, None)
    assert recipes.SENTINELS == ("S3", "D3", "A3")


def test_interaction_is_one_over_one_plus_separation():
    x = np.array([-1.0, 0.0, 0.25, 3.0])
    w = recipes.interaction(x)
    assert w.shape == (4, 4)
    np.testing.assert_allclose(np.diag(w), 1.0, rtol=0, atol=0)
    assert w[0, 1] == pytest.approx(0.5, rel=1e-15)
    assert w[1, 2] == pytest.approx(0.8, rel=1e-15)
    assert w[0, 3] == pytest.approx(0.2, rel=1e-15)
    np.testing.assert_allclose(w, w.T, rtol=0, atol=0)


@pytest.mark.parametrize("family_id", sorted(EXPECTED_PULSES))
def test_pilot_drives_follow_the_table_of_section_4(family_id):
    tilt, m, q = EXPECTED_PULSES[family_id]
    x = recipes.grid("nom")
    k = np.arange(640)
    in_p = (k >= 0) & (k < m)
    in_q = (k >= q) & (k < q + m)
    drives = {drive_id: recipes.drive(family_id, drive_id, "nom") for drive_id in
              ("Z", "T+", "T-", "B+", "B-", "L", "W")}
    for u in drives.values():
        assert u.shape == (640, 128) and u.dtype == np.float64

    assert not drives["Z"].any()
    np.testing.assert_allclose(drives["T+"], np.outer(in_p, tilt * x), rtol=0, atol=1e-15)
    np.testing.assert_allclose(drives["T-"], -drives["T+"], rtol=0, atol=0)
    np.testing.assert_allclose(drives["B+"], np.outer(in_p.astype(float) - in_q, tilt * x),
                               rtol=0, atol=1e-15)
    np.testing.assert_allclose(drives["B-"], -drives["B+"], rtol=0, atol=0)

    # First nonzero tilt at interval 0, last at m - 1; the reversal covers q to q + m - 1.
    assert list(np.flatnonzero(drives["T+"].any(axis=1))) == list(range(m))
    assert list(np.flatnonzero(drives["B+"].any(axis=1))) == list(range(m)) + list(range(q, q + m))
    # B shares its whole past with T before q, and departs from it exactly at q.
    np.testing.assert_array_equal(drives["B+"][:q], drives["T+"][:q])
    np.testing.assert_array_equal(drives["B-"][:q], drives["T-"][:q])
    assert np.abs(drives["B+"][q] - drives["T+"][q]).max() == pytest.approx(tilt * 12.7, rel=1e-12)
    np.testing.assert_allclose(drives["B+"][q], -tilt * x, rtol=0, atol=1e-15)
    assert not drives["T+"][q].any()

    # L: a bump of height 0.08 Ha and width 0.55 bohr, centred 0.5 bohr right of the
    # rightmost well, during the first pulse only.
    centre = EXPECTED_RIGHTMOST[family_id] + 0.5
    bump = 0.08 * np.exp(-((x - centre) ** 2) / (2 * 0.55**2))
    np.testing.assert_allclose(drives["L"], np.outer(in_p, bump), rtol=0, atol=1e-15)
    assert abs(x[np.argmax(drives["L"][0])] - centre) <= 0.1 + 1e-12
    assert 0.07 < drives["L"][0].max() <= 0.08 and drives["L"].min() >= 0.0

    # W: 0.04 v0 during the first pulse, which deepens every well.
    v0 = recipes.static_potential(family_id, x)
    np.testing.assert_allclose(drives["W"], np.outer(in_p, 0.04 * v0), rtol=0, atol=1e-15)
    assert drives["W"][0].max() < 0.0 and not drives["W"][m:].any()


@pytest.mark.parametrize("family_id", ["S1", "S4", "D1", "D2", "D3", "D4"])
def test_w_is_even_for_a_symmetric_static_potential(family_id):
    w = recipes.drive(family_id, "W", "nom")
    np.testing.assert_allclose(w, w[:, ::-1], rtol=0, atol=1e-15)
    # A tilt is odd, and W of an asymmetric family is not even: the test can tell.
    tilt = recipes.drive(family_id, "T+", "nom")
    np.testing.assert_allclose(tilt, -tilt[:, ::-1], rtol=0, atol=1e-15)
    asymmetric = recipes.drive("A1", "W", "nom")
    assert np.abs(asymmetric - asymmetric[:, ::-1]).max() > 1e-3


def test_half_step_variant_repeats_every_nominal_row_twice():
    for family_id, drive_id in (("S3", "B+"), ("A3", "B+"), ("D3", "Z"), ("D3", "L")):
        nominal = recipes.drive(family_id, drive_id, "nom")
        halved = recipes.drive(family_id, drive_id, "hdt")
        assert halved.shape == (1280, 128)
        np.testing.assert_array_equal(halved[0::2], nominal)
        np.testing.assert_array_equal(halved[1::2], nominal)
    # S3: m = 20 and q = 120 become rows 0 to 39 and 240 to 279.
    active = np.flatnonzero(recipes.drive("S3", "B+", "hdt").any(axis=1))
    assert list(active) == list(range(40)) + list(range(240, 280))


def test_drives_are_re_evaluated_on_the_wide_and_fine_grids():
    nominal = recipes.drive("A3", "B+", "nom")
    wide = recipes.drive("A3", "B+", "wide")
    fine = recipes.drive("A3", "B+", "fine")
    assert wide.shape == (640, 168) and fine.shape == (640, 257)
    np.testing.assert_allclose(wide[:, 20:148], nominal, rtol=0, atol=1e-14)
    np.testing.assert_allclose(fine[:, 1::2], nominal, rtol=0, atol=1e-14)
    # The tilt keeps growing into the wider box: 0.05 * 16.7 at the last point.
    assert wide[0, -1] == pytest.approx(0.05 * 16.7, rel=1e-12)


def test_calibration_drives_of_section_3():
    x = recipes.grid("nom")
    k = np.arange(640)
    tilt = np.outer(k < 20, 0.05 * x)
    assert not recipes.drive("CAL", "Z", "nom").any()
    np.testing.assert_allclose(recipes.drive("CAL", "T+", "nom"), tilt, rtol=0, atol=1e-15)
    np.testing.assert_allclose(recipes.drive("CAL", "T-", "nom"), -tilt, rtol=0, atol=1e-15)
    # First nonzero tilt at interval 0, last at 19: the pulse covers 0 <= t < 1.
    assert list(np.flatnonzero(recipes.drive("CAL", "T+", "nom").any(axis=1))) == list(range(20))
    assert recipes.times("nom")[20] == pytest.approx(1.0, abs=1e-13)

    # T+U: T+ with 0.1 Ha added at every point on intervals 0 to 19.
    shifted = recipes.drive("CAL", "T+U", "nom") - recipes.drive("CAL", "T+", "nom")
    np.testing.assert_allclose(shifted[:20], 0.1, rtol=0, atol=1e-15)
    assert not shifted[20:].any()

    # Reduced grid: the same pulse on 32 points.
    reduced = recipes.drive("CAL", "T+", "red")
    assert reduced.shape == (640, 32)
    np.testing.assert_allclose(reduced[:20], np.broadcast_to(0.05 * recipes.grid("red"), (20, 32)),
                               rtol=0, atol=1e-15)
    assert not reduced[20:].any()


def test_timing_diagnostic_is_active_on_intervals_5_to_24_of_40():
    u = recipes.drive("CAL", "D+", "k40")
    assert u.shape == (40, 128)
    assert list(np.flatnonzero(u.any(axis=1))) == list(range(5, 25))
    np.testing.assert_allclose(u[5:25], np.broadcast_to(0.05 * recipes.grid("k40"), (20, 128)),
                               rtol=0, atol=1e-15)
    assert not u[:5].any() and not u[25:].any()


@pytest.mark.parametrize("family_id, drive_id, variant", [
    ("CAL", "D+", "nom"),  # the diagnostic exists only on k40
    ("CAL", "B+", "nom"),  # the anchor has no second pulse
    ("CAL", "L", "nom"),
    ("S1", "T+U", "nom"),  # calibration drives are not pilot drives
    ("S1", "D+", "k40"),
    ("S1", "B+", "k40"),  # q = 160 lies beyond 40 intervals
    ("S1", "X", "nom"),
    ("S9", "Z", "nom"),
    ("S1", "Z", "big"),
])
def test_undefined_drives_are_refused(family_id, drive_id, variant):
    with pytest.raises(ValueError):
        recipes.drive(family_id, drive_id, variant)


def test_stage_a_is_the_sixteen_calibration_cases():
    expected = []
    for sector in ("1e", "2e"):
        expected += [("CAL", sector, "nom", drive_id, "calibration")
                     for drive_id in ("Z", "T+", "T-", "T+U")]
        expected += [("CAL", sector, "red", drive_id, "calibration")
                     for drive_id in ("Z", "T+", "T-")]
        expected += [("CAL", sector, "k40", "D+", "calibration")]
    cases = recipes.stage_a_cases()
    assert len(cases) == 16
    assert cases == expected
    assert all(isinstance(case, recipes.Case) for case in cases)


def test_stage_b_is_84_pilot_trajectories_per_sector_and_36_resolution_cases():
    cases = recipes.stage_b_cases()
    pilot = [case for case in cases if case.role == "pilot"]
    resolution = [case for case in cases if case.role == "resolution"]
    assert len(cases) == 204 and len(pilot) == 168 and len(resolution) == 36
    assert cases == pilot + resolution  # the pilot first, then the resolution study
    for sector in ("1e", "2e"):
        assert sum(case.sector == sector for case in pilot) == 84
    families = sorted(EXPECTED_PULSES)
    assert {(c.family_id, c.sector, c.drive_id) for c in pilot} == {
        (f, s, d) for f in families for s in ("1e", "2e")
        for d in ("Z", "T+", "T-", "B+", "B-", "L", "W")}
    assert {case.variant for case in pilot} == {"nom"}
    assert {(c.family_id, c.sector, c.variant, c.drive_id) for c in resolution} == {
        (f, s, v, d) for f in ("S3", "D3", "A3") for s in ("1e", "2e")
        for v in ("wide", "fine", "hdt") for d in ("Z", "B+")}
    # No case twice, and every ID is valid and distinct, calibration included.
    everything = recipes.stage_a_cases() + cases
    ids = [schema.make_trajectory_id(schema.make_system_id(c.family_id, c.sector, c.variant),
                                     c.drive_id) for c in everything]
    assert len(set(ids)) == len(ids) == 220


@pytest.mark.parametrize("cases", [recipes.stage_a_cases(), recipes.stage_b_cases(),
                                   recipes.stage_b_cases(("A3", "S3"))])
def test_cases_sharing_a_ground_state_are_adjacent(cases):
    systems = [(case.family_id, case.sector, case.variant) for case in cases]
    changes = sum(a != b for a, b in zip(systems, systems[1:]))
    assert changes == len(set(systems)) - 1


def test_families_argument_restricts_both_parts_of_stage_b():
    cases = recipes.stage_b_cases(("S1", "D1", "A1"))
    assert len(cases) == 3 * 2 * 7
    assert {case.family_id for case in cases} == {"S1", "D1", "A1"}
    assert {case.role for case in cases} == {"pilot"}
    # A sentinel brings its resolution cases with it: 14 pilot and 12 resolution.
    sentinel = recipes.stage_b_cases(("S3",))
    assert [case.role for case in sentinel].count("pilot") == 14
    assert [case.role for case in sentinel].count("resolution") == 12
    # The order is the table's, whatever the order asked for.
    assert recipes.stage_b_cases(("A1", "S1", "D1")) == cases
    assert recipes.stage_b_cases(recipes.PILOT_FAMILIES) == recipes.stage_b_cases()
    for bad in (("S1", "S9"), ("CAL",)):
        with pytest.raises(ValueError, match="Not pilot families"):
            recipes.stage_b_cases(bad)


def test_recipe_describes_a_case_for_the_manifest():
    record = recipes.recipe(recipes.Case("A3", "2e", "hdt", "B+", "resolution"))
    assert record["trajectory_id"] == "A3.2e.hdt.B+" and record["system_id"] == "A3.2e.hdt"
    assert record["class"] == "asymmetric" and record["electrons"] == "ud"
    assert record["static_potential"]["wells"] == [
        {"depth_ha": 2.5, "centre_bohr": -1.5, "width_bohr": 0.95},
        {"depth_ha": 2.1, "centre_bohr": 1.5, "width_bohr": 1.05}]
    assert record["interaction"] == "1 / (1 + |x - x'|)" and record["stencil"] == 3
    assert record["grid"]["n_points"] == 128 and record["grid"]["wall_bohr"] == 12.9
    assert record["grid"]["dx_bohr"] == 0.2
    assert record["grid"]["x_first_bohr"] == pytest.approx(-12.7, abs=1e-13)
    assert record["time"] == {"dt_au": 0.025, "n_intervals": 1280, "row_repeats": 2}
    assert record["drive"]["tilt_ha_per_bohr"] == 0.05
    assert record["drive"]["pulse_intervals_m"] == 20
    assert record["drive"]["second_pulse_start_q"] == 120
    # m and q count nominal intervals. The active rows are those of this variant's u.
    assert [term["active_rows"] for term in record["drive"]["terms"]] == [[0, 39], [240, 279]]
    assert [term["profile"] for term in record["drive"]["terms"]] == ["+F x", "-F x"]
    assert record["paired_z_trajectory_id"] == "A3.2e.hdt.Z"


def test_recipes_are_json_and_agree_with_the_drive_arrays():
    for case in recipes.stage_a_cases() + recipes.stage_b_cases():
        record = recipes.recipe(case)
        assert json.loads(json.dumps(record, allow_nan=False)) == record
        assert record == recipes.recipe(case)
        u = recipes.drive(case.family_id, case.drive_id, case.variant)
        active = set()
        for term in record["drive"]["terms"]:
            first, last = term["active_rows"]
            active |= set(range(first, last + 1))
        assert active == set(np.flatnonzero(u.any(axis=1)))
        assert record["role"] == case.role and record["sector"] == case.sector


def test_recipe_pairs_each_case_with_a_z_run_that_exists():
    everything = recipes.stage_a_cases() + recipes.stage_b_cases()
    ids = {recipes.recipe(case)["trajectory_id"] for case in everything}
    for case in everything:
        paired = recipes.recipe(case)["paired_z_trajectory_id"]
        if case.variant == "k40":
            assert paired is None  # the diagnostic variant runs D+ alone
        else:
            assert paired in ids and paired.endswith(".Z")
    diagnostic = recipes.recipe(recipes.Case("CAL", "1e", "k40", "D+", "calibration"))
    assert [term["active_rows"] for term in diagnostic["drive"]["terms"]] == [[5, 24]]
    assert diagnostic["drive"]["second_pulse_start_q"] is None
    uniform = recipes.recipe(recipes.Case("CAL", "2e", "nom", "T+U", "calibration"))
    assert [term["active_rows"] for term in uniform["drive"]["terms"]] == [[0, 19], [0, 19]]


@pytest.mark.parametrize("case", [
    recipes.Case("S1", "3e", "nom", "Z", "pilot"),
    recipes.Case("S1", "2e", "nom", "Z", "production"),
    recipes.Case("S1", "2e", "nom", "D+", "pilot"),
    recipes.Case("S1", "2e", "big", "Z", "pilot"),
])
def test_recipe_refuses_a_case_the_brief_does_not_define(case):
    with pytest.raises(ValueError):
        recipes.recipe(case)


def test_recipes_does_not_import_idea():
    tree = ast.parse((HERE / "recipes.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported == {"__future__", "pathlib", "typing", "numpy", "schema"}


# Box study. Expected values are written out from section 1 of box_protocol.md, or parsed from
# its own table.

# name: (G, first point, last point, wall, sites beyond each end of the nominal grid), by hand
# from x[i] = (i - (G - 1) / 2) * 0.2 with the walls one spacing beyond each end sample.
EXPECTED_BOX_VARIANTS = {
    "g208": (208, -20.7, 20.7, 20.9, 40),
    "g408": (408, -40.7, 40.7, 40.9, 140),
    "g808": (808, -80.7, 80.7, 80.9, 340),
}
# (smaller, larger): index in the larger grid of the first point of the smaller one, which is
# half the difference of their point counts. The five boxes of the study give ten nested pairs.
EXPECTED_NESTING = {
    ("nom", "wide"): 20, ("nom", "g208"): 40, ("nom", "g408"): 140, ("nom", "g808"): 340,
    ("wide", "g208"): 20, ("wide", "g408"): 120, ("wide", "g808"): 320,
    ("g208", "g408"): 100, ("g208", "g808"): 300,
    ("g408", "g808"): 200,
}


def protocol_table() -> dict[str, tuple[int, float]]:
    """Parse the variant table of box_protocol.md: name -> (interior points, wall in bohr)."""
    text = (HERE / "box_protocol.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `([a-z0-9]+)` \| (\d+) \| ±([0-9.]+) \|", text, flags=re.MULTILINE)
    return {name: (int(n_points), float(wall)) for name, n_points, wall in rows}


def assert_walled_symmetric_grid(x, n_points, wall_bohr, dx_bohr=0.2):
    """Assert that x is n_points uniform points, symmetric about zero, one spacing off the walls."""
    assert x.shape == (n_points,) and x.dtype == np.float64
    np.testing.assert_allclose(np.diff(x), dx_bohr, rtol=0, atol=1e-13)
    np.testing.assert_allclose(x, -x[::-1], rtol=0, atol=1e-13)
    assert x[0] - dx_bohr == pytest.approx(-wall_bohr, abs=1e-13)
    assert x[-1] + dx_bohr == pytest.approx(wall_bohr, abs=1e-13)


def system_changes(cases) -> int:
    """Count how often the (family, sector, variant) changes along a list of cases."""
    systems = [(case.family_id, case.sector, case.variant) for case in cases]
    return sum(a != b for a, b in zip(systems, systems[1:]))


def test_box_variants_are_the_rows_of_the_protocol_table(monkeypatch):
    table = protocol_table()
    assert table == {"nom": (128, 12.9), "wide": (168, 16.9), "g208": (208, 20.9),
                     "g408": (408, 40.9), "g808": (808, 80.9)}
    for name, (n_points, wall) in table.items():
        # Every box of the study has 0.2 bohr, 0.05 a.u. and 640 intervals.
        assert recipes.VARIANTS[name] == (n_points, 0.2, wall, 0.05, 640)
    assert {name: values[:1] + values[3:4] for name, values in EXPECTED_BOX_VARIANTS.items()} == {
        name: table[name] for name in ("g208", "g408", "g808")}
    # The new boxes are the three rows the pilot does not hold, in the order of the table, and
    # they run the drives of the study.
    assert recipes.BOX_VARIANTS == ("g208", "g408", "g808")
    assert [name for name in table if name not in ("nom", "wide")] == list(recipes.BOX_VARIANTS)
    assert recipes.BOX_DRIVES == ("Z", "B+")
    # 206 points at 0.2 bohr put the walls at 20.7 bohr, not 20.9: such a box is refused. So
    # is the certifier with 806 points, whose walls would sit at 80.7 bohr.
    monkeypatch.setitem(recipes.VARIANTS, "g208", recipes.Variant(206, 0.2, 20.9, 0.05, 640))
    with pytest.raises(ValueError, match="walls"):
        recipes.grid("g208")
    monkeypatch.setitem(recipes.VARIANTS, "g808", recipes.Variant(806, 0.2, 80.9, 0.05, 640))
    with pytest.raises(ValueError, match="walls"):
        recipes.grid("g808")


@pytest.mark.parametrize("variant", sorted(EXPECTED_BOX_VARIANTS))
def test_box_grids_are_symmetric_with_walls_one_spacing_beyond_each_end(variant):
    n_points, first, last, wall, _ = EXPECTED_BOX_VARIANTS[variant]
    x = recipes.grid(variant)
    assert_walled_symmetric_grid(x, n_points, wall)
    np.testing.assert_allclose(x[[0, -1]], [first, last], rtol=0, atol=1e-13)
    for i in (0, 1, n_points // 2 - 1, n_points // 2, n_points - 1):
        assert x[i] == pytest.approx((i - (n_points - 1) / 2) * 0.2, abs=1e-13)
    # No point sits at zero: the two central points are -0.1 and +0.1 bohr.
    assert x[n_points // 2 - 1:n_points // 2 + 1] == pytest.approx([-0.1, 0.1], abs=1e-13)
    t = recipes.times(variant)
    assert t.shape == (641,) and t.dtype == np.float64 and t[0] == 0.0
    assert t[[1, 20, 640]] == pytest.approx([0.05, 1.0, 32.0], abs=1e-13)
    # The check can tell: a grid one site off centre, another box, and walls at the end samples.
    for wrong in (x + 0.2, recipes.grid("wide")):
        with pytest.raises(AssertionError):
            assert_walled_symmetric_grid(wrong, n_points, wall)
    with pytest.raises(AssertionError):
        assert_walled_symmetric_grid(x, n_points, last)


def test_box_grids_hold_the_smaller_grids_as_their_central_blocks():
    nom, wide = recipes.grid("nom"), recipes.grid("wide")
    for variant, (n_points, _, _, _, pad) in EXPECTED_BOX_VARIANTS.items():
        big = recipes.grid(variant)
        assert pad == (n_points - 128) // 2
        np.testing.assert_allclose(big[pad:pad + 128], nom, rtol=0, atol=1e-13)
        np.testing.assert_allclose(big[pad - 20:pad + 148], wide, rtol=0, atol=1e-13)
        # Outside the block the grid goes on at the same spacing.
        np.testing.assert_allclose(big[:pad], nom[0] - 0.2 * np.arange(pad, 0, -1),
                                   rtol=0, atol=1e-13)
        np.testing.assert_allclose(big[pad + 128:], nom[-1] + 0.2 * np.arange(1, pad + 1),
                                   rtol=0, atol=1e-13)
        # The offsets matter: one site to either side does not coincide.
        assert np.abs(big[pad - 1:pad + 127] - nom).max() > 0.19
        assert np.abs(big[pad + 1:pad + 129] - nom).max() > 0.19
    # The 208-point grid is in turn the central block of the 408-point one.
    np.testing.assert_allclose(recipes.grid("g408")[100:308], recipes.grid("g208"),
                               rtol=0, atol=1e-13)
    assert np.abs(recipes.grid("g408")[101:309] - recipes.grid("g208")).max() > 0.19


@pytest.mark.parametrize("smaller, larger", sorted(EXPECTED_NESTING))
def test_every_smaller_box_is_the_central_block_of_every_larger_one(smaller, larger):
    first = EXPECTED_NESTING[smaller, larger]
    small, big = recipes.grid(smaller), recipes.grid(larger)
    assert first == (big.size - small.size) // 2 and (big.size - small.size) % 2 == 0
    block = slice(first, first + small.size)
    np.testing.assert_allclose(big[block], small, rtol=0, atol=1e-13)
    # The wall of the smaller box is a point of the larger one, the first beyond the block.
    wall = recipes.VARIANTS[smaller].wall_bohr
    assert big[first - 1] == pytest.approx(-wall, abs=1e-13)
    assert big[first + small.size] == pytest.approx(wall, abs=1e-13)
    # The static potential and every B+ row of the larger box, restricted to the block, are
    # those of the smaller box, for each sentinel.
    for family_id in ("S3", "D3", "A3"):
        np.testing.assert_allclose(recipes.static_potential(family_id, big)[block],
                                   recipes.static_potential(family_id, small), rtol=0, atol=1e-14)
        b_small = recipes.drive(family_id, "B+", smaller)
        b_big = recipes.drive(family_id, "B+", larger)
        np.testing.assert_allclose(b_big[:, block], b_small, rtol=0, atol=1e-14)
        # One site off, the tilt differs by F dx = 0.01 Ha on every driven row.
        assert np.abs(b_big[:, first + 1:first + 1 + small.size] - b_small).max() == pytest.approx(
            0.05 * 0.2, rel=1e-9)
    # The offsets matter: one site to either side does not coincide.
    assert np.abs(big[first - 1:first - 1 + small.size] - small).max() > 0.19
    assert np.abs(big[first + 1:first + 1 + small.size] - small).max() > 0.19


@pytest.mark.parametrize("variant", sorted(EXPECTED_BOX_VARIANTS))
@pytest.mark.parametrize("family_id", ["S3", "D3", "A3"])
def test_potential_and_drives_on_a_box_grid_restrict_to_the_nominal_ones(family_id, variant):
    n_points, _, last, _, pad = EXPECTED_BOX_VARIANTS[variant]
    block = slice(pad, pad + 128)
    x, nom = recipes.grid(variant), recipes.grid("nom")
    v0, v0_nom = recipes.static_potential(family_id, x), recipes.static_potential(family_id, nom)
    assert v0.shape == (n_points,)
    np.testing.assert_allclose(v0[block], v0_nom, rtol=0, atol=1e-14)
    # Beyond the nominal walls the wells have died away, so the larger box adds no potential.
    # The largest is S3 at +12.9 bohr: 2.2 exp(-12.4^2 / (2 * 1.35^2)), about 1e-18 Ha.
    assert np.abs(np.delete(v0, np.arange(pad, pad + 128))).max() < 1e-15

    b_plus, b_nom = recipes.drive(family_id, "B+", variant), recipes.drive(family_id, "B+", "nom")
    assert b_plus.shape == (640, n_points) and b_plus.dtype == np.float64
    # Every row, restricted to the central block, is the nominal row.
    np.testing.assert_allclose(b_plus[:, block], b_nom, rtol=0, atol=1e-14)
    # By hand: the sentinels have F = 0.05 Ha/bohr, m = 20 and q = 120, so B+ is +F x on
    # intervals 0 to 19, -F x on 120 to 139 and zero elsewhere, over the whole box.
    k = np.arange(640)
    sign = (k < 20).astype(float) - ((k >= 120) & (k < 140))
    x_by_hand = (np.arange(n_points) - (n_points - 1) / 2) * 0.2
    np.testing.assert_allclose(b_plus, np.outer(sign, 0.05 * x_by_hand), rtol=0, atol=1e-14)
    assert list(np.flatnonzero(b_plus.any(axis=1))) == list(range(20)) + list(range(120, 140))
    # The tilt keeps growing into the larger box.
    assert b_plus[0, -1] == pytest.approx(0.05 * last, rel=1e-12)
    assert b_plus[120, 0] == pytest.approx(0.05 * last, rel=1e-12)
    undriven = recipes.drive(family_id, "Z", variant)
    assert undriven.shape == (640, n_points) and not undriven.any()
    # The block matters: one site off, the tilt differs by F dx = 0.01 Ha on every driven
    # row and the wells no longer line up.
    shifted = slice(pad + 1, pad + 129)
    assert np.abs(b_plus[:, shifted] - b_nom).max() == pytest.approx(0.05 * 0.2, rel=1e-9)
    assert np.abs(v0[shifted] - v0_nom).max() > 1e-2


def test_box_cases_are_36_in_the_order_sentinel_sector_variant_drive():
    cases = recipes.box_cases()
    expected = [(family_id, sector, variant, drive_id, "resolution")
                for family_id in ("S3", "D3", "A3")
                for sector in ("1e", "2e")
                for variant in ("g208", "g408", "g808")
                for drive_id in ("Z", "B+")]
    assert len(cases) == 36 and cases == expected
    assert all(isinstance(case, recipes.Case) for case in cases)
    assert cases[:7] == [("S3", "1e", "g208", "Z", "resolution"),
                         ("S3", "1e", "g208", "B+", "resolution"),
                         ("S3", "1e", "g408", "Z", "resolution"),
                         ("S3", "1e", "g408", "B+", "resolution"),
                         ("S3", "1e", "g808", "Z", "resolution"),
                         ("S3", "1e", "g808", "B+", "resolution"),
                         ("S3", "2e", "g208", "Z", "resolution")]
    assert cases[-1] == ("A3", "2e", "g808", "B+", "resolution")
    # 3 sentinels x 2 sectors x 3 new boxes x 2 drives.
    for name, values in (("family_id", ("S3", "D3", "A3")), ("sector", ("1e", "2e")),
                         ("variant", ("g208", "g408", "g808")), ("drive_id", ("Z", "B+"))):
        for value in values:
            assert sum(getattr(case, name) == value for case in cases) == 36 // len(values)

    # Cases that share a ground state are adjacent: 18 systems, so the system changes 17 times.
    assert len({(case.family_id, case.sector, case.variant) for case in cases}) == 18
    assert system_changes(cases) == 17
    # The count can tell: grouped by drive instead, every system comes round twice.
    assert system_changes(sorted(cases, key=lambda case: case.drive_id)) == 35

    # The pilot and the calibration are as they were, and no trajectory ID is used twice.
    earlier = recipes.stage_a_cases() + recipes.stage_b_cases()
    assert len(earlier) == 220
    assert not any(case.variant in ("g208", "g408", "g808") for case in earlier)
    ids = [schema.make_trajectory_id(schema.make_system_id(c.family_id, c.sector, c.variant),
                                     c.drive_id) for c in earlier + cases]
    assert len(set(ids)) == len(ids) == 256


def test_box_cases_take_sentinel_families_only():
    everything = recipes.box_cases()
    assert recipes.box_cases(("S3", "D3", "A3")) == everything
    assert recipes.box_cases(recipes.SENTINELS) == everything
    one = recipes.box_cases(("D3",))
    assert len(one) == 12 and one == [case for case in everything if case.family_id == "D3"]
    # The order is that of the sentinels, whatever the order asked for.
    two = recipes.box_cases(("A3", "S3"))
    assert [case.family_id for case in two] == ["S3"] * 12 + ["A3"] * 12
    assert system_changes(two) == 11
    # A pilot family that is no sentinel, an unknown family, the anchor and a misspelling.
    for bad in (("S1",), ("S9",), ("CAL",), ("S3", "D1"), ("s3",)):
        with pytest.raises(ValueError, match="Not sentinel families"):
            recipes.box_cases(bad)


def test_recipe_of_a_box_case_and_its_ids():
    record = recipes.recipe(recipes.Case("A3", "2e", "g408", "B+", "resolution"))
    assert record["trajectory_id"] == "A3.2e.g408.B+" and record["system_id"] == "A3.2e.g408"
    assert record["variant"] == "g408" and record["role"] == "resolution"
    assert record["class"] == "asymmetric" and record["electrons"] == "ud"
    assert record["interaction"] == "1 / (1 + |x - x'|)" and record["stencil"] == 3
    assert record["grid"]["n_points"] == 408 and record["grid"]["wall_bohr"] == 40.9
    assert record["grid"]["dx_bohr"] == 0.2
    assert record["grid"]["x_first_bohr"] == pytest.approx(-40.7, abs=1e-13)
    assert record["grid"]["x_last_bohr"] == pytest.approx(40.7, abs=1e-13)
    assert record["time"] == {"dt_au": 0.05, "n_intervals": 640, "row_repeats": 1}
    assert record["drive"]["tilt_ha_per_bohr"] == 0.05
    assert record["drive"]["pulse_intervals_m"] == 20
    assert record["drive"]["second_pulse_start_q"] == 120
    assert [term["active_rows"] for term in record["drive"]["terms"]] == [[0, 19], [120, 139]]
    assert [term["profile"] for term in record["drive"]["terms"]] == ["+F x", "-F x"]
    assert record["paired_z_trajectory_id"] == "A3.2e.g408.Z"

    # The undriven one-electron case on the certifier box: no drive term, and its own partner.
    certifier = recipes.recipe(recipes.Case("S3", "1e", "g808", "Z", "resolution"))
    assert certifier["trajectory_id"] == "S3.1e.g808.Z" and certifier["system_id"] == "S3.1e.g808"
    assert certifier["class"] == "single" and certifier["electrons"] == "u"
    assert certifier["grid"]["n_points"] == 808 and certifier["grid"]["wall_bohr"] == 80.9
    assert certifier["grid"]["dx_bohr"] == 0.2
    assert certifier["grid"]["x_first_bohr"] == pytest.approx(-80.7, abs=1e-13)
    assert certifier["grid"]["x_last_bohr"] == pytest.approx(80.7, abs=1e-13)
    assert certifier["time"] == {"dt_au": 0.05, "n_intervals": 640, "row_repeats": 1}
    assert certifier["drive"]["terms"] == []
    assert certifier["paired_z_trajectory_id"] == "S3.1e.g808.Z"

    cases = recipes.box_cases()
    ids = {recipes.recipe(case)["trajectory_id"] for case in cases}
    assert len(ids) == 36
    for case in cases:
        record = recipes.recipe(case)
        assert json.loads(json.dumps(record, allow_nan=False)) == record
        assert record == recipes.recipe(case)
        # The IDs parse back to the case, and the archive name leads back to the ID.
        assert schema.parse_trajectory_id(record["trajectory_id"]) == (
            case.family_id, case.sector, case.variant, case.drive_id)
        assert record["system_id"] == schema.make_system_id(case.family_id, case.sector,
                                                            case.variant)
        name = schema.archive_name(record["trajectory_id"])
        assert schema.trajectory_id_from_archive_name(name) == record["trajectory_id"]
        # Each box case has its undriven partner on the same box in the same list.
        assert record["paired_z_trajectory_id"] in ids
        assert record["paired_z_trajectory_id"] == f"{record['system_id']}.Z"
        assert record["role"] == "resolution"
        assert record["grid"]["n_points"] == EXPECTED_BOX_VARIANTS[case.variant][0]
        assert record["grid"]["wall_bohr"] == EXPECTED_BOX_VARIANTS[case.variant][3]
        u = recipes.drive(case.family_id, case.drive_id, case.variant)
        active = set()
        for term in record["drive"]["terms"]:
            first, last = term["active_rows"]
            active |= set(range(first, last + 1))
        assert active == set(np.flatnonzero(u.any(axis=1)))

    # A box that is not in the table, a drive the family lacks, a new role and a third sector.
    for bad in (recipes.Case("A3", "2e", "g308", "B+", "resolution"),
                recipes.Case("A3", "2e", "g208", "D+", "resolution"),
                recipes.Case("A3", "2e", "g208", "B+", "box"),
                recipes.Case("A3", "3e", "g208", "B+", "resolution")):
        with pytest.raises(ValueError):
            recipes.recipe(bad)
    # An upper-case variant, a missing drive, a fifth part and a sign inside the variant.
    for bad_id in ("A3.2e.G208.B+", "A3.2e.g208", "A3.2e.g208.B+.Z", "A3.2e.g-208.B+"):
        with pytest.raises(ValueError):
            schema.parse_trajectory_id(bad_id)
