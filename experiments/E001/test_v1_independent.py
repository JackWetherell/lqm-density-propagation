"""Tests of the reviewer's independent route for the one-electron sector of Dataset v1.

None of them reads a candidate, a run directory or an expected density. The inputs are rebuilt here
from the formulas of brief.md with the standard library, the propagation is repeated with kernels
the route does not use, several relations need no reference at all, and a set of deliberate
corruptions must be rejected at the protocol's own limits. Hartree atomic units.

Three families of the table (one per class, none of the test split) are propagated on the real
408-point grid under all seven drives, which costs about four seconds on one thread. The dense
cross-checks run on a grid of 24 points with a table of three short-pulse rows.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

import box_independent as bi
import independent as ind
import lw_independent as lw
import v1_independent as v1

DX = 0.2
DT = 0.05
INPUT_LIMIT = 1e-12  # v1_protocol.md, section 5: stored inputs equal the recipe to 1e-12.
DENSITY_LIMIT = 1e-6  # The brief's limit on D for two densities that should be equal.

# SHA-256 of v1_families.csv as recorded in v1_protocol.md, section 2.
TABLE_SHA256 = "2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d"

# Three rows restated by hand from v1_families.csv: wells (depth, centre, width), F, m, q.
HAND: dict[str, dict] = {
    "V1S001": {"wells": ((2.48, -0.19, 1.23),), "F": 0.023, "m": 36, "q": 204},
    "V1D001": {"wells": ((2.31, -1.62, 1.05), (2.31, 1.62, 1.05)), "F": 0.022, "m": 16, "q": 160},
    "V1A001": {"wells": ((1.93, -1.89, 0.97), (1.98, 1.77, 1.14)), "F": 0.021, "m": 28, "q": 212},
}
# Centre of the bump of drive L, the rightmost well centre plus 0.5 bohr, worked out by hand.
BUMP_CENTRE_BOHR: dict[str, float] = {"V1S001": 0.31, "V1D001": 2.12, "V1A001": 2.27}

# A small table with shorter pulses, and a small box, the way a fixture of the pipeline would
# shrink them. Same wells as HAND.
TINY_TABLE = """id,class,A1,c1,w1,A2,c2,w2,F,m,q,split
TS1,single,2.48,-0.19,1.23,,,,0.023,4,12,train
TD1,symmetric,2.31,-1.62,1.05,2.31,1.62,1.05,0.022,3,10,train
TA1,asymmetric,1.93,-1.89,0.97,1.98,1.77,1.14,0.021,5,14,validation
"""
TINY_HAND: dict[str, dict] = {
    "TS1": {**HAND["V1S001"], "m": 4, "q": 12},
    "TD1": {**HAND["V1D001"], "m": 3, "q": 10},
    "TA1": {**HAND["V1A001"], "m": 5, "q": 14},
}
TINY_LAYOUT = ind.Variant(n_points=24, dx_bohr=0.5, n_intervals=24)


def hand_row(k: int, drive_id: str, x: list[float], v0: list[float], row: dict) -> list[float]:
    """Row k of a drive from the brief's table of drives, point by point, with math.exp."""
    m, q, tilt = row["m"], row["q"], row["F"]
    p = 1 if 0 <= k < m else 0
    q_on = 1 if q <= k < q + m else 0
    centre = max(c for _, c, _ in row["wells"]) + 0.5
    if drive_id == "Z":
        return [0.0 for _ in x]
    if drive_id == "T+":
        return [+tilt * xi * p for xi in x]
    if drive_id == "T-":
        return [-tilt * xi * p for xi in x]
    if drive_id == "B+":
        return [+tilt * xi * (p - q_on) for xi in x]
    if drive_id == "B-":
        return [-tilt * xi * (p - q_on) for xi in x]
    if drive_id == "L":
        return [0.08 * math.exp(-((xi - centre) ** 2) / (2 * 0.55 * 0.55)) * p for xi in x]
    if drive_id == "W":
        return [0.04 * vi * p for vi in v0]
    raise AssertionError(drive_id)


def hand_inputs(row: dict, n_points: int, dx: float, n_intervals: int,
                drive_id: str) -> dict[str, np.ndarray]:
    """Rebuild x, v0 and u from the brief's formulas with the standard library."""
    x = [(i - (n_points - 1) / 2) * dx for i in range(n_points)]
    v0 = [-sum(a * math.exp(-((xi - c) ** 2) / (2 * w * w)) for a, c, w in row["wells"])
          for xi in x]
    u = [hand_row(k, drive_id, x, v0, row) for k in range(n_intervals)]
    return {"x": np.array(x), "v0": np.array(v0), "u": np.array(u)}


def distance(a: np.ndarray, b: np.ndarray, dx: float = DX) -> np.ndarray:
    """D(a, b) = dx sum |a - b| / (2 N) with N = 1, over the last axis."""
    return dx * np.abs(a - b).sum(axis=-1) / 2.0


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the route at the small table and the small box."""
    table = tmp_path / "tiny_families.csv"
    table.write_text(TINY_TABLE, encoding="utf-8")
    monkeypatch.setattr(v1, "TABLE", table)
    monkeypatch.setitem(bi.VARIANTS, "g408", TINY_LAYOUT)


@pytest.fixture(scope="module")
def real() -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Trajectories of three families on the real grid, all drives, with diagnostics."""
    return {(family_id, drive_id): v1.diagnostics(family_id, "1e", "g408", drive_id)
            for family_id in HAND for drive_id in v1.DRIVE_IDS}


# --------------------------------------------------------------------------------------------
# The table, the cases and the interface
# --------------------------------------------------------------------------------------------


def test_the_table_is_the_frozen_record() -> None:
    assert hashlib.sha256(v1.TABLE.read_bytes()).hexdigest() == TABLE_SHA256
    table = v1.families()
    assert len(table) == 240
    assert list(table) == [f"V1{letter}{i:03d}" for letter in "SDA" for i in range(1, 81)]
    for family_id, family in table.items():
        assert family.family_id == family_id
        expected_class = {"S": "single", "D": "symmetric", "A": "asymmetric"}[family_id[2]]
        assert family.family_class == expected_class
        assert len(family.wells) == (1 if expected_class == "single" else 2)
        assert family.split in ("train", "validation", "test")
        m, q = family.pulse_intervals, family.second_pulse_start
        assert 8 <= m <= 40 and m % 4 == 0 and 120 <= q <= 240 and q % 4 == 0
        assert 0.02 <= family.tilt_ha_per_bohr <= 0.05
        if expected_class == "symmetric":
            (a1, c1, w1), (a2, c2, w2) = family.wells
            assert (a1, w1) == (a2, w2) and c1 == -c2 and c1 < 0.0
        if expected_class == "asymmetric":
            assert family.wells[0][1] < 0.0 < family.wells[1][1]


def test_hand_rows_restate_the_table() -> None:
    table = v1.families()
    for family_id, row in HAND.items():
        family = table[family_id]
        assert family.wells == row["wells"]
        assert family.tilt_ha_per_bohr == row["F"]
        assert (family.pulse_intervals, family.second_pulse_start) == (row["m"], row["q"])
        assert family.split != "test"
        centre = v1.rightmost_centre_bohr(family.wells) + 0.5
        assert centre == pytest.approx(BUMP_CENTRE_BOHR[family_id], abs=1e-15)


def test_cases_are_every_family_and_drive_in_order() -> None:
    cases = v1.cases()
    assert len(cases) == 1680 and len(set(cases)) == 1680
    assert v1.SECTORS == ("1e",)
    assert v1.DRIVE_IDS == ("Z", "T+", "T-", "B+", "B-", "L", "W")
    assert cases[:8] == [("V1S001", "1e", "g408", d) for d in v1.DRIVE_IDS] + [
        ("V1S002", "1e", "g408", "Z")]
    assert cases[-1] == ("V1A080", "1e", "g408", "W")
    assert [c[0] for c in cases[::7]] == list(v1.families())
    assert all(isinstance(c, tuple) and len(c) == 4 for c in cases)
    assert isinstance(v1.TABLE, Path)
    assert {"1e.reference", "1e.cross_check", "shared_with_the_candidate",
            "shared_by_all_reviewer_routes"} <= set(v1.KERNELS)


@pytest.mark.parametrize("case", [
    ("V1S001", "2e", "g408", "Z"), ("V1S001", "1e", "nom", "Z"), ("V1S001", "1e", "g808", "T+"),
    ("V1S081", "1e", "g408", "Z"), ("S3", "1e", "g408", "L"), ("V1S001", "1e", "g408", "T"),
    ("V1S001", "1e", "g408", "D+"), ("v1s001", "1e", "g408", "Z"),
])
def test_reference_refuses_a_case_outside_cases(case: tuple[str, str, str, str]) -> None:
    assert case not in v1.cases()
    with pytest.raises(ValueError):
        v1.reference(*case)
    with pytest.raises(ValueError):
        v1.diagnostics(*case)
    with pytest.raises(ValueError):
        v1.case_inputs(*case)


def test_the_box_is_that_of_the_protocol() -> None:
    layout = bi.VARIANTS["g408"]
    assert (layout.n_points, layout.n_intervals, layout.dx_bohr) == (408, 640, 0.2)
    assert bi.DT_AU == 0.05
    x = v1.case_inputs("V1S001", "1e", "g408", "Z")["x"]
    assert x[0] == pytest.approx(-40.7, abs=1e-12) and x[-1] == pytest.approx(40.7, abs=1e-12)
    assert np.array_equal(x[::-1], -x)
    assert x[203] == pytest.approx(-0.1, abs=1e-13) and x[204] == pytest.approx(0.1, abs=1e-13)
    assert x[140] == pytest.approx(-12.7, abs=1e-12) and x[267] == pytest.approx(12.7, abs=1e-12)


def test_density_sha256_is_the_hash_of_little_endian_doubles() -> None:
    n = np.arange(12, dtype=np.float64).reshape(3, 4) / 7.0
    raw = b"".join(np.float64(v).astype("<f8").tobytes() for v in n.ravel())
    assert len(raw) == 96
    assert v1.density_sha256(n) == hashlib.sha256(raw).hexdigest()
    assert v1.density_sha256(n.astype(">f8")) == v1.density_sha256(n)
    assert v1.density_sha256(np.asfortranarray(n)) == v1.density_sha256(n)
    assert v1.density_sha256(n[:, ::-1][:, ::-1]) == v1.density_sha256(n)
    moved = n.copy()
    moved[1, 2] = np.nextafter(moved[1, 2], 1.0)
    assert v1.density_sha256(moved) != v1.density_sha256(n)
    assert len(v1.density_sha256(n)) == 64


# --------------------------------------------------------------------------------------------
# Inputs against the brief, rebuilt by hand
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", list(HAND))
def test_inputs_equal_the_formulas_of_the_brief(family_id: str) -> None:
    row = HAND[family_id]
    for drive_id in v1.DRIVE_IDS:
        mine = v1.case_inputs(family_id, "1e", "g408", drive_id)
        hand = hand_inputs(row, 408, 0.2, 640, drive_id)
        assert mine["x"].shape == (408,) and mine["v0"].shape == (408,)
        assert mine["u"].shape == (640, 408) and mine["t"].shape == (641,)
        for key in ("x", "t", "v0", "u"):
            assert mine[key].dtype == np.float64
        assert np.array_equal(mine["t"], np.arange(641) * 0.05)
        assert np.abs(mine["x"] - hand["x"]).max() <= 1e-13
        assert np.abs(mine["v0"] - hand["v0"]).max() <= 1e-15
        assert np.abs(mine["u"] - hand["u"]).max() <= 1e-15
        active = np.flatnonzero(np.abs(mine["u"]).sum(axis=1) > 0)
        m, q = row["m"], row["q"]
        if drive_id == "Z":
            assert active.size == 0
        elif drive_id in ("B+", "B-"):
            assert np.array_equal(active, np.r_[np.arange(m), np.arange(q, q + m)])
            assert np.array_equal(mine["u"][q], -mine["u"][0])
        else:
            assert np.array_equal(active, np.arange(m))


def test_drive_values_at_points_worked_out_by_hand() -> None:
    # V1A001: F = 0.021, m = 28, q = 212, wells (1.93, -1.89, 0.97) and (1.98, 1.77, 1.14).
    x = v1.case_inputs("V1A001", "1e", "g408", "Z")["x"]
    i = 215  # x = (215 - 203.5) * 0.2 = 2.3 bohr
    assert x[i] == pytest.approx(2.3, abs=1e-13)
    v0_here = -(1.93 * math.exp(-((2.3 + 1.89) ** 2) / (2 * 0.97**2))
                + 1.98 * math.exp(-((2.3 - 1.77) ** 2) / (2 * 1.14**2)))
    u = {d: v1.case_inputs("V1A001", "1e", "g408", d)["u"] for d in v1.DRIVE_IDS}
    assert u["T+"][0, i] == pytest.approx(0.021 * 2.3, abs=1e-15)
    assert u["T+"][27, i] == pytest.approx(0.0483, abs=1e-15) and u["T+"][28, i] == 0.0
    assert u["T-"][5, i] == pytest.approx(-0.0483, abs=1e-15)
    assert u["B+"][27, i] == pytest.approx(0.0483, abs=1e-15) and u["B+"][28, i] == 0.0
    assert u["B+"][211, i] == 0.0 and u["B+"][212, i] == pytest.approx(-0.0483, abs=1e-15)
    assert u["B+"][239, i] == pytest.approx(-0.0483, abs=1e-15) and u["B+"][240, i] == 0.0
    assert u["B-"][0, i] == pytest.approx(-0.0483, abs=1e-15)
    assert u["B-"][212, i] == pytest.approx(+0.0483, abs=1e-15)
    # L: centre 1.77 + 0.5 = 2.27, so x = 2.3 is 0.03 bohr right of it.
    assert u["L"][0, i] == pytest.approx(0.08 * math.exp(-(0.03**2) / (2 * 0.55**2)), abs=1e-15)
    assert u["L"][0, i] == pytest.approx(0.07988, abs=2e-5)
    assert u["L"][27, i] > 0.0 and u["L"][28, i] == 0.0
    assert np.argmax(u["L"][0]) == i and u["L"].min() >= 0.0
    assert u["W"][0, i] == pytest.approx(0.04 * v0_here, abs=1e-15)
    assert u["W"][0].max() < 0.0 or u["W"][0].max() == 0.0  # the wells deepen everywhere
    assert u["W"][28, i] == 0.0


def test_builder_agrees_with_the_earlier_frozen_builders(tmp_path: Path,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """The pilot sentinels through this module equal the builders frozen for the box study
    (Z and B+) and for the L and W validation (L and W), bit for bit."""
    lines = ["id,class,A1,c1,w1,A2,c2,w2,F,m,q,split",
             "S3,single,2.2,0.5,1.35,,,,0.050,20,120,train",
             "D3,symmetric,2.4,-1.5,0.95,2.4,1.5,0.95,0.050,20,120,train",
             "A3,asymmetric,2.5,-1.5,0.95,2.1,1.5,1.05,0.050,20,120,train"]
    table = tmp_path / "pilot.csv"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(v1, "TABLE", table)
    for family_id in ("S3", "D3", "A3"):
        for drive_id in ("Z", "B+"):
            mine = v1.case_inputs(family_id, "1e", "g408", drive_id)
            earlier = bi.case_inputs(family_id, "g408", drive_id)
            for key in ("x", "t", "v0", "u"):
                assert np.array_equal(mine[key], earlier[key])
        for drive_id in ("L", "W"):
            mine = v1.case_inputs(family_id, "1e", "g408", drive_id)
            earlier = lw.case_inputs(family_id, "g408", drive_id)
            assert np.abs(mine["u"]).max() > 0.0
            for key in ("x", "t", "v0", "u"):
                assert np.array_equal(mine[key], earlier[key])


def test_reference_follows_a_replaced_table_and_box(tiny: None) -> None:
    assert v1.cases() == [(f, "1e", "g408", d) for f in ("TS1", "TD1", "TA1")
                          for d in v1.DRIVE_IDS]
    out = v1.reference("TA1", "1e", "g408", "B-")
    assert out["x"].shape == (24,) and out["t"].shape == (25,)
    assert out["u"].shape == (24, 24) and out["n"].shape == (25, 24)
    hand = hand_inputs(TINY_HAND["TA1"], 24, 0.5, 24, "B-")
    assert np.abs(out["u"] - hand["u"]).max() <= 1e-15
    with pytest.raises(ValueError):
        v1.reference("V1S001", "1e", "g408", "Z")


def test_a_pulse_that_does_not_fit_is_refused(tiny: None, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(bi.VARIANTS, "g408", ind.Variant(n_points=24, dx_bohr=0.5, n_intervals=16))
    v1.reference("TS1", "1e", "g408", "B+")  # q + m = 16 fits exactly
    v1.reference("TA1", "1e", "g408", "T+")  # m = 5 fits
    with pytest.raises(ValueError):
        v1.reference("TA1", "1e", "g408", "B+")  # q + m = 19 does not
    monkeypatch.setitem(bi.VARIANTS, "g408", ind.Variant(n_points=24, dx_bohr=0.5, n_intervals=4))
    v1.reference("TS1", "1e", "g408", "L")  # m = 4 fits exactly
    for drive_id in ("T+", "T-", "L", "W"):
        with pytest.raises(ValueError):
            v1.reference("TA1", "1e", "g408", drive_id)
    assert v1.reference("TA1", "1e", "g408", "Z")["n"].shape == (5, 24)


@pytest.mark.parametrize("bad_row", [
    "TX1,asymmetric,2.0,-1.6,1.0,2.1,,1.0,0.02,4,12,train",  # incomplete second well
    "TS1,single,2.5,0.0,1.0,,,,0.02,4,12,train",  # repeated id
    "TX2,single,2.5,0.0,0.0,,,,0.02,4,12,train",  # no width
])
def test_a_malformed_table_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                      bad_row: str) -> None:
    table = tmp_path / "bad.csv"
    table.write_text(TINY_TABLE + bad_row + "\n", encoding="utf-8")
    monkeypatch.setattr(v1, "TABLE", table)
    with pytest.raises(ValueError):
        v1.cases()
    table.write_text("id,class,A1,c1,w1,F,m,q\nTS1,single,2.5,0.0,1.0,0.02,4,12\n",
                     encoding="utf-8")
    with pytest.raises(ValueError):
        v1.families()


# --------------------------------------------------------------------------------------------
# Propagation against kernels the route does not use
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", ["TS1", "TD1", "TA1"])
@pytest.mark.parametrize("drive_id", ["Z", "T+", "T-", "B+", "B-", "L", "W"])
def test_against_a_dense_exponential_with_hand_built_inputs(tiny: None, family_id: str,
                                                            drive_id: str) -> None:
    """Dense Pade exponential per interval, row index written out, inputs from math.exp."""
    row = TINY_HAND[family_id]
    points, dx, intervals = 24, 0.5, 24
    hand = hand_inputs(row, points, dx, intervals, drive_id)
    kinetic = (np.eye(points) / dx**2
               - 0.5 / dx**2 * (np.eye(points, k=1) + np.eye(points, k=-1)))
    _, vectors = np.linalg.eigh(kinetic + np.diag(hand["v0"]))
    psi = vectors[:, 0].astype(np.complex128) / math.sqrt(dx)
    expected = [np.abs(psi) ** 2]
    for k in range(intervals):  # row k acts on [t[k], t[k+1]) and gives sample k + 1
        step = scipy.linalg.expm(-1j * DT * (kinetic + np.diag(hand["v0"] + hand["u"][k])))
        psi = step @ psi
        expected.append(np.abs(psi) ** 2)
    mine = v1.reference(family_id, "1e", "g408", drive_id)
    assert distance(mine["n"], np.array(expected), dx).max() <= 1e-12
    if drive_id != "Z":
        assert distance(mine["n"], mine["n"][0], dx).max() > 1e-5  # the comparison has teeth


@pytest.mark.parametrize("case", [("V1S001", "T+"), ("V1S001", "W"), ("V1D001", "B-"),
                                  ("V1D001", "L"), ("V1A001", "B+"), ("V1A001", "T-")])
def test_against_chebyshev_stepping_on_the_real_grid(real: dict, case: tuple[str, str]) -> None:
    mine = real[case]
    stepped = ind.one_electron_chebyshev(mine["x"], mine["v0"], mine["u"], DT)
    assert distance(mine["n"], stepped["n"]).max() <= 1e-11
    assert distance(mine["n"], mine["n"][0]).max() > 1e-3


@pytest.mark.parametrize("drive_id", ["B+", "L", "W"])
def test_halving_the_interval_changes_nothing(real: dict, drive_id: str) -> None:
    mine = real[("V1A001", drive_id)]
    halved = ind.one_electron_spectral(mine["x"], mine["v0"], np.repeat(mine["u"], 2, axis=0),
                                       DT / 2)
    assert halved["n"].shape[0] == 1281
    assert distance(mine["n"], halved["n"][::2]).max() <= 1e-12


def test_reference_is_the_density_of_diagnostics_and_repeats_bitwise(real: dict) -> None:
    for case in (("V1S001", "T+"), ("V1D001", "W"), ("V1A001", "B-")):
        first = v1.reference(case[0], "1e", "g408", case[1])
        assert set(first) == {"x", "t", "v0", "u", "n"}
        assert all(first[key].dtype == np.float64 for key in first)
        for key in first:
            assert np.array_equal(first[key], real[case][key])
        assert v1.density_sha256(first["n"]) == v1.density_sha256(real[case]["n"])


# --------------------------------------------------------------------------------------------
# Exact relations of the equations (review/v1_predictions.md, section 2)
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", list(HAND))
def test_norm_positivity_stationarity_and_a_shared_start(real: dict, family_id: str) -> None:
    start = real[(family_id, "Z")]["n"][0]
    assert start.min() > 0.0  # nodeless ground state on the whole grid
    for drive_id in v1.DRIVE_IDS:
        n = real[(family_id, drive_id)]["n"]
        assert np.abs(DX * n.sum(axis=1) - 1.0).max() <= 1e-12
        assert np.abs(real[(family_id, drive_id)]["norm2"] - 1.0).max() <= 1e-12
        assert n.min() >= 0.0
        assert np.array_equal(n[0], start)
        if drive_id == "Z":
            assert distance(n, start).max() <= 1e-12
        else:
            assert distance(n[1], start) > 1e-6  # row 0 is felt at sample 1
            assert distance(n, start).max() > 1e-3


@pytest.mark.parametrize("family_id", list(HAND))
@pytest.mark.parametrize("sign", ["+", "-"])
def test_b_equals_its_t_through_q_and_leaves_it_at_the_next_sample(real: dict, family_id: str,
                                                                    sign: str) -> None:
    q = HAND[family_id]["q"]
    t_case, b_case = real[(family_id, "T" + sign)], real[(family_id, "B" + sign)]
    assert np.array_equal(t_case["u"][:q], b_case["u"][:q])
    assert not np.array_equal(t_case["u"][q], b_case["u"][q])
    separation = distance(t_case["n"], b_case["n"])
    assert separation[: q + 1].max() <= 1e-12
    assert separation[q + 1] > DENSITY_LIMIT
    assert separation[q + 1 :].min() > DENSITY_LIMIT


def test_reflection_on_the_symmetric_family(real: dict) -> None:
    for pair in (("T+", "T-"), ("B+", "B-")):
        plus, minus = real[("V1D001", pair[0])]["n"], real[("V1D001", pair[1])]["n"]
        assert distance(minus, plus[:, ::-1]).max() <= 1e-11
        assert distance(minus, plus).max() > 1e-3  # the pair is not simply equal
    for drive_id in ("Z", "W"):
        case = real[("V1D001", drive_id)]
        assert distance(case["n"], case["n"][:, ::-1]).max() <= 1e-11
        assert np.abs(case["X"]).max() <= 1e-11
        assert np.abs(case["N_left"] - 0.5).max() <= 1e-11
    for drive_id in ("L", "T+", "B+"):
        n = real[("V1D001", drive_id)]["n"]
        assert distance(n, n[:, ::-1]).max() > 1e-4
    # The other two families have no such symmetry, so the test above is not vacuous.
    for family_id in ("V1S001", "V1A001"):
        plus, minus = real[(family_id, "T+")]["n"], real[(family_id, "T-")]["n"]
        assert distance(minus, plus[:, ::-1]).max() > 1e-3


@pytest.mark.parametrize("family_id", list(HAND))
def test_energy_is_constant_on_every_run_of_identical_rows(real: dict, family_id: str) -> None:
    for drive_id in v1.DRIVE_IDS:
        case = real[(family_id, drive_id)]
        for start, stop in ind.constant_runs(case["u"]):
            samples = slice(start, stop + 1)
            energy = case["E_kin"][samples] + DX * (case["n"][samples] @ (case["v0"]
                                                                         + case["u"][start]))
            assert np.ptp(energy) <= 1e-11


@pytest.mark.parametrize("family_id", list(HAND))
def test_work_has_the_sign_and_size_the_energy_requires(real: dict, family_id: str) -> None:
    m = HAND[family_id]["m"]
    for drive_id in ("T+", "T-", "B+", "B-", "L", "W"):
        case = real[(family_id, drive_id)]
        change = case["n"] - case["n"][0]
        work = DX * (change[: m + 1] @ case["u"][0])
        assert work[0] == 0.0 and work[1:].max() < 0.0
        field_free = case["E_kin"] + DX * (case["n"] @ case["v0"])
        gained = field_free[m] - field_free[0]
        assert gained > 1e-8  # well above round-off, so the equality below is not vacuous
        assert gained == pytest.approx(-work[m], abs=1e-11)
        assert field_free[1:].min() > field_free[0]
        if drive_id.startswith("T"):
            moved = case["X"][1 : m + 1] - case["X"][0]
            assert (moved < 0.0).all() if drive_id == "T+" else (moved > 0.0).all()


# --------------------------------------------------------------------------------------------
# Guards that need no reference (review/v1_predictions.md, section 3)
# --------------------------------------------------------------------------------------------


def ground_orbital(case: dict) -> tuple[np.ndarray, float]:
    """Ground orbital (normalised with dx) and its kinetic energy, from a dense eigensolve.

    In RAM only. Used for the exact lattice coefficients of the first driven sample.
    """
    hop = -0.5 / DX**2
    dense = np.diag(1.0 / DX**2 + case["v0"]) + hop * (np.eye(408, k=1) + np.eye(408, k=-1))
    _, vectors = np.linalg.eigh(dense)
    psi = vectors[:, 0] * np.sign(vectors[:, 0].sum()) / math.sqrt(DX)
    kinetic = DX * (psi @ psi / DX**2 + 2.0 * hop * (psi[:-1] @ psi[1:]))
    return psi, float(kinetic)


@pytest.mark.parametrize("family_id", list(HAND))
def test_first_driven_sample_obeys_the_lattice_f_sum_rule(real: dict, family_id: str) -> None:
    """X[1] - X[0] = -s F [(1 - dx^2 <T>) dt^2/2 - C4 dt^4/24] up to order dt^6.

    From [x, [T, x]] = 1 - dx^2 T on the three-point stencil. C4 is the exact lattice quartic
    coefficient for a real ground orbital: dx sum v''_i psi_{i-1} psi_{i+1}
    + dx sum psi_i psi_{i+1} (v_{i+1} - v_i)^2, with v'' the second difference. Tests the stencil,
    F, dt, the sign and the first active interval with no reference array.
    """
    tilt = HAND[family_id]["F"]
    psi, kinetic = ground_orbital(real[(family_id, "Z")])
    v0 = real[(family_id, "Z")]["v0"]
    curvature = (v0[2:] - 2.0 * v0[1:-1] + v0[:-2]) / DX**2
    quartic = DX * (curvature * psi[:-2] * psi[2:]).sum() + DX * (
        psi[:-1] * psi[1:] * (v0[1:] - v0[:-1]) ** 2).sum()
    assert kinetic == pytest.approx(real[(family_id, "Z")]["E_kin"][0], abs=1e-11)
    leading = 1.0 - DX**2 * kinetic
    assert 0.975 < leading < 0.995 and 0.2 < quartic < 4.0
    for drive_id, sign in (("T+", 1.0), ("T-", -1.0), ("B+", 1.0), ("B-", -1.0)):
        case = real[(family_id, drive_id)]
        ratio = (case["X"][1] - case["X"][0]) / (-sign * tilt * DT**2 / 2.0)
        assert ratio == pytest.approx(leading - quartic * DT**2 / 12.0, abs=2e-7)
        assert abs(ratio - leading) > 20e-7  # the quartic term is resolved, the bound is not slack
        assert abs(ratio - 1.0) > 5e-3  # and so is the lattice term dx^2 <T>


@pytest.mark.parametrize("family_id", list(HAND))
def test_first_driven_sample_obeys_the_double_commutator(real: dict, family_id: str) -> None:
    """n_i[1] - n_i[0] = dt^2/(2 dx^2) [(u_{i+1} - u_i) b_i - (u_i - u_{i-1}) b_{i-1}], order dt^2.

    b_i = sqrt(n_i n_{i+1}) for one electron in a real nodeless orbital. Needs the stored first two
    samples and the stored row 0 only.
    """
    for drive_id in ("T+", "T-", "B+", "B-", "L", "W"):
        case = real[(family_id, drive_id)]
        n0, row = case["n"][0], case["u"][0]
        bond = np.sqrt(n0[:-1] * n0[1:])
        flow = np.diff(row) * bond
        predicted = np.zeros_like(n0)
        predicted[:-1] += flow
        predicted[1:] -= flow
        predicted *= DT**2 / (2.0 * DX**2)
        actual = case["n"][1] - n0
        size = np.abs(actual).sum()
        assert DX * size / 2.0 > DENSITY_LIMIT
        assert np.abs(actual - predicted).sum() <= 0.02 * size
        assert np.abs(actual + predicted).sum() >= 1.9 * size  # the reversed drive misses


def test_l_pushes_the_density_left_at_first(real: dict) -> None:
    for family_id in HAND:
        x_mean = real[(family_id, "L")]["X"]
        assert x_mean[1] < x_mean[0]


# --------------------------------------------------------------------------------------------
# Deliberate corruptions, compared at the protocol's limits
# --------------------------------------------------------------------------------------------


def compare(candidate: dict, reference: dict) -> tuple[bool, int | None]:
    """Return (inputs equal to 1e-12, first sample with D above 1e-6 or None)."""
    inputs_equal = all(
        candidate[key].shape == reference[key].shape
        and float(np.abs(candidate[key] - reference[key]).max()) <= INPUT_LIMIT
        for key in ("x", "t", "v0", "u")
    )
    above = np.flatnonzero(distance(candidate["n"], reference["n"]) > DENSITY_LIMIT)
    return inputs_equal, (int(above[0]) if above.size else None)


def candidate(reference: dict, *, stored_v0: np.ndarray | None = None,
              stored_u: np.ndarray | None = None, used_v0: np.ndarray | None = None,
              used_u: np.ndarray | None = None, stepping: bool = False) -> dict:
    """A stand-in candidate: stored arrays, and a density propagated with the arrays used."""
    v0 = reference["v0"] if used_v0 is None else used_v0
    u = reference["u"] if used_u is None else used_u
    route = ind.one_electron_chebyshev if stepping else ind.one_electron_spectral
    return {"x": reference["x"], "t": reference["t"],
            "v0": reference["v0"] if stored_v0 is None else stored_v0,
            "u": reference["u"] if stored_u is None else stored_u,
            "n": route(reference["x"], v0, u, DT)["n"]}


def late_by_one(u: np.ndarray) -> np.ndarray:
    shifted = np.zeros_like(u)
    shifted[1:] = u[:-1]
    return shifted


def rebuilt(family_id: str, drive_id: str, reference: dict, **changes) -> tuple[np.ndarray,
                                                                                 np.ndarray]:
    """v0 and u of a family with some fields of its table row replaced."""
    family = dataclasses.replace(v1.families()[family_id], **changes)
    v0 = ind.gaussian_wells(reference["x"], family.wells)
    return v0, v1.drive_rows(reference["x"], v0, 640, family, drive_id)


@pytest.mark.parametrize("case", [("V1S001", "T+"), ("V1D001", "B-"), ("V1A001", "L"),
                                  ("V1A001", "W"), ("V1D001", "Z")])
def test_an_uncorrupted_candidate_from_another_route_passes(real: dict,
                                                            case: tuple[str, str]) -> None:
    assert compare(candidate(real[case], stepping=True), real[case]) == (True, None)


@pytest.mark.parametrize("stored_too", [True, False])
def test_a_pulse_one_interval_late_fails_at_sample_one(real: dict, stored_too: bool) -> None:
    for case in (("V1S001", "T+"), ("V1A001", "L"), ("V1D001", "W"), ("V1A001", "B-")):
        late = late_by_one(real[case]["u"])
        made = candidate(real[case], used_u=late, stored_u=late if stored_too else None)
        assert compare(made, real[case]) == (not stored_too, 1)


@pytest.mark.parametrize("stored_too", [True, False])
def test_a_swapped_sign_fails_at_sample_one(real: dict, stored_too: bool) -> None:
    for family_id in HAND:
        for right, wrong in (("T+", "T-"), ("B-", "B+")):
            swapped = real[(family_id, wrong)]["u"]
            made = candidate(real[(family_id, right)], used_u=swapped,
                             stored_u=swapped if stored_too else None)
            assert compare(made, real[(family_id, right)]) == (not stored_too, 1)


def test_a_shifted_pulse_fails_where_the_rows_first_differ(real: dict) -> None:
    for family_id, row in HAND.items():
        m, q = row["m"], row["q"]
        truth_t, truth_b = real[(family_id, "T+")], real[(family_id, "B+")]
        # First pulse longer or shorter by the lattice step of four intervals.
        for length, first in ((m + 4, m + 1), (m - 4, m - 3)):
            _, u = rebuilt(family_id, "T+", truth_t, pulse_intervals=length)
            assert compare(candidate(truth_t, used_u=u, stored_u=u), truth_t) == (False, first)
            assert compare(candidate(truth_t, used_u=u), truth_t) == (True, first)
        # Second pulse early or late by one interval, and late by four.
        for start, first in ((q - 1, q), (q + 1, q + 1), (q + 4, q + 1)):
            _, u = rebuilt(family_id, "B+", truth_b, second_pulse_start=start)
            assert compare(candidate(truth_b, used_u=u, stored_u=u), truth_b) == (False, first)
            assert compare(candidate(truth_b, used_u=u), truth_b) == (True, first)


def test_a_wrong_well_fails_at_sample_zero(real: dict) -> None:
    table = v1.families()
    for family_id in HAND:
        truth = real[(family_id, "T+")]
        (depth, centre, width), *others = table[family_id].wells
        for wells in (((depth + 0.01, centre, width), *others),  # one lattice step of depth
                      ((depth, centre + 0.01, width), *others),  # one lattice step of centre
                      ((depth, centre, width + 0.01), *others)):  # one lattice step of width
            v0, u = rebuilt(family_id, "T+", truth, wells=wells)
            assert not np.array_equal(v0, truth["v0"])
            assert compare(candidate(truth, used_v0=v0, stored_v0=v0), truth) == (False, 0)
            assert compare(candidate(truth, used_v0=v0), truth) == (True, 0)
    # The wells of the next row of the table, with the family's own pulse.
    truth = real[("V1A001", "W")]
    v0, u = rebuilt("V1A001", "W", truth, wells=table["V1A002"].wells)
    made = candidate(truth, used_v0=v0, stored_v0=v0, used_u=u, stored_u=u)
    assert compare(made, truth) == (False, 0)


def bump(x: np.ndarray, centre: float, denominator: float, m: int) -> np.ndarray:
    u = np.zeros((640, x.size))
    u[:m] = 0.08 * np.exp(-((x - centre) ** 2) / denominator)
    return u


def test_a_wrong_bump_of_l_fails_at_once(real: dict) -> None:
    for family_id, row in HAND.items():
        truth = real[(family_id, "L")]
        right = max(c for _, c, _ in row["wells"])
        left = min(c for _, c, _ in row["wells"])
        wrong = {
            "right centre minus 0.5": bump(truth["x"], right - 0.5, 2 * 0.55**2, row["m"]),
            "on the centre": bump(truth["x"], right, 2 * 0.55**2, row["m"]),
            "0.5 with no well centre": bump(truth["x"], 0.5, 2 * 0.55**2, row["m"]),
            "0.55 squared as the whole denominator": bump(truth["x"], right + 0.5, 0.55**2,
                                                          row["m"]),
        }
        if len(row["wells"]) == 2:
            wrong["leftmost centre plus 0.5"] = bump(truth["x"], left + 0.5, 2 * 0.55**2,
                                                     row["m"])
        # The right bump through the same helper passes: the helper is not what fails.
        good = bump(truth["x"], right + 0.5, 2 * 0.55**2, row["m"])
        assert compare(candidate(truth, used_u=good, stored_u=good), truth) == (True, None)
        for label, u in wrong.items():
            stored, first = compare(candidate(truth, used_u=u, stored_u=u), truth)
            assert not stored and first is not None and 1 <= first <= 2, label
            stored, first = compare(candidate(truth, used_u=u), truth)
            assert stored and first is not None and 1 <= first <= 2, label


def test_w_from_the_wrong_potential_fails_within_the_pulse(real: dict) -> None:
    table = v1.families()
    for family_id, row in HAND.items():
        truth = real[(family_id, "W")]
        m = row["m"]
        other = table["V1D002" if family_id != "V1D001" else "V1A002"].wells
        shapes = {
            "another family": 0.04 * ind.gaussian_wells(truth["x"], other),
            "the sign reversed": -0.04 * truth["v0"],
            "one part in a hundred instead of four": 0.01 * truth["v0"],
        }
        if len(row["wells"]) == 2:
            shapes["the first well only"] = 0.04 * ind.gaussian_wells(truth["x"],
                                                                     row["wells"][:1])
        for label, shape in shapes.items():
            u = np.zeros_like(truth["u"])
            u[:m] = shape
            stored, first = compare(candidate(truth, used_u=u, stored_u=u), truth)
            assert not stored and first is not None and 1 <= first <= m, label
            stored, first = compare(candidate(truth, used_u=u), truth)
            assert stored and first is not None and 1 <= first <= m, label


def test_one_lattice_step_of_the_tilt_fails_within_three_samples(real: dict) -> None:
    for family_id, row in HAND.items():
        truth = real[(family_id, "T-")]
        _, u = rebuilt(family_id, "T-", truth, tilt_ha_per_bohr=row["F"] + 0.001)
        stored, first = compare(candidate(truth, used_u=u, stored_u=u), truth)
        assert not stored and first is not None and 1 <= first <= 3
        stored, first = compare(candidate(truth, used_u=u), truth)
        assert stored and first is not None and 1 <= first <= 3


# --------------------------------------------------------------------------------------------
# The measures that decide nothing, and the frozen list of hashes
# --------------------------------------------------------------------------------------------


def test_share_outside_and_wall_populations_by_index() -> None:
    n = np.zeros((2, 408))
    n[0, 139] = 1.0  # last point outside the central block on the left, x = -12.9
    n[0, 140] = 10.0  # first point inside, x = -12.7
    n[1, 268] = 2.0  # first point outside on the right, x = +12.9
    n[1, 267] = 20.0
    assert np.allclose(v1.share_outside_central(n, DX), [0.2, 0.4], rtol=0, atol=1e-15)
    assert v1.share_outside_central(n, DX, central_points=408).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        v1.share_outside_central(n, DX, central_points=127)
    walls = np.zeros((1, 408))
    walls[0, 4] = 1.0  # x = -39.9, exactly 1.0 bohr from the left wall: counted
    walls[0, 5] = 5.0  # x = -39.7: not counted
    walls[0, 403] = 3.0  # x = +39.9: counted
    walls[0, 402] = 7.0
    assert np.allclose(v1.wall_populations(walls, DX), [[0.2, 0.6]], rtol=0, atol=1e-15)


def test_the_frozen_hash_list_matches_the_cases_and_a_recomputed_sample() -> None:
    path = Path(v1.__file__).resolve().parent / "review" / "v1_independent_outputs.sha256"
    lines = path.read_text(encoding="utf-8").splitlines()
    cases = v1.cases()
    assert len(lines) == len(cases) == 1680
    frozen: dict[str, str] = {}
    for line, (family_id, sector, variant, drive_id) in zip(lines, cases):
        digest, name = line.split("  ")
        assert name == f"{family_id}.{sector}.{variant}.{drive_id}"
        assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")
        frozen[name] = digest
    assert len(frozen) == 1680
    # Different trajectories have different hashes, except nothing: even B and T differ after q.
    assert len(set(frozen.values())) == 1680
    for family_id, drive_id in (("V1S001", "Z"), ("V1D001", "B+"), ("V1A001", "L"),
                                ("V1A080", "W")):
        n = v1.reference(family_id, "1e", "g408", drive_id)["n"]
        assert v1.density_sha256(n) == frozen[f"{family_id}.1e.g408.{drive_id}"]
