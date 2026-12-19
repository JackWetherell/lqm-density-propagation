"""Tests of the reviewer's E003 v2 route that need no solver output. Training families only.

Each test scores a prediction of ``review/v2_predictions.md``, which was committed before any
trajectory existed (commit 087acfa). Exact relations are asserted at the round-off floors predicted
there for this route, hand estimates at the ranges frozen there. No validation or test trajectory is
computed: the held-out families appear only through the drive table, which needs every ordinal.
"""

from __future__ import annotations

import csv
import functools
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

import v2_independent as v2

HERE = Path(__file__).resolve().parent
DX = v2.DX_BOHR
H = v2.H_BASE_AU
TRAIN = [fam for fam in v2.families() if fam.split == "train"]
TRAIN_BY_CLASS = {
    cls: [fam.family_id for fam in TRAIN if fam.family_class == cls] for cls in v2.CLASSES
}
# The first three training families of each class, in file order.
SAMPLE = [fid for cls in v2.CLASSES for fid in TRAIN_BY_CLASS[cls][:3]]
TILTS = ("C", "P")


@functools.lru_cache(maxsize=None)
def trajectory(family_id: str, drive_id: str, h_au: float = H) -> dict[str, np.ndarray]:
    return v2.reference(family_id, drive_id, h_au)


def first_moment(n: np.ndarray, x: np.ndarray) -> np.ndarray:
    return DX * (n @ x)


def expectation(n: np.ndarray, f: np.ndarray) -> np.ndarray:
    return DX * (n @ f)


# --------------------------------------------------------------------------------------------
# Family table, draw and drive table
# --------------------------------------------------------------------------------------------


def test_family_table_is_the_pinned_file_and_split_counts_match_the_brief():
    assert hashlib.sha256(v2.FAMILY_TABLE.read_bytes()).hexdigest() == v2.FAMILY_TABLE_SHA256
    counts = {}
    for fam in v2.families():
        counts[(fam.split, fam.family_class)] = counts.get((fam.split, fam.family_class), 0) + 1
    for cls in v2.CLASSES:
        assert counts[("train", cls)] == 56
        assert counts[("validation", cls)] == 12
        assert counts[("test", cls)] == 12


def test_ordinals_enumerate_train_validation_test_in_file_order():
    with v2.FAMILY_TABLE.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = [(row["id"], row["split"]) for split in ("train", "validation", "test")
                for row in rows if row["split"] == split]
    table = v2.drive_table()
    assert [(row["id"], row["split"]) for row in table] == expected
    assert [row["ordinal"] for row in table] == list(range(240))
    assert table[0]["id"] == rows[0]["id"]  # the file starts with a training row


def test_draw_matches_the_brief_restated_literally():
    table = v2.drive_table()
    for i in (0, 1, 55, 167, 168, 203, 204, 239):
        rng = np.random.Generator(np.random.PCG64(20261218 + i))
        s = int(rng.choice([-1, 1]))
        a_index = 2 * int(rng.integers(2, 16))
        j_index = 2 * int(rng.integers(20, 41))
        assert (table[i]["s"], table[i]["A"], table[i]["J"]) == (s, a_index, j_index)


def test_drive_table_columns_ranges_and_derived_values():
    by_id = {fam.family_id: fam for fam in v2.families()}
    for row in v2.drive_table():
        assert tuple(row) == v2.DRIVE_TABLE_COLUMNS
        fam = by_id[row["id"]]
        assert row["s"] in (-1, 1)
        assert row["A"] % 2 == 0 and 4 <= row["A"] <= 30
        assert row["J"] % 2 == 0 and 40 <= row["J"] <= 80
        assert row["a_au"] == row["A"] / 10 and row["b_au"] == row["J"] / 10
        assert row["slope_ha_per_bohr"] == row["s"] * 2 * fam.F_ha_per_bohr
        assert 0.04 <= abs(row["slope_ha_per_bohr"]) <= 0.1
        centres = [c for _, c, _ in fam.wells]
        assert row["c_right_bohr"] == max(centres) + 0.5
        assert row["c_left_bohr"] == min(centres) - 0.5
        if fam.family_class == "single":
            assert len(fam.wells) == 1
            assert abs(row["c_right_bohr"] - row["c_left_bohr"] - 1.0) < 1e-12
        else:
            assert len(fam.wells) == 2


def test_frozen_drive_table_hash_matches_the_csv_bytes():
    text = v2.drive_table_csv()
    assert text.endswith("\n") and not text.endswith("\n\n")
    lines = text.splitlines()
    assert lines[0] == ",".join(v2.DRIVE_TABLE_COLUMNS) and len(lines) == 241
    frozen = (HERE / "review" / "v2_drive_table.sha256").read_text().split()[0]
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == frozen == v2.drive_table_sha256()


# --------------------------------------------------------------------------------------------
# Inputs restated by hand
# --------------------------------------------------------------------------------------------

# Rows of v1_families.csv restated by hand: wells (A, c, w) and F.
HAND_ROWS = {
    "V1S001": (((2.48, -0.19, 1.23),), 0.023),
    "V1D001": (((2.31, -1.62, 1.05), (2.31, 1.62, 1.05)), 0.022),
    "V1A002": (((2.46, -1.84, 1.12), (1.99, 1.71, 1.19)), 0.048),
}


@pytest.mark.parametrize("family_id", sorted(HAND_ROWS))
def test_inputs_rebuilt_point_by_point_with_the_standard_library(family_id):
    wells, amplitude = HAND_ROWS[family_id]
    fam = v2.family(family_id)
    assert fam.split == "train" and fam.wells == wells and fam.F_ha_per_bohr == amplitude
    params = v2.drive_parameters(family_id)
    s, a_index, j_index = params["s"], params["A"], params["J"]
    x = [(i - 63.5) * 0.2 for i in range(128)]
    v0 = [-sum(a * math.exp(-((xi - c) ** 2) / (2 * w * w)) for a, c, w in wells) for xi in x]
    c_right = max(c for _, c, _ in wells) + 0.5
    c_left = min(c for _, c, _ in wells) - 0.5

    def g(xi, centre):
        return 0.16 * math.exp(-((xi - centre) ** 2) / (2 * 0.55 * 0.55))

    def row(drive_id, k):
        tilt = [s * 2 * amplitude * xi for xi in x]
        right = [g(xi, c_right) for xi in x]
        both = [g(xi, c_right) + g(xi, c_left) for xi in x]
        zero = [0.0] * 128
        if drive_id == "Z":
            return zero
        if drive_id == "C":
            return tilt
        if drive_id == "P":
            return tilt if a_index <= k < j_index else zero
        if drive_id == "L":
            return right
        return zero if k < a_index else (right if k < j_index else both)

    for drive_id in v2.DRIVES:
        case = v2.inputs(family_id, drive_id)
        assert np.array_equal(case["x"], np.array(x))
        assert np.abs(case["t"] - 0.1 * np.arange(101)).max() == 0.0
        assert np.abs(case["v0"] - np.array(v0)).max() <= 2e-15
        assert case["u"].shape == (100, 128)
        for k in sorted({0, a_index - 1, a_index, j_index - 1, j_index, 99}):
            assert np.abs(case["u"][k] - np.array(row(drive_id, k))).max() <= 2e-15, (drive_id, k)


def test_refined_inputs_repeat_each_row_and_keep_switch_times():
    for family_id in SAMPLE:
        for drive_id in v2.DRIVES:
            base = v2.inputs(family_id, drive_id, 0.1)
            for h_au, factor in ((0.05, 2), (0.025, 4)):
                fine = v2.inputs(family_id, drive_id, h_au)
                assert fine["u"].shape == (100 * factor, 128)
                assert np.array_equal(fine["u"], np.repeat(base["u"], factor, axis=0))
                assert np.array_equal(fine["t"][::factor], base["t"])  # bitwise common times


# --------------------------------------------------------------------------------------------
# Interface
# --------------------------------------------------------------------------------------------


def test_reference_keys_shapes_and_dtypes():
    for h_au, n_intervals in ((0.1, 100), (0.05, 200), (0.025, 400)):
        ref = trajectory(SAMPLE[0], "D", h_au)
        expected = {"x": (128,), "t": (n_intervals + 1,), "v0": (128,), "u": (n_intervals, 128),
                    "n": (n_intervals + 1, 128), "j_link": (n_intervals + 1, 127)}
        assert {key: value.shape for key, value in ref.items()} == expected
        assert all(value.dtype == np.float64 for value in ref.values())
        assert all(np.isfinite(value).all() for value in ref.values())


def test_held_out_families_are_refused_without_the_flag():
    table = v2.drive_table()
    for split in ("validation", "test"):
        family_id = next(row["id"] for row in table if row["split"] == split)
        with pytest.raises(ValueError, match=split):
            v2.reference(family_id, "Z")
        with pytest.raises(ValueError, match=split):
            v2.cross_check(family_id, "Z")


def test_unknown_step_and_drive_are_refused():
    with pytest.raises(ValueError):
        v2.reference(SAMPLE[0], "Z", 0.2)
    with pytest.raises(ValueError):
        v2.reference(SAMPLE[0], "X")


# --------------------------------------------------------------------------------------------
# Every training trajectory: exact relations, guards and inequalities (sections 3 to 6, 10)
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def training_stats() -> dict[str, dict]:
    stats = {}
    for fam in TRAIN:
        params = v2.drive_parameters(fam.family_id)
        s, a_index, j_index = params["s"], params["A"], params["J"]
        runs = {drive_id: v2.reference(fam.family_id, drive_id) for drive_id in v2.DRIVES}
        x = runs["Z"]["x"]
        n = {d: r["n"] for d, r in runs.items()}
        j = {d: r["j_link"] for d, r in runs.items()}
        u = {d: r["u"] for d, r in runs.items()}
        right = v2.bump(x, params["c_right_bohr"])
        left = v2.bump(x, params["c_left_bohr"])
        at_rest = np.zeros(127)
        span = slice(a_index, j_index + 1)
        shifted = slice(0, j_index - a_index + 1)

        st = {"class": fam.family_class}
        st["number"] = max(np.abs(DX * n[d].sum(axis=1) - 1.0).max() for d in v2.DRIVES)
        st["z_drift_n"] = np.abs(n["Z"] - n["Z"][0]).max()
        st["z_drift_j"] = np.abs(j["Z"]).max()
        st["j0"] = max(np.abs(j[d][0]).max() for d in v2.DRIVES)
        st["frame0_bitwise"] = all(np.array_equal(n[d][0], n["Z"][0]) for d in v2.DRIVES)
        st["delay"] = max(
            np.abs(n["P"][span] - n["C"][shifted]).max(),
            np.abs(j["P"][span] - j["C"][shifted]).max(),
            np.abs(n["D"][span] - n["L"][shifted]).max(),
            np.abs(j["D"][span] - j["L"][shifted]).max(),
        )
        st["pre_switch"] = max(
            max(np.abs(n[d][: a_index + 1] - n["Z"][: a_index + 1]).max(),
                np.abs(j[d][: a_index + 1] - j["Z"][: a_index + 1]).max())
            for d in ("P", "D")
        )
        st["break_pc"] = np.abs(j["P"][j_index + 1] - j["C"][j_index + 1 - a_index]).max()
        st["break_dl"] = np.abs(j["D"][j_index + 1] - j["L"][j_index + 1 - a_index]).max()
        st["R1"] = {
            d: v2.switch_response_ratio(n[d][k0], j[d][k0], j[d][k0 + 1], at_rest,
                                        u[d][k0] - (u[d][k0 - 1] if k0 else 0.0), H, DX)
            for d, k0 in (("C", 0), ("L", 0), ("P", a_index), ("D", a_index))
        }
        st["R2"] = {
            "P": v2.switch_response_ratio(n["P"][j_index], j["P"][j_index], j["P"][j_index + 1],
                                          j["C"][j_index + 1 - a_index],
                                          u["P"][j_index] - u["P"][j_index - 1], H, DX),
            "D": v2.switch_response_ratio(n["D"][j_index], j["D"][j_index], j["D"][j_index + 1],
                                          j["L"][j_index + 1 - a_index],
                                          u["D"][j_index] - u["D"][j_index - 1], H, DX),
        }
        st["rho"] = {d: v2.continuity_ratio(n[d], j[d], H, DX) for d in ("C", "P", "L", "D")}
        bond = np.sqrt(n["C"][0][:-1] * n["C"][0][1:])
        resolved = bond > 1e-8
        st["c_links"] = int(resolved.sum())
        st["c_links_wrong_sign"] = int(np.sum(np.sign(j["C"][1][resolved]) != -s))
        st["c_total_sign"] = int(np.sign(j["C"][1].sum()))
        st["l_total_sign"] = int(np.sign(j["L"][1].sum()))
        g1 = s * (first_moment(n["C"], x) - first_moment(n["C"][0], x))
        g2 = s * (first_moment(n["P"][span], x) - first_moment(n["P"][0], x))
        g3 = expectation(n["L"], right) - expectation(n["L"][0], right)
        g4a = expectation(n["D"][span], right) - expectation(n["D"][0], right)
        g4b = (expectation(n["D"][j_index:], right + left) - expectation(n["D"][0], right)
               - expectation(n["D"][j_index], left))
        st["G_max"] = {"G1": g1.max(), "G2": g2.max(), "G3": g3.max(),
                       "G4": max(g4a.max(), g4b.max())}
        st["G_min"] = {"G1": g1.min(), "G2": g2.min(), "G3": g3.min(),
                       "G4": min(g4a.min(), g4b.min())}
        st["feasibility"] = max(
            ((DX * j[d]) ** 2 - n[d][:, :-1] * n[d][:, 1:]).max() for d in v2.DRIVES
        )
        stats[fam.family_id] = st
    return stats


def _worst(stats: dict, key: str) -> tuple[float, str]:
    family_id = max(stats, key=lambda fid: stats[fid][key])
    return stats[family_id][key], family_id


def test_number_is_conserved_to_round_off(training_stats):
    worst, family_id = _worst(training_stats, "number")
    assert worst <= 1e-13, (worst, family_id)


def test_zero_drive_is_stationary_and_starts_without_current(training_stats):
    for key in ("z_drift_n", "z_drift_j"):
        worst, family_id = _worst(training_stats, key)
        assert worst <= 1e-13, (key, worst, family_id)
    assert all(st["j0"] == 0.0 for st in training_stats.values())
    assert all(st["frame0_bitwise"] for st in training_stats.values())


def test_delay_identities_hold_through_the_second_switch_only(training_stats):
    worst, family_id = _worst(training_stats, "delay")
    assert worst <= 1e-12, (worst, family_id)
    worst, family_id = _worst(training_stats, "pre_switch")
    assert worst <= 1e-12, (worst, family_id)
    # The identities break at J + 1 (so they do not hold "for k >= A").
    assert min(st["break_pc"] for st in training_stats.values()) > 1e-6
    assert min(st["break_dl"] for st in training_stats.values()) > 1e-6


def test_first_driven_frame_ratio_r1_in_frozen_ranges(training_stats):
    for family_id, st in training_stats.items():
        r1 = st["R1"]
        if st["class"] == "single":
            assert 0.995 <= r1["C"] <= 0.9995, (family_id, r1)
        else:
            assert 0.994 <= r1["C"] <= 1.001, (family_id, r1)
        assert 0.98 <= r1["L"] <= 1.02, (family_id, r1)
        # P and D at A + 1 repeat C and L at frame 1 (delay identity).
        assert abs(r1["P"] - r1["C"]) <= 1e-9 and abs(r1["D"] - r1["L"]) <= 1e-9, (family_id, r1)
        # Proposed checker tolerances accept every exact training trajectory.
        assert abs(r1["C"] - 1) <= 0.01 and abs(r1["L"] - 1) <= 0.03


def test_second_switch_ratio_r2_in_frozen_ranges(training_stats):
    for family_id, st in training_stats.items():
        assert 0.99 <= st["R2"]["P"] <= 1.01, (family_id, st["R2"])
        assert 0.95 <= st["R2"]["D"] <= 1.05, (family_id, st["R2"])


def test_first_step_current_signs(training_stats):
    for family_id, st in training_stats.items():
        params = v2.drive_parameters(family_id)
        assert st["c_links"] > 20, family_id
        assert st["c_links_wrong_sign"] == 0, (family_id, st["c_links_wrong_sign"])
        assert st["c_total_sign"] == -params["s"], family_id
        assert st["l_total_sign"] == -1, family_id


def test_continuity_residual_ratio_in_frozen_range(training_stats):
    for family_id, st in training_stats.items():
        for drive_id, rho in st["rho"].items():
            assert 2e-4 <= rho <= 3e-2, (family_id, drive_id, rho)
            assert rho <= 0.1


def test_energy_inequalities_hold_and_bite(training_stats):
    for family_id, st in training_stats.items():
        for name, value in st["G_max"].items():
            assert value <= 1e-13, (family_id, name, value)
    for name in ("G1", "G2", "G3", "G4"):
        assert min(st["G_min"][name] for st in training_stats.values()) < -1e-6, name


def test_bond_real_part_recovers_re_conj_psi_psi_from_n_and_j():
    """Added after the mutation run, where dropping the current term survived (not a prediction).

    A seeded complex state with phase steps below pi / 2 on every link: the helper must return
    Re(conj(psi_l) psi_{l+1}) to rounding, and the current term must matter at this phase step.
    """
    rng = np.random.default_rng(20261219)
    amplitude = rng.uniform(0.2, 1.0, 128)
    phase = np.cumsum(rng.uniform(-1.2, 1.2, 128))
    psi = amplitude * np.exp(1j * phase)
    n = np.abs(psi) ** 2
    j_link = (psi[:-1].conj() * psi[1:]).imag / DX
    exact = (psi[:-1].conj() * psi[1:]).real
    assert exact.min() > 0.0
    assert np.abs(v2.bond_real_part(n, j_link, DX) - exact).max() <= 1e-14
    assert np.abs(np.sqrt(n[:-1] * n[1:]) - exact).max() > 1e-2


def test_link_feasibility(training_stats):
    worst, family_id = _worst(training_stats, "feasibility")
    assert worst <= 1e-15, (worst, family_id)


# --------------------------------------------------------------------------------------------
# Mirror relations and a reversed tilt
# --------------------------------------------------------------------------------------------


# Frozen predictions that missed when this file first ran (commit 57de292). Kept as strict xfails
# so that the record stays visible and an unexpected pass is flagged.
MIRROR_MISSED = {
    "V1D054": (
        "Frozen bound 1e-12 missed by 1.3e-12 in every drive: the frame-0 asymmetry of a nearly "
        "degenerate tunnelling pair (gap 0.024 Ha). See test_ground_state_asymmetry_scales_as_"
        "inverse_gap, added after the miss."
    ),
}


@pytest.mark.parametrize("family_id", [
    pytest.param(fid, marks=pytest.mark.xfail(strict=True, reason=MIRROR_MISSED[fid]))
    if fid in MIRROR_MISSED else fid
    for fid in TRAIN_BY_CLASS["symmetric"]
])
def test_mirror_relations_for_symmetric_wells(family_id):
    params = v2.drive_parameters(family_id)
    x = v2.grid()
    assert np.array_equal(x[::-1], -x)
    assert params["c_left_bohr"] == -params["c_right_bohr"]
    assert np.array_equal(v2.bump(x, params["c_right_bohr"])[::-1],
                          v2.bump(x, params["c_left_bohr"]))
    slope = params["slope_ha_per_bohr"]
    assert np.array_equal((slope * x)[::-1], (-slope) * x)
    for drive_id in v2.DRIVES:
        ref = v2.reference(family_id, drive_id)
        assert np.array_equal(ref["v0"][::-1], ref["v0"])
        n_m, j_m = v2.propagate(ref["x"], ref["v0"], ref["u"][:, ::-1].copy(), H)
        assert np.abs(n_m - ref["n"][:, ::-1]).max() <= 1e-12, drive_id
        assert np.abs(j_m + ref["j_link"][:, ::-1]).max() <= 1e-12, drive_id
        if drive_id == "Z":
            assert np.abs(ref["n"] - ref["n"][:, ::-1]).max() <= 1e-12


def test_ground_state_asymmetry_scales_as_inverse_gap():
    """Added after the mirror miss above, so not blind.

    The computed ground vector of a symmetric double well mixes in the antisymmetric partner at
    about eps ||H|| / gap, so the mirror floor is set by the tunnelling gap and not by eps alone.
    Bound: asymmetry of n[0] times the gap within 1e-13 Ha / bohr (eps ||H|| is about 1.1e-14).
    """
    for family_id in TRAIN_BY_CLASS["symmetric"]:
        x = v2.grid()
        v0 = v2.inputs(family_id, "Z")["v0"]
        levels = scipy.linalg.eigh_tridiagonal(
            1.0 / DX**2 + v0, np.full(127, -0.5 / DX**2), eigvals_only=True,
            select="i", select_range=(0, 1))
        gap = float(levels[1] - levels[0])
        n0 = v2.propagate(x, v0, np.zeros((1, 128)), H)[0][0]
        assert np.abs(n0 - n0[::-1]).max() * gap <= 1e-13, (family_id, gap)


@pytest.mark.parametrize("family_id", TRAIN_BY_CLASS["single"])
def test_reversed_tilt_reverses_the_first_current(family_id):
    params = v2.drive_parameters(family_id)
    ref = v2.reference(family_id, "C")
    x, v0 = ref["x"], ref["v0"]
    n_rev, j_rev = v2.propagate(x, v0, -ref["u"], H)
    bond = np.sqrt(ref["n"][0][:-1] * ref["n"][0][1:])
    resolved = bond > 1e-8
    for n, j, u, sign in ((ref["n"], ref["j_link"], ref["u"], params["s"]),
                          (n_rev, j_rev, -ref["u"], -params["s"])):
        assert np.sign(j[1].sum()) == -sign
        assert np.all(np.sign(j[1][resolved]) == -sign)
        r1 = v2.switch_response_ratio(n[0], j[0], j[1], np.zeros(127), u[0], H, DX)
        assert 0.995 <= r1 <= 0.9995, r1
        assert (sign * (first_moment(n, x) - first_moment(n[0], x))).max() <= 1e-13


# --------------------------------------------------------------------------------------------
# Time step: refinement identity, order of the first step and of the continuity residual
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("family_id", SAMPLE)
def test_refined_trajectories_agree_at_common_times(family_id):
    for drive_id in v2.DRIVES:
        base = trajectory(family_id, drive_id, 0.1)
        for h_au, factor in ((0.05, 2), (0.025, 4)):
            fine = trajectory(family_id, drive_id, h_au)
            assert np.abs(fine["n"][::factor] - base["n"]).max() <= 1e-13, (drive_id, h_au)
            assert np.abs(fine["j_link"][::factor] - base["j_link"]).max() <= 1e-13, (
                drive_id, h_au)


@pytest.mark.parametrize("family_id", SAMPLE)
def test_first_step_orders_in_h(family_id):
    a_index = v2.drive_parameters(family_id)["A"]
    for drive_id, base_index in (("C", 0), ("L", 0), ("P", a_index), ("D", a_index)):
        summed, density = {}, {}
        for h_au, factor in v2.REFINEMENT.items():
            ref = trajectory(family_id, drive_id, h_au)
            k0 = base_index * factor
            summed[h_au] = DX * ref["j_link"][k0 + 1].sum()
            density[h_au] = np.abs(ref["n"][k0 + 1] - ref["n"][k0]).sum()
        low, high = (1.99, 2.002) if drive_id in TILTS else (1.97, 2.03)
        for coarse, fine in ((0.1, 0.05), (0.05, 0.025)):
            assert low <= summed[coarse] / summed[fine] <= high, (drive_id, coarse, summed)
            assert 3.9 <= density[coarse] / density[fine] <= 4.1, (drive_id, coarse, density)


@pytest.mark.parametrize("family_id", SAMPLE)
def test_continuity_residual_is_second_order_and_sees_a_reversed_current(family_id):
    for drive_id in ("C", "P", "L", "D"):
        integral = {}
        for h_au in v2.REFINEMENT:
            ref = trajectory(family_id, drive_id, h_au)
            residual = v2.continuity_residual(ref["n"], ref["j_link"], h_au, DX)
            integral[h_au] = h_au * np.abs(residual).sum()
        for coarse, fine in ((0.1, 0.05), (0.05, 0.025)):
            assert 0.2 <= integral[fine] / integral[coarse] <= 0.3, (drive_id, integral)
        ref = trajectory(family_id, drive_id)
        reversed_rho = v2.continuity_ratio(ref["n"], -ref["j_link"], H, DX)
        assert 1.9 <= reversed_rho <= 2.1, (drive_id, reversed_rho)


# --------------------------------------------------------------------------------------------
# First step against its Taylor series, from stored n and u only (section 4.1)
# --------------------------------------------------------------------------------------------


def _commutator_moments(x, potential, psi):
    """Return <ad_H^m X> for m = 2, 3, 4 and the magnitude scale of the m = 3 sum."""

    def apply(v):
        out = (1.0 / DX**2 + potential) * v
        out[:-1] -= v[1:] / (2.0 * DX**2)
        out[1:] -= v[:-1] / (2.0 * DX**2)
        return out

    powers = [psi]
    for _ in range(4):
        powers.append(apply(powers[-1]))

    def terms(m):
        return [math.comb(m, k) * (-1) ** k * DX * float(np.dot(powers[m - k] * x, powers[k]))
                for k in range(m + 1)]

    third = terms(3)
    return math.fsum(terms(2)), math.fsum(third), math.fsum(terms(4)), sum(map(abs, third))


@pytest.mark.parametrize("family_id", SAMPLE)
def test_first_step_matches_the_series_to_third_order(family_id):
    for drive_id in ("C", "L"):
        ref = trajectory(family_id, drive_id)
        psi = np.sqrt(ref["n"][0])
        ad2, ad3, ad4, scale3 = _commutator_moments(ref["x"], ref["v0"] + ref["u"][0], psi)
        assert abs(ad3) <= 1e-12 * scale3
        leading = -H * ad2
        third = H**3 / 6.0 * ad4
        measured = DX * ref["j_link"][1].sum()
        assert abs(measured - (leading + third)) <= 1e-4 * abs(leading + third), (
            drive_id, measured, leading, third)
        if drive_id == "C" and v2.family(family_id).family_class == "single":
            assert abs(third) >= 3e-4 * abs(leading), (drive_id, leading, third)


# --------------------------------------------------------------------------------------------
# Second and third routes
# --------------------------------------------------------------------------------------------


def _dense_pade_route(x, v0, u, h_au):
    """Ground state by numpy.linalg.eigh, intervals by scipy.linalg.expm on the dense matrix."""
    size = x.size
    hop = -0.5 / DX**2
    kinetic = (np.diag(np.full(size, 1.0 / DX**2)) + np.diag(np.full(size - 1, hop), 1)
               + np.diag(np.full(size - 1, hop), -1))
    _, vectors = np.linalg.eigh(kinetic + np.diag(v0))
    psi = (vectors[:, 0] * np.sign(vectors[:, 0].sum()) / np.sqrt(DX)).astype(np.complex128)
    frames = [psi]
    propagators = {}
    for row in u:
        key = row.tobytes()
        if key not in propagators:
            propagators[key] = scipy.linalg.expm(-1j * h_au * (kinetic + np.diag(v0 + row)))
        psi = propagators[key] @ psi
        frames.append(psi)
    states = np.array(frames)
    n = states.real**2 + states.imag**2
    j_link = (states[:, :-1].conj() * states[:, 1:]).imag / DX
    return n, j_link


@pytest.mark.parametrize("family_id", SAMPLE)
def test_chebyshev_and_dense_pade_routes_agree(family_id):
    for drive_id in v2.DRIVES:
        ref = trajectory(family_id, drive_id)
        other = v2.cross_check(family_id, drive_id)
        assert np.abs(other["n"] - ref["n"]).max() <= 1e-12, drive_id
        assert np.abs(other["j_link"] - ref["j_link"]).max() <= 1e-12, drive_id
        n_dense, j_dense = _dense_pade_route(ref["x"], ref["v0"], ref["u"], H)
        assert np.abs(n_dense - ref["n"]).max() <= 1e-12, drive_id
        assert np.abs(j_dense - ref["j_link"]).max() <= 1e-12, drive_id
