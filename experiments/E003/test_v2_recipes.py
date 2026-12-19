"""Tests of the Dataset v2 recipe, from section 2 of brief.md and the solver task.

The expected values are written by hand from the brief and the family table: the grid
formula, the known draws of ordinals 0, 56 and 112, the switch rows of P and D, and the drive
profiles. Full drive arrays are compared for training families only. The draw itself is
checked for all 240 ordinals, because it uses nothing but the ordinal.
"""

from __future__ import annotations

import ast
import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest

import v2_recipes

HERE = Path(__file__).resolve().parent
E001 = HERE.parent / "E001"

FAMILY_TABLE_SHA256 = "2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d"
COLUMNS = "ordinal,id,class,split,s,A,J,a_au,b_au,slope_ha_per_bohr,c_right_bohr,c_left_bohr"
STEPS = {0.1: (1, 100, "v2h100"), 0.05: (2, 200, "v2h050"), 0.025: (4, 400, "v2h025")}


def by_hand_grid() -> np.ndarray:
    return np.array([(i - 63.5) * 0.2 for i in range(128)])


def gaussian(x: np.ndarray, centre: float) -> np.ndarray:
    return 0.16 * np.exp(-(x - centre) ** 2 / (2 * 0.55**2))


def family_rows() -> dict[str, dict[str, str]]:
    with (E001 / "v1_families.csv").open(encoding="utf-8", newline="") as handle:
        return {row["id"]: row for row in csv.DictReader(handle)}


def drive_table() -> list[dict[str, str]]:
    with v2_recipes.DRIVE_TABLE.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def training_ids() -> list[str]:
    return [family_id for family_id, row in family_rows().items() if row["split"] == "train"]


def assert_v2_grid(x: np.ndarray) -> None:
    """The grid of the brief: 128 points, 0.2 bohr apart, mirror-symmetric, walls at +-12.9."""
    assert x.shape == (128,) and x.dtype == np.float64
    assert np.array_equal(x[::-1], -x)
    assert np.abs(np.diff(x) - 0.2).max() < 1e-14
    dx = x[1] - x[0]  # the spacing iDEA takes
    assert abs(x[-1] + dx - 12.9) < 1e-12 and abs(x[0] - dx + 12.9) < 1e-12


def assert_switch_rows(u: np.ndarray, A: int, J: int, during: np.ndarray,
                       after: np.ndarray) -> None:
    """Rows A - 1, A, J - 1 and J of a P or D drive at h = 0.1 a.u., and the first and last."""
    assert u.shape == (100, 128)
    assert not u[0].any() and not u[A - 1].any()
    np.testing.assert_allclose(u[A], during, rtol=0, atol=1e-14)
    np.testing.assert_allclose(u[J - 1], during, rtol=0, atol=1e-14)
    np.testing.assert_allclose(u[J], after, rtol=0, atol=1e-14)
    np.testing.assert_allclose(u[99], after, rtol=0, atol=1e-14)


# ---- grid and times

def test_grid_is_mirror_symmetric_bit_for_bit_with_walls_at_12_9_bohr():
    x = v2_recipes.grid()
    assert_v2_grid(x)
    assert np.array_equal(x, by_hand_grid())
    assert x[0] == -x[127] and x[63] == -x[64]
    assert abs(x[0] + 12.7) < 1e-14 and abs(x[64] - 0.1) < 1e-15


def test_grid_equals_the_nominal_grid_of_e001():
    import recipes

    assert np.array_equal(v2_recipes.grid(), recipes.grid("nom"))


@pytest.mark.parametrize("wrong", ["shifted", "short", "wide_walls"])
def test_the_grid_assertions_refuse_a_wrong_grid(wrong):
    x = by_hand_grid()
    bad = {"shifted": x + 0.05, "short": x[:-1], "wide_walls": x * (13.0 / 12.9)}[wrong]
    with pytest.raises(AssertionError):
        assert_v2_grid(bad)


@pytest.mark.parametrize("h_au", sorted(STEPS))
def test_times_cover_ten_au_in_k_steps(h_au):
    _, n_intervals, name = STEPS[h_au]
    t = v2_recipes.times(h_au)
    assert t.shape == (n_intervals + 1,) and t[0] == 0.0
    assert abs(t[-1] - 10.0) < 1e-12
    assert np.abs(np.diff(t) - h_au).max() < 1e-14
    assert v2_recipes.n_intervals(h_au) == n_intervals == round(10 / h_au)
    assert v2_recipes.variant(h_au) == name


def test_common_times_are_equal_bit_for_bit_across_steps():
    base = v2_recipes.times(0.1)
    for h_au, (repeat, _, _) in STEPS.items():
        assert np.array_equal(v2_recipes.times(h_au)[::repeat], base)


@pytest.mark.parametrize("h_au", [0.2, 0.0125, 0.075, 0.1000000001, 1, -0.1])
def test_unsupported_steps_are_refused(h_au):
    with pytest.raises(ValueError, match="Unsupported time step"):
        v2_recipes.times(h_au)
    with pytest.raises(ValueError, match="Unsupported time step"):
        v2_recipes.drive_rows("V1S001", "P", h_au)


# ---- families

def test_the_family_table_has_the_brief_hash_and_a_changed_copy_is_refused(tmp_path):
    assert v2_recipes.FAMILY_TABLE_SHA256 == FAMILY_TABLE_SHA256
    path = E001 / "v1_families.csv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == FAMILY_TABLE_SHA256
    table = v2_recipes.load_family_table(path)
    assert len(table.families) == 240

    changed = tmp_path / "v1_families.csv"
    changed.write_bytes(path.read_bytes().replace(b"V1S001,single,2.48", b"V1S001,single,2.49"))
    with pytest.raises(ValueError, match="SHA-256"):
        v2_recipes.load_family_table(changed)


def test_families_are_ordered_by_split_then_file_order():
    rows = family_rows()
    ordered = v2_recipes.ordered_families()
    assert [ordinal for ordinal, _, _ in ordered] == list(range(240))
    expected = [family_id for split in ("train", "validation", "test")
                for family_id, row in rows.items() if row["split"] == split]
    assert [family_id for _, family_id, _ in ordered] == expected
    assert [split for _, _, split in ordered] == ["train"] * 168 + ["validation"] * 36 + ["test"] * 36
    assert ordered[0][1] == "V1S001" and ordered[56][1] == "V1D001" and ordered[112][1] == "V1A002"


def test_static_potential_is_the_sum_of_the_table_wells():
    x = by_hand_grid()
    single = -2.48 * np.exp(-(x + 0.19) ** 2 / (2 * 1.23**2))  # V1S001
    double = (-2.46 * np.exp(-(x + 1.84) ** 2 / (2 * 1.12**2))  # V1A002
              - 1.99 * np.exp(-(x - 1.71) ** 2 / (2 * 1.19**2)))
    np.testing.assert_allclose(v2_recipes.static_potential("V1S001"), single, rtol=0, atol=1e-15)
    np.testing.assert_allclose(v2_recipes.static_potential("V1A002"), double, rtol=0, atol=1e-15)
    for family_id in training_ids():
        assert (v2_recipes.static_potential(family_id) < 0).all()
    with pytest.raises(ValueError, match="Not a Dataset v2 family"):
        v2_recipes.static_potential("S3")


# ---- the draw

@pytest.mark.parametrize("ordinal, family_id, expected, slope", [
    (0, "V1S001", (1, 24, 48), 0.046),
    (56, "V1D001", (1, 26, 56), 0.044),
    (112, "V1A002", (1, 30, 62), 0.096),
])
def test_the_draw_reproduces_known_values(ordinal, family_id, expected, slope):
    assert v2_recipes.draw(ordinal) == expected
    parameters = v2_recipes.drive_parameters(family_id)
    assert parameters.ordinal == ordinal
    assert (parameters.s, parameters.A, parameters.J) == expected
    assert abs(parameters.slope_ha_per_bohr - slope) < 1e-15


def test_the_draw_is_the_brief_code_for_every_ordinal():
    for ordinal in range(240):
        rng = np.random.Generator(np.random.PCG64(20261218 + ordinal))
        s = int(rng.choice([-1, 1]))
        A = 2 * int(rng.integers(2, 16))
        J = 2 * int(rng.integers(20, 41))
        assert v2_recipes.draw(ordinal) == (s, A, J)


def test_every_draw_is_in_range():
    draws = [v2_recipes.draw(ordinal) for ordinal in range(240)]
    assert {s for s, _, _ in draws} == {-1, 1}
    assert all(A % 2 == 0 and 4 <= A <= 30 for _, A, _ in draws)
    assert all(J % 2 == 0 and 40 <= J <= 80 for _, _, J in draws)
    for bad in (-1, 240, 1.0, "0"):
        with pytest.raises(ValueError, match="Not a family ordinal"):
            v2_recipes.draw(bad)


# ---- drives at h = 0.1 a.u.

# Hand-checked families: one per class and both signs, A from 4 to 30 and J up to 80.
# (family, s, A, J, 2 s F in Ha/bohr, centre of G_R, centre of G_L), from the two tables.
BY_HAND = [
    ("V1S001", 1, 24, 48, 0.046, 0.31, -0.69),
    ("V1S005", -1, 4, 78, -0.042, -0.08, -1.08),
    ("V1D001", 1, 26, 56, 0.044, 2.12, -2.12),
    ("V1D010", -1, 28, 80, -0.096, 2.40, -2.40),
    ("V1A002", 1, 30, 62, 0.096, 2.21, -2.34),
]


@pytest.mark.parametrize("family_id, s, A, J, slope, c_right, c_left", BY_HAND)
def test_p_and_d_switch_on_the_right_rows(family_id, s, A, J, slope, c_right, c_left):
    x = by_hand_grid()
    tilt = slope * x
    g_right, g_left = gaussian(x, c_right), gaussian(x, c_left)
    assert v2_recipes.draw(v2_recipes.drive_parameters(family_id).ordinal) == (s, A, J)
    assert_switch_rows(v2_recipes.drive_rows(family_id, "P"), A, J, tilt, np.zeros(128))
    assert_switch_rows(v2_recipes.drive_rows(family_id, "D"), A, J, g_right, g_right + g_left)


@pytest.mark.parametrize("family_id, s, A, J, slope, c_right, c_left", BY_HAND)
def test_z_c_and_l_hold_one_profile_on_every_row(family_id, s, A, J, slope, c_right, c_left):
    x = by_hand_grid()
    assert np.array_equal(v2_recipes.drive_rows(family_id, "Z"), np.zeros((100, 128)))
    for drive_id, profile in (("C", slope * x), ("L", gaussian(x, c_right))):
        u = v2_recipes.drive_rows(family_id, drive_id)
        assert u.shape == (100, 128) and u.dtype == np.float64
        np.testing.assert_allclose(u, np.broadcast_to(profile, u.shape), rtol=0, atol=1e-14)


def test_the_switch_test_detects_a_drive_shifted_by_one_row(monkeypatch):
    family_id, s, A, J, slope, c_right, c_left = BY_HAND[2]
    x = by_hand_grid()
    tilt = slope * x
    g_right, g_left = gaussian(x, c_right), gaussian(x, c_left)
    for drive_id, during, after in (("P", tilt, np.zeros(128)), ("D", g_right, g_right + g_left)):
        u = v2_recipes.drive_rows(family_id, drive_id)
        for shift in (1, -1):
            with pytest.raises(AssertionError):
                assert_switch_rows(np.roll(u, shift, axis=0), A, J, during, after)

    # A recipe whose draw puts both switches one row late fails the same test.
    real_draw = v2_recipes.draw
    monkeypatch.setattr(v2_recipes, "draw",
                        lambda ordinal: (lambda s, A, J: (s, A + 1, J + 1))(*real_draw(ordinal)))
    for drive_id, during, after in (("P", tilt, np.zeros(128)), ("D", g_right, g_right + g_left)):
        with pytest.raises(AssertionError):
            assert_switch_rows(v2_recipes.drive_rows(family_id, drive_id), A, J, during, after)


def test_every_training_drive_follows_the_brief_table():
    """All rows of all five drives of the 168 training families, from the frozen table's values."""
    x = by_hand_grid()
    rows = {row["id"]: row for row in drive_table()}
    k = np.arange(100)[:, None]
    for family_id in training_ids():
        row = rows[family_id]
        A, J = int(row["A"]), int(row["J"])
        tilt = float(row["slope_ha_per_bohr"]) * x
        g_right = gaussian(x, float(row["c_right_bohr"]))
        g_left = gaussian(x, float(row["c_left_bohr"]))
        on = (k >= A) & (k < J)
        expected = {
            "Z": np.zeros((100, 128)), "C": np.broadcast_to(tilt, (100, 128)),
            "P": np.where(on, tilt, 0.0), "L": np.broadcast_to(g_right, (100, 128)),
            "D": np.where(on, g_right, 0.0) + np.where(k >= J, g_right + g_left, 0.0),
        }
        for drive_id, want in expected.items():
            np.testing.assert_allclose(v2_recipes.drive_rows(family_id, drive_id), want,
                                       rtol=0, atol=1e-14, err_msg=f"{family_id} {drive_id}")


def test_unknown_drives_and_families_are_refused():
    with pytest.raises(ValueError, match="Unknown drive"):
        v2_recipes.drive_rows("V1S001", "W")
    with pytest.raises(ValueError, match="Not a Dataset v2 family"):
        v2_recipes.drive_rows("V9S001", "Z")


# ---- refining the time step

@pytest.mark.parametrize("h_au", [0.05, 0.025])
def test_refining_h_keeps_every_switch_at_the_same_physical_time(h_au):
    repeat, n_intervals, _ = STEPS[h_au]
    t_fine, t_base = v2_recipes.times(h_au), v2_recipes.times(0.1)
    for family_id in training_ids():
        A, J = v2_recipes.drive_parameters(family_id).A, v2_recipes.drive_parameters(family_id).J
        for drive_id in v2_recipes.DRIVES:
            base = v2_recipes.drive_rows(family_id, drive_id)
            fine = v2_recipes.drive_rows(family_id, drive_id, h_au)
            assert fine.shape == (n_intervals, 128)
            assert np.array_equal(fine, np.repeat(base, repeat, axis=0)), (family_id, drive_id)
            if drive_id in ("P", "D"):
                changes = np.nonzero(np.any(fine[1:] != fine[:-1], axis=1))[0] + 1
                assert list(changes) == [A * repeat, J * repeat], (family_id, drive_id)
                for switch_row, count in zip(changes, (A, J)):
                    assert t_fine[switch_row] == t_base[count]
                    assert abs(t_fine[switch_row] - count / 10) < 1e-12


# ---- the frozen drive table

def test_the_drive_table_regenerates_byte_for_byte():
    assert v2_recipes.verify() == []
    lines = v2_recipes.DRIVE_TABLE.read_text(encoding="utf-8").splitlines()
    assert lines[0] == COLUMNS and ",".join(v2_recipes.COLUMNS) == COLUMNS
    assert len(lines) == 241
    assert lines[1] == "0,V1S001,single,train,1,24,48,2.4,4.8,0.046,0.31,-0.69"
    assert lines[57] == "56,V1D001,symmetric,train,1,26,56,2.6,5.6,0.044,2.12,-2.12"
    assert lines[113] == "112,V1A002,asymmetric,train,1,30,62,3.0,6.2,0.096,2.21,-2.34"


def test_the_drive_table_agrees_with_the_draw_and_the_family_table():
    families = family_rows()
    for row in drive_table():
        ordinal = int(row["ordinal"])
        s, A, J = v2_recipes.draw(ordinal)
        family = families[row["id"]]
        centres = [float(family["c1"])] + ([float(family["c2"])] if family["c2"] else [])
        assert (int(row["s"]), int(row["A"]), int(row["J"])) == (s, A, J)
        assert (row["class"], row["split"]) == (family["class"], family["split"])
        assert abs(float(row["a_au"]) - A / 10) < 1e-12 and abs(float(row["b_au"]) - J / 10) < 1e-12
        assert abs(float(row["slope_ha_per_bohr"]) - 2 * s * float(family["F"])) < 1e-12
        assert abs(float(row["c_right_bohr"]) - (max(centres) + 0.5)) < 1e-12
        assert abs(float(row["c_left_bohr"]) - (min(centres) - 0.5)) < 1e-12


def test_verify_names_a_planted_difference_and_the_cli_exits_non_zero(tmp_path, monkeypatch, capsys):
    planted = tmp_path / "v2_drives.csv"
    planted.write_bytes(v2_recipes.DRIVE_TABLE.read_bytes().replace(
        b"56,V1D001,symmetric,train,1,26,56", b"56,V1D001,symmetric,train,1,27,56"))
    problems = v2_recipes.verify(planted)
    assert problems and "line 58" in problems[-1]
    assert v2_recipes.verify(tmp_path / "missing.csv")

    assert v2_recipes.main(["--verify"]) == 0
    monkeypatch.setattr(v2_recipes, "DRIVE_TABLE", planted)
    assert v2_recipes.main(["--verify"]) == 1
    assert "line 58" in capsys.readouterr().err


def test_freeze_writes_the_same_bytes_and_never_replaces_a_table(tmp_path):
    fresh = tmp_path / "v2_drives.csv"
    v2_recipes.freeze(fresh)
    assert fresh.read_bytes() == v2_recipes.DRIVE_TABLE.read_bytes()
    existing = tmp_path / "existing.csv"
    existing.write_text("not a table\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        v2_recipes.freeze(existing)
    assert existing.read_text(encoding="utf-8") == "not a table\n"


def test_the_recipe_does_not_import_idea():
    tree = ast.parse(Path(v2_recipes.__file__).read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree)
                if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree)
                 if isinstance(node, ast.ImportFrom) and node.module}
    assert "iDEA" not in imported and "solver_idea" not in imported
