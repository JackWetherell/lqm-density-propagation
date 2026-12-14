"""Tests of the E001 file contract and of the synthetic trajectories built on it.

Expected values are written out from section 5 of brief.md.
"""

import numpy as np
import pytest

import schema
import synthetic


def test_keys_follow_the_brief_and_only_two_electrons_carry_p_same():
    ids = ("schema_version", "run_id", "family_id", "system_id", "trajectory_id", "drive_id",
           "sector")
    arrays = ("x", "v0", "t", "u", "n", "j_link", "norm2", "X", "X2", "N_left", "E_kin", "E_int")
    assert schema.expected_keys("1e") == ids + arrays
    assert schema.expected_keys("2e") == ids + arrays + ("P_same",)
    assert schema.SCHEMA_VERSION == "lqm-e001-v1"


def test_shapes_for_the_nominal_grid():
    shapes = schema.expected_shapes("2e", 128, 640)
    assert shapes["x"] == shapes["v0"] == (128,)
    assert shapes["t"] == (641,)
    assert shapes["u"] == (640, 128)
    assert shapes["n"] == (641, 128)
    assert shapes["j_link"] == (641, 127)
    for name in ("norm2", "X", "X2", "N_left", "E_kin", "E_int", "P_same"):
        assert shapes[name] == (641,)
    assert "P_same" not in schema.expected_shapes("1e", 128, 640)


def test_nominal_payload_size_matches_the_brief():
    # Section 5 expects about 321 MiB for 84 trajectories in each sector.
    def numbers(sector):
        return sum(int(np.prod(shape)) for shape in schema.expected_shapes(sector, 128, 640).values())

    pilot_bytes = 84 * 8 * (numbers("1e") + numbers("2e"))
    assert pilot_bytes / 2**20 == pytest.approx(321.0, abs=0.05)
    assert 20 * pilot_bytes / 2**30 == pytest.approx(6.27, abs=0.005)


@pytest.mark.parametrize("sector, shape", [("3e", (8, 4)), ("2e", (1, 4)), ("1e", (8, 0))])
def test_shapes_reject_unknown_sectors_and_degenerate_grids(sector, shape):
    with pytest.raises(ValueError):
        schema.expected_shapes(sector, *shape)


def test_ids_compose_and_parse():
    system_id = schema.make_system_id("S3", "2e", "nom")
    assert system_id == "S3.2e.nom"
    trajectory_id = schema.make_trajectory_id(system_id, "B+")
    assert trajectory_id == "S3.2e.nom.B+"
    assert schema.parse_trajectory_id(trajectory_id) == ("S3", "2e", "nom", "B+")


@pytest.mark.parametrize("drive_id", ["Z", "T+", "T-", "B+", "B-", "L", "W", "T+U"])
def test_archive_names_are_safe_and_invertible(drive_id):
    trajectory_id = schema.make_trajectory_id("CAL.1e.k40", drive_id)
    name = schema.archive_name(trajectory_id)
    assert name.endswith(".npz") and "+" not in name and "-" not in name
    assert schema.trajectory_id_from_archive_name(name) == trajectory_id


def test_signed_drives_get_distinct_archive_names():
    names = {schema.archive_name(f"D1.2e.nom.{drive}") for drive in ("T+", "T-", "B+", "B-")}
    assert names == {"D1.2e.nom.Tp.npz", "D1.2e.nom.Tm.npz", "D1.2e.nom.Bp.npz",
                     "D1.2e.nom.Bm.npz"}


@pytest.mark.parametrize("bad", ["s1.2e.nom.Z", "S1.3e.nom.Z", "S1.2e.Nom.Z", "S1.2e.nom.t+",
                                 "S1.2e.nom.Tp", "S1.2e.nom", "S1.2e.nom.T+-", "S1.2e.nom.Z.extra",
                                 "../S1.2e.nom.Z"])
def test_malformed_trajectory_ids_are_rejected(bad):
    with pytest.raises(ValueError):
        schema.parse_trajectory_id(bad)


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_synthetic_trajectory_satisfies_the_contract(sector):
    payload = synthetic.make_trajectory(sector, n_points=16, n_intervals=12)
    assert tuple(payload) == schema.expected_keys(sector)
    for name in schema.ID_FIELDS:
        assert payload[name].shape == () and payload[name].dtype.kind == "U"
    assert str(payload["schema_version"]) == schema.SCHEMA_VERSION
    assert str(payload["trajectory_id"]) == f"X1.{sector}.syn.T+"
    for name, shape in schema.expected_shapes(sector, 16, 12).items():
        assert payload[name].shape == shape, name
        assert payload[name].dtype == np.float64, name
        assert np.isfinite(payload[name]).all(), name

    x, t, n = payload["x"], payload["t"], payload["n"]
    dx = x[1] - x[0]
    np.testing.assert_allclose(np.diff(x), 0.2, rtol=0, atol=schema.GRID_ATOL)
    np.testing.assert_allclose(np.diff(t), 0.05, rtol=0, atol=schema.GRID_ATOL)
    assert t[0] == 0.0 and x[0] == pytest.approx(-1.5) and x[-1] == pytest.approx(1.5)
    assert n.min() >= 0.0
    np.testing.assert_allclose(dx * n.sum(axis=1), schema.N_ELECTRONS[sector], rtol=0, atol=1e-13)
    np.testing.assert_allclose(payload["X"], dx * (n @ x), rtol=0, atol=1e-14)


def test_synthetic_drive_is_a_tilt_on_the_first_intervals_only():
    payload = synthetic.make_trajectory("1e", n_points=16, n_intervals=12, pulse_intervals=4)
    tilt = np.tile(0.05 * payload["x"], (4, 1))
    np.testing.assert_allclose(payload["u"][:4], tilt, rtol=0, atol=1e-15)
    assert not payload["u"][4:].any()
    # The centre moves against the tilt, so the first moment falls once the drive is on.
    assert payload["X"][0] == pytest.approx(0.0, abs=1e-14) and payload["X"][-1] < 0.0


def test_synthetic_trajectories_differ_by_seed_and_repeat_exactly():
    a = synthetic.make_trajectory(seed=1)
    b = synthetic.make_trajectory(seed=1)
    c = synthetic.make_trajectory(seed=2)
    assert all(np.array_equal(a[key], b[key]) for key in a)
    assert not np.array_equal(a["n"], c["n"])
