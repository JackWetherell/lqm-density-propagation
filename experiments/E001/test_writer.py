"""Tests that writer.py lets only reduced data of the E001 schema reach the disk.

The rules are those of the docstring of schema.py and section 5 of brief.md. Payloads are
synthetic. The arrays posing as states are random numbers, and none of them is ever written:
every rejection is followed by a check that the directory is still empty.
"""

import ast
import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pytest

import schema
import synthetic
import writer

HERE = Path(__file__).resolve().parent
G, K = 16, 12  # the synthetic default: 16 points and 12 intervals


def good(sector: str = "2e", **kwargs) -> dict[str, np.ndarray]:
    return synthetic.make_trajectory(sector, **kwargs)


def with_ids(payload: dict, **changes: str) -> dict:
    """Return the payload with some ID fields replaced by 0-d Unicode arrays."""
    return {**payload, **{name: np.array(value) for name, value in changes.items()}}


def complex_state() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.standard_normal((K + 1, G, G)) + 1j * rng.standard_normal((K + 1, G, G))


def replaced(name: str, value) -> callable:
    return lambda payload: {**payload, name: value}


def edited(name: str, index, value: float) -> callable:
    def change(payload):
        array = payload[name].copy()
        array[index] = value
        return {**payload, name: array}
    return change


def without(name: str) -> callable:
    return lambda payload: {key: value for key, value in payload.items() if key != name}


# label: (sector, change applied to a good payload, text the rejection must contain)
REJECTIONS = {
    # Rule 1: exactly the expected keys.
    "missing density": ("2e", without("n"), "Missing keys ['n']"),
    "missing id": ("1e", without("run_id"), "Missing keys ['run_id']"),
    "missing sector": ("2e", without("sector"), "sector"),
    "2e without P_same": ("2e", without("P_same"), "Missing keys ['P_same']"),
    "1e with P_same": ("1e", replaced("P_same", np.ones(K + 1)), "Unexpected keys ['P_same']"),
    "extra complex state": ("2e", replaced("psi", complex_state()), "Unexpected keys ['psi']"),
    "extra real array of configuration-space size": (
        "2e", replaced("pair_density", np.abs(complex_state()) ** 2),
        "Unexpected keys ['pair_density']"),
    "extra small real diagnostic": ("1e", replaced("dipole", np.zeros(K + 1)),
                                    "Unexpected keys ['dipole']"),
    "extra real and imaginary parts": (
        "2e", lambda p: {**p, "re": complex_state().real, "im": complex_state().imag},
        "Unexpected keys ['im', 're']"),
    # Rule 3: float64 exactly.
    "float32 density": ("2e", lambda p: {**p, "n": p["n"].astype(np.float32)},
                        "n has dtype float32"),
    "integer times": ("2e", replaced("t", np.arange(K + 1)), "t has dtype int64"),
    "complex density": ("2e", lambda p: {**p, "n": p["n"].astype(np.complex128)},
                        "n has dtype complex128"),
    "complex64 flux": ("1e", lambda p: {**p, "j_link": p["j_link"].astype(np.complex64)},
                       "j_link has dtype complex64"),
    "object array": ("2e", lambda p: {**p, "X": p["X"].astype(object)}, "X has dtype object"),
    "big-endian float": ("2e", lambda p: {**p, "X": p["X"].astype(">f8")}, "X has dtype >f8"),
    "list instead of array": ("2e", lambda p: {**p, "X": list(p["X"])},
                              "X must be a numpy.ndarray"),
    "masked array": ("2e", lambda p: {**p, "n": np.ma.masked_invalid(p["n"])},
                     "n must be a numpy.ndarray"),
    # Rule 3: shapes for one G and K.
    "density one point too wide": ("2e", replaced("n", np.ones((K + 1, G + 1))), "n has shape"),
    "density one frame short": ("2e", lambda p: {**p, "n": p["n"][:-1]}, "n has shape"),
    "flux on G links": ("1e", replaced("j_link", np.zeros((K + 1, G))), "j_link has shape"),
    "drive with K + 1 rows": ("2e", replaced("u", np.zeros((K + 1, G))), "u has shape"),
    "state-sized array under an allowed key": (
        "2e", replaced("n", np.abs(complex_state()) ** 2), "n has shape"),
    "flattened state under an allowed key": (
        "2e", replaced("v0", np.ones(G * G)), "v0 has shape"),
    "scalar norm": ("2e", replaced("norm2", np.array(1.0)), "norm2 has shape"),
    "single grid point": ("1e", replaced("x", np.array([0.0])), "x has shape"),
    # Rule 3: finite values.
    "nan in density": ("2e", edited("n", (3, 4), np.nan), "n holds a non-finite value"),
    "infinite energy": ("1e", edited("E_kin", 0, np.inf), "E_kin holds a non-finite value"),
    # Rule 2: IDs.
    "wrong schema version": ("2e", lambda p: with_ids(p, schema_version="lqm-e001-v0"),
                             "schema_version"),
    "run id with a space": ("2e", lambda p: with_ids(p, run_id="Run 1"), "Invalid run_id"),
    "run id with a path": ("2e", lambda p: with_ids(p, run_id="../x"), "Invalid run_id"),
    "lower-case family": ("2e", lambda p: with_ids(p, family_id="x1", system_id="x1.2e.syn",
                                                   trajectory_id="x1.2e.syn.T+"),
                          "Invalid trajectory_id"),
    "drive id with a slash": ("2e", lambda p: with_ids(p, drive_id="T/",
                                                       trajectory_id="X1.2e.syn.T/"),
                              "Invalid trajectory_id"),
    "trajectory id with a path": ("2e", lambda p: with_ids(p, trajectory_id="../X1.2e.syn.T+"),
                                  "Invalid trajectory_id"),
    "id as a Python string": ("2e", replaced("run_id", "syn-001"), "run_id must be a 0-d array"),
    "id as bytes": ("2e", replaced("family_id", np.array(b"X1")), "family_id must be a 0-d array"),
    "id as a 1-d array": ("2e", replaced("drive_id", np.array(["T+"])),
                          "drive_id must be a 0-d array"),
    "id as an object array": ("2e", replaced("run_id", np.array("syn-001", dtype=object)),
                              "run_id must be a 0-d array"),
    "unknown sector": ("2e", lambda p: with_ids(p, sector="3e"), "Unknown sector"),
    # Rule 2: IDs that do not agree with each other.
    "family differs from trajectory": ("2e", lambda p: with_ids(p, family_id="X2"), "family_id"),
    "drive differs from trajectory": ("2e", lambda p: with_ids(p, drive_id="T-"), "drive_id"),
    "system differs from trajectory": ("2e", lambda p: with_ids(p, system_id="X1.2e.nom"),
                                       "system_id"),
    "trajectory of another sector": ("2e", lambda p: with_ids(p, trajectory_id="X1.1e.syn.T+"),
                                     "sector"),
    "1e label on a 2e payload": ("2e", lambda p: with_ids(p, sector="1e", system_id="X1.1e.syn",
                                                          trajectory_id="X1.1e.syn.T+"),
                                 "Unexpected keys ['P_same']"),
    # Rule 4: uniform grids.
    "one grid point moved": ("2e", edited("x", 3, 0.123), "x does not increase"),
    "grid perturbed by 1e-9": ("1e", lambda p: {**p, "x": p["x"] + 1e-9 * (np.arange(G) == 5)},
                               "x does not increase"),
    "decreasing grid": ("2e", lambda p: {**p, "x": p["x"][::-1].copy()}, "x does not increase"),
    "times not from zero": ("2e", lambda p: {**p, "t": p["t"] + 0.05}, "t starts at"),
    "uneven times": ("1e", edited("t", 4, 0.21), "t does not increase"),
}


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_accepts_a_valid_payload_and_the_archive_reopens_with_exactly_its_keys(sector, tmp_path):
    payload = good(sector)
    writer.check_payload(payload)
    record = writer.write_trajectory(tmp_path, payload)

    assert set(record) == {"file", "sha256", "n_bytes"}
    assert record["file"] == f"X1.{sector}.syn.Tp.npz" == schema.archive_name(f"X1.{sector}.syn.T+")
    path = tmp_path / record["file"]
    assert [entry.name for entry in tmp_path.iterdir()] == [record["file"]]
    assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["n_bytes"] == path.stat().st_size

    with np.load(path, allow_pickle=False) as archive:
        assert tuple(archive.files) == schema.expected_keys(sector)
        for name in schema.ID_FIELDS:
            assert archive[name].ndim == 0 and archive[name].dtype.kind == "U"
            assert str(archive[name]) == str(payload[name])
        shapes = schema.expected_shapes(sector, G, K)
        for name, shape in shapes.items():
            assert archive[name].dtype == np.float64 and archive[name].shape == shape
            np.testing.assert_array_equal(archive[name], payload[name])
        assert all(not np.iscomplexobj(archive[name]) for name in archive.files)
    # Uncompressed: the file is the numbers plus a small container overhead.
    numbers = 8 * sum(int(np.prod(shape)) for shape in shapes.values())
    assert numbers < record["n_bytes"] < numbers + 8192


@pytest.mark.parametrize("label", sorted(REJECTIONS))
def test_rejected_payload_names_the_problem_and_creates_no_file(label, tmp_path):
    sector, change, message = REJECTIONS[label]
    payload = good(sector)
    writer.check_payload(payload)  # the unchanged payload is fine
    bad = change(payload)
    with pytest.raises(writer.RejectedPayload) as caught:
        writer.check_payload(bad)
    assert message in str(caught.value)
    with pytest.raises(writer.RejectedPayload):
        writer.write_trajectory(tmp_path, bad)
    assert list(tmp_path.iterdir()) == []


def test_rejected_payload_is_a_value_error_and_non_mappings_are_rejected(tmp_path):
    assert issubclass(writer.RejectedPayload, ValueError)
    for bad in ([("sector", np.array("2e"))], None, np.zeros(3), {}, {1: np.zeros(3)}):
        with pytest.raises(writer.RejectedPayload):
            writer.write_trajectory(tmp_path, bad)
    assert list(tmp_path.iterdir()) == []


def test_the_payload_is_checked_before_any_file_is_opened(tmp_path, monkeypatch):
    def no_open(self, *args, **kwargs):
        raise AssertionError(f"opened {self} before the payload was checked")

    monkeypatch.setattr(Path, "open", no_open)
    bad = {**good("2e"), "psi": complex_state()}
    with pytest.raises(writer.RejectedPayload, match="psi"):
        writer.write_trajectory(tmp_path, bad)
    # The guard itself works: a valid payload does reach the open.
    with pytest.raises(AssertionError, match="before the payload was checked"):
        writer.write_trajectory(tmp_path, good("2e"))
    monkeypatch.undo()
    assert list(tmp_path.iterdir()) == []


def test_grid_tolerance_is_the_schema_value(tmp_path):
    assert schema.GRID_ATOL == 1e-12
    payload = good("1e")
    nudge = np.arange(G) == 5
    writer.check_payload({**payload, "x": payload["x"] + 1e-13 * nudge})  # within tolerance
    with pytest.raises(writer.RejectedPayload, match="x does not increase"):
        writer.check_payload({**payload, "x": payload["x"] + 1e-11 * nudge})


def test_identical_payloads_give_identical_archives(tmp_path):
    """The manifest hashes files, so a hash must not depend on when a file was written."""
    first_dir, second_dir = tmp_path / "a", tmp_path / "b"
    first_dir.mkdir()
    second_dir.mkdir()
    first = writer.write_trajectory(first_dir, good("2e"))
    second = writer.write_trajectory(second_dir, good("2e"))
    assert first == second
    # The zip members carry a fixed date and no compression, so nothing varies with the clock.
    with zipfile.ZipFile(first_dir / first["file"]) as archive:
        for member in archive.infolist():
            assert member.date_time == (1980, 1, 1, 0, 0, 0)
            assert member.compress_type == zipfile.ZIP_STORED
    # Different numbers give a different hash.
    third_dir = tmp_path / "c"
    third_dir.mkdir()
    assert writer.write_trajectory(third_dir, good("2e", seed=1))["sha256"] != first["sha256"]


def test_never_overwrites_an_existing_archive(tmp_path):
    first = writer.write_trajectory(tmp_path, good("2e", seed=0))
    path = tmp_path / first["file"]
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        writer.write_trajectory(tmp_path, good("2e", seed=1))  # the same ID, other numbers
    assert path.read_bytes() == original
    assert [entry.name for entry in tmp_path.iterdir()] == [first["file"]]
    # A different trajectory goes beside it.
    second = writer.write_trajectory(tmp_path, good("2e", drive_id="T-"))
    assert sorted(entry.name for entry in tmp_path.iterdir()) == sorted(
        [first["file"], second["file"]])
    assert second["file"] == "X1.2e.syn.Tm.npz"


def test_directory_must_already_exist(tmp_path):
    missing = tmp_path / "trajectories"
    with pytest.raises(FileNotFoundError):
        writer.write_trajectory(missing, good("1e"))
    assert list(tmp_path.iterdir()) == []
    a_file = tmp_path / "not-a-directory"
    a_file.write_text("x", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        writer.write_trajectory(a_file, good("1e"))
    assert a_file.read_text(encoding="utf-8") == "x"


def test_a_failure_while_writing_removes_the_partial_file(tmp_path, monkeypatch):
    def failing_savez(handle, **arrays):
        handle.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(writer.np, "savez", failing_savez)
    with pytest.raises(OSError, match="disk full"):
        writer.write_trajectory(tmp_path, good("2e"))
    assert list(tmp_path.iterdir()) == []


def test_an_archive_that_does_not_read_back_is_removed(tmp_path, monkeypatch):
    real_savez = np.savez

    def dropping_savez(handle, **arrays):
        arrays.pop("P_same")
        real_savez(handle, **arrays)

    monkeypatch.setattr(writer.np, "savez", dropping_savez)
    with pytest.raises(OSError, match="reopened with keys"):
        writer.write_trajectory(tmp_path, good("2e"))
    assert list(tmp_path.iterdir()) == []

    def altering_savez(handle, **arrays):
        arrays["n"] = arrays["n"] + 1e-9
        real_savez(handle, **arrays)

    monkeypatch.setattr(writer.np, "savez", altering_savez)
    with pytest.raises(OSError, match="field n does not read back"):
        writer.write_trajectory(tmp_path, good("2e"))
    assert list(tmp_path.iterdir()) == []


def test_the_payload_is_not_modified_and_no_pickle_is_needed(tmp_path):
    payload = good("2e")
    saved = {name: np.array(value, copy=True) for name, value in payload.items()}
    record = writer.write_trajectory(tmp_path, payload)
    assert list(payload) == list(saved)
    for name, value in saved.items():
        np.testing.assert_array_equal(payload[name], value)
    # Every member is a plain .npy that loads without pickle.
    with np.load(tmp_path / record["file"], allow_pickle=False) as archive:
        for name in archive.files:
            assert archive[name].dtype.hasobject is False


def test_writer_does_not_import_idea_or_the_validator():
    tree = ast.parse((HERE / "writer.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported == {"__future__", "hashlib", "logging", "collections", "pathlib", "numpy",
                        "schema"}
