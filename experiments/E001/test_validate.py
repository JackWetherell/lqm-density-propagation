"""Tests of the storage audits against section 5 of brief.md and the rules of schema.py.

Every file is written inside pytest's temporary directory from synthetic arrays. Where a test
needs a forbidden file to show that the audit catches it, the file is a harmless stand-in:
random numbers that are not a state of anything, a pickled dict of two integers, or the
eight-byte HDF5 signature followed by zeros. No solver is run and no wavefunction exists.
"""

import hashlib
import io
import json
import os
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest

import schema
import synthetic
import validate

RNG = np.random.default_rng(20261214)


def save(directory: Path, payload: dict, name: str | None = None) -> Path:
    """Write a payload with plain np.savez under its contract name, or under `name`."""
    path = directory / (name or schema.archive_name(str(payload["trajectory_id"])))
    np.savez(path, **payload)
    return path


def harmless_complex(shape: tuple[int, ...]) -> np.ndarray:
    return RNG.random(shape) + 1j * RNG.random(shape)


@pytest.mark.parametrize("sector", ["1e", "2e"])
def test_accepts_a_synthetic_archive_of_each_sector(tmp_path, sector):
    payload = synthetic.make_trajectory(sector, n_points=16, n_intervals=12, drive_id="B-")
    path = save(tmp_path, payload)
    assert validate.audit_archive(path) == {
        "ok": True, "problems": [], "file": f"X1.{sector}.syn.Bm.npz",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_bytes": path.stat().st_size, "sector": sector, "n_points": 16, "n_intervals": 12,
    }


# One fault at a time. Each entry changes a valid 2e payload, optionally names the file, and
# gives a fragment that one of the reported problems must contain.

def _set(key, value):
    def change(payload):
        payload[key] = value(payload) if callable(value) else value
    return change


def _drop(key):
    def change(payload):
        del payload[key]
    return change


def _poke(key, index, value):
    def change(payload):
        payload[key] = payload[key].copy()
        payload[key][index] = value
    return change


FAULTS = {
    "extra key": (_set("extra", np.zeros(3)), None, "unexpected key 'extra'"),
    "missing key": (_drop("E_kin"), None, "missing key 'E_kin'"),
    "complex array under an extra key": (
        _set("psi", lambda p: harmless_complex((4,))), None, "unexpected key 'psi' (complex128"),
    "real square array under an extra key": (
        _set("pair_probability", lambda p: RNG.random((16, 16))), None,
        "unexpected key 'pair_probability' (float64, shape (16, 16))"),
    "complex array under an allowed key": (
        _set("n", lambda p: p["n"].astype(np.complex128)), None, "'n' has dtype complex128"),
    "float32": (_set("u", lambda p: p["u"].astype(np.float32)), None, "'u' has dtype float32"),
    "integer array": (_set("N_left", lambda p: np.ones(13, dtype=np.int64)), None,
                      "'N_left' has dtype int64"),
    "big-endian float64": (_set("X", lambda p: p["X"].astype(">f8")), None, "'X' has dtype >f8"),
    "wrong shape": (_set("X", lambda p: p["X"][:-1]), None, "'X' has shape (12,), expected (13,)"),
    "density with a frame too many": (
        _set("n", lambda p: np.vstack([p["n"], p["n"][-1:]])), None,
        "'n' has shape (14, 16), expected (13, 16)"),
    "NaN": (_poke("n", (3, 2), np.nan), None, "'n' holds non-finite values"),
    "infinity": (_poke("E_int", 5, np.inf), None, "'E_int' holds non-finite values"),
    "system ID of another family": (
        _set("system_id", np.array("X2.2e.syn")), None, "system_id is 'X2.2e.syn'"),
    "drive ID that disagrees": (_set("drive_id", np.array("T-")), None, "drive_id is 'T-'"),
    "family ID that disagrees": (_set("family_id", np.array("X9")), None, "family_id is 'X9'"),
    "sector that disagrees": (_set("sector", np.array("1e")), None, "sector is '1e'"),
    "malformed trajectory ID": (
        _set("trajectory_id", np.array("x1.2e.syn.T+")), "X1.2e.syn.Tp.npz", "Invalid family ID"),
    "wrong schema version": (
        _set("schema_version", np.array("lqm-e001-v0")), None, "schema_version is 'lqm-e001-v0'"),
    "invalid run ID": (_set("run_id", np.array("Run 1")), None, "invalid run ID 'Run 1'"),
    "ID stored as bytes": (_set("run_id", np.array(b"syn-001")), None,
                           "ID field 'run_id' must be a 0-d fixed-width Unicode array"),
    "ID stored as a one-element array": (
        _set("family_id", np.array(["X1"])), None, "ID field 'family_id' must be a 0-d"),
    "wrong file name": (lambda p: None, "wrong.npz", "file name is 'wrong.npz'"),
    "file name of another trajectory": (
        lambda p: None, "X1.2e.syn.Tm.npz", "expected 'X1.2e.syn.Tp.npz'"),
    "non-uniform grid": (_poke("x", 5, 0.2 * (5 - 7.5) + 1e-6), None,
                         "'x' is not uniformly spaced"),
    "decreasing grid": (_set("x", lambda p: p["x"][::-1].copy()), None, "'x' does not increase"),
    "non-uniform time": (_poke("t", 4, 4 * 0.05 + 1e-9), None, "'t' is not uniformly spaced"),
    "time that does not start at zero": (_set("t", lambda p: p["t"] + 0.05), None, "'t' starts at"),
    "object array under an extra key": (
        _set("junk", lambda p: np.array([{"a": 1}, None], dtype=object)), None,
        "key 'junk' cannot be loaded with allow_pickle=False"),
    "object array under an allowed key": (
        _set("E_kin", lambda p: p["E_kin"].astype(object)), None,
        "key 'E_kin' cannot be loaded with allow_pickle=False"),
    "one-electron key set in a two-electron archive": (_drop("P_same"), None,
                                                       "missing key 'P_same'"),
}


@pytest.mark.parametrize("fault", FAULTS)
def test_rejects_each_fault(tmp_path, fault):
    change, name, fragment = FAULTS[fault]
    payload = synthetic.make_trajectory("2e", n_points=16, n_intervals=12)
    reference = validate.audit_archive(save(tmp_path, payload))
    assert reference["ok"], reference["problems"]
    (tmp_path / reference["file"]).unlink()

    change(payload)
    audit = validate.audit_archive(save(tmp_path, payload, name))
    assert audit["ok"] is False
    assert any(fragment in problem for problem in audit["problems"]), audit["problems"]


def test_a_one_electron_archive_may_not_carry_p_same(tmp_path):
    payload = synthetic.make_trajectory("1e")
    payload["P_same"] = np.ones(13)
    audit = validate.audit_archive(save(tmp_path, payload))
    assert not audit["ok"] and any("unexpected key 'P_same'" in p for p in audit["problems"])


def test_a_small_grid_time_error_within_tolerance_passes(tmp_path):
    # The tolerance is schema.GRID_ATOL = 1e-12. A step off by 1e-14 is inside it.
    payload = synthetic.make_trajectory("2e")
    payload["x"] = payload["x"].copy()
    payload["x"][5] += 1e-14
    assert validate.audit_archive(save(tmp_path, payload))["ok"]


def test_files_that_are_not_archives_are_problems_and_never_raise(tmp_path):
    not_a_zip = tmp_path / "X1.2e.syn.Tp.npz"
    not_a_zip.write_bytes(RNG.random(64).tobytes())
    bare_npy = tmp_path / "X1.2e.syn.Z.npz"
    with bare_npy.open("wb") as stream:
        np.save(stream, np.arange(4.0))
    truncated = tmp_path / "X1.2e.syn.Tm.npz"
    good = save(tmp_path, synthetic.make_trajectory("2e", drive_id="B+"))
    truncated.write_bytes(good.read_bytes()[:2000])
    missing = tmp_path / "X1.2e.syn.L.npz"

    for path in (not_a_zip, bare_npy, truncated, missing):
        audit = validate.audit_archive(path)
        assert audit["ok"] is False and audit["problems"], path.name
        assert audit["sector"] is None and audit["n_points"] is None
    assert validate.audit_archive(missing)["sha256"] is None
    assert validate.audit_archive(not_a_zip)["n_bytes"] == 512


def add_second_density(path: Path) -> None:
    """Append a second member named n.npy. NumPy shows one of the two and hides the other."""
    buffer = io.BytesIO()
    np.save(buffer, RNG.random((13, 16)))
    with pytest.warns(UserWarning, match="Duplicate name"):
        with zipfile.ZipFile(path, "a") as archive:
            archive.writestr("n.npy", buffer.getvalue())


def test_a_second_member_of_the_same_name_cannot_hide(tmp_path):
    path = save(tmp_path, synthetic.make_trajectory("2e", n_points=16, n_intervals=12))
    assert validate.audit_archive(path)["ok"]
    add_second_density(path)
    audit = validate.audit_archive(path)
    assert audit["ok"] is False
    assert any("member names occur more than once: ['n.npy']" in p for p in audit["problems"])


def make_run(root: Path, run_id: str = "syn-001") -> Path:
    """Write a synthetic run directory with every kind of file the layout provides for."""
    run = root / run_id
    (run / "trajectories").mkdir(parents=True)
    for sector in ("1e", "2e"):
        for drive in ("Z", "T+"):
            save(run / "trajectories",
                 synthetic.make_trajectory(sector, drive_id=drive, run_id=run_id,
                                           tilt_ha_per_bohr=0.0 if drive == "Z" else 0.05))
    (run / "run.json").write_text(json.dumps({"note": "synthetic"}), encoding="utf-8")
    (run / "manifest.json").write_text("{}", encoding="utf-8")
    (run / "log.txt").write_text("synthetic run\n", encoding="utf-8")

    check = run / "checks" / "independent-density"
    (check / "independent").mkdir(parents=True)
    (check / "outcome.json").write_text(json.dumps({"status": "pass"}), encoding="utf-8")
    (check / "residuals.csv").write_text("case,frame,value\nX1,0,0.0\n", encoding="utf-8")
    payload = synthetic.make_trajectory("2e", run_id=run_id)
    np.savez(check / "independent" / "X1.2e.syn.Tp.npz",
             **{key: payload[key] for key in ("x", "t", "v0", "u", "n")})

    (run / "readout" / "figures").mkdir(parents=True)
    (run / "readout" / "report.md").write_text("# Synthetic readout: D ≤ 10⁻⁶\n",
                                               encoding="utf-8")
    (run / "readout" / "report.pdf").write_bytes(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n1 0 obj\n")
    (run / "readout" / "metrics.json").write_text("{}", encoding="utf-8")
    (run / "readout" / "figures" / "first_moment.png").write_bytes(
        b"\x89PNG\r\n\x1a\n" + bytes(16))
    return run


def test_run_tree_audit_passes_on_a_correct_run_directory(tmp_path):
    run = make_run(tmp_path)
    files = [path for path in run.rglob("*") if path.is_file()]
    audit = validate.audit_run_tree(run)
    assert audit == {"ok": True, "problems": [], "files": 14,
                     "bytes": sum(path.stat().st_size for path in files),
                     "trajectory_archives": 4, "state_files": 0}
    assert len(files) == 14


def _stray_npy(run):
    np.save(run / "trajectories" / "density.npy", RNG.random((13, 16)))


def _pickle(run):
    (run / "checks" / "independent-density" / "cache.pkl").write_bytes(pickle.dumps({"a": 1}))


def _ascii_pickle(run):
    (run / "cache.pickle").write_bytes(pickle.dumps({"a": 1}, protocol=0))


def _unknown_text(run):
    (run / "notes.txt").write_text("a note\n", encoding="utf-8")


def _independent_with(**extra):
    def change(run):
        path = run / "checks" / "independent-density" / "independent" / "X1.2e.syn.Tp.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        path.unlink()
        arrays.update({key: value for key, value in extra.items() if value is not None})
        for key in [key for key, value in extra.items() if value is None]:
            del arrays[key]
        np.savez(path, **arrays)
    return change


def _archive_outside_trajectories(run):
    source = run / "trajectories" / "X1.2e.syn.Tp.npz"
    (run / "checks" / "independent-density" / source.name).write_bytes(source.read_bytes())


def _outcome_at_top_level(run):
    (run / "outcome.json").write_text("{}", encoding="utf-8")


def _archive_in_readout(run):
    source = run / "trajectories" / "X1.2e.syn.Tp.npz"
    (run / "readout" / source.name).write_bytes(source.read_bytes())


def _memory_map(run):
    mapped = np.memmap(run / "trajectories" / "buffer.dat", dtype=np.float64, mode="w+", shape=(8,))
    mapped[:] = RNG.random(8)
    mapped.flush()
    del mapped


def _zero_filled_buffer(run):
    # Zero bytes are valid UTF-8, so only the NUL test tells this from text.
    mapped = np.memmap(run / "trajectories" / "buffer.tmp", dtype=np.float64, mode="w+", shape=(8,))
    mapped.flush()
    del mapped


def _hdf5_stand_in(run):
    (run / "trajectories" / "store.h5").write_bytes(b"\x89HDF\r\n\x1a\n" + bytes(64))


def _numpy_file_called_log(run):
    with (run / "log.txt").open("wb") as stream:
        np.save(stream, RNG.random(4))


def _symbolic_link(run):
    os.symlink(run / "log.txt", run / "readout" / "log-link.txt")


def _archive_with(change, drive="T+"):
    def apply(run):
        payload = synthetic.make_trajectory("2e", drive_id=drive, run_id="syn-001")
        change(payload)
        path = run / "trajectories" / schema.archive_name(str(payload["trajectory_id"]))
        path.unlink()
        np.savez(path, **payload)
    return apply


def _broken_json(run):
    (run / "checks" / "independent-density" / "outcome.json").write_text("{not json", "utf-8")


def _pdf_that_is_not_a_pdf(run):
    (run / "readout" / "report.pdf").write_bytes(RNG.random(32).tobytes())


def _nested_trajectory(run):
    source = run / "trajectories" / "X1.2e.syn.Tp.npz"
    (run / "trajectories" / "old").mkdir()
    (run / "trajectories" / "old" / source.name).write_bytes(source.read_bytes())


# Fault -> (what to do to a correct run directory, fragment of a problem, state files expected).
TREE_FAULTS = {
    "stray .npy": (_stray_npy, "trajectories/density.npy: not part of the run layout", 1),
    "pickle": (_pickle, "cache.pkl: not part of the run layout (pickle content)", 1),
    "ASCII pickle": (_ascii_pickle, "cache.pickle: not part of the run layout", 1),
    "unknown file": (_unknown_text, "notes.txt: not part of the run layout (text content)", 0),
    "real forbidden key in an independent archive": (
        _independent_with(j_link=RNG.random((13, 15))), "unexpected key 'j_link'", 1),
    "complex forbidden key in an independent archive": (
        _independent_with(psi=harmless_complex((4,))), "unexpected key 'psi' (complex128", 1),
    "complex density in an independent archive": (
        _independent_with(n=harmless_complex((13, 16))), "'n' has dtype complex128", 1),
    "float32 in an independent archive": (
        _independent_with(v0=np.zeros(16, dtype=np.float32)), "'v0' has dtype float32", 0),
    "inconsistent shapes in an independent archive": (
        _independent_with(n=RNG.random((12, 16))), "'n' has shape (12, 16), expected (13, 16)", 0),
    "density without its time grid in an independent archive": (
        _independent_with(t=None), "'n' needs ['t'] beside it", 0),
    "square array as the only content of an independent archive": (
        _independent_with(x=None, t=None, v0=None, u=None, n=RNG.random((16, 16))),
        "'n' needs ['x', 't'] beside it", 0),
    "square array under x in an independent archive": (
        _independent_with(t=None, v0=None, u=None, n=None, x=RNG.random((16, 16))),
        "'x' has 2 dimensions, expected 1", 0),
    "archive outside trajectories/": (
        _archive_outside_trajectories, "X1.2e.syn.Tp.npz: not part of the run layout (zip", 1),
    "outcome.json in the wrong folder": (
        _outcome_at_top_level, "outcome.json: not part of the run layout", 0),
    "archive under readout/": (_archive_in_readout, "readout/X1.2e.syn.Tp.npz: not part", 1),
    "archive in a subfolder of trajectories/": (
        _nested_trajectory, "trajectories/old/X1.2e.syn.Tp.npz: not part of the run layout", 1),
    "memory map": (_memory_map, "buffer.dat: not part of the run layout (binary content)", 1),
    "zero-filled buffer": (
        _zero_filled_buffer, "buffer.tmp: not part of the run layout (binary content)", 1),
    "HDF5": (_hdf5_stand_in, "store.h5: not part of the run layout (hdf5 content)", 1),
    "NumPy file under a text name": (
        _numpy_file_called_log, "log.txt: expected text, found npy content", 1),
    "symbolic link": (_symbolic_link, "readout/log-link.txt: symbolic link", 0),
    "trajectory archive with a complex extra key": (
        _archive_with(lambda p: p.update(psi=harmless_complex((4, 4)))),
        "trajectories/X1.2e.syn.Tp.npz: unexpected key 'psi'", 1),
    "trajectory archive with a complex density": (
        _archive_with(lambda p: p.update(n=p["n"].astype(complex))), "'n' has dtype complex128", 1),
    "trajectory archive with an object array": (
        _archive_with(lambda p: p.update(E_kin=p["E_kin"].astype(object))),
        "cannot be loaded with allow_pickle=False", 1),
    "trajectory archive with a NaN": (
        _archive_with(lambda p: p["n"].__setitem__((2, 2), np.nan)), "holds non-finite values", 0),
    "trajectory archive from another run": (
        _archive_with(lambda p: p.update(run_id=np.array("syn-002"))),
        "trajectory archives carry more than one run ID", 0),
    "outcome that is not JSON": (_broken_json, "outcome.json: not valid JSON", 0),
    "PDF that is not a PDF": (
        _pdf_that_is_not_a_pdf, "readout/report.pdf: expected pdf, found binary content", 1),
}


@pytest.mark.parametrize("fault", TREE_FAULTS)
def test_run_tree_audit_fails_on_each_fault(tmp_path, fault):
    change, fragment, state_files = TREE_FAULTS[fault]
    run = make_run(tmp_path)
    assert validate.audit_run_tree(run)["ok"]
    change(run)
    audit = validate.audit_run_tree(run)
    assert audit["ok"] is False
    assert any(fragment in problem for problem in audit["problems"]), audit["problems"]
    assert audit["state_files"] == state_files


def test_state_files_are_counted_one_per_file(tmp_path):
    run = make_run(tmp_path)
    for change in (_stray_npy, _pickle, _memory_map, _unknown_text, _outcome_at_top_level,
                   _archive_with(lambda p: p.update(psi=harmless_complex((4, 4)))),
                   _archive_with(lambda p: p["n"].__setitem__((2, 2), np.nan), drive="Z")):
        change(run)
    audit = validate.audit_run_tree(run)
    # The .npy, the pickle, the memory map and the archive with a complex key. The note, the
    # misplaced outcome and the archive with a NaN are problems that cannot hold a state.
    assert audit["state_files"] == 4
    assert audit["files"] == 14 + 5 and audit["trajectory_archives"] == 2
    assert not audit["ok"]


def test_run_tree_counts_an_archive_with_a_hidden_member_as_a_state_file(tmp_path):
    run = make_run(tmp_path)
    add_second_density(run / "trajectories" / "X1.2e.syn.Tp.npz")
    audit = validate.audit_run_tree(run)
    assert audit["ok"] is False and audit["state_files"] == 1
    assert audit["trajectory_archives"] == 3


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read anything")
def test_what_cannot_be_read_is_reported_and_not_skipped(tmp_path):
    run = make_run(tmp_path)
    sealed_file = run / "log.txt"
    sealed_directory = run / "checks" / "independent-density" / "independent"
    sealed_file.chmod(0o000)
    sealed_directory.chmod(0o000)
    try:
        audit = validate.audit_run_tree(run)
        scratch = validate.audit_scratch_tree(run)
    finally:
        sealed_file.chmod(0o644)
        sealed_directory.chmod(0o755)
    for found in (audit, scratch):
        assert found["ok"] is False and found["state_files"] == 1
        assert any(p.startswith("log.txt: cannot be read") for p in found["problems"])
        assert any(p.startswith("checks/independent-density/independent: directory cannot be "
                                "listed") for p in found["problems"])
    assert validate.audit_run_tree(run)["ok"]


def test_run_tree_audit_of_something_that_is_not_a_directory(tmp_path):
    audit = validate.audit_run_tree(tmp_path / "absent")
    assert audit["ok"] is False and audit["problems"] == ["not a directory"]


def test_no_problem_message_holds_an_absolute_path(tmp_path):
    run = make_run(tmp_path)
    _stray_npy(run)
    _symbolic_link(run)
    problems = validate.audit_run_tree(run)["problems"]
    assert problems and not any(str(tmp_path) in problem for problem in problems)


def make_scratch(root: Path) -> Path:
    scratch = root / "scratch"
    (scratch / "trial").mkdir(parents=True)
    (scratch / "timing.py").write_text("print('timing')\n", encoding="utf-8")
    (scratch / "trial" / "log.txt").write_text("12 intervals\n", encoding="utf-8")
    payload = synthetic.make_trajectory("2e", n_points=16, n_intervals=12)
    np.savez(scratch / "trial" / "reduced.npz", x=payload["x"], n=payload["n"])
    np.save(scratch / "moment.npy", payload["X"])
    # A valid archive whose density happens to be square: 13 frames on 13 points.
    save(scratch / "trial", synthetic.make_trajectory("1e", n_points=13, n_intervals=12))
    (scratch / "figure.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(16))
    return scratch


def test_scratch_audit_lists_reduced_data_without_flags(tmp_path):
    scratch = make_scratch(tmp_path)
    audit = validate.audit_scratch_tree(scratch)
    assert audit["ok"] is True and audit["problems"] == [] and audit["state_files"] == 0
    assert audit["files"] == 6 and audit["trajectory_archives"] == 1
    assert audit["bytes"] == sum(p.stat().st_size for p in scratch.rglob("*") if p.is_file())
    listing = {entry["file"]: entry for entry in audit["listing"]}
    assert sorted(listing) == ["figure.png", "moment.npy", "trial/X1.1e.syn.Tp.npz",
                               "trial/reduced.npz"]
    assert listing["trial/reduced.npz"]["kind"] == "zip"
    assert listing["trial/reduced.npz"]["arrays"] == [
        {"key": "x", "dtype": "float64", "shape": [16]},
        {"key": "n", "dtype": "float64", "shape": [13, 16]}]
    assert listing["moment.npy"]["arrays"] == [{"key": "", "dtype": "float64", "shape": [13]}]
    assert listing["trial/X1.1e.syn.Tp.npz"]["kind"] == "trajectory archive"
    assert {"key": "n", "dtype": "float64", "shape": [13, 13]} in \
        listing["trial/X1.1e.syn.Tp.npz"]["arrays"]
    assert all(entry["flags"] == [] for entry in audit["listing"])


def _complex_npz(scratch):
    np.savez(scratch / "trial" / "amplitudes.npz", a=harmless_complex((5,)), x=np.arange(5.0))


def _square_real_npy(scratch):
    np.save(scratch / "pair.npy", RNG.random((16, 16)))


def _three_dimensional_npy(scratch):
    np.save(scratch / "stack.npy", RNG.random((3, 4, 5)))


def _object_npy(scratch):
    np.save(scratch / "things.npy", np.array([{"a": 1}, None], dtype=object), allow_pickle=True)


def _structured_npy(scratch):
    np.save(scratch / "parts.npy", np.zeros(4, dtype=[("re", "f8"), ("im", "f8")]))


def _scratch_pickle(scratch):
    (scratch / "state.pkl").write_bytes(pickle.dumps({"a": 1}))


def _raw_binary(scratch):
    (scratch / "dump.bin").write_bytes(RNG.random(8).tobytes())


def _zero_filled_raw(scratch):
    (scratch / "buffer").write_bytes(bytes(64))


def _text_called_npy(scratch):
    (scratch / "empty.npy").write_text("not an array\n", encoding="utf-8")


SCRATCH_FAULTS = {
    "complex array": (_complex_npz, "trial/amplitudes.npz: a: complex array (complex128"),
    "square real array": (_square_real_npy, "pair.npy: array: square real array (shape (16, 16))"),
    "real array of three dimensions": (
        _three_dimensional_npy, "stack.npy: array: real array with more than two dimensions"),
    "object array": (_object_npy, "things.npy: array: object array, which NumPy cannot load"),
    "structured array": (_structured_npy, "parts.npy: array: structured array"),
    "pickle": (_scratch_pickle, "state.pkl: pickle or HDF5 container"),
    "raw binary": (_raw_binary, "dump.bin: binary file of unrecognised type"),
    "zero-filled raw binary": (_zero_filled_raw, "buffer: binary file of unrecognised type"),
    "text with a NumPy suffix": (_text_called_npy, "empty.npy: has a NumPy suffix"),
}


@pytest.mark.parametrize("fault", SCRATCH_FAULTS)
def test_scratch_audit_flags_each_fault(tmp_path, fault):
    change, fragment = SCRATCH_FAULTS[fault]
    scratch = make_scratch(tmp_path)
    change(scratch)
    audit = validate.audit_scratch_tree(scratch)
    assert audit["ok"] is False and audit["state_files"] == 1
    assert any(fragment in problem for problem in audit["problems"]), audit["problems"]
    flagged = [entry for entry in audit["listing"] if entry["flags"]]
    assert len(flagged) == 1


def test_scratch_audit_judges_an_archive_under_another_name_from_its_headers(tmp_path):
    # A valid payload under a name that is not a contract name is not a trajectory archive.
    # Its 13 x 13 density is then a square real array like any other.
    scratch = make_scratch(tmp_path)
    (scratch / "trial" / "X1.1e.syn.Tp.npz").rename(scratch / "trial" / "copy.npz")
    audit = validate.audit_scratch_tree(scratch)
    assert audit["trajectory_archives"] == 0 and audit["state_files"] == 1
    assert any("trial/copy.npz: n: square real array (shape (13, 13))" in p
               for p in audit["problems"])


def test_scratch_audit_reports_keys_dtypes_and_shapes_of_a_flagged_file(tmp_path):
    scratch = make_scratch(tmp_path)
    _complex_npz(scratch)
    listing = {entry["file"]: entry for entry in validate.audit_scratch_tree(scratch)["listing"]}
    assert listing["trial/amplitudes.npz"]["arrays"] == [
        {"key": "a", "dtype": "complex128", "shape": [5]},
        {"key": "x", "dtype": "float64", "shape": [5]}]
    assert len(listing["trial/amplitudes.npz"]["flags"]) == 1
