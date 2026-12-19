"""Tests of the Dataset v2 generator. Training families only: V1S001 and V1D001.

What is pinned here: where iDEA puts the walls on the v2 grid, which drive row iDEA reads for
each interval (captured, and checked step by step against a dense exponential written in the
test), the zero-current admission, the archive contract for every supported step, the run
record and manifest, refusal of a dirty tree, an existing directory and a foreign session,
and resumption that skips archives that verify and stops on one that does not. An audit hook
records every file opened for writing during a run. No validation or test family is solved.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.linalg

import v2_generate
import v2_recipes

import iDEA  # noqa: E402  (after v2_generate, which silences iDEA's progress bar)
import observables  # noqa: E402
import schema  # noqa: E402
import solver_idea  # noqa: E402
import validate  # noqa: E402
import writer  # noqa: E402

SINGLE, DOUBLE = "V1S001", "V1D001"  # both training families
DOUBLE_A, DOUBLE_J = 26, 56  # the draw of V1D001, ordinal 56
H = 0.1


# ---- every file opened for writing, by audit hook

_writes: list[str] | None = None


def _audit(event: str, args: tuple) -> None:
    if _writes is None or event != "open":
        return
    path, mode, flags = args
    # A descriptor was opened by a call already seen, Python's bytecode cache is no state, and
    # the null device keeps nothing (subprocesses that record the environment send output there).
    if isinstance(path, int) or "__pycache__" in str(path) or str(path) == os.devnull:
        return
    if isinstance(mode, str):
        writing = any(letter in mode for letter in "wxa+")
    else:
        writing = isinstance(flags, int) and bool(
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND))
    if writing:
        _writes.append(str(path))


sys.addaudithook(_audit)  # inert while _writes is None; a hook cannot be removed


def run_recording_writes(function, *args, **kwargs):
    global _writes
    _writes = []
    try:
        return function(*args, **kwargs), list(_writes)
    finally:
        _writes = None


# ---- a generated run, shared by the tests that only read it

@pytest.fixture(scope="module")
def single_run(tmp_path_factory):
    """All five trajectories of V1S001 at h = 0.1 a.u., generated once into a temporary root."""
    root = tmp_path_factory.mktemp("v2-runs")
    record, writes = run_recording_writes(v2_generate.execute, "t-v2-001", H, [SINGLE],
                                          out_root=root, allow_dirty=True, command="test")
    yield root / "t-v2-001", record, writes
    shutil.rmtree(root, ignore_errors=True)


def copy_run(run_dir: Path, tmp_path: Path) -> Path:
    target = tmp_path / "copy" / run_dir.name
    shutil.copytree(run_dir, target)
    return target


def read_record(run_dir: Path) -> dict:
    return json.loads((run_dir / "record.json").read_text(encoding="utf-8"))


def write_record(run_dir: Path, record: dict) -> None:
    (run_dir / "record.json").write_text(json.dumps(record), encoding="utf-8")


def dense_hamiltonian(x: np.ndarray, v0: np.ndarray) -> np.ndarray:
    """T + v0 with the three-point kinetic matrix and zero wavefunction one spacing beyond each end."""
    dx = x[1] - x[0]
    return (np.diag(1.0 / dx**2 + v0) + np.diag(np.full(x.size - 1, -0.5 / dx**2), 1)
            + np.diag(np.full(x.size - 1, -0.5 / dx**2), -1))


# ---- the system on the v2 grid

def test_the_system_is_one_electron_on_the_v2_grid_with_the_three_point_stencil():
    system = v2_generate.build_system(SINGLE)
    assert system.electrons == "u" and system.count == 1 and system.stencil == 3
    assert np.array_equal(system.x, v2_recipes.grid())
    assert np.array_equal(system.v_ext, v2_recipes.static_potential(SINGLE))


def test_idea_holds_the_wavefunction_at_zero_at_12_9_bohr():
    """Standing waves vanishing at +-L are exact eigenvectors of iDEA's kinetic matrix only for
    L one spacing beyond the last grid point, which must be 12.9 bohr."""
    system = v2_generate.build_system(SINGLE)
    kinetic = np.asarray(iDEA.methods.non_interacting.kinetic_energy_operator(system))
    x, dx = system.x, system.x[1] - system.x[0]

    def worst_residual(wall: float) -> float:
        worst = 0.0
        for j in (1, 2, 7, 64, 128):
            phi = np.sin(j * np.pi * (x + wall) / (2 * wall))
            energy = (1 - np.cos(j * np.pi * dx / (2 * wall))) / dx**2
            worst = max(worst, np.abs(kinetic @ phi - energy * phi).max())
        return worst

    wall = x[-1] + dx
    assert abs(wall - 12.9) < 1e-12
    assert worst_residual(wall) < 1e-9
    for wrong in (12.7, 13.1):
        assert worst_residual(wrong) > 1e-3


# ---- the ground state and the zero-current check

def test_the_ground_state_is_admitted_and_at_rest():
    _, state, admission = v2_generate.ground_state(DOUBLE)
    assert admission["admitted"], admission["reasons"]
    assert admission["max_initial_current_per_au"] == 0.0  # a real eigenvector carries none
    assert admission["limits"]["max_initial_current_per_au"] == 1e-12
    assert np.isrealobj(np.asarray(state.space))


def test_a_moving_state_fails_the_current_check_and_a_resting_one_passes():
    system, state, admission = v2_generate.ground_state(SINGLE)
    moving = copy.deepcopy(state)
    moving.space = np.asarray(state.space) * np.exp(0.5j * system.x)  # momentum 0.5, same density
    current = v2_generate.initial_current(system, moving)
    assert current is not None and current > 1e-3

    resting = copy.deepcopy(admission)
    v2_generate.add_current_check(resting, v2_generate.initial_current(system, state))
    assert resting["admitted"] and resting["reasons"] == []

    record = copy.deepcopy(admission)
    v2_generate.add_current_check(record, current)
    assert not record["admitted"]
    assert len(record["reasons"]) == 1 and record["reasons"][0].startswith("current:")


# ---- what iDEA is given, and what it computes

def test_idea_reads_interval_k_from_row_k_plus_1_and_never_row_0(monkeypatch):
    system, state, _ = v2_generate.ground_state(DOUBLE)
    captured = {}
    real_propagate = iDEA.methods.interacting.propagate

    def capture(s, initial, v_ptrb, t, *args, **kwargs):
        captured.update(v_ptrb=np.array(v_ptrb), t=np.array(t))
        return real_propagate(s, initial, v_ptrb, t, *args, **kwargs)

    monkeypatch.setattr(iDEA.methods.interacting, "propagate", capture)
    u = v2_recipes.drive_rows(DOUBLE, "D")
    solver_idea.trajectory(system, state, u, H)
    assert captured["v_ptrb"].shape == (101, 128)
    assert not captured["v_ptrb"][0].any()
    assert np.array_equal(captured["v_ptrb"][1:], u)
    assert np.array_equal(captured["t"], v2_recipes.times(H))
    assert captured["t"][1] - captured["t"][0] == H


def test_each_interval_is_one_exact_step_under_its_own_row():
    system, state, _ = v2_generate.ground_state(DOUBLE)
    u = v2_recipes.drive_rows(DOUBLE, "P")
    psi = solver_idea.evolve(system, state, u, H)  # in RAM only
    hamiltonian = dense_hamiltonian(system.x, v2_recipes.static_potential(DOUBLE))

    def step(row: np.ndarray, frame: np.ndarray) -> np.ndarray:
        return scipy.linalg.expm(-1j * H * (hamiltonian + np.diag(row))) @ frame

    for k in (0, DOUBLE_A - 1, DOUBLE_A, DOUBLE_J - 1, DOUBLE_J, 99):
        assert np.abs(psi[k + 1] - step(u[k], psi[k])).max() < 1e-12, k
    # The wrong row at either switch is told apart by many orders of magnitude.
    assert np.abs(psi[DOUBLE_A + 1] - step(u[DOUBLE_A - 1], psi[DOUBLE_A])).max() > 1e-6
    assert np.abs(psi[DOUBLE_J + 1] - step(u[DOUBLE_J - 1], psi[DOUBLE_J])).max() > 1e-6


def test_p_and_d_equal_z_through_frame_a_and_first_differ_at_frame_a_plus_1():
    system, state, _ = v2_generate.ground_state(DOUBLE)
    runs = {drive_id: solver_idea.trajectory(system, state, v2_recipes.drive_rows(DOUBLE, drive_id), H)
            for drive_id in ("Z", "P", "D")}
    for drive_id in ("P", "D"):
        for field in ("n", "j_link"):
            driven, still = runs[drive_id][field], runs["Z"][field]
            assert np.array_equal(driven[:DOUBLE_A + 1], still[:DOUBLE_A + 1]), (drive_id, field)
            assert not np.array_equal(driven[DOUBLE_A + 1], still[DOUBLE_A + 1]), (drive_id, field)


# ---- the archive contract

def fake_reduced(n_intervals: int) -> dict[str, np.ndarray]:
    shapes = schema.expected_shapes("1e", 128, n_intervals)
    names = set(shapes) - {"x", "v0", "t", "u"}
    return {name: np.full(shapes[name], 0.25) for name in names}


@pytest.mark.parametrize("h_au, n_intervals, variant", [(0.1, 100, "v2h100"), (0.05, 200, "v2h050"),
                                                        (0.025, 400, "v2h025")])
def test_a_payload_has_the_schema_shapes_passes_the_writer_and_holds_no_complex_array(
        tmp_path, h_au, n_intervals, variant):
    payload = v2_generate.build_payload(SINGLE, "P", h_au, "t-v2-002", fake_reduced(n_intervals))
    writer.check_payload(payload)
    assert tuple(payload) == schema.expected_keys("1e")
    shapes = schema.expected_shapes("1e", 128, n_intervals)
    for key in shapes:
        assert payload[key].dtype == np.float64 and payload[key].shape == shapes[key], key
    assert str(payload["trajectory_id"][()]) == f"{SINGLE}.1e.{variant}.P"
    assert str(payload["system_id"][()]) == f"{SINGLE}.1e.{variant}"
    assert np.array_equal(payload["u"], v2_recipes.drive_rows(SINGLE, "P", h_au))

    file = writer.write_trajectory(tmp_path, payload)
    assert file["file"] == f"{SINGLE}.1e.{variant}.P.npz" == schema.archive_name(
        f"{SINGLE}.1e.{variant}.P")
    with np.load(tmp_path / file["file"], allow_pickle=False) as archive:
        assert not any(archive[key].dtype.kind == "c" for key in archive.files)
    assert validate.audit_archive(tmp_path / file["file"])["ok"]
    assert validate.audit_scratch_tree(tmp_path)["state_files"] == 0
    assert v2_generate.verify_archive(tmp_path / file["file"], "t-v2-002", SINGLE, "P", h_au) == []


def test_a_payload_refuses_a_state_and_the_writer_creates_no_file(tmp_path):
    reduced = fake_reduced(100)
    with pytest.raises(ValueError, match="unexpected"):
        v2_generate.build_payload(SINGLE, "Z", H, "t-v2-003", {**reduced, "psi": np.zeros(128, complex)})
    with pytest.raises(ValueError, match="missing"):
        v2_generate.build_payload(SINGLE, "Z", H, "t-v2-003",
                                  {k: v for k, v in reduced.items() if k != "j_link"})
    payload = v2_generate.build_payload(SINGLE, "Z", H, "t-v2-003", reduced)
    with pytest.raises(writer.RejectedPayload):
        writer.write_trajectory(tmp_path, {**payload, "psi": np.zeros((101, 128), complex)})
    assert list(tmp_path.iterdir()) == []


def test_the_payload_passes_the_reduction_through_unchanged():
    system, state, _ = v2_generate.ground_state(SINGLE)
    psi = solver_idea.evolve(system, state, v2_recipes.drive_rows(SINGLE, "C"), H)
    reduced = observables.reduce(psi, system.x, "1e")
    payload = v2_generate.build_payload(SINGLE, "C", H, "t-v2-004", reduced)
    for key, value in reduced.items():
        assert np.array_equal(payload[key], value), key
    j = np.imag(np.conj(psi[:, :-1]) * psi[:, 1:]) / (system.x[1] - system.x[0])
    assert np.array_equal(payload["j_link"], j)


# ---- a generated run

def test_a_run_stores_every_drive_with_a_manifest_and_writes_nothing_else(single_run):
    run_dir, record, writes = single_run
    assert record["status"] == "complete" and record["planned_trajectories"] == 5
    assert [entry["drive_id"] for entry in record["manifest"]] == ["Z", "C", "P", "L", "D"]
    files = sorted(path.name for path in (run_dir / "trajectories").iterdir())
    assert files == sorted(f"{SINGLE}.1e.v2h100.{drive}.npz" for drive in "ZCPLD")
    for entry in record["manifest"]:
        content = (run_dir / "trajectories" / entry["file"]).read_bytes()
        assert entry["sha256"] == hashlib.sha256(content).hexdigest()
        assert entry["n_bytes"] == len(content)
        assert (entry["family_id"], entry["split"]) == (SINGLE, "train")
        assert entry["trajectory_id"] == f"{SINGLE}.1e.v2h100.{entry['drive_id']}"
        assert v2_generate.verify_archive(run_dir / "trajectories" / entry["file"], "t-v2-001",
                                          SINGLE, entry["drive_id"], H) == []
    assert sorted(path.name for path in run_dir.iterdir()) == ["log.txt", "record.json",
                                                               "trajectories"]
    assert record["disk"]["ok"] and record["disk"]["wavefunction_files_written"] == 0
    allowed = re.compile(r"(record\.json(\.tmp)?|log\.txt|trajectories/V1S001\.1e\.v2h100\.[ZCPLD]\.npz)")
    for path in writes:
        relative = Path(path).resolve().relative_to(run_dir.resolve()).as_posix()
        assert allowed.fullmatch(relative), relative


def test_the_run_record_names_its_inputs_code_and_environment(single_run):
    run_dir, record, _ = single_run
    assert read_record(run_dir) == json.loads(json.dumps(record))
    assert (record["h_au"], record["variant"], record["n_intervals"]) == (0.1, "v2h100", 100)
    assert record["schema_version"] == "lqm-e001-v1" and record["sector"] == "1e"
    assert record["families_sha256"] == v2_recipes.FAMILY_TABLE_SHA256
    for key, path in (("drives_sha256", v2_recipes.DRIVE_TABLE),
                      ("brief_sha256", Path(v2_recipes.__file__).with_name("brief.md"))):
        assert record[key] == hashlib.sha256(path.read_bytes()).hexdigest()
    session = record["sessions"][0]
    assert session["command"] == "test"
    assert re.fullmatch(r"[0-9a-f]{40}", session["code_sha"])
    for package, key in (("iDEA-latest", "iDEA-latest"), ("numpy", "numpy"), ("scipy", "scipy")):
        assert session["packages"][key] == importlib.metadata.version(package)
    assert set(session["thread_env"]) == {"OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                          "MKL_NUM_THREADS"}
    assert record["solver"]["stencil"] == 3 and record["solver"]["electrons"] == "u"
    system_id = f"{SINGLE}.1e.v2h100"
    assert record["admissions"][system_id]["admitted"]
    assert record["admissions"][system_id]["max_initial_current_per_au"] == 0.0
    assert set(record["timings"]) == {entry["trajectory_id"] for entry in record["manifest"]}


def test_the_stored_trajectories_conserve_charge_and_start_at_rest(single_run):
    run_dir, record, _ = single_run
    for entry in record["manifest"]:
        with np.load(run_dir / "trajectories" / entry["file"], allow_pickle=False) as archive:
            dx = archive["x"][1] - archive["x"][0]
            assert np.abs(dx * archive["n"].sum(axis=1) - 1).max() < 1e-10
            assert np.abs(archive["norm2"] - 1).max() < 1e-10
            assert np.abs(archive["j_link"][0]).max() == 0.0


def test_the_stored_p_and_d_equal_the_stored_z_through_frame_a_and_part_at_a_plus_1(single_run):
    """On the archives the generator wrote, which share one ground state per family."""
    run_dir, _, _ = single_run
    A = v2_recipes.drive_parameters(SINGLE).A
    assert A == 24

    def stored(drive_id: str) -> dict[str, np.ndarray]:
        with np.load(run_dir / "trajectories" / f"{SINGLE}.1e.v2h100.{drive_id}.npz",
                     allow_pickle=False) as archive:
            return {key: archive[key] for key in ("n", "j_link")}

    still = stored("Z")
    for drive_id in ("P", "D"):
        driven = stored(drive_id)
        for field in ("n", "j_link"):
            assert np.array_equal(driven[field][:A + 1], still[field][:A + 1]), (drive_id, field)
            assert not np.array_equal(driven[field][A + 1], still[field][A + 1]), (drive_id, field)
    for drive_id in ("C", "L"):  # driven from the first interval
        assert not np.array_equal(stored(drive_id)["n"][1], still["n"][1])


def test_the_disk_audit_flags_a_state_file_and_anything_outside_the_layout(single_run, tmp_path):
    run_dir = copy_run(single_run[0], tmp_path)
    record = read_record(run_dir)
    assert v2_generate.disk_audit(run_dir, record)["ok"]
    np.save(run_dir / "trajectories" / "psi.npy", np.zeros((101, 128), dtype=np.complex128))
    (run_dir / "notes.txt").write_text("stray\n", encoding="utf-8")
    audit = v2_generate.disk_audit(run_dir, record)
    assert not audit["ok"] and audit["wavefunction_files_written"] == 1
    assert sorted(audit["layout_problems"]) == ["notes.txt: not part of the run layout",
                                                "trajectories/psi.npy: not part of the run layout"]


def test_an_existing_run_directory_is_refused_and_left_unchanged(single_run):
    run_dir, _, _ = single_run
    before = (run_dir / "record.json").read_bytes()
    with pytest.raises(FileExistsError):
        v2_generate.execute("t-v2-001", H, [SINGLE], out_root=run_dir.parent, allow_dirty=True)
    assert (run_dir / "record.json").read_bytes() == before


def test_generation_refuses_a_directory_that_holds_a_preflight(tmp_path):
    (tmp_path / "t-v2-009").mkdir()
    (tmp_path / "t-v2-009" / "preflight.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        v2_generate.execute("t-v2-009", H, [SINGLE], out_root=tmp_path, allow_dirty=True)
    assert [path.name for path in (tmp_path / "t-v2-009").iterdir()] == ["preflight.json"]


def test_generation_refuses_a_drive_table_that_does_not_regenerate(tmp_path, monkeypatch):
    planted = tmp_path / "v2_drives.csv"
    planted.write_bytes(v2_recipes.DRIVE_TABLE.read_bytes().replace(b",0.046,", b",0.047,", 1))
    monkeypatch.setattr(v2_recipes, "DRIVE_TABLE", planted)
    with pytest.raises(RuntimeError, match="does not regenerate"):
        v2_generate.execute("t-v2-010", H, [SINGLE], out_root=tmp_path / "runs", allow_dirty=True)
    assert not (tmp_path / "runs").exists()


def test_resume_skips_archives_that_verify_and_completes_the_rest(single_run, tmp_path,
                                                                 monkeypatch):
    run_dir = copy_run(single_run[0], tmp_path)
    record = read_record(run_dir)
    lost = record["manifest"].pop()  # D: written, then the session died before recording it
    gone = record["manifest"].pop()  # L: never written
    (run_dir / "trajectories" / gone["file"]).unlink()
    record["status"] = "stopped"
    write_record(run_dir, record)

    calls = []
    real = solver_idea.trajectory
    monkeypatch.setattr(solver_idea, "trajectory",
                        lambda *args: calls.append(args) or real(*args))
    resumed = v2_generate.execute("t-v2-001", H, [SINGLE], out_root=run_dir.parent,
                                  resume=True, allow_dirty=True)
    assert len(calls) == 1 and resumed["status"] == "complete"
    entries = {entry["drive_id"]: entry for entry in resumed["manifest"]}
    assert list(entries) == ["Z", "C", "P", "L", "D"]
    assert entries["D"].get("recovered_on_resume") and entries["D"]["sha256"] == lost["sha256"]
    assert len(resumed["sessions"]) == 2 and resumed["sessions"][1]["archives_found"] == 4

    with pytest.raises(FileExistsError, match="complete"):
        v2_generate.execute("t-v2-001", H, [SINGLE], out_root=run_dir.parent, resume=True,
                            allow_dirty=True)


def test_resume_stops_on_an_archive_that_does_not_verify(single_run, tmp_path):
    run_dir = copy_run(single_run[0], tmp_path)
    record = read_record(run_dir)
    record["status"] = "stopped"
    write_record(run_dir, record)
    path = run_dir / "trajectories" / f"{SINGLE}.1e.v2h100.P.npz"
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}

    # The drive shifted by one row: the schema holds, the recipe does not.
    shifted = {**arrays, "u": np.roll(arrays["u"], 1, axis=0)}
    path.unlink()
    with path.open("xb") as handle:
        np.savez(handle, allow_pickle=False, **shifted)
    planted = path.read_bytes()
    with pytest.raises(RuntimeError, match="u differs from the recipe"):
        v2_generate.execute("t-v2-001", H, [SINGLE], out_root=run_dir.parent, resume=True,
                            allow_dirty=True)
    assert path.read_bytes() == planted

    # Charge lost from the density: it matches the recipe but not the manifest's hash.
    path.unlink()
    with path.open("xb") as handle:
        np.savez(handle, allow_pickle=False, **{**arrays, "n": 0.99 * arrays["n"]})
    with pytest.raises(RuntimeError, match="differs from the hash"):
        v2_generate.execute("t-v2-001", H, [SINGLE], out_root=run_dir.parent, resume=True,
                            allow_dirty=True)


def test_resume_stops_on_an_archive_the_run_does_not_plan(single_run, tmp_path):
    run_dir = copy_run(single_run[0], tmp_path)
    record = read_record(run_dir)
    record["status"] = "stopped"
    write_record(run_dir, record)
    foreign = run_dir / "trajectories" / f"{DOUBLE}.1e.v2h100.Z.npz"
    shutil.copy(run_dir / "trajectories" / f"{SINGLE}.1e.v2h100.Z.npz", foreign)
    with pytest.raises(RuntimeError, match="not planned by this run"):
        v2_generate.execute("t-v2-001", H, [SINGLE], out_root=run_dir.parent, resume=True,
                            allow_dirty=True)
    assert foreign.exists()


@pytest.mark.parametrize("key, value", [("h_au", 0.05), ("drives_sha256", "0" * 64),
                                        ("family_filter", [DOUBLE])])
def test_a_different_session_cannot_resume_the_run(single_run, tmp_path, key, value):
    run_dir = copy_run(single_run[0], tmp_path)
    record = read_record(run_dir)
    record.update({key: value, "status": "stopped"})
    write_record(run_dir, record)
    with pytest.raises(RuntimeError, match="Cannot resume"):
        v2_generate.execute("t-v2-001", H, [SINGLE], out_root=run_dir.parent, resume=True,
                            allow_dirty=True)


def test_a_dirty_tree_is_refused_before_anything_is_created(tmp_path, monkeypatch):
    real_git = v2_generate.e001_run.git
    monkeypatch.setattr(v2_generate.e001_run, "git",
                        lambda *args: " M experiments/E003/v2_generate.py"
                        if args[0] == "status" else real_git(*args))
    with pytest.raises(RuntimeError, match="uncommitted"):
        v2_generate.execute("t-v2-005", H, [SINGLE], out_root=tmp_path)
    with pytest.raises(RuntimeError, match="uncommitted"):
        v2_generate.preflight("t-v2-006", [SINGLE], out_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("run_id, h_au, family_ids, error", [
    ("T_bad", H, [SINGLE], "Invalid run ID"),
    ("t-v2-007", 0.2, [SINGLE], "Unsupported time step"),
    ("t-v2-007", H, ["V9S001"], "Not a list of distinct"),
    ("t-v2-007", H, [SINGLE, SINGLE], "Not a list of distinct"),
])
def test_bad_arguments_are_refused_before_anything_is_created(tmp_path, run_id, h_au,
                                                              family_ids, error):
    with pytest.raises(ValueError, match=error):
        v2_generate.execute(run_id, h_au, family_ids, out_root=tmp_path, allow_dirty=True)
    assert list(tmp_path.iterdir()) == []


def test_the_command_line_refuses_a_step_or_resume_with_the_preflight():
    for extra in (["--h", "0.1"], ["--resume"]):
        with pytest.raises(SystemExit):
            v2_generate.main(["--preflight", "--run-id", "t-v2-008", *extra])


# ---- the pre-flight

def test_the_preflight_writes_one_summary_and_refuses_an_existing_directory(tmp_path):
    summary, writes = run_recording_writes(v2_generate.preflight, "t-pre-001", [SINGLE, DOUBLE],
                                           out_root=tmp_path, allow_dirty=True, command="test")
    run_dir = tmp_path / "t-pre-001"
    assert [path.name for path in run_dir.iterdir()] == ["preflight.json"]
    assert [Path(path).name for path in writes] == ["preflight.json"]
    stored = json.loads((run_dir / "preflight.json").read_text(encoding="utf-8"))
    assert stored["systems"] == stored["admitted"] == 2 and stored["ok"]
    assert stored["family_filter"] == [SINGLE, DOUBLE]
    assert stored["smallest_gap"]["family_id"] in (SINGLE, DOUBLE)
    assert stored["closest_pair_across_splits"] is None  # one split, nothing to compare
    assert stored["largest_initial_current_per_au"] == 0.0
    assert stored["families_sha256"] == v2_recipes.FAMILY_TABLE_SHA256
    with pytest.raises(FileExistsError):
        v2_generate.preflight("t-pre-001", [SINGLE], out_root=tmp_path, allow_dirty=True)


def test_the_preflight_summary_finds_the_closest_pair_and_seals_test_families():
    """Synthetic densities under made-up IDs. No real validation or test family is solved."""
    x = v2_recipes.grid()
    dx = x[1] - x[0]

    def density(centre: float) -> np.ndarray:
        n = np.exp(-(x - centre) ** 2)
        return n / (dx * n.sum())

    splits = {"TRA1": "train", "TRA2": "train", "VAL1": "validation", "TST1": "test"}
    centres = {"TRA1": -3.0, "TRA2": 2.0, "VAL1": 0.0, "TST1": 2.05}
    entries = [{"family_id": fid, "system_id": f"{fid}.1e.v2h100", "sector": "1e",
                "split": split, "pilot": False, "file_sha256": fid, "group": f"g:{fid}",
                "x": x, "n0": density(centres[fid])} for fid, split in splits.items()]
    admissions = {fid: {"admitted": True, "reasons": [], "gap_ha": 0.5 + index / 10,
                        "residual_ha": 1e-13, "max_initial_current_per_au": 0.0,
                        "energy_ha": -1.0, "norm2": 1.0}
                  for index, fid in enumerate(splits)}
    summary = v2_generate.summarise(admissions, splits, entries)
    closest = summary["closest_pair_across_splits"]
    assert {closest["a"]["family_id"], closest["b"]["family_id"]} == {"TRA2", "TST1"}
    assert summary["smallest_gap"] == {"family_id": "TRA1", "split": "train", "gap_ha": 0.5}
    assert set(summary["admissions"]["TST1"]) == {"admitted", "reasons", "gap_ha"}
    assert "energy_ha" in summary["admissions"]["VAL1"]
    assert summary["ok"]
