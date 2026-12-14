"""Tests of the E001 generator on the tiny pipeline: what it writes, refuses, survives and resumes."""

import hashlib
import json

import numpy as np
import pytest

import manifest
import recipes
import run
import schema
import solver_idea
import validate


def test_a_complete_run_holds_only_the_planned_layout(tiny_runs):
    run_dir, record = tiny_runs["calibration_dir"], tiny_runs["calibration_record"]
    assert record["status"] == "complete" and len(record["trajectories"]) == 16
    assert record["disk"]["wavefunction_files_written"] == 0
    top = sorted(path.name for path in run_dir.iterdir())
    assert top == ["checks", "log.txt", "manifest.json", "run.json", "trajectories"]
    archives = sorted(path.name for path in (run_dir / "trajectories").iterdir())
    assert len(archives) == 16 and all(name.endswith(".npz") for name in archives)
    tree = validate.audit_run_tree(run_dir)
    assert tree["ok"], tree["problems"]
    assert tree["state_files"] == 0 and tree["trajectory_archives"] == 16


def test_archives_hold_reduced_fields_only(tiny_runs):
    for path in sorted((tiny_runs["pilot_dir"] / "trajectories").glob("*.2e.fine.Bp.npz")):
        with np.load(path, allow_pickle=False) as archive:
            assert tuple(archive.files) == schema.expected_keys("2e")
            n_points = archive["x"].size
            for key in archive.files:
                assert archive[key].dtype.kind in "Uf", key
                # Nothing of configuration-space size: the largest field is (K + 1, G).
                assert archive[key].size <= archive["n"].size, key
            assert archive["n"].shape[1] == n_points == 65


def test_the_manifest_is_deterministic_content_and_matches_the_files(tiny_runs):
    run_dir, record = tiny_runs["calibration_dir"], tiny_runs["calibration_record"]
    data = (run_dir / "manifest.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == record["manifest_sha256"]
    document = manifest.load(run_dir / "manifest.json")
    assert manifest.verify(run_dir, document) == []
    header = document["header"]
    assert header["brief_sha256"] == hashlib.sha256(run.BRIEF.read_bytes()).hexdigest()
    assert header["solver"]["stencil"] == 3 and header["seeds"]["split_seed"] == 20261214
    text = data.decode("utf-8")
    for forbidden in ("wall_s", "started_utc", "peak_rss", "/tmp", "/home"):
        assert forbidden not in text
    rows = {row["trajectory_id"]: row for row in document["trajectories"]}
    assert rows["CAL.2e.nom.T+"]["paired_z_id"] == "CAL.2e.nom.Z"
    assert rows["CAL.2e.nom.Z"]["paired_z_id"] is None and rows["CAL.1e.k40.D+"]["paired_z_id"] is None


def test_timings_and_host_live_in_the_run_record(tiny_runs):
    record = json.loads((tiny_runs["pilot_dir"] / "run.json").read_text(encoding="utf-8"))
    session = record["sessions"][0]
    for key in ("command", "started_utc", "ended_utc", "code_sha", "wall_s", "cpu_s", "peak_rss_mib",
                "platform", "thread_env", "packages"):
        assert key in session, key
    assert record["calibration"]["run_id"] == "cal-t01" and record["partial"] is False
    entry = record["trajectories"]["S1.2e.nom.T+"]
    assert entry["role"] == "pilot" and entry["wall_s"] > 0 and entry["max_norm_error"] < 1e-8
    assert record["disk"]["trajectory_bytes"] == sum(t["n_bytes"] for t in record["trajectories"].values())


def test_an_existing_run_is_never_reused_or_reopened(tiny_runs, tiny_tables):
    with pytest.raises(FileExistsError):
        run.execute("a", tiny_runs["calibration_dir"], allow_dirty=True)
    with pytest.raises(FileExistsError, match="complete"):
        run.execute("a", tiny_runs["calibration_dir"], allow_dirty=True, resume=True)


def test_a_dirty_tree_is_refused_before_anything_is_created(tiny_tables, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "git", lambda *args: " M experiments/E001/run.py"
                        if args[0] == "status" else "0" * 40)
    with pytest.raises(RuntimeError, match="uncommitted"):
        run.execute("a", tmp_path / "cal-x01")
    assert not (tmp_path / "cal-x01").exists()


def test_a_malformed_run_id_is_refused(tiny_tables, tmp_path):
    with pytest.raises(ValueError, match="run ID"):
        run.execute("a", tmp_path / "Cal_001", allow_dirty=True)
    assert not (tmp_path / "Cal_001").exists()


def test_the_pilot_needs_a_passed_calibration(tiny_runs, tiny_tables, tmp_path, copy_run):
    with pytest.raises(ValueError, match="calibration"):
        run.execute("b", tmp_path / "pilot-x01", allow_dirty=True)
    unchecked = copy_run(tiny_runs["calibration_dir"], "cal-unchecked")
    with pytest.raises(RuntimeError, match="no check outcome"):
        run.execute("b", tmp_path / "pilot-x02", calibration_dir=unchecked, allow_dirty=True)
    assert not (tmp_path / "pilot-x01").exists() and not (tmp_path / "pilot-x02").exists()


def test_families_filter_is_parsed_and_checked():
    assert run.parse_families("S1, D1,A1") == ("S1", "D1", "A1")
    assert run.parse_families(None) is None and run.parse_families("") is None
    with pytest.raises(ValueError):
        run.parse_families("S1,Q9")
    with pytest.raises(ValueError):
        run.plan("a", ("S1",))
    assert len(run.plan("b", ("S1", "D1", "A1"))) == 42


def test_an_interrupted_run_keeps_reduced_data_only_and_resumes(tiny_tables, tmp_path, monkeypatch):
    run_dir = tmp_path / "cal-x03"
    real, calls = solver_idea.trajectory, {"n": 0}

    def fails_on_the_sixth(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 6:
            raise RuntimeError("planted interruption")
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_idea, "trajectory", fails_on_the_sixth)
    with pytest.raises(RuntimeError, match="planted interruption"):
        run.execute("a", run_dir, allow_dirty=True)
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert record["status"] == "stopped" and "planted interruption" in record["sessions"][0]["error"]
    assert len(record["trajectories"]) == 5 and not (run_dir / "manifest.json").exists()
    tree = validate.audit_run_tree(run_dir)
    assert tree["state_files"] == 0 and tree["trajectory_archives"] == 5
    assert record["disk"]["wavefunction_files_written"] == 0
    before = {path.name: path.read_bytes() for path in (run_dir / "trajectories").iterdir()}

    monkeypatch.setattr(solver_idea, "trajectory", real)
    resumed = run.execute("a", run_dir, allow_dirty=True, resume=True)
    assert resumed["status"] == "complete" and len(resumed["trajectories"]) == 16
    assert [s["archives_found"] for s in resumed["sessions"]] == [0, 5]
    # Archives written before the interruption are left exactly as they were.
    for name, data in before.items():
        assert (run_dir / "trajectories" / name).read_bytes() == data
    assert manifest.verify(run_dir, manifest.load(run_dir / "manifest.json")) == []


def test_resume_recovers_an_archive_written_just_before_a_crash(tiny_tables, tmp_path, monkeypatch):
    # The process dies after an archive is on disk and before run.json records it.
    run_dir = tmp_path / "cal-x04"
    real, calls = solver_idea.trajectory, {"n": 0}

    def stops_on_the_third(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_idea, "trajectory", stops_on_the_third)
    with pytest.raises(KeyboardInterrupt):
        run.execute("a", run_dir, allow_dirty=True)
    record_path = run_dir / "run.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    forgotten = sorted(record["trajectories"])[0]
    del record["trajectories"][forgotten]
    record_path.write_text(json.dumps(record), encoding="utf-8")

    monkeypatch.setattr(solver_idea, "trajectory", real)
    resumed = run.execute("a", run_dir, allow_dirty=True, resume=True)
    assert resumed["status"] == "complete" and len(resumed["trajectories"]) == 16
    assert resumed["trajectories"][forgotten]["recovered_on_resume"] is True


def test_resume_refuses_a_damaged_archive_and_deletes_nothing(tiny_tables, tmp_path, monkeypatch):
    run_dir = tmp_path / "cal-x05"
    real, calls = solver_idea.trajectory, {"n": 0}

    def stops_on_the_third(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("planted")
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_idea, "trajectory", stops_on_the_third)
    with pytest.raises(RuntimeError):
        run.execute("a", run_dir, allow_dirty=True)
    damaged = sorted((run_dir / "trajectories").iterdir())[0]
    damaged.write_bytes(damaged.read_bytes()[:1000])
    monkeypatch.setattr(solver_idea, "trajectory", real)
    with pytest.raises(RuntimeError, match="fails its audit"):
        run.execute("a", run_dir, allow_dirty=True, resume=True)
    assert damaged.exists() and len(list((run_dir / "trajectories").iterdir())) == 2


def test_a_family_that_fails_admission_is_quarantined_whole(tiny_runs, tiny_tables, tmp_path, monkeypatch):
    import check

    real_build, real_ground, built = solver_idea.build_system, solver_idea.ground_state, {}

    def build(family_id, sector, variant):
        system = real_build(family_id, sector, variant)
        built[id(system)] = (family_id, sector, variant)
        return system

    def ground(system):
        state, record = real_ground(system)
        if built[id(system)] == ("D2", "2e", "nom"):
            record = {**record, "gap_ha": 2e-5, "admitted": False,
                      "reasons": ["gap: planted for the test, 2.000e-05 Ha"]}
        return state, record

    monkeypatch.setattr(solver_idea, "build_system", build)
    monkeypatch.setattr(solver_idea, "ground_state", ground)
    run_dir = tmp_path / "pilot-x06"
    record = run.execute("b", run_dir, calibration_dir=tiny_runs["calibration_dir"],
                         family_filter=("S1", "D2"), allow_dirty=True)
    assert record["status"] == "complete" and record["partial"] is True
    assert list(record["quarantined"]) == ["D2"]
    stored = {schema.parse_trajectory_id(t)[0] for t in record["trajectories"]}
    # Neither sector of the quarantined family is written, although only one failed.
    assert stored == {"S1"} and len(record["trajectories"]) == 14
    assert not list((run_dir / "trajectories").glob("D2.*"))
    document = manifest.load(run_dir / "manifest.json")
    assert list(document["header"]["quarantined"]) == ["D2"]

    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"],
                          family_filter=("S1", "D2"))
    assert outcome["verdict"] == "REVIEW" and outcome["failed_checks"] == ["admission.gap_ha"]
    assert outcome["coverage"]["quarantined_families"] == ["D2"]
    assert len(outcome["coverage"]["quarantined_trajectories"]) == 14
    assert outcome["coverage"]["missing"] == []


def test_a_partial_reproduction_run_is_marked_partial_and_checks(tiny_runs, tiny_tables, tmp_path):
    import check

    run_dir = tmp_path / "pilot-x07"
    record = run.execute("b", run_dir, calibration_dir=tiny_runs["calibration_dir"],
                         family_filter=("S1", "D1", "A1"), allow_dirty=True)
    assert record["partial"] is True and len(record["trajectories"]) == 42
    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"],
                          family_filter=("S1", "D1", "A1"))
    assert outcome["verdict"] == "PASS" and outcome["partial"] is True
    assert outcome["coverage"]["expected"] == 42
    # Checked as if it were the whole pilot, the same run is incomplete.
    whole = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"])
    assert whole["verdict"] == "REVIEW" and len(whole["coverage"]["missing"]) == 204 - 42


def test_output_summary_reports_the_worst_frame():
    x = recipes.grid("nom")
    n = np.full((3, x.size), 2 / (x.size * 0.2))
    n[1] *= 1 + 1e-6
    # A negative point, with what it lost moved to its neighbour so the number is unchanged.
    n[2, 6] += n[2, 5] + 1e-9
    n[2, 5] = -1e-9
    summary = run.output_summary({"n": n, "norm2": np.array([1.0, 1.0, 1 - 4e-7])}, x, "2e")
    assert summary["max_number_error"] == pytest.approx(2e-6, rel=1e-3)
    assert summary["max_norm_error"] == pytest.approx(4e-7, rel=1e-6)
    assert summary["min_density_per_bohr"] == -1e-9
