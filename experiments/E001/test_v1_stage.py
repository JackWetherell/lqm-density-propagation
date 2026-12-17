"""Tests of stage v1 on the tiny pipeline: the cases, the shards, the run, its check and its faults."""

from __future__ import annotations

import json

import numpy as np
import pytest

import check
import conftest
import recipes
import run
import solver_idea

FAMILIES = conftest.V1_TINY_FAMILIES


def blocks_of(outcome: dict, comparison_id: str) -> dict:
    return next(record for record in outcome["checks"] if record["id"] == comparison_id)


# ---- the cases

def test_dataset_v1_plans_every_family_sector_and_drive_on_the_production_box():
    cases = recipes.v1_cases()
    assert len(cases) == 240 * 2 * 7 == 3360
    assert {case.variant for case in cases} == {"g408"} and {case.role for case in cases} == {"dataset"}
    assert [case.family_id for case in cases[::14]] == list(recipes.V1_FAMILIES)
    assert [(c.sector, c.drive_id) for c in cases[:14]] == [
        (sector, drive) for sector in ("1e", "2e") for drive in ("Z", "T+", "T-", "B+", "B-", "L", "W")]
    assert recipes.v1_cases(["V1A002", "V1S001"]) == [c for c in cases
                                                      if c.family_id in ("V1S001", "V1A002")]
    with pytest.raises(ValueError, match="Not Dataset v1 families"):
        recipes.v1_cases(["S3"])
    assert run.plan("v1", None) == cases


def test_a_v1_family_with_a_pilot_familys_numbers_gets_the_pilots_arrays(monkeypatch):
    # The new families go through the code the pilot went through: same potential, same drives.
    twin = recipes.FAMILIES["A3"]._replace(family_id="V1X001")
    monkeypatch.setitem(recipes.V1_FAMILIES, "V1X001", twin)
    x = recipes.grid("g408")
    assert np.array_equal(recipes.static_potential("V1X001", x), recipes.static_potential("A3", x))
    for drive in recipes.V1_DRIVES:
        assert np.array_equal(recipes.drive("V1X001", drive, "g408"), recipes.drive("A3", drive, "g408"))


def test_every_switch_of_dataset_v1_falls_on_a_fourth_sample():
    for family_id in recipes.V1_FAMILIES:
        for drive in ("B+", "L", "W"):
            terms = recipes.recipe(recipes.Case(family_id, "1e", "g408", drive, "dataset"))["drive"]["terms"]
            for term in terms:
                first, last = term["active_rows"]
                assert first % 4 == 0 and (last + 1) % 4 == 0, (family_id, drive, term)


def test_shards_are_disjoint_and_hold_every_family():
    everything = list(recipes.V1_FAMILIES)
    first, second = run.shard_families("v1", None, "0/2"), run.shard_families("v1", None, "1/2")
    assert list(first) == everything[0::2] and list(second) == everything[1::2]
    assert len(first) == len(second) == 120
    for shard in (first, second):
        classes = [recipes.V1_FAMILIES[family].cls for family in shard]
        assert {cls: classes.count(cls) for cls in recipes.V1_CLASSES} == {
            cls: 40 for cls in recipes.V1_CLASSES}
    thirds = [run.shard_families("v1", None, f"{index}/3") for index in range(3)]
    assert sorted(family for shard in thirds for family in shard) == sorted(everything)
    chosen = ("V1S002", "V1S001", "V1D001")
    assert run.shard_families("v1", chosen, "0/2") == ("V1S001", "V1D001")
    assert run.shard_families("v1", chosen, "1/2") == ("V1S002",)


@pytest.mark.parametrize("stage, text, message", [
    ("v1", "2/2", "less than N"), ("v1", "-1/2", "less than N"), ("v1", "half", "Not a shard"),
    ("v1", "0/2/3", "Not a shard"), ("b", "0/2", "stage v1 only"),
])
def test_a_malformed_shard_is_refused(stage, text, message):
    with pytest.raises(ValueError, match=message):
        run.shard_families(stage, None, text)


def test_an_empty_shard_is_refused():
    with pytest.raises(ValueError, match="is empty"):
        run.shard_families("v1", ("V1S001",), "1/2")


# ---- a run and its check

def test_the_tiny_run_stores_every_case_and_passes_its_check(tiny_v1):
    record, outcome = tiny_v1["record"], tiny_v1["outcome"]
    assert record["status"] == "complete" and len(record["trajectories"]) == 3 * 14
    assert record["quarantined"] == {} and record["disk"]["wavefunction_files_written"] == 0
    assert {entry["role"] for entry in record["trajectories"].values()} == {"dataset"}
    assert outcome["verdict"] == "PASS", outcome["failed_checks"]
    assert outcome["coverage"]["present"] == outcome["coverage"]["expected"] == 42
    assert outcome["coverage"]["missing"] == [] and outcome["coverage"]["unexpected"] == []


def test_the_manifest_names_the_table_and_the_protocol(tiny_v1):
    document = json.loads((tiny_v1["run_dir"] / "manifest.json").read_text(encoding="utf-8"))
    header = document["header"]
    assert header["stage"] == "v1"
    assert header["families_sha256"] == tiny_v1["record"]["families_sha256"]
    assert header["families_sha256"] == run.sha256_file(tiny_v1["root"] / "v1_families.csv")
    assert header["protocol_sha256"] == run.sha256_file(run.V1_PROTOCOL)
    assert {row["role"] for row in document["trajectories"]} == {"dataset"}
    assert {row["variant"] for row in document["trajectories"]} == {"g408"}


def test_the_check_makes_every_comparison_of_the_protocol(tiny_v1):
    outcome = tiny_v1["outcome"]
    ids = {record["id"] for record in outcome["checks"]}
    assert {"storage.state_files", "storage.problems", "storage.manifest", "v1.table",
            "admission.admitted", "admission.gap_ha", "output.number", "output.norm",
            "output.min_density", "input.x", "input.t", "input.v0", "input.u", "stationarity",
            "reflection", "branch.drive_before_q", "branch.drive_at_q",
            "branch.density_through_q", "dataset.leaks", "provenance.revisions",
            "coverage.missing", "coverage.unexpected"} <= ids
    assert all(record["status"] == "PASS" for record in outcome["checks"] if record["mandatory"])
    # One undriven run per system, one reflection per sector of the symmetric family, and a
    # branch comparison for each sign in every system.
    assert blocks_of(outcome, "stationarity")["cases"] == 6
    assert blocks_of(outcome, "reflection")["cases"] == 2
    assert blocks_of(outcome, "branch.density_through_q")["cases"] == 12
    assert blocks_of(outcome, "input.u")["cases"] == 42
    assert set(outcome["dataset"]["splits"]) == set(FAMILIES)
    assert len(outcome["reach"]) == 42
    for summary in outcome["reach"].values():
        assert 0 <= summary["final_outside_window"] <= summary["max_outside_window"] < 1


def test_the_stored_drives_are_the_tables(tiny_v1, tiny_v1_tables):
    run_ = check.load_run(tiny_v1["run_dir"])
    table = check.v1_table()
    for family in FAMILIES:
        row = table[family]
        stored = run_.trajectory(check.tid(family, "2e", "g408", "B+"))
        active = np.flatnonzero(np.abs(stored["u"]).max(axis=1) > 0)
        assert active.tolist() == [*range(row["m"]), *range(row["q"], row["q"] + row["m"])]
        x = stored["x"]
        assert np.allclose(stored["u"][0], row["tilt"] * x, atol=1e-14)
        assert np.allclose(stored["u"][row["q"]], -row["tilt"] * x, atol=1e-14)


# ---- faults the check must catch

def recheck(run_dir, **kwargs) -> dict:
    return check.check("v1", run_dir, **kwargs)


def test_a_changed_table_fails_the_check(tiny_v1, tiny_v1_tables, copy_run):
    copy = copy_run(tiny_v1["run_dir"], "v1-t01")
    text = tiny_v1_tables.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("V1D001"))
    cells = row.split(",")
    cells[8] = f"{float(cells[8]) + 0.001:.3f}"
    tiny_v1_tables.write_text(text.replace(row, ",".join(cells)), encoding="utf-8")
    outcome = recheck(copy)
    assert outcome["verdict"] == "REVIEW"
    assert {"v1.table", "input.u"} <= set(outcome["failed_checks"])
    worst = blocks_of(outcome, "input.u")["worst"]
    assert worst["case"].startswith("V1D001")


@pytest.mark.parametrize("field, change, failed", [
    ("n", lambda n: n * 1.001, "output.number"),
    ("v0", lambda v0: v0 * 1.01, "input.v0"),
    ("u", lambda u: np.roll(u, 1, axis=0), "input.u"),
    ("norm2", lambda norm2: norm2 - 1e-6, "output.norm"),
])
def test_a_changed_archive_fails_the_check(tiny_v1, tiny_v1_tables, copy_run, rewrite_archive,
                                           field, change, failed):
    copy = copy_run(tiny_v1["run_dir"], "v1-t01")

    def edit(fields: dict) -> None:
        fields[field] = change(fields[field])

    rewrite_archive(copy, "V1A002.2e.g408.T+", edit)
    outcome = recheck(copy)
    assert outcome["verdict"] == "REVIEW" and failed in outcome["failed_checks"]


def test_a_moving_undriven_density_fails_stationarity(tiny_v1, tiny_v1_tables, copy_run,
                                                      rewrite_archive):
    copy = copy_run(tiny_v1["run_dir"], "v1-t01")
    donor = check.load_run(tiny_v1["run_dir"]).trajectory("V1S001.2e.g408.T+")["n"]
    rewrite_archive(copy, "V1S001.2e.g408.Z", lambda fields: fields.update(n=donor.copy()))
    outcome = recheck(copy)
    assert "stationarity" in outcome["failed_checks"]


def test_a_branch_that_leaves_its_tilt_early_fails(tiny_v1, tiny_v1_tables, copy_run,
                                                   rewrite_archive):
    copy = copy_run(tiny_v1["run_dir"], "v1-t01")
    q = check.v1_table()["V1S001"]["q"]

    def edit(fields: dict) -> None:
        fields["n"][q] = fields["n"][q + 2]

    rewrite_archive(copy, "V1S001.1e.g408.B-", edit)
    outcome = recheck(copy)
    assert "branch.density_through_q" in outcome["failed_checks"]


def test_a_reflection_that_does_not_hold_fails(tiny_v1, tiny_v1_tables, copy_run, rewrite_archive):
    copy = copy_run(tiny_v1["run_dir"], "v1-t01")
    donor = check.load_run(tiny_v1["run_dir"]).trajectory("V1D001.2e.g408.T+")["n"]
    rewrite_archive(copy, "V1D001.2e.g408.T-", lambda fields: fields.update(n=donor.copy()))
    outcome = recheck(copy)
    assert "reflection" in outcome["failed_checks"]


def test_a_missing_or_unplanned_trajectory_fails_coverage(tiny_v1, tiny_v1_tables, copy_run):
    copy = copy_run(tiny_v1["run_dir"], "v1-t01")  # a check is added to the run it reads
    # A run checked as a shard it was not generated as holds trajectories the shard does not plan.
    outcome = recheck(copy, family_filter=("V1S001",))
    assert "coverage.unexpected" in outcome["failed_checks"]
    (copy / "trajectories" / "V1A002.2e.g408.W.npz").unlink()
    outcome = recheck(copy)
    assert outcome["coverage"]["missing"] == ["V1A002.2e.g408.W"]
    assert "coverage.missing" in outcome["failed_checks"]


def test_a_family_in_two_splits_is_a_leak(tiny_v1, tiny_v1_tables, copy_run, rewrite_archive):
    # The same system stored under a second family ID that the table puts in another split.
    text = tiny_v1_tables.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("V1D001"))
    assert row.endswith(",train")
    twin = row.replace("V1D001", "V1D099")[: -len("train")] + "test"
    tiny_v1_tables.write_text(text + twin + "\n", encoding="utf-8")
    report = check.v1_dataset_blocks(check.load_run(tiny_v1["run_dir"]), check.v1_table(),
                                     ["V1D001"])[1]["leak_report"]
    assert report["ok"]
    run_ = check.load_run(tiny_v1["run_dir"])
    archives = dict(run_.archives)
    for sector in ("1e", "2e"):
        archives[f"V1D099.{sector}.g408.Z"] = archives[f"V1D001.{sector}.g408.Z"]
    doubled = run_._replace(archives=archives)
    result, audit = check.v1_dataset_blocks(doubled, check.v1_table(), ["V1D001", "V1D099"])
    assert not audit["leak_report"]["ok"]
    assert next(block for block in result if block.comparison_id == "dataset.leaks").values[0] > 0


# ---- interruption, quarantine

def test_an_interrupted_shard_resumes_and_passes(tiny_v1_tables, tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "v1-t02"
    shard = run.shard_families("v1", None, "0/2")
    assert shard == ("V1S001", "V1A002")
    real, calls = solver_idea.trajectory, []

    def stops_on_the_tenth(*args, **kwargs):
        calls.append(1)
        if len(calls) == 10:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_idea, "trajectory", stops_on_the_tenth)
    with pytest.raises(KeyboardInterrupt):
        run.execute("v1", run_dir, family_filter=shard, allow_dirty=True)
    stopped = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert stopped["status"] == "stopped" and len(stopped["trajectories"]) == 9
    assert not (run_dir / "manifest.json").exists()
    assert stopped["disk"]["wavefunction_files_written"] == 0

    monkeypatch.setattr(solver_idea, "trajectory", real)
    with pytest.raises(RuntimeError, match="family filter"):
        run.execute("v1", run_dir, family_filter=run.shard_families("v1", None, "1/2"),
                    allow_dirty=True, resume=True)
    resumed = run.execute("v1", run_dir, family_filter=shard, allow_dirty=True, resume=True)
    assert resumed["status"] == "complete" and len(resumed["trajectories"]) == 28
    assert [session["archives_found"] for session in resumed["sessions"]] == [0, 9]
    assert resumed["partial"] is True and resumed["family_filter"] == list(shard)
    outcome = check.check("v1", run_dir, family_filter=shard)
    assert outcome["verdict"] == "PASS", outcome["failed_checks"]
    assert outcome["coverage"]["expected"] == 28


def test_a_sector_that_fails_admission_leaves_the_other_sector_stored(tiny_v1_tables, tmp_path,
                                                                     monkeypatch):
    # Dataset v1 is generated sector by sector, so a failed admission costs only its own sector.
    real = solver_idea.ground_state

    def ground(system):
        state, admission = real(system)
        if system.electrons == "ud" and np.allclose(
                system.v_ext, recipes.static_potential("V1D001", system.x)):
            admission = {**admission, "admitted": False, "reasons": ["planted rejection"]}
        return state, admission

    monkeypatch.setattr(solver_idea, "ground_state", ground)
    run_dir = tmp_path / "runs" / "v1-t03"
    record = run.execute("v1", run_dir, allow_dirty=True)
    assert record["status"] == "complete" and record["quarantined"] == {}
    assert len(record["trajectories"]) == 35
    assert sorted(record["not_admitted"]) == sorted(
        f"V1D001.2e.g408.{drive}" for drive in recipes.V1_DRIVES)
    assert sum(name.startswith("V1D001.1e") for name in record["trajectories"]) == 7
    assert not any(name.startswith("V1D001.2e") for name in record["trajectories"])
    outcome = check.check("v1", run_dir)
    assert outcome["verdict"] == "REVIEW" and "admission.admitted" in outcome["failed_checks"]
    assert sorted(outcome["coverage"]["missing"]) == sorted(record["not_admitted"])
    assert blocks_of(outcome, "admission.admitted")["worst"]["case"] == "V1D001.2e.g408"
