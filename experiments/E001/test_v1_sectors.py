"""Tests of the phased generation of Dataset v1: sector selection, pairing and the index."""

from __future__ import annotations

import json

import numpy as np
import pytest

import check
import compare_runs
import conftest
import recipes
import run
import solver_idea
import v1_index
import v1_preflight
import v1_sampling

FAMILIES = conftest.V1_TINY_FAMILIES


# ---- the plan

def test_a_sector_is_planned_the_same_alone_or_with_the_other():
    both = recipes.v1_cases()
    one, two = recipes.v1_cases(sectors=["1e"]), recipes.v1_cases(sectors=("2e",))
    assert len(one) == len(two) == 240 * 7 == 1680
    assert one == [case for case in both if case.sector == "1e"]
    assert two == [case for case in both if case.sector == "2e"]
    assert recipes.v1_cases(sectors=("2e", "1e")) == both
    assert {case.variant for case in one} == {"g408"} and {case.role for case in one} == {"dataset"}
    assert run.plan("v1", ("V1A002",), ("1e",)) == recipes.v1_cases(["V1A002"], ["1e"])


@pytest.mark.parametrize("sectors", [[], ["3e"], ["1e", "1e"], ["1e", "x"]])
def test_a_bad_selection_of_sectors_is_refused(sectors):
    with pytest.raises(ValueError, match="Not a selection of sectors"):
        recipes.v1_sectors(sectors)


def test_sectors_are_parsed_from_the_command_line():
    assert run.parse_sectors(None) is None and run.parse_sectors("") is None
    assert run.parse_sectors("1e") == ("1e",) and run.parse_sectors("2e, 1e") == ("1e", "2e")
    with pytest.raises(ValueError):
        run.parse_sectors("1e,1e")
    with pytest.raises(ValueError, match="stage v1 only"):
        run.plan("b", None, ("1e",))


def test_the_split_belongs_to_the_family_and_not_to_the_sector():
    rows, split_of = v1_sampling.read_table(recipes.V1_TABLE)
    assert set(split_of) == {row.family_id for row in rows} == set(recipes.V1_FAMILIES)
    table = check.v1_table()
    for sector in recipes.SECTORS:
        for case in recipes.v1_cases(sectors=[sector])[::7]:
            assert table[case.family_id]["split"] == split_of[case.family_id]


# ---- one phase

def test_the_one_electron_phase_holds_one_sector_and_says_so(tiny_v1_phased):
    phase = tiny_v1_phased["1e"]
    record, outcome = phase["record"], phase["outcome"]
    assert record["status"] == "complete" and record["sectors"] == ["1e"]
    assert record["partial"] is False and record["family_filter"] is None
    assert len(record["trajectories"]) == 3 * 7
    assert all(".1e." in name for name in record["trajectories"])
    assert sorted(record["admissions"]) == sorted(f"{family}.1e.g408" for family in FAMILIES)
    document = json.loads((phase["run_dir"] / "manifest.json").read_text(encoding="utf-8"))
    assert document["header"]["sectors"] == ["1e"]
    assert {row["sector"] for row in document["trajectories"]} == {"1e"}
    assert outcome["verdict"] == "PASS", outcome["failed_checks"]
    assert outcome["sectors"] == ["1e"] and outcome["coverage"]["expected"] == 21
    ids = {item["id"] for item in outcome["checks"]}
    assert {"v1.sectors", "stationarity", "reflection", "branch.density_through_q",
            "dataset.leaks", "v1.independent_cases"} <= ids
    assert "admission.exchange_asymmetry" not in ids  # a two-electron check


def test_the_two_electron_phase_adds_the_other_sector_without_the_first(tiny_v1_phased):
    one, two = tiny_v1_phased["1e"], tiny_v1_phased["2e"]
    assert two["record"]["sectors"] == ["2e"] and len(two["record"]["trajectories"]) == 21
    assert two["outcome"]["verdict"] == "PASS", two["outcome"]["failed_checks"]
    assert not set(one["record"]["trajectories"]) & set(two["record"]["trajectories"])
    # Nothing of the first phase was touched by the second.
    for entry in one["record"]["trajectories"].values():
        assert run.sha256_file(one["run_dir"] / "trajectories" / entry["file"]) == entry["sha256"]


def test_a_phase_checked_for_other_sectors_fails(tiny_v1_phased, tiny_v1_tables, copy_run):
    copy = copy_run(tiny_v1_phased["1e"]["run_dir"], "v1-t1e")  # a check is added to the run it reads
    # Asked for no sectors, the check takes those the run declares, so that a check made
    # without the option cannot withdraw a run's evidence (found by the reviewer).
    outcome = check.check("v1", copy)
    assert outcome["verdict"] == "PASS" and outcome["sectors"] == ["1e"]
    outcome = check.check("v1", copy, sectors=("1e", "2e"))
    assert outcome["verdict"] == "REVIEW"
    assert {"v1.sectors", "coverage.missing"} <= set(outcome["failed_checks"])
    outcome = check.check("v1", copy, sectors=("2e",))
    assert {"v1.sectors", "coverage.missing", "coverage.unexpected"} <= set(outcome["failed_checks"])


def test_both_sectors_together_match_the_two_phases(tiny_v1, tiny_v1_phased):
    # The one-electron trajectories are the same numbers whether generated alone or not.
    together = check.load_run(tiny_v1["run_dir"])
    alone = check.load_run(tiny_v1_phased["1e"]["run_dir"])
    for trajectory_id in alone.archives:
        first, second = together.trajectory(trajectory_id), alone.trajectory(trajectory_id)
        assert np.array_equal(first["u"], second["u"]) and np.array_equal(first["v0"], second["v0"])
        assert np.abs(first["n"] - second["n"]).max() < 1e-10


def test_resume_keeps_the_sectors_of_the_first_session(tiny_v1_tables, tmp_path, monkeypatch):
    run_dir = tmp_path / "runs" / "v1-t04"
    real, calls = solver_idea.trajectory, []

    def stops(*args, **kwargs):
        calls.append(1)
        if len(calls) == 5:
            raise RuntimeError("planted interruption")
        return real(*args, **kwargs)

    monkeypatch.setattr(solver_idea, "trajectory", stops)
    with pytest.raises(RuntimeError, match="planted interruption"):
        run.execute("v1", run_dir, sectors=("1e",), allow_dirty=True)
    monkeypatch.setattr(solver_idea, "trajectory", real)
    for other in (None, ("2e",), ("1e", "2e")):
        with pytest.raises(RuntimeError, match="sectors"):
            run.execute("v1", run_dir, sectors=other, allow_dirty=True, resume=True)
    resumed = run.execute("v1", run_dir, sectors=("1e",), allow_dirty=True, resume=True)
    assert resumed["status"] == "complete" and len(resumed["trajectories"]) == 21
    assert [session["archives_found"] for session in resumed["sessions"]] == [0, 4]
    assert check.check("v1", run_dir, sectors=("1e",))["verdict"] == "PASS"


def test_two_runs_of_a_phase_are_compared_on_that_phase(tiny_v1_phased, tiny_v1_tables, tmp_path):
    again = tmp_path / "runs" / "v1-t1e-again"
    run.execute("v1", again, sectors=("1e",), allow_dirty=True)
    record = json.loads((again / "run.json").read_text(encoding="utf-8"))
    assert compare_runs.planned_ids(record) == check.v1_ids(None, ("1e",))
    assert check.check("v1", again, sectors=("1e",))["verdict"] == "PASS"
    result = compare_runs.compare(tiny_v1_phased["1e"]["run_dir"], again)
    assert result["ok"], result["problems"]
    assert len(result["trajectories"]) == 21
    assert max(entry["max_d"] for entry in result["trajectories"].values()) < 1e-9


# ---- the pre-flight

def test_the_preflight_takes_a_sector(tiny_v1_tables):
    _, split_of = v1_sampling.read_table(tiny_v1_tables)
    admissions, entries = v1_preflight.survey(FAMILIES, split_of, sectors=("1e",))
    assert sorted(admissions) == sorted(f"{family}.1e.g408" for family in FAMILIES)
    assert {entry["sector"] for entry in entries} == {"1e"}
    assert v1_preflight.summarise(admissions, entries)["leaks"]["ok"]


# ---- the index

def test_the_index_of_one_phase_names_what_is_stored_and_what_is_not(tiny_v1_phased,
                                                                     tiny_v1_tables):
    index = v1_index.build([tiny_v1_phased["1e"]["run_dir"]])
    assert index["index_version"] == "lqm-e001-v1-index-1"
    assert index["counts"]["trajectories"] == 21 and index["counts"]["families"] == 3
    assert [item["sectors"] for item in index["runs"]] == [["1e"]]
    assert index["pairing"]["both_sectors_stored"] == 0
    assert index["pairing"]["by_sector"]["1e"]["stored"] == 3
    assert index["pairing"]["by_sector"]["2e"]["not generated"] == 3
    assert index["pairing"]["incomplete_pairings"] == []
    table = check.v1_table()
    for family_id, family in index["families"].items():
        assert family["split"] == table[family_id]["split"] and not family["paired"]
        assert family["sectors"]["1e"] == {"status": "stored", "run_id": "v1-t1e", "trajectories": 7}
        assert family["sectors"]["2e"] == {"status": "not generated"}
    for entry in index["trajectories"]:
        assert entry["split"] == table[entry["family_id"]]["split"] and entry["run_id"] == "v1-t1e"
    assert "/" not in json.dumps(index["trajectories"])  # file names only, no paths


def test_the_index_joins_the_phases_and_each_family_keeps_one_split(tiny_v1_phased,
                                                                    tiny_v1_tables):
    dirs = [tiny_v1_phased["2e"]["run_dir"], tiny_v1_phased["1e"]["run_dir"]]
    index = v1_index.build(dirs)
    assert index == v1_index.build(dirs[::-1])  # whatever order the runs are named in
    assert index["counts"]["trajectories"] == 42 and index["pairing"]["both_sectors_stored"] == 3
    assert [item["run_id"] for item in index["runs"]] == ["v1-t1e", "v1-t2e"]
    for family_id in FAMILIES:
        splits = {entry["split"] for entry in index["trajectories"]
                  if entry["family_id"] == family_id}
        assert len(splits) == 1 and index["families"][family_id]["paired"]
    by_split = index["counts"]["trajectories_by_sector_and_split"]
    assert by_split["1e"] == by_split["2e"]
    one = v1_index.build([tiny_v1_phased["1e"]["run_dir"]])
    kept = [entry for entry in index["trajectories"] if entry["sector"] == "1e"]
    assert kept == one["trajectories"]  # adding a phase changes no entry of the first
    assert v1_index.text(index).endswith("\n") and json.loads(v1_index.text(index)) == index


def test_a_two_electron_system_that_fails_admission_is_an_incomplete_pairing(
        tiny_v1_phased, tiny_v1_tables, tmp_path, monkeypatch):
    real = solver_idea.ground_state

    def ground(system):
        state, admission = real(system)
        if np.allclose(system.v_ext, recipes.static_potential("V1D001", system.x)):
            admission = {**admission, "admitted": False, "reasons": ["planted rejection"]}
        return state, admission

    monkeypatch.setattr(solver_idea, "ground_state", ground)
    run_dir = tmp_path / "runs" / "v1-t2e-b"
    record = run.execute("v1", run_dir, sectors=("2e",), allow_dirty=True)
    assert len(record["trajectories"]) == 14 and len(record["not_admitted"]) == 7
    # Its check is a REVIEW, so the index refuses the run until a person has accepted it.
    assert check.check("v1", run_dir, sectors=("2e",))["verdict"] == "REVIEW"
    with pytest.raises(ValueError, match="no current passed check"):
        v1_index.build([tiny_v1_phased["1e"]["run_dir"], run_dir])
    monkeypatch.setattr(v1_index.evidence, "accepted_check",
                        lambda run_dir, stage: {"check_id": "accepted-by-hand"})
    index = v1_index.build([tiny_v1_phased["1e"]["run_dir"], run_dir])
    assert index["pairing"]["incomplete_pairings"] == ["V1D001"]
    family = index["families"]["V1D001"]
    assert family["sectors"]["1e"]["status"] == "stored" and family["sectors"]["1e"]["trajectories"] == 7
    assert family["sectors"]["2e"] == {"status": "not admitted", "run_id": "v1-t2e-b", "trajectories": 0}
    assert not family["paired"] and index["pairing"]["both_sectors_stored"] == 2
    assert sum(entry["family_id"] == "V1D001" for entry in index["trajectories"]) == 7


def test_the_index_refuses_what_it_cannot_vouch_for(tiny_v1, tiny_v1_phased, tiny_v1_tables,
                                                    copy_run, tmp_path):
    one = tiny_v1_phased["1e"]["run_dir"]
    with pytest.raises(ValueError, match="planned by both|stored in both"):
        v1_index.build([one, tiny_v1["run_dir"]])  # the same sector in two runs
    with pytest.raises(ValueError, match="no current passed check"):
        v1_index.build([copy_run(one, "v1-t1e")])  # a copy without its check
    text = tiny_v1_tables.read_text(encoding="utf-8")
    tiny_v1_tables.write_text(text.replace(",0.023,", ",0.024,", 1), encoding="utf-8")
    assert text != tiny_v1_tables.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="another family table"):
        v1_index.build([one])


def test_the_index_is_written_once(tiny_v1_phased, tiny_v1_tables, tmp_path, capsys):
    out = tmp_path / "index.json"
    assert v1_index.main([str(tiny_v1_phased["1e"]["run_dir"]), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["counts"]["trajectories"] == 21
    with pytest.raises(FileExistsError):
        v1_index.main([str(tiny_v1_phased["1e"]["run_dir"]), "--out", str(out)])


# ---- the reviewer's route and its two relations in the check

def test_every_one_electron_trajectory_is_compared_with_the_independent_route(tiny_v1_phased):
    outcome = tiny_v1_phased["1e"]["outcome"]
    checks = {item["id"]: item for item in outcome["checks"]}
    assert checks["v1.independent"]["cases"] == 21 and checks["v1.independent"]["status"] == "PASS"
    assert checks["v1.independent"]["worst"]["value"] < 1e-10
    assert outcome["independent_frozen"] == 21 and len(outcome["independent_cases"]) == 21
    assert checks["v1.independent_cases"]["worst"]["value"] == 21
    assert checks["v1.sum_rule"]["cases"] == 3 * 4 and not checks["v1.sum_rule"]["mandatory"]
    assert checks["v1.sum_rule"]["worst"]["value"] < 1e-2
    assert checks["reflection.reversal"]["cases"] == 1
    # The two-electron phase has no independent route of its own, and says so by comparing none.
    two = {item["id"]: item for item in tiny_v1_phased["2e"]["outcome"]["checks"]}
    assert "v1.independent" not in two and "v1.sum_rule" not in two
    assert tiny_v1_phased["2e"]["outcome"]["independent_frozen"] == 0


def test_a_drive_applied_one_interval_late_is_caught_by_the_route_alone(
        tiny_v1_phased, tiny_v1_tables, copy_run, rewrite_archive):
    # Stored drive right, density delayed by one sample: number, inputs and stationarity pass.
    copy = copy_run(tiny_v1_phased["1e"]["run_dir"], "v1-t1e")

    def delay(fields: dict) -> None:
        for name in ("n", "X", "X2", "N_left"):
            fields[name] = np.concatenate([fields[name][:1], fields[name][:-1]])

    rewrite_archive(copy, "V1S001.1e.g408.T+", delay)
    outcome = check.check("v1", copy, sectors=("1e",))
    # The edited bytes no longer match the manifest, and the branch B+ no longer follows it.
    assert set(outcome["failed_checks"]) == {"storage.manifest", "branch.density_through_q",
                                             "v1.independent"}
    checks = {item["id"]: item for item in outcome["checks"]}
    assert checks["v1.independent"]["worst"]["case"] == "V1S001.1e.g408.T+"
    for passed in ("output.number", "output.norm", "output.moments", "input.u", "input.v0",
                   "stationarity"):
        assert checks[passed]["status"] == "PASS"
    assert checks["v1.sum_rule"]["worst"]["value"] == pytest.approx(1.0)  # no response at sample 1


def test_a_reversal_that_is_not_mirrored_fails(tiny_v1_phased, tiny_v1_tables, copy_run,
                                               rewrite_archive):
    copy = copy_run(tiny_v1_phased["1e"]["run_dir"], "v1-t1e")
    donor = check.load_run(tiny_v1_phased["1e"]["run_dir"]).trajectory("V1D001.1e.g408.B+")["n"]
    rewrite_archive(copy, "V1D001.1e.g408.B-", lambda fields: fields.update(n=donor.copy()))
    outcome = check.check("v1", copy, sectors=("1e",))
    assert {"reflection.reversal", "v1.independent"} <= set(outcome["failed_checks"])


def test_a_frozen_case_left_uncompared_fails(tiny_v1_phased, tiny_v1_tables, copy_run, monkeypatch):
    copy = copy_run(tiny_v1_phased["1e"]["run_dir"], "v1-t1e")
    real = check.v1_independent.cases
    monkeypatch.setattr(check.v1_independent, "cases", lambda: real()[:-7])
    outcome = check.check("v1", copy, sectors=("1e",))
    assert outcome["failed_checks"] == ["v1.independent_cases"]
    assert outcome["independent_frozen"] == 21
    assert "V1A002.1e.g408.W" in next(item for item in outcome["checks"]
                                      if item["id"] == "v1.independent_cases")["worst"]["reason"]


def test_a_shortened_hash_list_or_a_missing_route_fails(tiny_v1_phased, tiny_v1_tables, copy_run,
                                                        tmp_path, monkeypatch):
    # The reviewer found that a checkout with fewer frozen lines, or without the route, passed.
    copy = copy_run(tiny_v1_phased["1e"]["run_dir"], "v1-t1e")
    short = tmp_path / "hashes.sha256"
    lines = check.V1_FROZEN_HASHES.read_text(encoding="utf-8").splitlines()
    short.write_text("\n".join(line for line in lines if not line.endswith("V1S001.1e.g408.W")) + "\n",
                     encoding="utf-8")
    monkeypatch.setattr(check, "V1_FROZEN_HASHES", short)
    outcome = check.check("v1", copy, sectors=("1e",))
    assert outcome["failed_checks"] == ["v1.independent_frozen"] and outcome["independent_frozen"] == 20
    monkeypatch.undo()
    conftest.apply_tiny_v1(monkeypatch, tmp_path)
    monkeypatch.setattr(check, "v1_independent", None)
    outcome = check.check("v1", copy, sectors=("1e",))
    assert outcome["failed_checks"] == ["v1.independent_cases"]


def test_stored_moments_are_held_to_the_stored_density(tiny_v1_phased, tiny_v1_tables, copy_run,
                                                       rewrite_archive):
    copy = copy_run(tiny_v1_phased["1e"]["run_dir"], "v1-t1e")
    rewrite_archive(copy, "V1A002.1e.g408.L", lambda fields: fields.update(X=2 * fields["X"]))
    outcome = check.check("v1", copy, sectors=("1e",))
    assert set(outcome["failed_checks"]) == {"storage.manifest", "output.moments"}


def test_a_test_family_gets_every_mandatory_check_and_no_measure_of_its_physics(
        tiny_v1_tables, tmp_path, monkeypatch):
    text = tiny_v1_tables.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("V1D001"))
    tiny_v1_tables.write_text(text.replace(row, row[: -len("train")] + "test"), encoding="utf-8")
    recipes_table = recipes.read_family_table(tiny_v1_tables)
    assert list(recipes_table) == list(FAMILIES)
    run_dir = tmp_path / "runs" / "v1-t05"
    run.execute("v1", run_dir, sectors=("1e",), allow_dirty=True)
    computed, real = [], check.blocks.distance_block

    def spy(trajectory_id, comparison_id, *args, **kwargs):
        computed.append((trajectory_id.split(".")[0], comparison_id))
        return real(trajectory_id, comparison_id, *args, **kwargs)

    monkeypatch.setattr(check.blocks, "distance_block", spy)
    outcome = check.check("v1", run_dir, sectors=("1e",))
    assert outcome["verdict"] == "PASS", outcome["failed_checks"]
    # The separation of B from its T is not even computed for the sealed family (Athena's
    # review), while its shared-history check is.
    assert ("V1D001", "branch.separation_after_q") not in computed
    assert computed.count(("V1D001", "branch.density_through_q")) == 2
    assert computed.count(("V1S001", "branch.separation_after_q")) == 2
    checks = {item["id"]: item for item in outcome["checks"]}
    assert checks["v1.independent"]["cases"] == 21 and checks["output.moments"]["cases"] == 21
    assert checks["reflection"]["cases"] == 1 and checks["branch.density_through_q"]["cases"] == 6
    assert checks["v1.outside_window"]["cases"] == 14 and checks["v1.sum_rule"]["cases"] == 8
    assert checks["branch.separation_after_q"]["cases"] == 4
    assert not any(name.startswith("V1D001") for name in outcome["reach"])
    assert not any(name.startswith("V1D001") for name in outcome["separation"])
