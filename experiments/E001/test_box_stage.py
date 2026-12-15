"""End-to-end tests of the box stage (run.py, check.py, compare_runs.py) on tiny grids.

Each test that plants a fault works on a copy in pytest's temporary directory. The tiny pilot
and box runs themselves are made once per session and never changed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import check
import compare_runs
import evidence
import run
import schema

SENTINEL_SYSTEMS = [(family, sector) for family in ("S3", "D3", "A3") for sector in ("1e", "2e")]


def tree_digest(directory: Path) -> dict[str, str]:
    """Return every file under a directory with its SHA-256."""
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def status_of(outcome: dict) -> dict[str, str]:
    return {record["id"]: record["status"] for record in outcome["checks"]}


# ------------------------------------------------------------------------------------------
# The stage as a whole
# ------------------------------------------------------------------------------------------

def test_the_box_stage_stores_every_planned_trajectory_and_no_state(tiny_box):
    record = tiny_box["box_record"]
    assert record["status"] == "complete" and record["stage"] == "box"
    assert len(record["trajectories"]) == record["planned_trajectories"] == 36
    assert record["disk"]["wavefunction_files_written"] == 0
    assert record["quarantined"] == {} and record["not_admitted"] == {}
    assert record["pilot"]["run_id"] == tiny_box["pilot_dir"].name
    assert len(record["protocol_sha256"]) == 64
    variants = {schema.parse_trajectory_id(key)[2] for key in record["trajectories"]}
    assert variants == {"g208", "g408", "g808"}


def test_the_box_check_passes_and_measures_every_pair(tiny_box):
    outcome = tiny_box["box_outcome"]
    assert outcome["verdict"] == "PASS", outcome["failed_checks"]
    assert outcome["coverage"]["expected"] == outcome["coverage"]["present"] == 36
    statuses = status_of(outcome)
    for mandatory in ("storage.state_files", "storage.manifest", "prerequisite.pilot",
                      "reuse.sha256", "stationarity", "box.initial", "box.undriven",
                      "box.triangle", "box.mass_bound", "box.independent",
                      "box.independent_cases", "provenance.revisions", "coverage.missing"):
        assert statuses[mandatory] == "PASS", mandatory
    assert statuses["box.distance"] == "INFO"
    assert set(outcome["pairs"]) == {f"{family}.{sector}" for family, sector in SENTINEL_SYSTEMS}
    for summary in outcome["pairs"].values():
        assert set(summary) == {"|".join(pair) for pair in check.BOX_PAIRS}
        for entry in summary.values():
            assert set(entry["crossing"]) == {"1e-06", "1e-04"}
            assert entry["undriven_max_d"] <= 1e-6
            assert np.isfinite(entry["max_d"]) and np.isfinite(entry["response_ratio"])
            assert entry["first_departure"]["level"] == 1e-10
    for measured in outcome["certificate"].values():
        assert set(measured["candidates"]) == set(check.BOX_CANDIDATES)
        assert measured["probe"]["mass"] >= 0 and measured["probe"]["bound"] >= 0
        for held in measured["candidates"].values():
            assert set(held["lapse"]) == {"1e-06", "1e-04"}
            assert held["max_bound"] >= held["max_measured"] >= 0
            assert held["certifier_walls_felt_from_au"] > 0
    for measured in outcome["escape"].values():
        assert set(measured["walls"]) == set(check.BOX_CANDIDATES) | {check.BOX_REFERENCE}
        assert measured["certifier"]["edge_population"] >= 0
        assert measured["flux_continuity"]["max_abs_error"] < 1e-3
    # Every case the reviewer froze was compared, on the reused grids too.
    compared = {schema.parse_trajectory_id(key)[2] for key in outcome["independent_cases"]}
    assert {"nom", "wide", "g208", "g408"} <= compared


def test_every_reused_trajectory_is_held_to_the_pilot_manifest(tiny_box):
    reuse = next(record for record in tiny_box["box_outcome"]["checks"] if record["id"] == "reuse.sha256")
    assert reuse["cases"] == 24 and reuse["missing"] == []   # two reused boxes, six systems, Z and B+


def test_the_check_reads_the_pilot_and_changes_nothing_in_it(tiny_box, tiny_tables, clone_run):
    box_dir = clone_run(tiny_box["box_dir"], "box-c01")
    before = tree_digest(tiny_box["pilot_dir"])
    outcome = check.check("box", box_dir, pilot_dir=tiny_box["pilot_dir"])
    assert outcome["check_id"] == "check-002"
    assert tree_digest(tiny_box["pilot_dir"]) == before


def test_first_crossings_in_the_outcome_follow_from_the_stored_rows(tiny_box):
    """The crossing recorded for a pair is the first row of its distance above the level."""
    box_dir, outcome = tiny_box["box_dir"], tiny_box["box_outcome"]
    table = (box_dir / "checks" / outcome["check_id"] / "residuals.csv").read_text().splitlines()
    header = table[0].split(",")
    rows = [dict(zip(header, line.split(","))) for line in table[1:]]
    series = [row for row in rows if row["comparison_id"] == "box.distance"
              and (row["family"], row["sector"], row["grid"]) == ("A3", "2e", "nom|g408")]
    assert len(series) == len(np.load(next((box_dir / "trajectories").glob("A3.2e.g408.Bp.npz")))["t"])
    for level in (1e-6, 1e-4):
        above = [row for row in series if float(row["measured"]) > level]
        recorded = outcome["pairs"]["A3.2e"]["nom|g408"]["crossing"][check.level_key(level)]
        assert recorded["step"] == (int(above[0]["step"]) if above else None)


# ------------------------------------------------------------------------------------------
# The pilot prerequisite
# ------------------------------------------------------------------------------------------

def test_the_generator_needs_an_accepted_pilot(tiny_box, tiny_tables, copy_run, tmp_path):
    with pytest.raises(ValueError, match="--pilot"):
        run.execute("box", tmp_path / "box-x01", allow_dirty=True)
    unchecked = copy_run(tiny_box["pilot_dir"], "pilot-x01")
    with pytest.raises(evidence.EvidenceError, match="no check has been run"):
        run.execute("box", tmp_path / "box-x02", pilot_dir=unchecked, allow_dirty=True)
    assert not (tmp_path / "box-x01").exists() and not (tmp_path / "box-x02").exists()


def test_a_partial_pilot_counts_only_for_its_own_families(tiny_box, clone_run):
    partial = clone_run(tiny_box["pilot_dir"], "pilot-p01")
    outcome_path = partial / "checks" / "check-001" / "outcome.json"
    outcome = json.loads(outcome_path.read_text())
    outcome.update({"family_filter": ["S1", "D1", "A1"], "partial": True})
    outcome_path.write_text(json.dumps(outcome))
    with pytest.raises(evidence.EvidenceError, match="does not cover"):
        run.passed_pilot(partial, ["S3", "D3", "A3"])
    assert run.passed_pilot(partial, ["S1"])["partial"] is True
    assert run.passed_pilot(tiny_box["pilot_dir"], ["S3", "D3", "A3"])["partial"] is False


def test_a_changed_pilot_archive_withdraws_the_prerequisite(tiny_box, tiny_tables, clone_run,
                                                            rewrite_archive):
    pilot = clone_run(tiny_box["pilot_dir"], "pilot-c01")
    box_dir = clone_run(tiny_box["box_dir"], "box-c02")
    rewrite_archive(pilot, "S3.1e.nom.B+", lambda fields: fields["n"].__imul__(1.0 + 1e-9))
    outcome = check.check("box", box_dir, pilot_dir=pilot)
    assert outcome["verdict"] == "REVIEW"
    assert {"prerequisite.pilot", "reuse.sha256", "box.initial", "box.triangle"} <= set(
        outcome["failed_checks"])
    assert outcome["pilot"] is None


def test_an_archive_that_differs_from_the_pilot_manifest_is_not_used(tiny_box, tiny_tables,
                                                                     clone_run, rewrite_archive):
    """The second line of defence, for a change the evidence rule was not asked about."""
    pilot = clone_run(tiny_box["pilot_dir"], "pilot-c02")
    loaded = check.load_run(pilot)
    stored, decision, reason = check.reused_trajectory(loaded, "D3.2e.wide.Z")
    assert stored is not None and decision.ok and reason == ""
    rewrite_archive(pilot, "D3.2e.wide.Z", lambda fields: fields["n"].__iadd__(1e-12))
    stored, decision, reason = check.reused_trajectory(loaded, "D3.2e.wide.Z")
    assert stored is None and not decision.ok and "differs from the hash" in reason
    stored, decision, reason = check.reused_trajectory(None, "D3.2e.wide.Z")
    assert stored is None and not decision.ok


def test_the_check_must_be_given_the_pilot_the_run_was_generated_against(tiny_box, tiny_tables,
                                                                         clone_run):
    box_dir = clone_run(tiny_box["box_dir"], "box-c03")
    record_path = box_dir / "run.json"
    record = json.loads(record_path.read_text())
    record["pilot"]["manifest_sha256"] = "0" * 64
    record_path.write_text(json.dumps(record))
    outcome = check.check("box", box_dir, pilot_dir=tiny_box["pilot_dir"])
    assert "prerequisite.pilot" in outcome["failed_checks"]
    reason = next(r for r in outcome["checks"] if r["id"] == "prerequisite.pilot")["worst"]["reason"]
    assert "generated against" in reason


def test_a_check_without_a_pilot_fails(tiny_box, tiny_tables, clone_run):
    outcome = check.check("box", clone_run(tiny_box["box_dir"], "box-c04"))
    assert outcome["verdict"] == "REVIEW" and "prerequisite.pilot" in outcome["failed_checks"]


# ------------------------------------------------------------------------------------------
# Missing and wrong trajectories
# ------------------------------------------------------------------------------------------

def test_a_missing_sentinel_cannot_read_as_complete(tiny_box, tiny_tables, clone_run):
    box_dir = clone_run(tiny_box["box_dir"], "box-c05")
    (box_dir / "trajectories" / schema.archive_name("D3.2e.g208.B+")).unlink()
    outcome = check.check("box", box_dir, pilot_dir=tiny_box["pilot_dir"])
    assert outcome["verdict"] == "REVIEW"
    assert {"coverage.missing", "box.initial", "box.mass_bound", "box.triangle"} <= set(
        outcome["failed_checks"])
    assert outcome["coverage"]["missing"] == ["D3.2e.g208.B+"]
    missing = {item["case"] for record in outcome["checks"] if record["id"] == "box.distance"
               for item in record["missing"]}
    assert missing == {"D3.2e.nom|g208.B+", "D3.2e.wide|g208.B+", "D3.2e.g208|g408.B+",
                       "D3.2e.g208|g808.B+"}
    assert "max_d" not in outcome["pairs"]["D3.2e"]["nom|g208"]


def test_a_density_displaced_by_one_site_fails_agreement_at_rest(tiny_box, tiny_tables, clone_run,
                                                                 rewrite_archive, refresh_manifest):
    """A wrong trajectory stored honestly: archive and manifest agree, the physics does not."""
    box_dir = clone_run(tiny_box["box_dir"], "box-c06")

    def displace(fields: dict) -> None:
        fields["n"] = np.roll(fields["n"], 1, axis=1)

    for drive in ("Z", "B+"):
        rewrite_archive(box_dir, f"S3.1e.g208.{drive}", displace)
    refresh_manifest(box_dir)
    outcome = check.check("box", box_dir, pilot_dir=tiny_box["pilot_dir"])
    assert {"box.initial", "box.undriven", "box.independent"} <= set(outcome["failed_checks"])
    assert "storage.manifest" not in outcome["failed_checks"]


def test_an_unadmitted_new_system_fails_the_check(tiny_box, tiny_tables, clone_run):
    box_dir = clone_run(tiny_box["box_dir"], "box-c07")
    record_path = box_dir / "run.json"
    record = json.loads(record_path.read_text())
    record["admissions"]["A3.2e.g408"].update({"admitted": False, "reasons": ["planted"]})
    record_path.write_text(json.dumps(record))
    outcome = check.check("box", box_dir, pilot_dir=tiny_box["pilot_dir"])
    assert "admission.admitted" in outcome["failed_checks"]


# ------------------------------------------------------------------------------------------
# Resume and reproduction
# ------------------------------------------------------------------------------------------

def test_a_resume_must_name_the_same_pilot(tiny_box, tmp_path):
    record = dict(tiny_box["box_record"], sessions=[{"code_sha": "c" * 40}])
    record_path = tmp_path / "run.json"
    record_path.write_text(json.dumps(record))
    found = {key: {"sha256": entry["sha256"]} for key, entry in record["trajectories"].items()}
    same = dict(stage="box", run_id=record["run_id"], code_sha="c" * 40, family_filter=None,
                brief_sha256=record["brief_sha256"], calibration=None, found=found)
    assert run.resumable_record(record_path, pilot=record["pilot"], **same)["stage"] == "box"
    other = dict(record["pilot"], manifest_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="its pilot was"):
        run.resumable_record(record_path, pilot=other, **same)


def test_a_repeat_of_the_box_stage_compares_as_a_reproduction(tiny_box, tiny_tables, tmp_path):
    repeat = tmp_path / "box-r01"
    run.execute("box", repeat, pilot_dir=tiny_box["pilot_dir"], allow_dirty=True, command="test")
    check.check("box", repeat, pilot_dir=tiny_box["pilot_dir"])
    comparison = compare_runs.compare(tiny_box["box_dir"], repeat)
    assert comparison["ok"], comparison["problems"]
    assert comparison["stage"] == "box"
    assert comparison["trajectories_planned"] == comparison["trajectories_compared"] == 36
    assert comparison["worst"]["max_d"] <= 1e-6


def test_a_family_filter_limits_the_box_stage_to_those_sentinels(tiny_tables):
    assert len(check.box_ids(("S3",))) == 12
    assert check.box_ids(("S1",)) == []
    assert [case.family_id for case in run.plan("box", ("D3",))] == ["D3"] * 12
    with pytest.raises(ValueError):
        run.plan("box", ("S1",))
    with pytest.raises(ValueError, match="stages b, box, lw and v1 only"):
        run.plan("a", ("S3",))
