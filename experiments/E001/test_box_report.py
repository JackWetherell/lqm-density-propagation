"""Tests of the box-study report: its numbers must follow from the saved tables, and missing
or uncertified evidence must never read as a result."""

from __future__ import annotations

import csv
import hashlib
import json
import shlex
from pathlib import Path

import numpy as np
import pytest

import box
import box_readout
import box_report
import check
import compare_runs
import evidence
import report
import run
import schema
from conftest import apply_tiny

RULE, STRICT = "1e-04", "1e-06"


@pytest.fixture(scope="session")
def tiny_report(tiny_box: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Generate the report once from the tiny runs, with the real notes file."""
    out = tmp_path_factory.mktemp("box-report") / "readout"
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, tiny_box["root"])
        metrics = box_report.generate(tiny_box["box_dir"], tiny_box["pilot_dir"], out, skip_tests=True)
    return {**tiny_box, "out": out, "metrics": metrics}


def residual_rows(out: Path) -> list[dict]:
    with (out / "residuals.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ------------------------------------------------------------------------------------------
# The generated report
# ------------------------------------------------------------------------------------------

def test_the_report_is_written_in_both_forms_with_its_tables(tiny_report):
    out, metrics = tiny_report["out"], tiny_report["metrics"]
    for name in ("report.md", "report.pdf", "metrics.json", "residuals.csv", "residuals_summary.csv",
                 "manifest_compact.json"):
        assert (out / name).stat().st_size > 0, name
    assert metrics["pdf_pages"] >= 5
    assert json.loads((out / "metrics.json").read_text())["verdict"] == metrics["verdict"]
    assert len(json.loads((out / "manifest_compact.json").read_text())) == 36
    for name in ("headline.png", "pairs.png", "reference.png", "maps.png", "escape.png", "scaling.png"):
        assert (out / "figures" / name).exists(), name


def test_without_review_and_reproduction_the_verdict_is_blocked(tiny_report):
    metrics = tiny_report["metrics"]
    status = {row["id"]: row["status"] for row in metrics["conditions"]["conditions"]}
    assert status == {"storage": "MET", "numerical": "MET", "reused_evidence": "MET", "table": "MET",
                      "coverage": "MET", "reference": "MET", "reproducibility": "NOT RUN",
                      "independent_review": "NOT RUN", "tests": "NOT RUN"}
    assert metrics["verdict"] == "BLOCKED"
    text = (tiny_report["out"] / "report.md").read_text()
    assert "Verdict: BLOCKED" in text and "Verdict: READY FOR REVIEW" not in text


def test_headline_numbers_are_recomputed_from_the_saved_table(tiny_report):
    """Section 9 of the brief: derive the extrema from the rows, and check what is displayed."""
    rows, metrics = residual_rows(tiny_report["out"]), tiny_report["metrics"]
    text = (tiny_report["out"] / "report.md").read_text()
    for small, large in check.BOX_PAIRS:
        label = f"{small}|{large}"
        table = metrics["pairs"][label]
        assert table["complete"] and len(table["systems"]) == 6
        worst = None
        for key, entry in table["systems"].items():
            family, sector = key.split(".")
            series = sorted((int(r["step"]), float(r["measured"])) for r in rows
                            if r["comparison_id"] == "box.distance"
                            and (r["family"], r["sector"], r["grid"]) == (family, sector, label))
            values = np.array([value for _, value in series])
            assert entry["max_d"] == values.max()
            for level, name in ((1e-6, STRICT), (1e-4, RULE)):
                above = np.flatnonzero(values > level)
                assert entry["crossing"][name]["step"] == (int(above[0]) if above.size else None)
            if worst is None or values.max() > worst[1]:
                worst = (key, values.max())
        assert table["extremes"]["max_d"]["system"] == worst[0]
        assert table["extremes"]["max_d"]["value"] == worst[1]
        if large in check.BOX_CANDIDATES or large == check.BOX_REFERENCE:
            assert report.sci(worst[1]) in text, label


def test_the_certificate_in_the_report_follows_from_the_saved_table(tiny_report):
    rows, metrics = residual_rows(tiny_report["out"]), tiny_report["metrics"]
    t_au = None
    for candidate in check.BOX_CANDIDATES:
        held = metrics["certificate"]["candidates"][candidate]
        largest = 0.0
        for family, sector in ((f, s) for f in check.SENTINELS for s in check.SECTORS):
            series = sorted((int(r["step"]), float(r["time_au"]), float(r["measured"])) for r in rows
                            if r["comparison_id"] == "box.certificate"
                            and (r["family"], r["sector"]) == (family, sector)
                            and r["grid"].endswith(f"@{candidate}"))
            t_au = np.array([time for _, time, _ in series])
            bound = np.array([value for _, _, value in series])
            largest = max(largest, bound.max())
            for level, name in ((1e-6, STRICT), (1e-4, RULE)):
                assert held["levels"][name]["by_system"][f"{family}.{sector}"] == box.certificate_lapse(
                    bound, t_au, level)[1]
        assert held["largest_bound"]["value"] == largest


def test_every_name_the_notes_quote_is_a_measured_value(tiny_report):
    named = box_report.facts(tiny_report["metrics"])
    assert all(isinstance(value, str) for value in named.values())
    notes = report.load_notes(box_report.NOTES, named)     # raises on an unknown name
    assert "aim_and_method" in notes
    with pytest.raises(KeyError):
        "{no_such_measurement}".format_map(named)


# ------------------------------------------------------------------------------------------
# Missing evidence
# ------------------------------------------------------------------------------------------

def test_a_missing_sentinel_cannot_appear_as_a_result(tiny_box, tiny_tables, clone_run, tmp_path):
    """One candidate loses one system. Its adequacy is NOT RUN and the others keep theirs."""
    box_dir = clone_run(tiny_box["box_dir"], "box-m01")
    (box_dir / "trajectories" / schema.archive_name("D3.2e.g208.B+")).unlink()
    check.check("box", box_dir, pilot_dir=tiny_box["pilot_dir"])
    metrics = box_report.generate(box_dir, tiny_box["pilot_dir"], tmp_path / "readout", skip_tests=True)
    status = {row["id"]: row["status"] for row in metrics["conditions"]["conditions"]}
    assert status["numerical"] == "NOT MET" and status["coverage"] == "NOT MET"
    assert metrics["verdict"] != "READY FOR REVIEW"
    assert metrics["pairs"]["g208|g408"]["missing"] == ["D3.2e"]
    adequacy = metrics["adequacy"]
    assert adequacy["status"] == "PARTIAL"
    assert adequacy["candidates"]["g208"]["status"] == "NOT RUN"
    assert adequacy["candidates"]["nom"]["status"] == "MEASURED"
    named = box_report.facts(metrics)
    assert named["adequate_rule_g208"] == named["adequate_strict_g208"] == "not measured"
    assert named["adequate_rule_nom"] != "not measured"
    text = (tmp_path / "readout" / "report.md").read_text()
    assert "NOT RUN (not compared with the reference at every frame for D3.2e)" in text


def test_a_missing_reference_run_leaves_no_candidate_with_an_adequacy(tiny_box, tiny_tables,
                                                                      clone_run, tmp_path):
    box_dir = clone_run(tiny_box["box_dir"], "box-m03")
    (box_dir / "trajectories" / schema.archive_name("A3.1e.g408.B+")).unlink()
    check.check("box", box_dir, pilot_dir=tiny_box["pilot_dir"])
    metrics = box_report.generate(box_dir, tiny_box["pilot_dir"], tmp_path / "readout", skip_tests=True)
    status = {row["id"]: row["status"] for row in metrics["conditions"]["conditions"]}
    assert status["reference"] == "NOT RUN" and metrics["verdict"] == "BLOCKED"
    assert metrics["certificate"]["status"] == metrics["adequacy"]["status"] == "NOT RUN"
    assert "A3.1e" in metrics["certificate"]["reason"]
    named = box_report.facts(metrics)
    assert {named[f"adequate_rule_{c}"] for c in check.BOX_CANDIDATES} == {"not measured"}
    assert "the reference has no certificate" in (tmp_path / "readout" / "report.md").read_text()


def test_a_run_without_a_check_is_blocked_and_claims_nothing(tiny_box, tiny_tables, copy_run, tmp_path):
    metrics = box_report.generate(copy_run(tiny_box["box_dir"], "box-m02"), tiny_box["pilot_dir"],
                                  tmp_path / "readout", skip_tests=True)
    assert metrics["verdict"] == "BLOCKED"
    assert metrics["adequacy"]["status"] == "NOT RUN" and metrics["certificate"]["status"] == "NOT RUN"
    assert all(not table["complete"] for table in metrics["pairs"].values())
    assert metrics["figures"] == {}


# ------------------------------------------------------------------------------------------
# The adequacy rule on its own
# ------------------------------------------------------------------------------------------

DT_AU, FINAL_STEP = 0.05, 640
T_AU = np.round(DT_AU * np.arange(FINAL_STEP + 1), 9)


def step_of(time_au: float | None) -> int | None:
    return None if time_au is None else int(round(time_au / DT_AU))


def crossings(rule_au: float | None, strict_au: float | None, system: str = "S3.2e") -> dict:
    """A pair table whose earliest first sample above each level is at the given time."""
    def entry(time: float | None) -> dict:
        found = None if time is None else {"system": system, "step": step_of(time), "time_au": time}
        return {"earliest": found, "latest": found, "not_crossed": [] if time is not None else [system]}
    return {"complete": True, "missing": [], "incomplete": {},
            "extremes": {f"crossing_{RULE}": entry(rule_au), f"crossing_{STRICT}": entry(strict_au)}}


def certified(rule_lapse: float | None, strict_lapse: float | None) -> dict:
    """A certificate whose first sample not certified at each level is at the given time."""
    def level(lapse: float | None) -> dict:
        step = step_of(lapse)
        return {"certified_throughout": lapse is None, "lapses_at_step": step, "lapses_at_au": lapse,
                "last_certified_step": FINAL_STEP if step is None else (step - 1 if step else None),
                "limiting_system": None if lapse is None else "A3.2e", "by_system": {}}
    one = {"status": "MEASURED", "levels": {RULE: level(rule_lapse), STRICT: level(strict_lapse)}}
    return {"status": "MEASURED", "candidates": {c: one for c in check.BOX_CANDIDATES}}


def tables_for(**by_candidate: dict) -> dict:
    tables = {}
    for candidate in check.BOX_CANDIDATES:
        held = by_candidate.get(candidate, crossings(None, None))
        tables[f"{candidate}|{check.BOX_REFERENCE}"] = held
        tables[f"{candidate}|{check.BOX_CERTIFIER}"] = held
    return tables


def test_the_first_sample_above_the_level_is_not_part_of_the_adequate_duration():
    """Found by Athena on pull request 10: the first failing frame was counted as usable."""
    result = box_readout.adequacy(tables_for(nom=crossings(10.9, 6.35)), certified(20.0, 9.0), T_AU)
    rule, strict = (result["candidates"]["nom"]["levels"][name] for name in (RULE, STRICT))
    assert (rule["status"], rule["limiting_system"], rule["excluded_by"]) == ("CROSSED", "S3.2e", "crossing")
    assert (rule["first_excluded_step"], rule["first_excluded_au"]) == (218, 10.9)
    assert (rule["last_adequate_step"], rule["adequate_through_au"]) == (217, 10.85)
    assert (strict["first_excluded_step"], strict["last_adequate_step"]) == (127, 126)
    assert strict["adequate_through_au"] == 6.3
    assert "adequate_until_au" not in rule       # the ambiguous name is gone, so nothing can read it
    assert box_report.adequate_text(rule) == "10.85 a.u. (first sample above at 10.90 a.u., S3.2e)"
    assert box_report.adequate_text(rule, brief=True) == "10.85 a.u."
    assert box_report.adequate_text({**rule, "bracket_au": [10.75, 11.05]}) == (
        "10.85 a.u. (first sample above at 10.90 a.u., S3.2e; 0.9 and 1.1 of the level first passed "
        "at 10.75 and 11.05)")


@pytest.mark.parametrize("first_above, last_inside, intervals, starts", [
    (218, 217, 217, 210), (294, 293, 293, 286), (370, 369, 369, 362)])
def test_intervals_and_starts_count_to_the_last_sample_inside(first_above, last_inside, intervals, starts):
    """The three first failing indices of box-001 at the rule's level, and Athena's counts."""
    result = box_readout.adequacy(tables_for(nom=crossings(first_above * DT_AU, None)),
                                  certified(None, None), T_AU)
    rule = result["candidates"]["nom"]["levels"][RULE]
    assert rule["last_adequate_step"] == last_inside
    assert box_report.usable_intervals(rule) == intervals
    assert box_report.usable_starts(rule) == starts


def test_a_crossing_at_frame_0_leaves_no_adequate_sample():
    result = box_readout.adequacy(tables_for(wide=crossings(0.0, 0.0)), certified(None, None), T_AU)
    rule = result["candidates"]["wide"]["levels"][RULE]
    assert (rule["status"], rule["first_excluded_step"]) == ("CROSSED", 0)
    assert rule["last_adequate_step"] is None and rule["adequate_through_au"] is None
    assert not rule["whole_run"]
    assert box_report.usable_intervals(rule) == box_report.usable_starts(rule) == 0
    assert box_report.adequate_text(rule, brief=True) == "no sample"
    assert box_report.adequate_text(rule).startswith("no sample (first sample above at 0.00 a.u.")


def test_a_crossing_at_the_final_frame_ends_the_adequate_duration_one_sample_earlier():
    result = box_readout.adequacy(tables_for(g208=crossings(32.0, None)), certified(None, None), T_AU)
    rule, strict = (result["candidates"]["g208"]["levels"][name] for name in (RULE, STRICT))
    assert (rule["status"], rule["first_excluded_step"], rule["last_adequate_step"]) == ("CROSSED", 640, 639)
    assert rule["adequate_through_au"] == 31.95 and not rule["whole_run"]
    assert box_report.usable_starts(rule) == 632
    assert result["smallest_adequate_for_whole_run"] == "nom"
    assert (strict["status"], strict["last_adequate_step"]) == ("NOT CROSSED", 640)


def test_no_crossing_is_adequate_through_the_final_sample():
    result = box_readout.adequacy(tables_for(), certified(None, None), T_AU)
    rule = result["candidates"]["nom"]["levels"][RULE]
    assert (rule["status"], rule["first_excluded_step"], rule["excluded_by"]) == ("NOT CROSSED", None, None)
    assert (rule["last_adequate_step"], rule["adequate_through_au"], rule["whole_run"]) == (640, 32.0, True)
    assert box_report.usable_intervals(rule) == 640 and box_report.usable_starts(rule) == 633
    assert box_report.adequate_text(rule) == "the whole 32 a.u."


def test_the_bracket_is_the_earliest_of_each_end_over_the_systems():
    """Found by the reviewer: the system that crosses the level first need not be the one whose
    distance first passes 0.9 or 1.1 of it."""
    table = crossings(18.5, 10.85, system="D3.2e")
    table["systems"] = {
        "D3.2e": {"bracket_au": {RULE: [18.4, 19.15], STRICT: [10.85, 10.9]}},
        "A3.2e": {"bracket_au": {RULE: [18.05, 18.7], STRICT: [10.95, 11.0]}},
        "S3.1e": {"bracket_au": {RULE: [24.0, None], STRICT: [14.6, 14.65]}},
    }
    result = box_readout.adequacy(tables_for(g208=table), certified(None, None), T_AU)
    levels = result["candidates"]["g208"]["levels"]
    assert levels[RULE]["limiting_system"] == "D3.2e"
    assert levels[RULE]["bracket_au"] == [18.05, 18.7]
    assert levels[STRICT]["bracket_au"] == [10.85, 10.9]
    assert levels[RULE]["adequate_through_au"] == 18.45
    assert box_report.adequate_text(levels[RULE]) == (
        "18.45 a.u. (first sample above at 18.50 a.u., D3.2e; 0.9 and 1.1 of the level first passed "
        "at 18.05 and 18.70)")


def test_a_departure_in_the_very_frame_of_the_lapse_is_not_certified():
    result = box_readout.adequacy(tables_for(wide=crossings(14.7, 8.65)), certified(14.7, 8.7), T_AU)
    rule, strict = (result["candidates"]["wide"]["levels"][name] for name in (RULE, STRICT))
    assert (rule["status"], rule["excluded_by"], rule["departure_seen_au"]) == ("UNCERTIFIED", "lapse", 14.7)
    assert (rule["first_excluded_step"], rule["last_adequate_step"]) == (294, 293)
    assert strict["status"] == "CROSSED"


def test_the_first_sample_not_certified_is_excluded_like_a_crossing():
    """The certificate lapses at 10 a.u. A departure seen at 15 a.u. is not a measured adequacy,
    and the sample of the lapse itself is not adequate either."""
    result = box_readout.adequacy(tables_for(g208=crossings(15.0, 12.0)), certified(10.0, 10.0), T_AU)
    for name in (RULE, STRICT):
        entry = result["candidates"]["g208"]["levels"][name]
        assert entry["status"] == "UNCERTIFIED" and not entry["whole_run"]
        assert (entry["first_excluded_step"], entry["first_excluded_au"]) == (200, 10.0)
        assert (entry["last_adequate_step"], entry["adequate_through_au"]) == (199, 9.95)
        assert box_report.adequate_text(entry).startswith(
            "at least 9.95 a.u., reference not certified from 10.00 a.u.")
    assert result["candidates"]["g208"]["levels"][RULE]["departure_seen_au"] == 15.0
    at_rest = box_readout.adequacy(tables_for(), certified(0.0, None), T_AU)
    entry = at_rest["candidates"]["nom"]["levels"][RULE]
    assert (entry["status"], entry["last_adequate_step"]) == ("UNCERTIFIED", None)
    assert box_report.adequate_text(entry) == "no sample, reference not certified from 0.00 a.u."


def test_no_departure_counts_as_the_whole_run_only_while_the_reference_is_certified():
    clean = box_readout.adequacy(tables_for(), certified(None, None), T_AU)
    assert clean["candidates"]["wide"]["levels"][RULE]["status"] == "NOT CROSSED"
    assert clean["smallest_adequate_for_whole_run"] == "nom"
    lapsed = box_readout.adequacy(tables_for(), certified(12.0, None), T_AU)
    entry = lapsed["candidates"]["wide"]["levels"][RULE]
    assert (entry["status"], entry["adequate_through_au"], entry["whole_run"]) == ("UNCERTIFIED", 11.95, False)
    assert lapsed["smallest_adequate_for_whole_run"] is None
    assert lapsed["candidates"]["wide"]["levels"][STRICT]["whole_run"]


def test_the_smallest_box_adequate_for_the_whole_run_is_named():
    result = box_readout.adequacy(tables_for(nom=crossings(10.9, 6.35), wide=crossings(14.0, 9.0)),
                                  certified(None, None), T_AU)
    assert result["smallest_adequate_for_whole_run"] == "g208"
    assert result["candidates"]["g208"]["levels"][RULE]["against_certifier_au"] == "not crossed"
    assert result["candidates"]["nom"]["levels"][RULE]["against_certifier_au"] == 10.9


def test_a_candidate_with_a_missing_system_has_no_adequacy():
    tables = tables_for()
    tables["wide|g408"] = {"complete": False, "missing": ["D3.1e"], "incomplete": {}, "extremes": {}}
    result = box_readout.adequacy(tables, certified(None, None), T_AU)
    assert result["status"] == "PARTIAL"
    assert result["candidates"]["wide"]["status"] == "NOT RUN"
    assert "D3.1e" in result["candidates"]["wide"]["reason"]
    assert box_readout.adequacy(tables, {"status": "NOT RUN", "reason": "no run"}, T_AU)["status"] == "NOT RUN"


def test_with_no_candidate_measured_the_adequacy_is_not_run_and_not_partial():
    tables = {label: {"complete": False, "missing": ["D3.1e"], "incomplete": {}, "extremes": {}}
              for label in tables_for()}
    result = box_readout.adequacy(tables, certified(None, None), T_AU)
    assert result["status"] == "NOT RUN" and "D3.1e" in result["reason"]


def test_a_candidate_with_a_series_that_is_not_whole_has_no_adequacy():
    tables = tables_for()
    tables["nom|g408"] = {"complete": False, "missing": [], "extremes": {},
                          "incomplete": {"A3.2e": "639 of 641 frames absent, the first is frame 1"}}
    result = box_readout.adequacy(tables, certified(None, None), T_AU)
    held = result["candidates"]["nom"]
    assert held["status"] == "NOT RUN"
    assert "A3.2e (639 of 641 frames absent" in held["reason"]
    assert result["candidates"]["g208"]["status"] == "MEASURED"


# ------------------------------------------------------------------------------------------
# Reproductions, notes and small pieces
# ------------------------------------------------------------------------------------------

def test_only_a_full_agreeing_repeat_of_this_run_at_its_revision_counts():
    stage = {"status": "RUN", "run_id": "box-001", "manifest_sha256": "m" * 64, "code_sha": "a" * 40,
             "check": {"check_id": "check-001"}}
    good = {"recorded_run": "box-001", "recorded_manifest_sha256": "m" * 64, "stage": "box",
            "reproduction_run": "box-r01", "reproduction_manifest_sha256": "r" * 64,
            "recorded_check_id": "check-001", "recorded_code_sha": "a" * 40,
            "reproduction_code_sha": "a" * 40, "partial": False, "family_filter": None,
            "trajectories_compared": 36, "trajectories_planned": 36, "ok": True, "problems": [],
            "verdict_differences": [], "limit": 1e-6, "worst": {"max_d": 5e-14}}
    assert box_readout.reproduction_counts(good, stage) == (True, "counts")
    # Arrays that happen to be bitwise equal in two distinct runs are still a reproduction.
    assert box_readout.reproduction_counts({**good, "bitwise_identical": 36}, stage) == (True, "counts")
    for change, reason in (({"recorded_run": "pilot-001"}, "not the box run"),
                           ({"recorded_manifest_sha256": "x" * 64}, "different run"),
                           ({"stage": "b"}, "its stage"),
                           ({"recorded_check_id": "check-002"}, "not the check shown"),
                           ({"reproduction_code_sha": "b" * 40}, "the repeat ran at"),
                           ({"partial": True}, "does not cover"),
                           ({"trajectories_compared": 35}, "does not cover"),
                           ({"ok": False}, "the comparison failed")):
        counts, note = box_readout.reproduction_counts({**good, **change}, stage)
        assert not counts and reason in note, change


def test_a_run_compared_with_itself_is_not_a_reproduction():
    """Found by Athena on pull request 10: a path given twice satisfied the gate."""
    stage = {"status": "RUN", "run_id": "box-001", "manifest_sha256": "m" * 64, "code_sha": "a" * 40,
             "check": {"check_id": "check-001"}}
    good = {"recorded_run": "box-001", "recorded_manifest_sha256": "m" * 64, "stage": "box",
            "reproduction_run": "box-r01", "reproduction_manifest_sha256": "r" * 64,
            "recorded_check_id": "check-001", "recorded_code_sha": "a" * 40,
            "reproduction_code_sha": "a" * 40, "partial": False, "family_filter": None,
            "trajectories_compared": 36, "trajectories_planned": 36, "ok": True, "problems": [],
            "verdict_differences": [], "limit": 1e-6, "worst": {"max_d": 5e-14}}
    for change, reason in (
            ({"reproduction_run": "box-001"}, "with itself"),
            ({"reproduction_manifest_sha256": "m" * 64}, "a copy of itself"),
            ({"reproduction_run": None}, "does not say which run"),
            ({"reproduction_manifest_sha256": None}, "does not say which run"),
            # Two counts that agree with each other and not with the plan of the stage.
            ({"trajectories_compared": 35, "trajectories_planned": 35}, "36 trajectories"),
            ({"trajectories_compared": 37, "trajectories_planned": 37}, "36 trajectories"),
            ({"family_filter": ["S3"]}, "does not cover"),
            # Found by the reviewer: a comparison was taken on its word. `ok` beside a listed
            # problem, a differing verdict or a distance over the limit is not agreement.
            ({"problems": ["D3.2e.g208.B+: max D 1.000e-03 exceeds 1e-06"]}, "the comparison failed"),
            ({"verdict_differences": ["output.number: PASS against FAIL"]}, "the comparison failed"),
            ({"worst": {"max_d": 1e-3}}, "the comparison failed"),
            ({"worst": None}, "the comparison failed")):
        counts, note = box_readout.reproduction_counts({**good, **change}, stage)
        assert not counts and reason in note, change


def test_comparing_the_box_run_with_itself_is_refused(tiny_box, tiny_tables, clone_run, tmp_path):
    box_dir = tiny_box["box_dir"]
    with pytest.raises(ValueError, match="same directory"):
        compare_runs.compare(box_dir, box_dir)
    link = tmp_path / "another-name"
    link.symlink_to(box_dir, target_is_directory=True)
    with pytest.raises(ValueError, match="same directory"):
        compare_runs.compare(box_dir, link)
    with pytest.raises(SystemExit):
        compare_runs.main([str(box_dir), str(box_dir), "--out", str(tmp_path / "compare")])
    assert not (tmp_path / "compare").exists()
    # A copy in another directory is still the same run, and the reader refuses it as well.
    comparison = compare_runs.compare(box_dir, clone_run(box_dir, "box-copy"))
    assert not comparison["ok"]
    assert any("both runs are called" in problem for problem in comparison["problems"])
    assert any("one manifest" in problem for problem in comparison["problems"])
    counts, note = box_readout.reproduction_counts(comparison, box_readout.box_stage(box_dir))
    assert not counts and "a copy of itself" in note


# ------------------------------------------------------------------------------------------
# The table, the pilot and the verdict
# ------------------------------------------------------------------------------------------

def check_dir_of(run_dir: Path) -> Path:
    return evidence.latest_check(run_dir)[1]


def forget_table_hash(run_dir: Path) -> None:
    """Make a check look like one made before checks recorded the hash of their table."""
    path = check_dir_of(run_dir) / "outcome.json"
    outcome = json.loads(path.read_text())
    outcome.pop("residuals_sha256")
    path.write_text(json.dumps(outcome))


def rewrite_table(run_dir: Path, change) -> None:
    """Rewrite a run's residual table. `change` maps the list of row dicts to a new list."""
    path = check_dir_of(run_dir) / "residuals.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns, rows = reader.fieldnames, list(reader)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer_ = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer_.writeheader()
        writer_.writerows(change(rows))


def status_of(metrics: dict) -> dict:
    return {row["id"]: row["status"] for row in metrics["conditions"]["conditions"]}


def test_the_check_records_the_hash_of_its_table(tiny_box):
    table = check_dir_of(tiny_box["box_dir"]) / "residuals.csv"
    assert tiny_box["box_outcome"]["residuals_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    assert tiny_box["pilot_outcome"]["residuals_sha256"] is not None


def test_a_table_cut_down_to_one_frame_per_series_supports_no_adequacy(tiny_box, tiny_tables, clone_run):
    """Found by Athena on pull request 10. With only step 0 left of each distance and
    certificate series, coverage and the reference still read MET and a single sample stood
    for the whole run."""
    box_dir = clone_run(tiny_box["box_dir"], "box-t01")
    forget_table_hash(box_dir)          # as box-001's check, made before the hash was recorded
    rewrite_table(box_dir, lambda rows: [row for row in rows if row["step"] in ("", "0") or row[
        "comparison_id"] not in ("box.distance", "box.certificate")])
    metrics = box_readout.build(box_dir, tiny_box["pilot_dir"], [], None, {"status": "NOT RUN"})
    table = metrics["table"]
    assert table["withheld"] == ["box.certificate", "box.distance"]
    assert all("rows where the check recorded" in problem for problem in table["problems"])
    status = status_of(metrics)
    assert status["table"] == "NOT MET" and status["coverage"] == "NOT MET"
    assert status["reference"] == "NOT RUN"
    assert metrics["certificate"]["status"] == metrics["adequacy"]["status"] == "NOT RUN"
    assert all(not pair["complete"] for pair in metrics["pairs"].values())
    assert metrics["verdict"] != "READY FOR REVIEW"
    # Rows of the other comparisons are untouched and still read.
    assert metrics["reliability"]["number_drift"] is not None


def test_a_frame_replaced_by_a_copy_of_its_neighbour_is_found_in_the_series(tiny_box, tiny_tables,
                                                                            clone_run, tmp_path):
    """The row counts still match. One frame is absent and another is there twice."""
    box_dir = clone_run(tiny_box["box_dir"], "box-t01")
    forget_table_hash(box_dir)

    def change(rows: list[dict]) -> list[dict]:
        series = [row for row in rows if row["comparison_id"] == "box.distance"
                  and (row["family"], row["sector"], row["grid"]) == ("D3", "2e", "g208|g408")]
        by_step = {row["step"]: row for row in series}
        by_step["3"].update({key: by_step["2"][key] for key in ("step", "time_au", "measured")})
        return rows

    rewrite_table(box_dir, change)
    metrics = box_report.generate(box_dir, tiny_box["pilot_dir"], tmp_path / "readout", skip_tests=True)
    assert metrics["table"]["problems"] == []                    # the counts cannot see it
    broken = metrics["table"]["series_not_whole"]
    assert list(broken) == ["box.distance D3.2e.g208|g408"]
    assert "the first is frame 3" in broken["box.distance D3.2e.g208|g408"]
    assert "frame 2 is given more than once" in broken["box.distance D3.2e.g208|g408"]
    pair = metrics["pairs"]["g208|g408"]
    assert not pair["complete"] and list(pair["incomplete"]) == ["D3.2e"] and pair["missing"] == []
    adequacy = metrics["adequacy"]
    assert adequacy["candidates"]["g208"]["status"] == "NOT RUN"
    assert "D3.2e (1 of" in adequacy["candidates"]["g208"]["reason"]
    assert adequacy["candidates"]["nom"]["status"] == adequacy["candidates"]["wide"]["status"] == "MEASURED"
    assert status_of(metrics)["coverage"] == "NOT MET"
    assert box_report.facts(metrics)["adequate_rule_g208"] == "not measured"
    assert "not compared with the reference at every frame for D3.2e" in (
        tmp_path / "readout" / "report.md").read_text()


def test_a_table_that_is_not_the_file_its_check_hashed_is_not_read(tiny_box, tiny_tables, clone_run):
    """Every count matches. One value was changed after the check."""
    box_dir = clone_run(tiny_box["box_dir"], "box-t01")

    def change(rows: list[dict]) -> list[dict]:
        row = next(row for row in rows if row["comparison_id"] == "box.distance" and row["step"] == "5")
        row["measured"] = "0.000000000e+00"
        return rows

    rewrite_table(box_dir, change)
    metrics = box_readout.build(box_dir, tiny_box["pilot_dir"], [], None, {"status": "NOT RUN"})
    assert metrics["table"]["withheld"] == "all"
    assert metrics["table"]["problems"] == ["the table is not the file the check hashed"]
    assert status_of(metrics)["table"] == "NOT MET"
    assert metrics["adequacy"]["status"] == "NOT RUN"
    assert metrics["reliability"]["number_drift"] is None
    assert metrics["verdict"] != "READY FOR REVIEW"


@pytest.mark.parametrize("steps, times, values, said", [
    ([0, 1, 2, 3], [0.0, 0.5, 1.0, 1.5], [0.0, 1.0, 2.0, 3.0], None),
    ([0, 2, 3], [0.0, 1.0, 1.5], [0.0, 2.0, 3.0], "1 of 4 frames absent, the first is frame 1"),
    ([0], [0.0], [0.0], "3 of 4 frames absent, the first is frame 1"),
    ([0, 1, 1, 2, 3], [0.0, 0.5, 0.5, 1.0, 1.5], [0.0, 1.0, 1.0, 2.0, 3.0], "frame 1 is given more than once"),
    ([0, 1, 2, 3, 4], [0.0, 0.5, 1.0, 1.5, 2.0], [0.0] * 5, "frame 4 is not a frame of the run"),
    ([0, 1, 2, 3], [0.0, 0.5, 1.1, 1.5], [0.0, 1.0, 2.0, 3.0], "frame 2 carries the time 1.1 a.u."),
    ([0, 1, 2, 3], [0.0, 0.5, 1.0, 1.5], [0.0, 1.0, float("nan"), 3.0], "frame 2 holds no finite value"),
    ([0, 1, 2, 3], [0.0, 0.5, 1.0, 1.5], [0.0, float("inf"), 2.0, 3.0], "frame 1 holds no finite value"),
])
def test_a_series_is_whole_only_with_every_frame_once_at_its_time(steps, times, values, said):
    series = {"step": np.array(steps), "time_au": np.array(times), "value": np.array(values)}
    problem = box_readout.series_problem(series, np.array([0.0, 0.5, 1.0, 1.5]))
    assert (problem is None) if said is None else (said in problem)


def test_a_crossing_is_named_by_its_stored_frame_and_not_by_its_place_in_the_array():
    series = {"step": np.array([5, 6, 7]), "time_au": np.array([0.25, 0.3, 0.35]),
              "value": np.array([1e-7, 2e-6, 3e-6])}
    assert box_readout.crossing(series, 1e-6) == {"status": "MEASURED", "step": 6, "time_au": 0.3}


def test_the_adequate_samples_in_the_report_follow_from_the_saved_rows(tiny_report):
    """Recomputed from the saved rows for every candidate and level: every adequate sample is
    inside the level and certified, the next sample is the first that is not, and the
    intervals shown count to the last adequate sample."""
    rows, metrics = residual_rows(tiny_report["out"]), tiny_report["metrics"]
    text = (tiny_report["out"] / "report.md").read_text()
    final = metrics["adequacy"]["final_step"]

    def first_above(comparison_id: str, label: str, level: float) -> int | None:
        found = []
        for family, sector in ((f, s) for f in check.SENTINELS for s in check.SECTORS):
            values = np.array([float(r["measured"]) for r in sorted(
                (r for r in rows if r["comparison_id"] == comparison_id
                 and (r["family"], r["sector"], r["grid"]) == (family, sector, label)),
                key=lambda r: int(r["step"]))])
            assert values.size == final + 1
            above = np.flatnonzero(values > level)
            found += [int(above[0])] if above.size else []
        return min(found) if found else None

    for candidate in check.BOX_CANDIDATES:
        for level, name in ((1e-6, STRICT), (1e-4, RULE)):
            entry = metrics["adequacy"]["candidates"][candidate]["levels"][name]
            departs = first_above("box.distance", f"{candidate}|{check.BOX_REFERENCE}", level)
            lapses = first_above("box.certificate", f"{check.BOX_REFERENCE}|{check.BOX_CERTIFIER}@{candidate}",
                                 box.CERTIFICATE_MARGIN * level)
            ends = [step for step in (departs, lapses) if step is not None]
            excluded = min(ends) if ends else None
            assert entry["first_excluded_step"] == excluded
            assert entry["last_adequate_step"] == (final if excluded is None else excluded - 1 if excluded
                                                   else None)
            assert entry["status"] == ("NOT CROSSED" if excluded is None else
                                       "UNCERTIFIED" if lapses is not None and lapses == excluded
                                       else "CROSSED")
        rule = metrics["adequacy"]["candidates"][candidate]["levels"][RULE]
        assert f"{box_report.usable_intervals(rule)} of {final} intervals" in text


def test_a_crossing_in_the_table_ends_the_adequate_duration_one_sample_earlier(tiny_box, tiny_tables,
                                                                             clone_run, tmp_path):
    """The tiny runs never reach their walls, so a crossing is written into a copy of the table:
    one system of the smallest box is above both levels from frame 10 on. The report must
    count to frame 9."""
    box_dir = clone_run(tiny_box["box_dir"], "box-t01")
    forget_table_hash(box_dir)

    def change(rows: list[dict]) -> list[dict]:
        for row in rows:
            if (row["comparison_id"], row["family"], row["sector"], row["grid"]) == (
                    "box.distance", "D3", "2e", f"nom|{check.BOX_REFERENCE}") and int(row["step"]) >= 10:
                row["measured"] = "2.000000000e-04"
        return rows

    rewrite_table(box_dir, change)
    metrics = box_report.generate(box_dir, tiny_box["pilot_dir"], tmp_path / "readout", skip_tests=True)
    final = metrics["adequacy"]["final_step"]
    dt_au = metrics["adequacy"]["run_end_au"] / final
    for name in (RULE, STRICT):
        entry = metrics["adequacy"]["candidates"]["nom"]["levels"][name]
        assert (entry["status"], entry["limiting_system"]) == ("CROSSED", "D3.2e")
        assert (entry["first_excluded_step"], entry["last_adequate_step"]) == (10, 9)
        assert entry["first_excluded_au"] == pytest.approx(10 * dt_au)
        assert entry["adequate_through_au"] == pytest.approx(9 * dt_au)
        assert entry["against_certifier_au"] == "not crossed"
    rule = metrics["adequacy"]["candidates"]["nom"]["levels"][RULE]
    assert box_report.usable_intervals(rule) == 9
    assert box_report.usable_starts(rule) == 2            # starts 0 and 1 have targets up to frame 9
    named = box_report.facts(metrics)
    assert named["adequate_rule_nom_au"] == f"{9 * dt_au:.2f}"
    assert named["first_above_rule_nom_au"] == f"{10 * dt_au:.2f}"
    assert named["intervals_nom_adequate"] == "9" and named["starts_nom_adequate"] == "2"
    text = (tmp_path / "readout" / "report.md").read_text()
    assert f"9 of {final} intervals, 2 starts" in text
    assert f"{9 * dt_au:.2f} a.u. (first sample above at {10 * dt_au:.2f} a.u., D3.2e" in text
    assert metrics["adequacy"]["candidates"]["wide"]["levels"][RULE]["status"] == "NOT CROSSED"


def test_from_stored_series_to_adequacy_the_first_failing_sample_is_left_out():
    """The whole path on the three first failing frames of box-001, through the functions the
    report uses: series, pair tables, certificate, rule, intervals and starts."""
    frames = np.arange(FINAL_STEP + 1)
    first_rule = {"nom": 218, "wide": 294, "g208": 370}
    first_strict = {"nom": 127, "wide": 173, "g208": 217}

    def series(rule: int | None, strict: int | None, later: int = 0) -> dict:
        value = np.full(frames.size, 5e-7)
        if strict is not None:
            value[frames >= strict + later] = 5e-5
        if rule is not None:
            value[frames >= rule + later] = 2e-4
        return {"step": frames, "time_au": T_AU, "value": value}

    distances, bounds = {}, {}
    for family in check.SENTINELS:
        for sector in check.SECTORS:
            later = 0 if (family, sector) == ("D3", "2e") else 40      # D3.2e departs first
            for small, large in check.BOX_PAIRS:
                held = (first_rule.get(small), first_strict.get(small)) if small in first_rule else (None, None)
                distances[family, sector, f"{small}|{large}"] = series(*held, later)
            for candidate in check.BOX_CANDIDATES:
                bounds[family, sector, f"{check.BOX_REFERENCE}|{check.BOX_CERTIFIER}@{candidate}"] = {
                    "step": frames, "time_au": T_AU, "value": np.zeros(frames.size)}
    tables = box_readout.pair_tables({}, distances, {})
    result = box_readout.adequacy(tables, box_readout.certificate(bounds), T_AU)
    expected = {"nom": (217, 10.85, 210, 126, 6.3), "wide": (293, 14.65, 286, 172, 8.6),
                "g208": (369, 18.45, 362, 216, 10.8)}
    for candidate, (last, through, starts, last_strict, through_strict) in expected.items():
        rule, strict = (result["candidates"][candidate]["levels"][name] for name in (RULE, STRICT))
        assert (rule["status"], rule["limiting_system"]) == ("CROSSED", "D3.2e")
        assert (rule["last_adequate_step"], rule["adequate_through_au"]) == (last, through)
        assert rule["first_excluded_step"] == last + 1
        assert (box_report.usable_intervals(rule), box_report.usable_starts(rule)) == (last, starts)
        assert (strict["last_adequate_step"], strict["adequate_through_au"]) == (last_strict, through_strict)
        value = distances["D3", "2e", f"{candidate}|{check.BOX_REFERENCE}"]["value"]
        assert value[last] <= 1e-4 < value[last + 1]


def test_without_a_pilot_nothing_is_read_from_one_and_the_verdict_is_withheld(tiny_box, tiny_tables):
    """Found by Athena on pull request 10: this call gave pilot NOT RUN beside reused_evidence MET."""
    metrics = box_readout.build(tiny_box["box_dir"], None, [], None, {"status": "NOT RUN"})
    assert metrics["pilot"]["status"] == "NOT RUN" and metrics["pilot"]["binding"]["status"] == "NOT RUN"
    assert status_of(metrics)["reused_evidence"] == "NOT RUN"
    assert metrics["pilot_edges"]["status"] == "NOT RUN"
    assert metrics["dataset"]["repeats"]["status"] == metrics["dataset"]["diversity"]["status"] == "NOT RUN"
    assert metrics["verdict"] == "BLOCKED"


def test_a_pilot_other_than_the_one_the_box_check_accepted_is_refused(tiny_box, tiny_tables, clone_run,
                                                                     tmp_path):
    """The same archives under a later check are not the evidence the box check accepted."""
    other = clone_run(tiny_box["pilot_dir"], "pilot-t01")
    check.check("b", other, calibration_dir=tiny_box["calibration_dir"])
    metrics = box_report.generate(tiny_box["box_dir"], other, tmp_path / "readout", skip_tests=True)
    binding = metrics["pilot"]["binding"]
    assert binding["status"] == "REFUSED"
    assert "not the one the box check accepted" in binding["reason"] and "check_id" in binding["reason"]
    assert status_of(metrics)["reused_evidence"] == "NOT MET"
    assert metrics["verdict"] != "READY FOR REVIEW"
    assert metrics["pilot_edges"]["status"] == "NOT RUN"
    assert "the pilot cannot be used" in metrics["pilot_edges"]["reason"]
    assert metrics["dataset"]["trajectories"] == 0
    assert "nom" not in metrics["costs"].get("boxes", {})       # the pilot's timings are not read
    assert "maps.png" not in metrics["figures"]                 # nor its densities
    assert "Nothing was read from it" in (tmp_path / "readout" / "report.md").read_text()
    # What the box check itself measured does not depend on the directory given to the report.
    assert metrics["adequacy"]["status"] == "MEASURED"


def test_a_pilot_that_changed_since_its_check_is_refused(tiny_box, tiny_tables, clone_run,
                                                        rewrite_archive):
    stale = clone_run(tiny_box["pilot_dir"], "pilot-t01")
    trajectory_id = check.tid("S3", "2e", "nom", "B+")

    def change(fields: dict) -> None:
        fields["n"][1] *= 1.0 + 1e-9

    rewrite_archive(stale, trajectory_id, change)
    metrics = box_readout.build(tiny_box["box_dir"], stale, [], None, {"status": "NOT RUN"})
    binding = metrics["pilot"]["binding"]
    assert binding["status"] == "REFUSED" and "no longer stands" in binding["reason"]
    assert str(stale.parent) not in binding["reason"] and "pilot-t01" in binding["reason"]
    assert status_of(metrics)["reused_evidence"] == "NOT MET"
    assert metrics["pilot_edges"]["status"] == "NOT RUN" and metrics["verdict"] != "READY FOR REVIEW"


def test_the_verdict_is_ready_only_with_a_bound_pilot_a_whole_table_and_another_run(
        tiny_box, tiny_tables, tmp_path):
    """End to end on the tiny runs, with a real repeat of the box stage and its comparison."""
    box_dir, pilot_dir = tiny_box["box_dir"], tiny_box["pilot_dir"]
    repeat = tmp_path / "box-r01"
    run.execute("box", repeat, pilot_dir=pilot_dir, allow_dirty=True, command="test")
    check.check("box", repeat, pilot_dir=pilot_dir)
    compared = tmp_path / "box-r01-compare"
    assert compare_runs.main([str(box_dir), str(repeat), "--out", str(compared)]) == 0
    outcome = tiny_box["box_outcome"]
    scorecard = tmp_path / "scorecard-box.json"
    scorecard.write_text(json.dumps({
        "status": "RUN", "complete": True, "reviewer": "claude-numerics", "blind": True,
        "reviewed_code_sha": tiny_box["box_record"]["sessions"][-1]["code_sha"],
        "checker_code_sha": outcome["checker_code_sha"], "run_id": outcome["run_id"],
        "check_id": outcome["check_id"], "disclosures": [], "blind_spots": [],
        "predictions": {"held": 1, "missed": 0, "not_testable": 0}, "corruptions": [],
        "recommendation": "pass", "summary": "Recorded for the test."}))
    tests = {"status": "RUN", "exit_status": 0, "summary": "passed, for the test"}

    def decided(pilot: Path | None = pilot_dir, comparisons: tuple = (compared,)) -> dict:
        return box_readout.build(box_dir, pilot, list(comparisons), scorecard, tests)

    ready = decided()
    assert ready["verdict"] == "READY FOR REVIEW", ready["verdict_reasons"]
    assert set(status_of(ready).values()) == {"MET"}
    # The command of the report without its reproduction argument: no reproduction in evidence.
    without = decided(comparisons=())
    assert without["verdict"] == "BLOCKED" and status_of(without)["reproducibility"] == "NOT RUN"
    assert decided(pilot=None)["verdict"] == "BLOCKED"
    # A comparison of the run with a copy of itself, written by hand past the command's refusal.
    forged = tmp_path / "forged-compare"
    forged.mkdir()
    record = json.loads((compared / "comparison.json").read_text())
    record.update({"reproduction_run": record["recorded_run"],
                   "reproduction_manifest_sha256": record["recorded_manifest_sha256"]})
    (forged / "comparison.json").write_text(json.dumps(record))
    refused = decided(comparisons=(forged,))
    assert refused["verdict"] == "BLOCKED" and not refused["reproductions"][0]["counts"]
    # Found by the reviewer: a reproduction that disagrees is not outvoted by one that agrees.
    failed = tmp_path / "failed-compare"
    failed.mkdir()
    record = json.loads((compared / "comparison.json").read_text())
    record.update({"reproduction_run": "box-r02", "reproduction_manifest_sha256": "f" * 64, "ok": False,
                   "problems": ["D3.2e.g208.B+: max D 1.000e-03 exceeds 1e-06"]})
    (failed / "comparison.json").write_text(json.dumps(record))
    outvoted = decided(comparisons=(compared, failed))
    assert status_of(outvoted)["reproducibility"] == "NOT MET" and outvoted["verdict"] == "REVISE"
    assert "box-r02" in outvoted["verdict_reasons"][0]


def test_the_two_largest_boxes_are_compared_on_the_points_of_each_candidate(tiny_report):
    """The measured agreement is recomputed here by plain slicing, and equals the stored table."""
    metrics, box_dir = tiny_report["metrics"], tiny_report["box_dir"]
    agreement = metrics["agreement"]
    assert agreement["status"] == "MEASURED" and agreement["series_compared_with_table"] == 18
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, tiny_report["root"])
        stored = check.load_run(box_dir)
        reference = stored.trajectory(check.tid("D3", "2e", check.BOX_REFERENCE, "B+"))
        certifier = stored.trajectory(check.tid("D3", "2e", check.BOX_CERTIFIER, "B+"))
        points = check.VARIANTS["nom"][0]
    dx_bohr = reference["x"][1] - reference["x"][0]
    inner = [n[:, (n.shape[1] - points) // 2: (n.shape[1] + points) // 2]
             for n in (reference["n"], certifier["n"])]
    d = dx_bohr * np.abs(inner[0] - inner[1]).sum(axis=1) / (2 * 2)
    held = agreement["windows"]["nom"]
    assert held["points"] == points
    assert held["by_system"]["D3.2e"]["max"] == pytest.approx(d.max(), rel=1e-12, abs=1e-18)
    assert held["by_system"]["D3.2e"]["final"] == pytest.approx(d[-1], rel=1e-12, abs=1e-18)
    assert held["largest"]["value"] == max(entry["max"] for entry in held["by_system"].values())
    # The table stores nine significant figures of twice this distance plus the number slack.
    largest = max(window["largest"]["value"] for window in agreement["windows"].values())
    assert agreement["largest_difference_from_table"] <= 2e-9 * largest + 1e-15


def test_the_cautious_probe_radius_is_the_speed_limit_alone():
    """On the real grids: 2 x 80.9 - 20.9 - (32 - 15) x 5 = 55.9 bohr."""
    assert box_readout.speed_limit_radius(15.0) == pytest.approx(55.9, abs=1e-9)
    assert box_readout.speed_limit_radius(32.0) == pytest.approx(2 * 80.9 - 20.9, abs=1e-9)


def test_the_probe_sensitivity_applies_the_rule_again_and_leaves_the_protocol_result(tiny_report):
    metrics = tiny_report["metrics"]
    sensitivity = metrics["sensitivity"]
    assert sensitivity["status"] == "MEASURED"
    assert len(sensitivity["changes"]) == len(check.BOX_CANDIDATES) * len(box.LEVELS)
    for change in sensitivity["changes"]:
        protocol = metrics["adequacy"]["candidates"][change["candidate"]]["levels"][change["level"]]
        assert change["last_adequate_step"]["protocol"] == protocol["last_adequate_step"]
        assert change["status"]["protocol"] == protocol["status"]
        lapses = change["lapse_au"]
        if sensitivity["radius_bohr"] <= sensitivity["protocol_radius_bohr"]:
            # A probe further in sees more mass, so the certificate can only lapse sooner.
            assert sensitivity["probe"]["mass"] >= sensitivity["protocol_probe"]["mass"]
            if lapses["protocol"] is not None:
                assert lapses["sensitivity"] is not None and lapses["sensitivity"] <= lapses["protocol"]
    named = box_report.facts(metrics)
    assert named["sensitivity_adequacy"] in ("no adequate duration changes", "an adequate duration changes")


def test_the_report_prints_the_command_that_made_it(tiny_report, tmp_path):
    metrics = tiny_report["metrics"]
    assert metrics["readout_revision"] == 2
    assert f"This report was made with: {metrics['command']}" in (tiny_report["out"] / "report.md").read_text()
    root = report.PROJECT_ROOT
    command = box_report.command_line(
        root / "runs/E001/box-001", root / "runs/E001/pilot-001",
        [root / "runs/E001/box-r01-compare-2", tmp_path / "elsewhere" / "cal-r03-compare-2"],
        root / "runs/E001/box-001/readout-r2", False)
    assert command == (
        "python experiments/E001/box_report.py --box runs/E001/box-001 --pilot runs/E001/pilot-001 "
        "--reproduction runs/E001/box-r01-compare-2 --reproduction cal-r03-compare-2 "
        "--out runs/E001/box-001/readout-r2")
    assert str(tmp_path) not in command                 # no machine path leaves with the report
    parsed = box_report.argument_parser().parse_args(shlex.split(command)[2:])
    assert [path.as_posix() for path in parsed.reproduction] == ["runs/E001/box-r01-compare-2",
                                                                 "cal-r03-compare-2"]
    assert parsed.box.as_posix() == "runs/E001/box-001" and not parsed.skip_tests
    # Every --reproduction the notes list for the report is one the documented command carries.
    listed = box_report.NOTES.read_text()
    assert "--reproduction runs/E001/box-r01-compare-2" in listed


def test_the_reader_review_counts_only_while_the_reader_is_as_reviewed(tmp_path):
    assert box_report.reader_review(tmp_path)["status"] == "NOT RUN"
    assert "has not been reviewed" in box_report.reader_review_text(box_report.reader_review(tmp_path))
    head = check.generator.git("rev-parse", "HEAD")
    path = tmp_path / "readout-box-r2.json"
    path.write_text(json.dumps({"reviewer": "claude-numerics", "recommendation": "pass"}))
    assert "lacks reviewed_code_sha, summary" in box_report.reader_review(tmp_path)["reason"]
    path.write_text(json.dumps({"reviewer": "claude-numerics", "recommendation": "pass",
                                "reviewed_code_sha": "0" * 40, "summary": "For the test."}))
    unknown = box_report.reader_review(tmp_path)
    assert unknown["status"] == "RUN" and not unknown["reader_unchanged"]
    assert "have changed since that review" in box_report.reader_review_text(unknown)
    assert head is not None


def test_a_note_becomes_paragraphs_and_tables():
    document = report.Document()
    box_report.add_note(document, "First line\nof one paragraph.\n\n| A | B |\n| --- | --- |\n"
                                  "| 1 | two words |\n| 3 | 4 |\n\nLast paragraph.")
    assert [element[0] for element in document] == ["p", "table", "p"]
    assert document[0][1] == "First line of one paragraph."
    assert document[1][1] == ["A", "B"] and document[1][2] == [["1", "two words"], ["3", "4"]]


def test_the_pdf_copy_drops_inline_marks_and_the_markdown_keeps_them():
    document = report.Document()
    document.h(2, "A `code` heading")
    document.p("**Bold.** Text with `code`.")
    document.table(["`a`"], [["**b**"]], [1.0])
    document.figure("x.png", "Caption with `code`")
    document.page_break()
    cleaned = box_report.plain(document)
    assert cleaned[0] == ("h", 2, "A code heading") and cleaned[1] == ("p", "Bold. Text with code.")
    assert cleaned[2][1:3] == (["a"], [["b"]]) and cleaned[3] == ("figure", "x.png", "Caption with code")
    assert cleaned[4] == document[4]
    assert "**Bold.**" in report.to_markdown(document)


def test_window_counts_and_tokens_match_the_architecture_guide():
    counted = box_readout.window_counts()["32"]
    assert counted["intervals"] == 640
    assert counted["per_trajectory"] == {"eight_targets": 633, "nine_targets": 632, "padded": 7}
    assert counted["per_split_and_sector"]["train"]["eight_targets"] == 744408
    assert box_readout.window_counts()["16"]["per_trajectory"]["eight_targets"] == 313
    assert {name: held["tokens_per_window"] for name, held in box_readout.tokens().items()} == {
        "nom": 128, "wide": 168, "g208": 208}


def earlier_report(directory: Path, run_dir: Path, table_sha256: str) -> None:
    """Write what revision 1 of a report commits about a run: its identity and its table hash."""
    stage = box_readout.box_stage(run_dir)
    directory.mkdir()
    (directory / "residuals.sha256").write_text(f"{table_sha256}  residuals.csv\n")
    (directory / "metrics.json").write_text(json.dumps({"box": {
        "run_id": stage["run_id"], "manifest_sha256": stage["manifest_sha256"],
        "check": {"check_id": stage["check"]["check_id"]}}}))


def test_one_changed_value_in_a_table_whose_hash_was_committed_is_refused(tiny_box, tiny_tables,
                                                                          clone_run, tmp_path, monkeypatch):
    """Found by the reviewer on box-001: the check recorded no hash, every count matched, and
    one value moved from above the level to below it still gave READY. The hash committed with
    revision 1 of the report now holds the table."""
    box_dir = clone_run(tiny_box["box_dir"], "box-t01")
    forget_table_hash(box_dir)
    table = check_dir_of(box_dir) / "residuals.csv"
    earlier_report(tmp_path / "report-box", box_dir, hashlib.sha256(table.read_bytes()).hexdigest())
    monkeypatch.setattr(box_readout, "EARLIER_REPORT", tmp_path / "report-box")
    untouched = box_readout.build(box_dir, tiny_box["pilot_dir"], [], None, {"status": "NOT RUN"})
    assert untouched["table"]["problems"] == [] and status_of(untouched)["table"] == "MET"
    assert "the hash committed with revision 1" in next(
        row["note"] for row in untouched["conditions"]["conditions"] if row["id"] == "table")

    def change(rows: list[dict]) -> list[dict]:
        row = next(row for row in rows if row["comparison_id"] == "box.distance" and row["step"] == "5")
        row["measured"] = "0.000000000e+00"
        return rows

    rewrite_table(box_dir, change)
    metrics = box_readout.build(box_dir, tiny_box["pilot_dir"], [], None, {"status": "NOT RUN"})
    assert metrics["table"]["withheld"] == "all"
    assert metrics["table"]["problems"] == [
        "the table is not the file revision 1 of the report committed the hash of"]
    assert status_of(metrics)["table"] == "NOT MET" and metrics["adequacy"]["status"] == "NOT RUN"
    assert metrics["verdict"] != "READY FOR REVIEW"
    # With no hash on record anywhere, the counts cannot see the change, and the note says so.
    monkeypatch.setattr(box_readout, "EARLIER_REPORT", tmp_path / "absent")
    unseen = box_readout.build(box_dir, tiny_box["pilot_dir"], [], None, {"status": "NOT RUN"})
    assert status_of(unseen)["table"] == "MET"
    assert "a changed value would not be seen" in next(
        row["note"] for row in unseen["conditions"]["conditions"] if row["id"] == "table")


def test_the_committed_hash_applies_to_the_run_it_was_committed_for(tiny_box, tiny_tables, clone_run,
                                                                   tmp_path, monkeypatch):
    stage = box_readout.box_stage(tiny_box["box_dir"])
    earlier_report(tmp_path / "report-box", tiny_box["box_dir"], "a" * 64)
    monkeypatch.setattr(box_readout, "EARLIER_REPORT", tmp_path / "report-box")
    assert box_readout.committed_table_hash(stage) == ("a" * 64, None)
    # Another run, or another check of this one: revision 1 said nothing about it.
    assert box_readout.committed_table_hash({**stage, "run_id": "box-t02"}) == (None, None)
    assert box_readout.committed_table_hash({**stage, "check": {"check_id": "check-999"}}) == (None, None)
    assert box_readout.committed_table_hash({"status": "NOT RUN"}) == (None, None)
    # Found by the reviewer: the manifest hash comes from a run record that nothing binds, and
    # changing that one field released the run from the committed hash. It is refused instead.
    held, problem = box_readout.committed_table_hash({**stage, "manifest_sha256": "x" * 64})
    assert held is None and "another manifest" in problem
    box_dir = clone_run(tiny_box["box_dir"], "box-t01")
    forget_table_hash(box_dir)
    record_path = box_dir / "run.json"
    record = json.loads(record_path.read_text())
    record["manifest_sha256"] = "x" * 64
    record_path.write_text(json.dumps(record))
    metrics = box_readout.build(box_dir, tiny_box["pilot_dir"], [], None, {"status": "NOT RUN"})
    assert metrics["table"]["withheld"] == "all" and not metrics["table"]["counts_compared"]
    assert any("another manifest" in problem for problem in metrics["table"]["problems"])
    assert status_of(metrics)["table"] == "NOT MET" and metrics["adequacy"]["status"] == "NOT RUN"
    monkeypatch.setattr(box_readout, "EARLIER_REPORT", tmp_path / "absent")
    assert box_readout.committed_table_hash(stage) == (None, None)


def test_the_paragraph_on_the_table_says_what_was_compared_and_how_it_fared():
    """Found by the reviewer: a table refused by a hash was described by its row counts, which
    matched, and as held by no record, when a record held it and differed."""
    base = {"rows_read": 10, "rows_recorded": 10, "sha256": "b" * 64, "series_not_whole": {}}
    sound = box_report.table_paragraph({**base, "problems": [], "counts_compared": True, "hashes": [
        {"held_by": "revision 1 of the report", "equal": True}]})
    assert "It equals the hash that revision 1 of the report recorded." in sound
    assert "The row count of every comparison equals the check's." in sound
    assert "The check itself was made before checks recorded a hash" in sound
    refused = box_report.table_paragraph({**base, "counts_compared": False, "hashes": [
        {"held_by": "revision 1 of the report", "equal": False}],
        "problems": ["the table is not the file revision 1 of the report committed the hash of"]})
    assert "It DIFFERS from the hash that revision 1 of the report recorded." in refused
    assert "refused before its row counts were compared" in refused and "Nothing was read from it" in refused
    assert "No record holds" not in refused and "equals the check's" not in refused
    by_check = box_report.table_paragraph({**base, "counts_compared": False, "hashes": [
        {"held_by": "the check", "equal": False}], "problems": ["the table is not the file the check hashed"]})
    assert "It DIFFERS from the hash that the check recorded." in by_check and "equals the hash" not in by_check
    bare = box_report.table_paragraph({**base, "problems": [], "counts_compared": True, "hashes": []})
    assert "No record holds a hash of this table" in bare and "a changed value would not be seen" in bare
    counts = box_report.table_paragraph({**base, "counts_compared": True, "hashes": [],
                                         "problems": ["box.distance has 1 rows where the check recorded 9"]})
    assert "Row counts that differ from the check's: box.distance has 1 rows" in counts


def test_a_refused_pilot_given_as_the_current_directory_keeps_its_message(tiny_box, tiny_tables,
                                                                         monkeypatch):
    """Only the leading directory of the message is replaced, never the text after it."""
    here = Path(".")

    def refuse(run_dir, stage):
        raise evidence.EvidenceError(f"{run_dir}: check-003 did not finish. It has no outcome.")

    monkeypatch.setattr(evidence, "accepted_check", refuse)
    binding = box_readout.bound_pilot(here, box_readout.box_stage(tiny_box["box_dir"]))
    assert binding["status"] == "REFUSED"
    assert binding["reason"].endswith(": check-003 did not finish. It has no outcome.")
    assert here.resolve().name in binding["reason"]


def test_the_reader_review_is_tied_to_the_working_tree_and_not_only_to_the_commit(tmp_path, monkeypatch):
    """Found by the reviewer: an uncommitted edit of a reader file was invisible to the tie."""
    (tmp_path / "readout-box-r2.json").write_text(json.dumps({
        "reviewer": "claude-numerics", "recommendation": "pass", "reviewed_code_sha": "c" * 40,
        "summary": "For the test."}))
    asked = []

    def git(*args: str) -> str | None:
        asked.append(args)
        return ""                      # `git diff --quiet` succeeded: no difference

    monkeypatch.setattr(check.generator, "git", git)
    assert box_report.reader_review(tmp_path)["reader_unchanged"]
    assert asked[0][:3] == ("diff", "--quiet", "c" * 40) and "HEAD" not in asked[0]
    assert "experiments/E001/box_notes.md" in asked[0] and "experiments/E001/box_readout.py" in asked[0]
    monkeypatch.setattr(check.generator, "git", lambda *args: None)     # a difference, or no such commit
    changed = box_report.reader_review(tmp_path)
    assert not changed["reader_unchanged"]
    assert "have changed since that review" in box_report.reader_review_text(changed)


def test_the_report_says_what_is_measured_and_what_is_estimated(tiny_report):
    """Athena's fifth finding had no test: the wording that keeps a comparison of finite boxes
    from reading as a bound against an unbounded domain."""
    text = (tiny_report["out"] / "report.md").read_text()
    for sentence in ("It is not a bound on the error of either against an unbounded domain",
                     "nothing here measures the error of a box against one",
                     "ESTIMATE, not a measurement",
                     "Measured: how far the two largest boxes agree",
                     "The propagator is not exactly zero ahead of that front",
                     "a measured agreement of two finite boxes and not a bound"):
        assert sentence in text, sentence
    assert "reference's error" not in text and "wall effect of at most" not in text
    # The certifier box is never a candidate, in the cost table as elsewhere.
    import re
    assert re.search(r"certifies the reference only \| \d+ \|", text)
    assert "run_dir" not in tiny_report["metrics"]["box"]
    assert ("WITH UNCOMMITTED CHANGES" in text) == bool(tiny_report["metrics"]["report_code_dirty"])
