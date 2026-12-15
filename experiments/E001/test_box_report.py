"""Tests of the box-study report: its numbers must follow from the saved tables, and missing
or uncertified evidence must never read as a result."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

import box
import box_readout
import box_report
import check
import report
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
    assert status == {"storage": "MET", "numerical": "MET", "reused_evidence": "MET",
                      "coverage": "MET", "reference": "MET", "reproducibility": "NOT RUN",
                      "independent_review": "NOT RUN", "tests": "NOT RUN"}
    assert metrics["verdict"] == "BLOCKED"
    text = (tiny_report["out"] / "report.md").read_text()
    assert "Verdict: BLOCKED" in text and "READY FOR REVIEW" not in text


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
    assert "NOT RUN (not compared with the reference for D3.2e)" in text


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

def crossings(rule_au: float | None, strict_au: float | None, system: str = "S3.2e") -> dict:
    def entry(time: float | None) -> dict:
        found = None if time is None else {"system": system, "time_au": time}
        return {"earliest": found, "latest": found, "not_crossed": [] if time is not None else [system]}
    return {"complete": True, "missing": [], "extremes": {f"crossing_{RULE}": entry(rule_au),
                                                          f"crossing_{STRICT}": entry(strict_au)}}


def certified(rule_lapse: float | None, strict_lapse: float | None) -> dict:
    def level(lapse: float | None) -> dict:
        return {"certified_throughout": lapse is None, "lapses_at_au": lapse,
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


def test_a_departure_inside_the_certified_span_sets_the_adequate_duration():
    result = box_readout.adequacy(tables_for(nom=crossings(10.9, 6.35)), certified(20.0, 9.0), 32.0)
    rule, strict = (result["candidates"]["nom"]["levels"][name] for name in (RULE, STRICT))
    assert (rule["status"], rule["adequate_until_au"], rule["limiting_system"]) == ("CROSSED", 10.9, "S3.2e")
    assert (strict["status"], strict["adequate_until_au"]) == ("CROSSED", 6.35)
    assert box_report.adequate_text(rule) == "10.90 a.u. (S3.2e)"
    assert box_report.adequate_text({**rule, "bracket_au": [10.75, 11.05]}) == (
        "10.90 a.u. (S3.2e, between 10.75 and 11.05)")


def test_the_bracket_is_the_earliest_of_each_end_over_the_systems():
    """Found by the reviewer: the system that crosses the level first need not be the one whose
    distance first passes 0.9 or 1.1 of it."""
    table = crossings(18.5, 10.85, system="D3.2e")
    table["systems"] = {
        "D3.2e": {"bracket_au": {RULE: [18.4, 19.15], STRICT: [10.85, 10.9]}},
        "A3.2e": {"bracket_au": {RULE: [18.05, 18.7], STRICT: [10.95, 11.0]}},
        "S3.1e": {"bracket_au": {RULE: [24.0, None], STRICT: [14.6, 14.65]}},
    }
    result = box_readout.adequacy(tables_for(g208=table), certified(None, None), 32.0)
    levels = result["candidates"]["g208"]["levels"]
    assert levels[RULE]["limiting_system"] == "D3.2e"
    assert levels[RULE]["bracket_au"] == [18.05, 18.7]
    assert levels[STRICT]["bracket_au"] == [10.85, 10.9]
    assert box_report.adequate_text(levels[RULE]) == "18.50 a.u. (D3.2e, between 18.05 and 18.70)"


def test_a_departure_in_the_very_frame_of_the_lapse_is_not_certified():
    result = box_readout.adequacy(tables_for(wide=crossings(14.7, 8.65)), certified(14.7, 8.7), 32.0)
    rule, strict = (result["candidates"]["wide"]["levels"][name] for name in (RULE, STRICT))
    assert (rule["status"], rule["adequate_until_au"], rule["departure_seen_au"]) == (
        "UNCERTIFIED", 14.7, 14.7)
    assert strict["status"] == "CROSSED"


def test_an_uncertified_reference_is_never_shown_as_certified():
    """The certificate lapses at 10 a.u. A departure seen at 15 a.u. is not a measured adequacy."""
    result = box_readout.adequacy(tables_for(g208=crossings(15.0, 12.0)), certified(10.0, 10.0), 32.0)
    for name in (RULE, STRICT):
        entry = result["candidates"]["g208"]["levels"][name]
        assert entry["status"] == "UNCERTIFIED" and entry["adequate_until_au"] == 10.0
        assert not entry["whole_run"]
        assert "reference not certified" in box_report.adequate_text(entry)
    assert result["candidates"]["g208"]["levels"][RULE]["departure_seen_au"] == 15.0


def test_no_departure_counts_as_the_whole_run_only_while_the_reference_is_certified():
    clean = box_readout.adequacy(tables_for(), certified(None, None), 32.0)
    assert clean["candidates"]["wide"]["levels"][RULE]["status"] == "NOT CROSSED"
    assert clean["smallest_adequate_for_whole_run"] == "nom"
    lapsed = box_readout.adequacy(tables_for(), certified(12.0, None), 32.0)
    entry = lapsed["candidates"]["wide"]["levels"][RULE]
    assert (entry["status"], entry["adequate_until_au"], entry["whole_run"]) == ("UNCERTIFIED", 12.0, False)
    assert lapsed["smallest_adequate_for_whole_run"] is None
    assert lapsed["candidates"]["wide"]["levels"][STRICT]["whole_run"]


def test_the_smallest_box_adequate_for_the_whole_run_is_named():
    result = box_readout.adequacy(tables_for(nom=crossings(10.9, 6.35), wide=crossings(14.0, 9.0)),
                                  certified(None, None), 32.0)
    assert result["smallest_adequate_for_whole_run"] == "g208"
    assert result["candidates"]["g208"]["levels"][RULE]["against_certifier_au"] == "not crossed"
    assert result["candidates"]["nom"]["levels"][RULE]["against_certifier_au"] == 10.9


def test_a_candidate_with_a_missing_system_has_no_adequacy():
    tables = tables_for()
    tables["wide|g408"] = {"complete": False, "missing": ["D3.1e"], "extremes": {}}
    result = box_readout.adequacy(tables, certified(None, None), 32.0)
    assert result["status"] == "PARTIAL"
    assert result["candidates"]["wide"]["status"] == "NOT RUN"
    assert "D3.1e" in result["candidates"]["wide"]["reason"]
    assert box_readout.adequacy(tables, {"status": "NOT RUN", "reason": "no run"}, 32.0)["status"] == "NOT RUN"


# ------------------------------------------------------------------------------------------
# Reproductions, notes and small pieces
# ------------------------------------------------------------------------------------------

def test_only_a_full_agreeing_repeat_of_this_run_at_its_revision_counts():
    stage = {"status": "RUN", "run_id": "box-001", "manifest_sha256": "m" * 64, "code_sha": "a" * 40,
             "check": {"check_id": "check-001"}}
    good = {"recorded_run": "box-001", "recorded_manifest_sha256": "m" * 64, "stage": "box",
            "recorded_check_id": "check-001", "recorded_code_sha": "a" * 40,
            "reproduction_code_sha": "a" * 40, "partial": False, "trajectories_compared": 36,
            "trajectories_planned": 36, "ok": True}
    assert box_readout.reproduction_counts(good, stage) == (True, "counts")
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
