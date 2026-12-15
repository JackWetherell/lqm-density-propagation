"""Tests of the report of the L and W validation: the rule is applied to the saved rows, the
first sample above a level is never part of what the box supports, and missing or altered
evidence never reads as a result."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

import box
import check
import compare_runs
import evidence
import lw_report
import report
import run
from conftest import apply_tiny

RULE, STRICT = "1e-04", "1e-06"
PAIR = "g408|g808"


@pytest.fixture(scope="session")
def tiny_lw_report(tiny_lw: dict, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Generate the report once from the tiny run, with the real notes file."""
    out = tmp_path_factory.mktemp("lw-report") / "readout"
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, tiny_lw["root"])
        metrics = lw_report.generate(tiny_lw["run_dir"], out, skip_tests=True)
    return {**tiny_lw, "out": out, "metrics": metrics}


def status_of(metrics: dict) -> dict:
    return {row["id"]: row["status"] for row in metrics["conditions"]["conditions"]}


def rewrite_table(run_dir: Path, change) -> None:
    """Rewrite a run's residual table and forget the hash its check recorded, as for a table
    made before checks recorded one. `change` maps the list of row dicts to a new list."""
    check_dir = evidence.latest_check(run_dir)[1]
    outcome = json.loads((check_dir / "outcome.json").read_text())
    outcome.pop("residuals_sha256", None)
    (check_dir / "outcome.json").write_text(json.dumps(outcome))
    path = check_dir / "residuals.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns, rows = reader.fieldnames, list(reader)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer_ = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer_.writeheader()
        writer_.writerows(change(rows))


# ------------------------------------------------------------------------------------------
# The generated report
# ------------------------------------------------------------------------------------------

def test_the_report_is_written_in_both_forms_with_its_figure(tiny_lw_report):
    out, metrics = tiny_lw_report["out"], tiny_lw_report["metrics"]
    for name in ("report.md", "report.pdf", "metrics.json", "residuals.csv", "residuals_summary.csv",
                 "manifest_compact.json", "figures/distance.png"):
        assert (out / name).stat().st_size > 0, name
    assert metrics["pdf_pages"] >= 3
    assert len(json.loads((out / "manifest_compact.json").read_text())) == 36
    text = (out / "report.md").read_text()
    assert f"This report was made with: {metrics['command']}" in text
    assert metrics["command"].startswith("python experiments/E001/lw_report.py --run lw-t01 --out readout")
    assert "run_dir" not in metrics["run"]
    for sentence in ("It compares two finite boxes", "Labelled as an estimate throughout",
                     "ESTIMATE of what the ±80.9 bohr box's own walls could add"):
        assert sentence in text, sentence


def test_without_review_and_reproduction_the_verdict_is_blocked(tiny_lw_report):
    metrics = tiny_lw_report["metrics"]
    assert status_of(metrics) == {
        "storage": "MET", "numerical": "MET", "table": "MET", "coverage": "MET", "independent": "MET",
        "reproducibility": "NOT RUN", "independent_review": "NOT RUN", "tests": "NOT RUN"}
    assert metrics["verdict"] == "BLOCKED"
    text = (tiny_lw_report["out"] / "report.md").read_text()
    assert "Verdict: BLOCKED" in text and "Verdict: READY FOR REVIEW" not in text


def test_the_rule_in_the_report_follows_from_the_saved_rows(tiny_lw_report):
    """Recomputed from the residual table for every drive, system and level."""
    with (tiny_lw_report["out"] / "residuals.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    applied = tiny_lw_report["metrics"]["rule"]
    assert applied["status"] == "MEASURED"
    final = applied["final_step"]
    for drive in check.LW_DRIVEN:
        entry = applied["drives"][drive]
        largest, firsts = 0.0, {RULE: [], STRICT: []}
        for family in check.SENTINELS:
            for sector in check.SECTORS:
                values = np.array([float(r["measured"]) for r in sorted(
                    (r for r in rows if r["comparison_id"] == "lw.distance"
                     and (r["family"], r["sector"], r["drive"], r["grid"]) == (family, sector, drive, PAIR)),
                    key=lambda r: int(r["step"]))])
                assert values.size == final + 1
                assert entry["by_system"][f"{family}.{sector}"]["max_d"] == values.max()
                largest = max(largest, values.max())
                for name, level in ((RULE, 1e-4), (STRICT, 1e-6)):
                    above = np.flatnonzero(values > level)
                    firsts[name] += [int(above[0])] if above.size else []
        assert entry["largest_d"]["value"] == largest
        for name in (RULE, STRICT):
            held = entry["levels"][name]
            first = min(firsts[name]) if firsts[name] else None
            assert held["first_above_step"] == first and held["exceeded"] == (first is not None)
            assert held["last_inside_step"] == (final if first is None else first - 1 if first else None)
        assert entry["status"] == ("NOT ACCEPTED" if firsts[RULE] else "ACCEPTED")
    assert applied["validated"] == all(e["status"] == "ACCEPTED" for e in applied["drives"].values())


def test_every_name_the_notes_quote_is_a_measured_value(tiny_lw_report):
    named = lw_report.facts(tiny_lw_report["metrics"])
    assert all(isinstance(value, str) for value in named.values())
    notes = report.load_notes(lw_report.NOTES, named)     # raises on an unknown name
    assert {"aim_and_method", "finding", "recommendation", "estimate", "commands"} <= set(notes)
    with pytest.raises(KeyError):
        "{no_such_measurement}".format_map(named)


# ------------------------------------------------------------------------------------------
# The rule on its own
# ------------------------------------------------------------------------------------------

DT_AU, FINAL = 0.05, 640
T_AU = np.round(DT_AU * np.arange(FINAL + 1), 9)


def distances(first_above: dict[tuple[str, str], int | None], *, low: float = 5e-7,
              high: float = 2e-4) -> dict:
    """Whole series for both drives and all six systems. A (drive, system) named in
    `first_above` is above the rule's level from that sample on."""
    frames, held = np.arange(FINAL + 1), {}
    for drive in check.LW_DRIVEN:
        for key in lw_report.systems():
            family, sector = key.split(".")
            value = np.full(frames.size, low)
            step = first_above.get((drive, key))
            if step is not None:
                value[frames >= step] = high
            held[family, sector, drive, PAIR] = {"step": frames, "time_au": T_AU, "value": value}
    return held


def test_a_drive_that_never_exceeds_the_level_is_accepted():
    applied = lw_report.rule(distances({}), {}, {}, T_AU)
    assert applied["status"] == "MEASURED" and applied["validated"]
    for drive in check.LW_DRIVEN:
        entry = applied["drives"][drive]
        held = entry["levels"][RULE]
        assert entry["status"] == "ACCEPTED" and not held["exceeded"]
        assert (held["last_inside_step"], held["inside_through_au"]) == (640, 32.0)
        assert lw_report.result_text(entry).startswith("accepted: D stays within 10⁻⁴ at every sample")
    assert lw_report.facts_text_validated(applied) == "accepted for both L and W"


@pytest.mark.parametrize("first, last, through", [(427, 426, 21.3), (640, 639, 31.95), (1, 0, 0.0)])
def test_the_first_sample_above_the_level_is_not_part_of_what_the_box_supports(first, last, through):
    applied = lw_report.rule(distances({("L", "D3.2e"): first, ("L", "A3.2e"): 640}), {}, {}, T_AU)
    entry = applied["drives"]["L"]
    held = entry["levels"][RULE]
    assert entry["status"] == "NOT ACCEPTED" and not applied["validated"]
    assert (held["first_above_step"], held["limiting_system"]) == (first, "D3.2e")
    assert (held["last_inside_step"], held["inside_through_au"]) == (last, through)
    assert f"so the box agrees through {through:.2f} a.u." in lw_report.result_text(entry)
    assert applied["drives"]["W"]["status"] == "ACCEPTED"
    assert lw_report.facts_text_validated(applied) == "not accepted for both L and W"


def test_a_level_exceeded_at_sample_0_leaves_no_sample():
    applied = lw_report.rule(distances({("W", "S3.1e"): 0}), {}, {}, T_AU)
    held = applied["drives"]["W"]["levels"][RULE]
    assert (held["first_above_step"], held["last_inside_step"], held["inside_through_au"]) == (0, None, None)
    assert "so the box agrees through no sample" in lw_report.result_text(applied["drives"]["W"])


def test_a_value_exactly_at_the_level_is_inside_it():
    applied = lw_report.rule(distances({("L", "S3.2e"): 100}, high=1e-4), {}, {}, T_AU)
    assert applied["drives"]["L"]["status"] == "ACCEPTED"


def test_a_system_without_a_whole_series_leaves_its_drive_unmeasured():
    held = distances({})
    del held["A3", "2e", "L", PAIR]
    applied = lw_report.rule(held, {}, {}, T_AU)
    assert applied["status"] == "PARTIAL" and not applied["validated"]
    assert applied["drives"]["L"]["status"] == "NOT RUN" and "A3.2e" in applied["drives"]["L"]["reason"]
    assert applied["drives"]["W"]["status"] == "ACCEPTED"
    broken = {("A3", "2e", "L", PAIR): "1 of 641 frames absent, the first is frame 7"}
    again = lw_report.rule(held, broken, {}, T_AU)
    assert "A3.2e (1 of 641 frames absent" in again["drives"]["L"]["reason"]
    nothing = lw_report.rule({}, {}, {}, T_AU)
    assert nothing["status"] == "NOT RUN"


def test_the_allowance_is_carried_beside_the_rule_and_does_not_decide_it():
    def stored(bound: float) -> dict:
        allowance = {inner: {"needed": True, "time_au": 18.8, "step": 376, "from_bohr": 54.9,
                             "mass": 1e-9, "bound": bound} for inner in check.LW_PROBED}
        return {"check": {"pairs": {key: {drive: {"allowance": allowance} for drive in check.LW_DRIVEN}
                                    for key in lw_report.systems()}}}

    small = lw_report.rule(distances({}, low=3e-5), {}, stored(2e-5), T_AU)
    entry = small["drives"]["L"]
    assert entry["status"] == "ACCEPTED" and entry["with_allowance"]["within_rule"]
    assert entry["with_allowance"]["value"] == pytest.approx(5e-5)
    large = lw_report.rule(distances({}, low=3e-5), {}, stored(9e-5), T_AU)
    entry = large["drives"]["L"]
    assert entry["status"] == "ACCEPTED"                      # the rule is on the measured D alone
    assert not entry["with_allowance"]["within_rule"]         # and the report says the estimate is not
    assert entry["allowance"]["g408"]["status"] == "ESTIMATE"
    named = lw_report.facts({"rule": large, "restricted": {}, "escape": {}, "box_study": {"status": "NOT RUN"},
                             "run": {"status": "NOT RUN"}, "reliability": {"independent_route": None},
                             "tests": {}})
    assert named["with_allowance_L"].endswith("which is above 10⁻⁴")


# ------------------------------------------------------------------------------------------
# Missing and altered evidence
# ------------------------------------------------------------------------------------------

def test_a_crossing_written_into_the_table_makes_the_drive_not_accepted(tiny_lw, tiny_tables, clone_run,
                                                                      tmp_path):
    """The tiny runs never reach their walls, so a crossing is written into a copy of the
    table: one system is above the level under L from sample 10 on."""
    run_dir = clone_run(tiny_lw["run_dir"], "lw-t01")

    def change(rows: list[dict]) -> list[dict]:
        for row in rows:
            if (row["comparison_id"], row["family"], row["sector"], row["drive"], row["grid"]) == (
                    "lw.distance", "D3", "2e", "L", PAIR) and int(row["step"]) >= 10:
                row["measured"] = "2.000000000e-04"
        return rows

    rewrite_table(run_dir, change)
    metrics = lw_report.generate(run_dir, tmp_path / "readout", skip_tests=True)
    entry = metrics["rule"]["drives"]["L"]
    held = entry["levels"][RULE]
    assert entry["status"] == "NOT ACCEPTED" and not metrics["rule"]["validated"]
    assert (held["first_above_step"], held["last_inside_step"], held["limiting_system"]) == (10, 9, "D3.2e")
    assert metrics["rule"]["drives"]["W"]["status"] == "ACCEPTED"
    text = (tmp_path / "readout" / "report.md").read_text()
    assert "L: NOT ACCEPTED" in text and "W: ACCEPTED" in text
    assert "not accepted for both L and W" in text
    assert "no hash of this table" in text.lower() or "No record holds a hash of this table" in text


def test_a_table_that_is_not_the_file_its_check_hashed_supports_no_answer(tiny_lw, tiny_tables, clone_run):
    run_dir = clone_run(tiny_lw["run_dir"], "lw-t01")
    path = evidence.latest_check(run_dir)[1] / "residuals.csv"
    text = path.read_text()
    row = next(line for line in text.splitlines() if ",lw.distance,5," in line)
    cells = row.split(",")
    cells[11] = "9.000000000e-01"
    path.write_text(text.replace(row, ",".join(cells)))
    metrics = lw_report.build(run_dir, [], None, {"status": "NOT RUN"})
    assert metrics["table"]["withheld"] == "all"
    assert metrics["table"]["problems"] == ["the table is not the file the check hashed"]
    assert status_of(metrics)["table"] == "NOT MET" and metrics["rule"]["status"] == "NOT RUN"
    assert metrics["verdict"] != "READY FOR REVIEW"


def test_a_series_with_a_frame_missing_leaves_its_drive_unmeasured(tiny_lw, tiny_tables, clone_run):
    run_dir = clone_run(tiny_lw["run_dir"], "lw-t01")

    def change(rows: list[dict]) -> list[dict]:
        series = {row["step"]: row for row in rows if (row["comparison_id"], row["family"], row["sector"],
                                                       row["drive"], row["grid"]) == (
                      "lw.distance", "S3", "1e", "W", PAIR)}
        series["4"].update({key: series["3"][key] for key in ("step", "time_au", "measured")})
        return rows

    rewrite_table(run_dir, change)
    metrics = lw_report.build(run_dir, [], None, {"status": "NOT RUN"})
    assert metrics["rule"]["status"] == "PARTIAL"
    assert metrics["rule"]["drives"]["W"]["status"] == "NOT RUN"
    assert "S3.1e (1 of" in metrics["rule"]["drives"]["W"]["reason"]
    assert metrics["rule"]["drives"]["L"]["status"] == "ACCEPTED"
    assert status_of(metrics)["coverage"] == "NOT MET" and not metrics["rule"]["validated"]


def test_a_run_without_a_check_is_blocked_and_claims_nothing(tiny_lw, tiny_tables, copy_run, tmp_path):
    metrics = lw_report.generate(copy_run(tiny_lw["run_dir"], "lw-m09"), tmp_path / "readout",
                                 skip_tests=True)
    assert metrics["verdict"] == "BLOCKED" and metrics["rule"]["status"] == "NOT RUN"
    assert metrics["figures"] == {}
    assert lw_report.facts(metrics)["validated"] == "not measured"


def test_the_verdict_is_ready_only_with_a_reproduction_by_another_run_and_a_review(tiny_lw, tiny_tables,
                                                                                tmp_path):
    run_dir = tiny_lw["run_dir"]
    repeat = tmp_path / "lw-r01"
    run.execute("lw", repeat, allow_dirty=True, command="test")
    check.check("lw", repeat)
    compared = tmp_path / "lw-r01-compare"
    assert compare_runs.main([str(run_dir), str(repeat), "--out", str(compared)]) == 0
    outcome = tiny_lw["outcome"]
    scorecard = tmp_path / "scorecard-lw.json"
    scorecard.write_text(json.dumps({
        "status": "RUN", "complete": True, "reviewer": "claude-numerics", "blind": True,
        "reviewed_code_sha": tiny_lw["record"]["sessions"][-1]["code_sha"],
        "checker_code_sha": outcome["checker_code_sha"], "run_id": outcome["run_id"],
        "check_id": outcome["check_id"], "disclosures": [], "blind_spots": [],
        "predictions": {"held": 1, "missed": 0, "not_testable": 0}, "corruptions": [],
        "recommendation": "pass", "summary": "Recorded for the test."}))
    tests = {"status": "RUN", "exit_status": 0, "summary": "passed, for the test"}
    ready = lw_report.build(run_dir, [compared], scorecard, tests)
    assert ready["verdict"] == "READY FOR REVIEW", ready["verdict_reasons"]
    assert set(status_of(ready).values()) == {"MET"}
    assert lw_report.build(run_dir, [], scorecard, tests)["verdict"] == "BLOCKED"
    with pytest.raises(ValueError, match="same directory"):
        compare_runs.compare(run_dir, run_dir)
    forged = tmp_path / "forged"
    forged.mkdir()
    record = json.loads((compared / "comparison.json").read_text())
    record.update({"reproduction_run": record["recorded_run"],
                   "reproduction_manifest_sha256": record["recorded_manifest_sha256"]})
    (forged / "comparison.json").write_text(json.dumps(record))
    refused = lw_report.build(run_dir, [forged], scorecard, tests)
    assert refused["verdict"] == "BLOCKED" and not refused["reproductions"][0]["counts"]
