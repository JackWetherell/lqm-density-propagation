"""Tests of the readout and the lab report: numbers come from the tables, and gaps stay visible."""

import csv
import json

import pytest

import check
import compare_runs
import pages
import readout
import report
import run


@pytest.fixture(scope="module")
def generated(tiny_runs, tmp_path_factory):
    """The report of the tiny runs, with no reproduction and no review recorded."""
    from conftest import apply_tiny

    out = tmp_path_factory.mktemp("report") / "readout"
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, tmp_path_factory.mktemp("tables"))
        metrics = report.generate(tiny_runs["calibration_dir"], tiny_runs["pilot_dir"], out,
                                  review_path=None, notes_path=out / "no-notes.md", skip_tests=True)
    return out, metrics


def test_every_deliverable_of_section_9_is_written(generated):
    out, metrics = generated
    names = sorted(path.name for path in out.iterdir())
    assert names == ["figures", "manifest_compact.json", "metrics.json", "report.md", "report.pdf",
                     "residuals.csv", "residuals_summary.csv"]
    assert sorted(path.name for path in (out / "figures").iterdir()) == [
        "branch.png", "calibration.png", "forecast.png", "headline.png", "matched.png",
        "resolution.png", "signal.png"]
    assert (out / "report.pdf").read_bytes().startswith(b"%PDF-")
    assert metrics["pdf_pages"] >= 4
    # The machine-readable results are strict JSON: nothing unmeasured hides as NaN.
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"),
                       parse_constant=lambda name: pytest.fail(f"metrics.json holds {name}"))
    assert saved["pdf_pages"] == metrics["pdf_pages"] and saved["verdict"] == metrics["verdict"]


def test_missing_reproduction_and_review_block_the_verdict_and_are_named(generated):
    out, metrics = generated
    assert metrics["verdict"] == "BLOCKED"
    statuses = {row["id"]: row["status"] for row in metrics["scale_up_rule"]["conditions"]}
    assert statuses["reproducibility"] == statuses["independent_review"] == "NOT RUN"
    assert statuses["storage"] == statuses["numerical"] == statuses["leakage"] == "MET"
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "Verdict: BLOCKED" in text
    assert "NOT RUN (no clean-clone reproduction was given). Owner: claude-repro" in text
    assert "NOT RUN (the independent review has not been recorded). Owner: claude-numerics" in text
    # Interpretation the lead has not written is shown as such, never left blank.
    assert "NOT WRITTEN. Owner: Claude Code" in text
    assert "no model has been trained" in text


def test_displayed_worst_case_is_recomputed_from_the_saved_table(generated):
    out, metrics = generated
    with (out / "residuals.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["stage"] for row in rows} == {"a", "b"}
    distances = [row for row in rows if row["comparison_id"] in ("independent.reference",
                                                                 "independent.cross_check")]
    worst = max(distances, key=lambda row: float(row["measured"]))
    shown = metrics["reliability"]["independent_route"]
    assert shown["value"] == pytest.approx(float(worst["measured"]), rel=1e-8)
    assert shown["case"] == ".".join([worst["family"], worst["sector"], worst["grid"], worst["drive"]])
    text = (out / "report.md").read_text(encoding="utf-8")
    # The rounded number on page 1 is this value through the report's one formatter.
    assert f"Worst D against the independent route {report.sci(float(worst['measured']))} at" in text
    numbers = [row for row in rows if row["comparison_id"] == "output.number"]
    largest = max(float(row["measured"]) for row in numbers)
    assert f"Largest particle-number error {report.sci(largest)} at" in text


def test_coverage_on_page_1_is_recomputed_from_the_archives(generated, tiny_runs):
    out, metrics = generated
    stored = {sector: len(list((tiny_runs["pilot_dir"] / "trajectories").glob(f"*.{sector}.nom.*.npz")))
              for sector in check.SECTORS}
    assert stored == {"1e": 84, "2e": 84}
    text = (out / "report.md").read_text(encoding="utf-8")
    for sector in check.SECTORS:
        assert metrics["sample"][sector]["trajectories_stored"] == stored[sector]
    assert text.count("12 of 12 families accepted, 0 quarantined; 84 of 84 trajectories stored.") == 2


def test_scores_follow_section_7(generated):
    _, metrics = generated
    scores = metrics["scores"]
    assert len(scores) == 168
    driven = scores["D3.2e.nom.B+"]
    assert driven["baselines_coincide_from_rest"] and driven["rest_equals_initial_density"]
    rest = readout.at_horizon(driven["forecasts"]["free_rollout_from_rest"], 1.0)
    # A forecast that stays at the initial density has E = S, so R = 1 when it is quoted.
    assert rest["E"] == pytest.approx(rest["S"], rel=1e-12)
    assert rest["R"] is None or rest["R"] == pytest.approx(1.0, rel=1e-12)
    zero = readout.at_horizon(scores["D3.2e.nom.Z"]["forecasts"]["copy_exact_history"], 1.0)
    assert zero["R"] is None and not zero["resolved"]
    summary = {(c["sector"], c["class"]): c for c in metrics["class_summary"]}
    assert len(summary) == 6
    assert all(c["driven_planned"] == 24 and c["driven_stored"] == 24 for c in summary.values())
    assert all(c["meets_rule"] == (c["resolved"] >= 20) for c in summary.values())


def test_a_missing_family_cannot_look_complete(tiny_runs, tiny_tables, copy_run, tmp_path):
    pilot = copy_run(tiny_runs["pilot_dir"], "pilot-gap")
    for path in sorted((pilot / "trajectories").glob("S2.*.npz")):
        path.unlink()
    check.check("b", pilot, calibration_dir=tiny_runs["calibration_dir"])
    out = tmp_path / "readout"
    metrics = report.generate(tiny_runs["calibration_dir"], pilot, out, review_path=None,
                              notes_path=out / "no-notes.md", skip_tests=True)
    assert metrics["verdict"] != "READY FOR REVIEW"
    assert metrics["sample"]["2e"]["families_accepted"] == 11
    assert metrics["sample"]["2e"]["trajectories_stored"] == 77  # seven drives of one family
    single = next(c for c in metrics["class_summary"] if (c["sector"], c["class"]) == ("2e", "single"))
    assert single["driven_stored"] == 18 and single["resolved"] <= 18 and not single["meets_rule"]
    statuses = {row["id"]: row["status"] for row in metrics["scale_up_rule"]["conditions"]}
    assert statuses["numerical"] == "NOT MET" and statuses["resolved"] == "NOT MET"
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "11 of 12 families accepted" in text and "77 of 84 trajectories stored" in text
    assert "coverage.missing" in text


def test_a_calibration_alone_gives_a_partial_readout(tiny_runs, tiny_tables, tmp_path):
    out = tmp_path / "readout"
    metrics = report.generate(tiny_runs["calibration_dir"], None, out, review_path=None,
                              notes_path=out / "no-notes.md", skip_tests=True)
    assert metrics["verdict"] == "BLOCKED" and "the pilot has not been run" in metrics["verdict_reasons"]
    assert sorted(path.name for path in (out / "figures").iterdir()) == ["calibration.png"]
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "NOT RUN (no pilot run directory was given). Owner: Claude Code" in text
    assert metrics["scores"] == {} and metrics["class_summary"] == []


def test_with_reproductions_and_a_review_the_verdict_follows_the_rule(tiny_runs, tiny_tables, tmp_path):
    reproduction = tmp_path / "cal-r01"
    run.execute("a", reproduction, allow_dirty=True)
    check.check("a", reproduction)
    partial = tmp_path / "pilot-r01"
    families = ("S1", "D1", "A1")
    run.execute("b", partial, calibration_dir=tiny_runs["calibration_dir"], family_filter=families,
                allow_dirty=True)
    check.check("b", partial, calibration_dir=tiny_runs["calibration_dir"], family_filter=families)
    comparisons = []
    for name, recorded, repeated in (("a", tiny_runs["calibration_dir"], reproduction),
                                     ("b", tiny_runs["pilot_dir"], partial)):
        directory = tmp_path / f"compare-{name}"
        assert compare_runs.main([str(recorded), str(repeated), "--out", str(directory)]) == 0
        comparisons.append(directory)
    review = tmp_path / "scorecard.json"
    scorecard = {
        "status": "RUN", "complete": True, "reviewer": "claude-numerics", "reviewed_code_sha": "0" * 40,
        "run_id": "cal-t01", "check_id": "check-001", "blind": True, "disclosures": ["One, for the test."],
        "predictions": {"held": 3, "missed": 1, "not_testable": 2},
        "corruptions": [{"name": "planted_for_the_test", "expected": "one check",
                         "failed_checks": ["storage.manifest", "output.norm"], "as_expected": True}],
        "blind_spots": ["A gap, for the test."], "recommendation": "pass",
        "summary": "Recorded for the test."}
    review.write_text(json.dumps(scorecard), encoding="utf-8")
    out = tmp_path / "readout"
    metrics = report.generate(tiny_runs["calibration_dir"], tiny_runs["pilot_dir"], out,
                              reproduction_dirs=comparisons, review_path=review,
                              notes_path=out / "no-notes.md", skip_tests=True)
    rule = metrics["scale_up_rule"]
    assert rule["evidence_complete"]
    assert metrics["verdict"] == ("READY FOR REVIEW" if rule["all_met"] else "REVISE")
    statuses = {row["id"]: row["status"] for row in rule["conditions"]}
    assert statuses["reproducibility"] == statuses["independent_review"] == "MET"
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "pilot-r01 (partial)" in text and "Recorded for the test." in text
    assert "3 held, 1 missed, 2 not testable" in text and "• A gap, for the test." in text
    # The manifest failure every rewritten archive causes is left out of the corruption table.
    assert "| planted_for_the_test | output.norm | yes |" in text

    # A scorecard without its required keys is evidence not run, and blocks the verdict.
    review.write_text(json.dumps({"status": "RUN", "complete": True}), encoding="utf-8")
    blocked = report.generate(tiny_runs["calibration_dir"], tiny_runs["pilot_dir"], tmp_path / "again",
                              reproduction_dirs=comparisons, review_path=review,
                              notes_path=out / "no-notes.md", skip_tests=True)
    assert blocked["verdict"] == "BLOCKED"
    assert blocked["review"]["reason"].startswith("the reviewer's scorecard lacks reviewer")


def test_notes_may_quote_measured_values_by_name_only(generated, tmp_path):
    _, metrics = generated
    named = report.facts(metrics)
    notes = tmp_path / "notes.md"
    notes.write_text("## finding\nThe verdict is {verdict} and the worst distance is "
                     "{worst_independent_d}.\n\n## recommendation\nNone yet.\n", encoding="utf-8")
    loaded = report.load_notes(notes, named)
    assert loaded["finding"] == (f"The verdict is BLOCKED and the worst distance is "
                                 f"{named['worst_independent_d']}.")
    assert loaded["recommendation"] == "None yet."
    notes.write_text("## finding\nThe answer is {a_number_nobody_measured}.\n", encoding="utf-8")
    with pytest.raises(KeyError):
        report.load_notes(notes, named)
    assert report.load_notes(tmp_path / "absent.md", named) == {}


def test_formatters():
    assert report.sci(6.04e-14) == "6.0 × 10⁻¹⁴"
    assert report.sci(1.25e3, 2) == "1.25 × 10³"
    assert report.sci(0.0) == "0" and report.sci(None) == report.sci(float("nan")) == "not measured"
    assert report.fixed(0.12345, 3) == "0.123" and report.fixed(None) == "not measured"
    assert report.located({"value": 2.5e-13, "case": "CAL.2e.red.T-", "time_au": 11.2}) == (
        "2.5 × 10⁻¹³ at CAL.2e.red.T-, t = 11.20 a.u.")
    assert report.located(None) == "NOT RUN (no record). Owner: Claude Code"
    assert report.missing({"reason": "not yet", "owner": "claude-repro"}) == (
        "NOT RUN (not yet). Owner: claude-repro")


def test_markdown_and_pdf_come_from_one_document(tmp_path):
    document = report.Document()
    document.page_break(single_sheet=True)
    document.h(1, "Title")
    document.p("A paragraph.")
    document.table(["Row", "Value"], [["a|b", 1.5]], [1, 1])
    text = report.to_markdown(document)
    assert text == "# Title\n\nA paragraph.\n\n| Row | Value |\n| --- | --- |\n| a\\|b | 1.5 |\n"
    assert report.to_pdf(document, tmp_path / "one.pdf", tmp_path, "footer") == 1


def test_the_readout_page_must_fit_one_sheet(tmp_path):
    document = report.Document()
    document.page_break(single_sheet=True)
    document.table(["Row"], [["text"]] * 200, [1])
    with pytest.raises(pages.Overflow):
        report.to_pdf(document, tmp_path / "long.pdf", tmp_path, "footer")


def test_table_formatters_for_counts_and_limits():
    assert report.measured(3.0, "checks") == "3" and report.measured(0.0, "files") == "0"
    assert report.measured(2.541e-13, "1") == "2.54 × 10⁻¹³"
    assert report.measured(None, "1") == "not measured"
    assert report.limit(1e-6, "max", "1") == "≤ 10⁻⁶"
    assert report.limit(-1e-12, "min", "bohr^-1") == "≥ −10⁻¹²"
    assert report.limit(0.1, "max", "1") == "≤ 10⁻¹"
    assert report.limit(2.5e-3, "max", "1") == "≤ 2.5 × 10⁻³"
    assert report.limit(1, "min", "checks") == "≥ 1" and report.limit(0, "max", "files") == "≤ 0"
    assert report.limit(None, "info", "1") == "none"


def test_box_study_extras_are_measured_from_the_archives(generated, tiny_runs):
    import numpy as np

    _, metrics = generated
    rows = {row["system"]: row for row in metrics["reliability"]["sentinels"]["rows"]}
    assert sorted(rows) == ["A3.1e", "A3.2e", "D3.1e", "D3.2e", "S3.1e", "S3.2e"]
    row = rows["D3.2e"]
    with np.load(tiny_runs["pilot_dir"] / "trajectories" / "D3.2e.nom.Bp.npz") as archive:
        n = archive["n"]
    assert row["end_density_nom"] == max(n[:, 0].max(), n[:, -1].max())
    assert row["end_density_initial"] == max(n[0, 0], n[0, -1])
    assert set(row["wide_first_above"]) == {"1e-06", "0.0001"}
    extremes = metrics["admission_extremes"]
    assert set(extremes) == {"gap_ha", "singlet_triplet_gap_ha", "exchange_asymmetry"}
    assert extremes["singlet_triplet_gap_ha"]["system"].split(".")[1] == "2e"


def test_the_shipped_notes_quote_only_values_that_exist(generated):
    # Every {name} in report_notes.md must be a measured value of a complete pair of runs.
    _, metrics = generated
    named = report.facts(metrics)
    import re

    wanted = set(re.findall(r"\{([a-zA-Z0-9_]+)\}", report.NOTES.read_text(encoding="utf-8")))
    # Values that need evidence the module fixture does not hold: review and reproductions.
    later = {name for name in wanted if name.startswith(("repro_", "predictions_", "corruptions_",
                                                         "review_", "cal_frozen", "box_departure_"))}
    assert wanted - later <= set(named), sorted(wanted - later - set(named))
