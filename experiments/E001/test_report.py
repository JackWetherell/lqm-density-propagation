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


@pytest.fixture(scope="module")
def repeats(tiny_runs, tmp_path_factory):
    """Clean-run repeats of both tiny stages with their comparisons, and a matching scorecard."""
    from conftest import apply_tiny

    root = tmp_path_factory.mktemp("repeats")
    families = ("S1", "D1", "A1")
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, tmp_path_factory.mktemp("repeat-tables"))
        calibration, pilot = root / "cal-r01", root / "pilot-r01"
        run.execute("a", calibration, allow_dirty=True)
        check.check("a", calibration)
        run.execute("b", pilot, calibration_dir=tiny_runs["calibration_dir"], family_filter=families,
                    allow_dirty=True)
        check.check("b", pilot, calibration_dir=tiny_runs["calibration_dir"], family_filter=families)
        comparisons = {}
        for name, recorded, repeated in (("a", tiny_runs["calibration_dir"], calibration),
                                         ("b", tiny_runs["pilot_dir"], pilot)):
            comparisons[name] = root / f"compare-{name}"
            assert compare_runs.main([str(recorded), str(repeated), "--out", str(comparisons[name])]) == 0
    revision = tiny_runs["calibration_record"]["sessions"][-1]["code_sha"]
    scorecard = {
        "status": "RUN", "complete": True, "reviewer": "claude-numerics", "reviewed_code_sha": revision,
        "checker_code_sha": tiny_runs["calibration_outcome"]["checker_code_sha"],
        "run_id": "cal-t01", "check_id": "check-001", "blind": True, "disclosures": ["One, for the test."],
        "predictions": {"held": 3, "missed": 1, "not_testable": 2},
        "corruptions": [{"name": "planted_for_the_test", "expected": "one check",
                         "failed_checks": ["storage.manifest", "output.norm"], "as_expected": True}],
        "blind_spots": ["A gap, for the test."], "recommendation": "pass",
        "summary": "Recorded for the test."}
    return {"root": root, "comparisons": comparisons, "scorecard": scorecard}


def report_with(tiny_runs, out, comparisons, scorecard, tmp_path, *, render=False):
    """Build the readout of the tiny runs with the given comparisons and scorecard.

    With `render` the whole report is generated into `out`. Without it only the measured
    content is built, which is all a test of the rule and the verdict needs.
    """
    review = tmp_path / "scorecard.json"
    review.write_text(json.dumps(scorecard), encoding="utf-8")
    if render:
        return report.generate(tiny_runs["calibration_dir"], tiny_runs["pilot_dir"], out,
                               reproduction_dirs=comparisons, review_path=review,
                               notes_path=out / "no-notes.md", skip_tests=True)
    return readout.build(tiny_runs["calibration_dir"], tiny_runs["pilot_dir"], comparisons, review)


def statuses(metrics):
    return {row["id"]: row["status"] for row in metrics["scale_up_rule"]["conditions"]}


def test_with_a_repeat_of_each_stage_and_a_matching_review_the_verdict_follows_the_rule(
        tiny_runs, tiny_tables, repeats, tmp_path):
    out = tmp_path / "readout"
    metrics = report_with(tiny_runs, out, [repeats["comparisons"]["a"], repeats["comparisons"]["b"]],
                          repeats["scorecard"], tmp_path, render=True)
    rule = metrics["scale_up_rule"]
    assert rule["evidence_complete"]
    assert metrics["verdict"] == ("READY FOR REVIEW" if rule["all_met"] else "REVISE")
    assert statuses(metrics)["reproducibility"] == statuses(metrics)["independent_review"] == "MET"
    assert [r["counts_for"] for r in metrics["reproductions"]] == ["calibration", "pilot"]
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "pilot-r01 (partial)" in text and "Recorded for the test." in text
    assert "3 held, 1 missed, 2 not testable" in text and "• A gap, for the test." in text
    # The manifest failure every rewritten archive causes is left out of the corruption table.
    assert "| planted_for_the_test | output.norm | yes |" in text
    # Each repeat is shown with the revision it was actually measured at.
    revision = tiny_runs["calibration_record"]["sessions"][-1]["code_sha"][:7]
    assert f"| cal-t01, {revision} | cal-r01, {revision} | 16 of 16 |" in text
    assert "yes, calibration" in text and "yes, pilot" in text


def test_two_calibration_repeats_do_not_stand_for_both_stages(tiny_runs, tiny_tables, repeats, tmp_path):
    # Athena's case: with the pilot's repeat removed, two successful rows from one stage
    # still gave READY FOR REVIEW.
    metrics = report_with(tiny_runs, tmp_path / "readout",
                          [repeats["comparisons"]["a"], repeats["comparisons"]["a"]],
                          repeats["scorecard"], tmp_path)
    row = next(r for r in metrics["scale_up_rule"]["conditions"] if r["id"] == "reproducibility")
    assert row["status"] == "NOT RUN" and row["note"] == "no reproduction of the pilot counts"
    assert metrics["verdict"] == "BLOCKED"
    assert "no reproduction of the pilot counts" in metrics["verdict_reasons"][0]


@pytest.mark.parametrize("change, note", [
    ({"reproduction_code_sha": "a" * 40}, "the repeat ran at aaaaaaa"),
    ({"recorded_manifest_sha256": "b" * 64}, "compares a different run that is also called pilot-t01"),
    ({"recorded_check_id": "check-000"}, "was made against check-000"),
    ({"trajectories_compared": 41}, "does not cover every trajectory it planned"),
    ({"family_filter": ["S1", "D1"]}, "does not cover the families S1, D1, A1"),
    ({"recorded_run": "pilot-other"}, "compares a run that is not shown here"),
])
def test_a_repeat_that_is_not_of_this_run_does_not_count(tiny_runs, tiny_tables, repeats, tmp_path,
                                                         change, note):
    altered = tmp_path / "compare-altered"
    altered.mkdir()
    comparison = json.loads((repeats["comparisons"]["b"] / "comparison.json").read_text(encoding="utf-8"))
    (altered / "comparison.json").write_text(json.dumps({**comparison, **change}), encoding="utf-8")
    metrics = report_with(tiny_runs, tmp_path / "readout", [repeats["comparisons"]["a"], altered],
                          repeats["scorecard"], tmp_path)
    assert statuses(metrics)["reproducibility"] == "NOT RUN" and metrics["verdict"] == "BLOCKED"
    assert metrics["reproductions"][1]["counts_for"] is None
    assert metrics["reproductions"][1]["count_note"].startswith(note)


def test_a_repeat_that_disagrees_is_a_condition_not_met(tiny_runs, tiny_tables, repeats, tmp_path):
    failed = tmp_path / "compare-failed"
    failed.mkdir()
    comparison = json.loads((repeats["comparisons"]["b"] / "comparison.json").read_text(encoding="utf-8"))
    (failed / "comparison.json").write_text(
        json.dumps({**comparison, "ok": False, "problems": ["planted for the test"]}), encoding="utf-8")
    metrics = report_with(tiny_runs, tmp_path / "readout", [repeats["comparisons"]["a"], failed],
                          repeats["scorecard"], tmp_path)
    assert statuses(metrics)["reproducibility"] == "NOT MET" and metrics["verdict"] == "REVISE"


@pytest.mark.parametrize("change, said", [
    ({"run_id": "cal-other"}, "run_id is cal-other, not cal-t01"),
    ({"reviewed_code_sha": "c" * 40}, "reviewed_code_sha is cccccccccccc"),
    ({"check_id": "check-007"}, "check_id is check-007, not check-001"),
    ({"checker_code_sha": "d" * 40}, "checker_code_sha is dddddddddddd"),
])
def test_a_scorecard_for_another_run_check_or_revision_does_not_count(
        tiny_runs, tiny_tables, repeats, tmp_path, change, said):
    # Athena's case: an unrelated run ID and reviewed revision on a complete scorecard.
    out = tmp_path / "readout"
    metrics = report_with(tiny_runs, out, [repeats["comparisons"]["a"], repeats["comparisons"]["b"]],
                          {**repeats["scorecard"], **change}, tmp_path)
    assert metrics["review"]["status"] == "NOT RUN" and said in metrics["review"]["reason"]
    assert metrics["review"]["reason"].startswith("no scorecard reviews this calibration and check")
    assert statuses(metrics)["independent_review"] == "NOT RUN" and metrics["verdict"] == "BLOCKED"
    assert "independent_review (no scorecard reviews" in metrics["verdict_reasons"][0]


def test_a_scorecard_missing_keys_does_not_count(tiny_runs, tiny_tables, repeats, tmp_path):
    metrics = report_with(tiny_runs, tmp_path / "readout",
                          [repeats["comparisons"]["a"], repeats["comparisons"]["b"]],
                          {"status": "RUN", "complete": True}, tmp_path)
    assert metrics["verdict"] == "BLOCKED"
    assert "scorecard.json lacks reviewer" in metrics["review"]["reason"]


@pytest.mark.parametrize("change", [{"recommendation": "revise"}, {"recommendation": "blocked"},
                                    {"complete": False}])
def test_a_review_that_does_not_recommend_a_pass_is_not_met_and_is_said_outright(
        tiny_runs, tiny_tables, repeats, tmp_path, change):
    out = tmp_path / "readout"
    render = change == {"recommendation": "revise"}
    metrics = report_with(tiny_runs, out, [repeats["comparisons"]["a"], repeats["comparisons"]["b"]],
                          {**repeats["scorecard"], **change}, tmp_path, render=render)
    assert statuses(metrics)["independent_review"] == "NOT MET"
    assert metrics["verdict"] == "REVISE" and "independent_review" in metrics["verdict_reasons"][0]
    row = next(r for r in metrics["scale_up_rule"]["conditions"] if r["id"] == "independent_review")
    if "recommendation" in change:
        assert row["note"] == f"the reviewer recommends: {change['recommendation']}"
    else:
        assert row["note"] == "the review is recorded as incomplete"
    if render:
        text = (out / "report.md").read_text(encoding="utf-8")
        # Said on page 1, in the review section and in the rule table.
        assert "the independent reviewer recommends: revise" in text
        assert "THE REVIEWER DOES NOT RECOMMEND A PASS" in text
        assert "| NOT MET | the reviewer recommends: revise |" in text


def test_the_scorecard_is_chosen_from_a_folder_by_what_it_reviewed(tiny_runs, tiny_tables, repeats,
                                                                   tmp_path):
    folder = tmp_path / "review"
    folder.mkdir()
    stale = {**repeats["scorecard"], "check_id": "check-000", "summary": "An earlier check."}
    (folder / "scorecard.json").write_text(json.dumps(stale), encoding="utf-8")
    (folder / "scorecard-r2.json").write_text(json.dumps(repeats["scorecard"]), encoding="utf-8")
    calibration = readout.stage_summary(tiny_runs["calibration_dir"], "calibration")
    review = readout.load_review(folder, calibration)
    assert review["scorecard_file"] == "scorecard-r2.json" and review["summary"] == "Recorded for the test."
    (folder / "scorecard-r2.json").unlink()
    assert readout.load_review(folder, calibration)["status"] == "NOT RUN"
    assert readout.load_review(tmp_path / "absent", calibration)["status"] == "NOT RUN"


def test_a_missing_sentinel_makes_the_study_incomplete(generated):
    # Athena's case: one sentinel's entry removed from otherwise complete metrics.
    _, metrics = generated
    pilot = json.loads(json.dumps(metrics["pilot"]))
    assert readout.sentinel_summary(pilot)["complete"]
    del pilot["check"]["resolution"]["S3.2e"]
    summary = readout.sentinel_summary(pilot)
    assert not summary["complete"] and not summary["meets_criterion"]
    assert summary["missing"] == ["S3.2e: no entry"] and len(summary["rows"]) == 5
    rule = readout.scale_up_rule(metrics["calibration"], pilot, metrics["class_summary"], summary,
                                 [], metrics["review"])
    row = next(r for r in rule["conditions"] if r["id"] == "sentinels")
    assert row["status"] == "NOT MET" and row["note"] == "missing: S3.2e: no entry"

    pilot = json.loads(json.dumps(metrics["pilot"]))
    pilot["check"]["resolution"]["D3.1e"]["fine.B+"]["response_ratio"] = None
    summary = readout.sentinel_summary(pilot)
    assert not summary["complete"] and summary["missing"] == ["D3.1e: no fine ratio"]


def test_a_check_that_did_not_finish_blocks_the_report(tiny_runs, tiny_tables, clone_run, tmp_path):
    calibration = clone_run(tiny_runs["calibration_dir"], "cal-t01")
    (calibration / "checks" / "check-002").mkdir()
    out = tmp_path / "readout"
    metrics = report.generate(calibration, tiny_runs["pilot_dir"], out, review_path=None,
                              notes_path=out / "no-notes.md", skip_tests=True)
    assert metrics["verdict"] == "BLOCKED"
    assert metrics["calibration"]["check"]["status"] == "NOT RUN"
    assert "check-002 did not finish" in metrics["verdict_reasons"][0]
    assert "check-002 did not finish" in (out / "report.md").read_text(encoding="utf-8")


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


def test_a_readout_crowded_with_failures_still_renders_and_moves_its_figure(tmp_path):
    figure = tmp_path / "headline.png"
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([0, 1], [0, 1])
    fig.savefig(figure, dpi=80)
    plt.close(fig)
    document = report.Document()
    document.page_break(single_sheet=True)
    document.table(["Readout row", "Measured"], [["Failures", "a failed check; " * 12]] * 22, [1, 5])
    document.figure("headline.png", "Figure 1. A caption.")
    assert report.to_pdf(document, tmp_path / "crowded.pdf", tmp_path, "footer") == 2
