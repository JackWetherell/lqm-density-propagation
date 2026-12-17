"""Tests of the lab report of the one-electron part of Dataset v1, on the tiny pipeline."""

from __future__ import annotations

import json

import pytest

import v1_report

PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture
def tiny_report(tiny_v1_phased, tiny_v1_tables, tmp_path, monkeypatch):
    monkeypatch.setattr(v1_report, "CENTRAL_POINTS", 32)
    monkeypatch.setattr(v1_report, "HORIZONS_AU", (0.5, 1.0))
    out = tmp_path / "readout"
    metrics = v1_report.generate(tiny_v1_phased["1e"]["run_dir"], out, review_path=None,
                                 skip_tests=True, command="test")
    return out, metrics


def test_the_report_is_written_in_both_forms_with_its_figures(tiny_report):
    out, metrics = tiny_report
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# E001c")
    assert (out / "report.pdf").read_bytes().startswith(b"%PDF") and metrics["pdf_pages"] >= 4
    figures = sorted(path.name for path in (out / "figures").iterdir())
    assert figures == sorted(metrics["figures"]) and len(figures) == 9
    for path in (out / "figures").iterdir():
        assert path.read_bytes().startswith(PNG)
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert saved["verdict"] == metrics["verdict"]
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert index["counts"]["trajectories"] == 21 and index["pairing"]["both_sectors_stored"] == 0


def test_without_review_and_reproduction_the_evidence_is_incomplete(tiny_report):
    _, metrics = tiny_report
    status = {row["id"]: row["status"] for row in metrics["conditions"]}
    assert status["reproduced in a clean clone"] == "NOT RUN"
    assert status["reviewed independently"] == "NOT RUN"
    assert status["tests pass"] == "NOT RUN"
    # The tiny run is made from a working tree, which may be dirty: then two conditions fail.
    clean = {"run complete, one sector, from a clean commit",
             "check passed, by the checker at the run's revision"}
    failed = {name for name, state in status.items() if state == "NOT MET"}
    assert failed <= clean
    assert metrics["verdict"] == ("REVISE" if failed else "BLOCKED")
    assert status["every planned trajectory stored, none not admitted"] == "MET"
    assert status["every trajectory compared with the independent route"] == "MET"
    assert status["index over the phase built for this table"] == "MET"
    assert status["window pipeline compatible with eight in, eight out"] == "MET"
    assert status["test split left out of every exploratory analysis"] == "MET"
    assert status["stored moments equal the same sums over the stored density"] == "NOT RUN"


def test_the_exploratory_parts_hold_no_test_family(tiny_report, tiny_v1_tables):
    _, metrics = tiny_report
    selection = metrics["analysis"]["selection"]
    assert set(selection["splits"]) == {"train", "validation"}
    for part in ("response", "baselines", "timescales", "diversity"):
        for item in metrics["analysis"][part]["trajectories"].values():
            assert item["split"] in ("train", "validation")


def test_a_failed_condition_makes_the_verdict_revise():
    rows = [{"id": "a", "status": "MET", "note": ""}, {"id": "b", "status": "NOT RUN", "note": ""}]
    assert v1_report.verdict(rows)[0] == "BLOCKED"
    assert v1_report.verdict(rows + [{"id": "c", "status": "NOT MET", "note": ""}])[0] == "REVISE"
    assert v1_report.verdict(rows[:1])[0] == "READY FOR REVIEW"


def test_without_a_run_the_report_says_so(tmp_path):
    out = tmp_path / "readout"
    metrics = v1_report.generate(None, out, review_path=None, skip_tests=True, command="test")
    assert metrics["verdict"] == "BLOCKED" and metrics["figures"] == {}
    assert "has not been made" in (out / "report.md").read_text(encoding="utf-8")


def test_the_portable_metrics_hold_no_descriptive_measure_of_the_check(tiny_report):
    out, metrics = tiny_report
    slim = json.loads((out / "metrics_compact.json").read_text(encoding="utf-8"))
    kept = {row["id"] for row in slim["run"]["check"]["checks"]}
    assert not kept & set(v1_report.DESCRIPTIVE) and "separation" not in slim["run"]["check"]
    assert {"output.number", "v1.independent", "stationarity"} <= kept
    assert "admissions" not in slim["run"]
    assert slim["index"]["counts"]["trajectories"] == 21  # a count is kept, a long table is not
    long_table = {"trajectories": {str(i): i for i in range(60)}, "counts": {"trajectories": 60}}
    assert v1_report.compact(long_table) == {"counts": {"trajectories": 60}}


STAGE = {"status": "RUN", "run_id": "v1-1e-001", "stored_trajectories": 1680}
GOOD = {"run_id": "v1-1e-001", "archives": 1680, "worst": 0.0, "limit": 1e-10, "within_limit": True}


@pytest.mark.parametrize("change, status, note", [
    ({}, "MET", "1680 archives"),
    ({"worst": 9.9e-11}, "MET", "1680 archives"),
    ({"run_id": "v1-1e-r01"}, "NOT MET", "it is about run 'v1-1e-r01'"),
    ({"archives": 1}, "NOT MET", "it covers 1 archives, not 1680"),
    ({"worst": 1.0, "within_limit": False}, "NOT MET", "above the limit"),
    ({"worst": 1.0, "within_limit": True}, "NOT MET", "above the limit"),  # its own flag is not trusted
    ({"worst": float("nan")}, "NOT MET", "not a finite number"),
    ({"worst": None}, "NOT MET", "not a finite number"),
    ({"worst": True}, "NOT MET", "not a finite number"),
])
def test_moments_evidence_counts_only_for_this_run_count_and_tolerance(change, status, note):
    found, said = v1_report.moments_evidence({**GOOD, **change}, STAGE)
    assert found == status and note in said


def test_no_moments_record_is_missing_evidence_and_not_a_pass():
    assert v1_report.moments_evidence(None, STAGE)[0] == "NOT RUN"
    assert v1_report.moments_evidence(GOOD, {"status": "NOT RUN"})[0] == "NOT RUN"


def test_an_unrelated_or_failed_moments_record_withholds_the_recommendation(
        tiny_v1_phased, tiny_v1_tables, tmp_path, monkeypatch):
    # Athena replayed the report with a record of another run, one archive and a failed
    # measurement, and it still recommended training.
    monkeypatch.setattr(v1_report, "CENTRAL_POINTS", 32)
    monkeypatch.setattr(v1_report, "HORIZONS_AU", (0.5, 1.0))
    record = tmp_path / "moments.json"
    record.write_text(json.dumps({"run_id": "another-run", "archives": 1, "worst": 1.0,
                                  "limit": 1e-10, "within_limit": False}), encoding="utf-8")
    out = tmp_path / "readout"
    metrics = v1_report.generate(tiny_v1_phased["1e"]["run_dir"], out, review_path=None,
                                 skip_tests=True, command="test", moments_path=record)
    held = next(row for row in metrics["conditions"] if row["id"].startswith("stored moments"))
    assert held["status"] == "NOT MET" and "another-run" in held["note"]
    assert metrics["verdict"] == "REVISE"
    assert v1_report.recommendation(metrics)[0].startswith("Not yet")
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "does not count" in text and "recommends starting" not in text

    good = tmp_path / "good.json"
    good.write_text(json.dumps({"run_id": "v1-t1e", "archives": 21, "worst": 0.0, "limit": 1e-10,
                                "within_limit": True}), encoding="utf-8")
    metrics = v1_report.generate(tiny_v1_phased["1e"]["run_dir"], tmp_path / "readout-2",
                                 review_path=None, skip_tests=True, command="test",
                                 moments_path=good)
    held = next(row for row in metrics["conditions"] if row["id"].startswith("stored moments"))
    assert held["status"] == "MET"
