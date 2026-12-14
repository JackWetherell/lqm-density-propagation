"""Tests of the residual blocks: thresholds, missing evidence, summaries and the CSV table."""

import csv

import numpy as np
import pytest

import blocks
import synthetic

TID = "X1.2e.syn.T+"


@pytest.fixture
def trajectory():
    return synthetic.make_trajectory("2e", n_points=16, n_intervals=12)


def test_a_clean_synthetic_trajectory_passes_every_output_check(trajectory):
    result = blocks.output_blocks(TID, trajectory)
    assert [block.comparison_id for block in result] == ["output.number", "output.norm",
                                                         "output.min_density"]
    assert all(block.ok and block.values.shape == (13,) for block in result)
    assert blocks.mandatory_failures(result) == []


def test_number_loss_fails_only_the_number_check(trajectory):
    # 2e-8 in the particle number against a limit of 1e-8. The stored norm is untouched.
    trajectory["n"][5] *= 1 - 1e-8
    failures = blocks.mandatory_failures(blocks.output_blocks(TID, trajectory))
    assert failures == ["output.number"]


def test_norm_loss_and_negative_density_fail_their_own_checks(trajectory):
    trajectory["norm2"][3] = 1 - 2e-8
    trajectory["n"][7, 0] = -2e-12
    summary = {record["id"]: record for record in
               blocks.summarise(blocks.output_blocks(TID, trajectory))}
    assert summary["output.norm"]["status"] == "FAIL"
    assert summary["output.norm"]["first_failure"]["step"] == 3
    assert summary["output.min_density"]["status"] == "FAIL"
    assert summary["output.min_density"]["worst"]["step"] == 7
    assert summary["output.min_density"]["worst"]["value"] == pytest.approx(-2e-12)


def test_distance_block_uses_the_brief_limit_and_reports_first_and_worst(trajectory):
    n = trajectory["n"]
    other = n.copy()
    dx = trajectory["x"][1] - trajectory["x"][0]
    # Move density 4e-6 / dx between two points: D = dx * 2 * (4e-6 / dx) / 4 = 2e-6 at frame 4.
    other[4, 2] += 4e-6 / dx
    other[4, 3] -= 4e-6 / dx
    # And three times as much at frame 9.
    other[9, 2] += 12e-6 / dx
    other[9, 3] -= 12e-6 / dx
    block = blocks.distance_block(TID, "independent.reference", n, other, trajectory)
    assert block.values[4] == pytest.approx(2e-6, rel=1e-9)
    assert not block.ok
    (record,) = blocks.summarise([block])
    assert record["status"] == "FAIL" and record["threshold"] == 1e-6
    assert record["first_failure"]["step"] == 4
    assert record["first_failure"]["time_au"] == pytest.approx(0.2)
    assert record["worst"]["step"] == 9 and record["worst"]["value"] == pytest.approx(6e-6, rel=1e-9)


def test_a_distance_just_inside_the_limit_passes(trajectory):
    n = trajectory["n"]
    other = n.copy()
    dx = trajectory["x"][1] - trajectory["x"][0]
    other[4, 2] += 1.9e-6 / dx
    other[4, 3] -= 1.9e-6 / dx
    block = blocks.distance_block(TID, "stationarity", n, other, trajectory)
    assert block.values.max() == pytest.approx(0.95e-6, rel=1e-9) and block.ok


def test_missing_evidence_is_never_a_pass():
    block = blocks.missing_block(TID, "independent.reference", "D", "1", 1e-6,
                                 "trajectory archive not found")
    assert block.missing and not block.ok
    (record,) = blocks.summarise([block])
    assert record["status"] == "MISSING" and record["worst"] is None
    assert record["missing"] == [{"case": TID, "reason": "trajectory archive not found"}]
    assert blocks.mandatory_failures([block]) == ["independent.reference"]


def test_nan_fails_a_threshold():
    block = blocks.value_block(TID, "resolution.timestep", "D", "1", float("nan"), 1e-6, "max")
    assert not block.ok


def test_one_missing_case_makes_the_whole_check_missing(trajectory):
    present = blocks.distance_block(TID, "stationarity", trajectory["n"], trajectory["n"], trajectory)
    absent = blocks.missing_block("X2.2e.syn.Z", "stationarity", "D", "1", 1e-6, "not run")
    (record,) = blocks.summarise([present, absent])
    assert record["status"] == "MISSING" and record["cases"] == 2
    assert record["worst"]["value"] == 0.0


def test_info_blocks_record_without_deciding(trajectory):
    block = blocks.distance_block(TID, "separation.after_q", trajectory["n"], 0 * trajectory["n"],
                                  trajectory, mandatory=False, threshold=None)
    (record,) = blocks.summarise([block])
    assert record["status"] == "INFO" and blocks.mandatory_failures([block]) == []


def test_csv_has_one_row_per_case_check_and_frame(tmp_path, trajectory):
    result = blocks.output_blocks(TID, trajectory)
    result.append(blocks.missing_block("X2.1e.syn.Z", "stationarity", "D", "1", 1e-6, "not run"))
    result.append(blocks.value_block(TID, "resolution.box", "response ratio", "1", 0.25, 0.10, "max",
                                     mandatory=False))
    path = tmp_path / "residuals.csv"
    assert blocks.write_csv(path, result, "a", "syn-001") == 3 * 13 + 2
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(rows[0]) == blocks.CSV_COLUMNS and len(rows) == 41
    first = rows[0]
    assert (first["stage"], first["run_id"], first["family"], first["sector"], first["drive"],
            first["grid"]) == ("a", "syn-001", "X1", "2e", "T+", "syn")
    assert first["step"] == "0" and float(first["time_au"]) == 0.0 and first["status"] == "PASS"
    missing = rows[39]
    assert missing["status"] == "MISSING" and missing["measured"] == ""
    assert missing["reason"] == "not run" and missing["step"] == ""
    single = rows[40]
    assert single["status"] == "FAIL" and single["step"] == "" and float(single["measured"]) == 0.25
    # The table is written once and never replaced.
    with pytest.raises(FileExistsError):
        blocks.write_csv(path, result, "a", "syn-001")


def test_summary_extrema_agree_with_the_rows(tmp_path, trajectory):
    trajectory["n"][6] *= 1 + 3e-8
    result = blocks.output_blocks(TID, trajectory)
    path = tmp_path / "residuals.csv"
    blocks.write_csv(path, result, "a", "syn-001")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["comparison_id"] == "output.number"]
    worst_row = max(rows, key=lambda row: float(row["measured"]))
    record = next(r for r in blocks.summarise(result) if r["id"] == "output.number")
    assert int(worst_row["step"]) == record["worst"]["step"] == 6
    assert float(worst_row["measured"]) == pytest.approx(record["worst"]["value"], rel=1e-8)
    assert worst_row["status"] == "FAIL"


def test_a_value_that_could_not_be_measured_ranks_worst_and_is_reported_as_none():
    measured = blocks.scope_block("admission.gap_ha", "excitation gap", "hartree", 0.3, 1e-4, "min",
                                  family="S1", sector="2e", grid="nom")
    unmeasured = blocks.scope_block("admission.gap_ha", "excitation gap", "hartree", float("nan"),
                                    1e-4, "min", family="S2", sector="2e", grid="nom",
                                    reason="no admission record in run.json")
    (record,) = blocks.summarise([measured, unmeasured])
    assert record["status"] == "FAIL"
    assert record["worst"] == {"case": "S2.2e.nom", "step": None, "time_au": None, "value": None,
                               "reason": "no admission record in run.json"}
    assert record["first_failure"]["case"] == "S2.2e.nom"


def test_strict_json_writes_unmeasured_numbers_as_null():
    import json

    value = {"ratio": float("nan"), "limit": np.float64(0.1), "frames": np.array([1, 2]),
             "nested": [float("inf"), {"ok": np.bool_(True)}], 3: "key"}
    clean = blocks.strict_json(value)
    assert clean == {"ratio": None, "limit": 0.1, "frames": [1, 2], "nested": [None, {"ok": True}],
                     "3": "key"}
    json.dumps(clean, allow_nan=False)
