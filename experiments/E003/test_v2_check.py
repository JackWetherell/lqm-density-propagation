"""Tests of the Dataset v2 check on copies of real training archives, with planted faults.

Needs the official run `runs/E003/data/v2-h100-001`; skipped where it is absent (a clean clone
before generation). Only training families are copied, so no held-out array is read here.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import v2_check
import v2_independent

HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "runs" / "E003" / "data" / "v2-h100-001"
FAMILIES = ("V1S001", "V1D001", "V1A002")
pytestmark = pytest.mark.skipif(not (RUN / "record.json").exists(), reason="Dataset v2 run not present")


def small_run(tmp_path: Path, relabel_test: str | None = None) -> tuple[Path, Path, list[dict]]:
    """A run of three training families copied from the official one, its table and the reviewer's rows."""
    record = json.loads((RUN / "record.json").read_text())
    run = tmp_path / "v2-h100-001"
    (run / "trajectories").mkdir(parents=True)
    entries = [e for e in record["manifest"] if e["family_id"] in FAMILIES]
    for e in entries:
        shutil.copy(RUN / "trajectories" / e["file"], run / "trajectories" / e["file"])
    (run / "record.json").write_text(json.dumps({"h_au": record.get("h_au", 0.1), "manifest": entries}))
    (run / "log.txt").write_text("copied for a test\n")
    with (HERE / "v2_drives.csv").open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["id"] in FAMILIES]
    if relabel_test:
        for r in rows:
            if r["id"] == relabel_test:
                r["split"] = "test"
    table = tmp_path / "v2_drives.csv"
    with table.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=v2_check.TABLE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    reviewer = [r for r in v2_independent.drive_table() if r["id"] in FAMILIES]
    if relabel_test:
        reviewer = [dict(r, split="test") if r["id"] == relabel_test else r for r in reviewer]
    return run, table, reviewer


def plant(run: Path, family: str, drive: str, change) -> None:
    """Rewrite one archive with `change(arrays)` and keep the manifest's hash in step with it."""
    record = json.loads((run / "record.json").read_text())
    entry = next(e for e in record["manifest"] if e["family_id"] == family and e["drive_id"] == drive)
    path = run / "trajectories" / entry["file"]
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    change(arrays)
    with path.open("wb") as handle:
        np.savez(handle, **arrays)
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (run / "record.json").write_text(json.dumps(record))


def run_check(tmp_path, run, table, reviewer, name="check-001"):
    return v2_check.check(run, name, tmp_path / "checks", reference=v2_independent.reference,
                          reviewer_table=reviewer, frozen_table=table)


def test_real_archives_pass(tmp_path):
    outcome = run_check(tmp_path, *small_run(tmp_path))
    assert outcome["verdict"] == "PASS", outcome["reasons"]
    assert outcome["trajectories"] == 15
    worst = outcome["worst_train_validation"]["train"]
    assert max(v for k, v in worst.items() if k.endswith("density_abs")) <= 1e-10


@pytest.mark.parametrize("fault, check", [
    (lambda a: a.__setitem__("j_link", -a["j_link"]), "two_routes"),                    # reversed current
    (lambda a: a.__setitem__("u", np.roll(a["u"], 1, axis=0)), "grid_and_drive"),       # one-row drive shift
    (lambda a: a.__setitem__("n", a["n"] * (1 - 1e-6)), "number"),                       # charge loss
])
def test_planted_faults_fail_their_check(tmp_path, fault, check):
    run, table, reviewer = small_run(tmp_path)
    plant(run, "V1D001", "P", fault)
    outcome = run_check(tmp_path, run, table, reviewer)
    assert outcome["verdict"] == "REVIEW" and not outcome["checks"][check]
    assert outcome["families"]["failed"] == ["V1D001"]


def test_a_truncated_archive_fails_integrity(tmp_path):
    run, table, reviewer = small_run(tmp_path)
    record = json.loads((run / "record.json").read_text())
    path = run / "trajectories" / record["manifest"][0]["file"]
    path.write_bytes(path.read_bytes()[:1000])
    outcome = run_check(tmp_path, run, table, reviewer)
    assert outcome["verdict"] == "REVIEW" and not outcome["checks"]["integrity"]


def test_a_shifted_propagation_with_the_true_drive_stored_fails_timing(tmp_path):
    """The generator's gap a mutation run found: dynamics one row late while `u` is the recipe's."""
    run, table, reviewer = small_run(tmp_path)
    def late(a):
        a["n"] = np.concatenate([a["n"][:1], a["n"][:-1]])
        a["j_link"] = np.concatenate([a["j_link"][:1], a["j_link"][:-1]])
    plant(run, "V1S001", "P", late)
    outcome = run_check(tmp_path, run, table, reviewer)
    assert not outcome["checks"]["timing"] and not outcome["checks"]["two_routes"]


def test_a_different_drive_table_is_reported(tmp_path):
    run, table, reviewer = small_run(tmp_path)
    reviewer[0] = dict(reviewer[0], J=int(reviewer[0]["J"]) + 2)
    outcome = run_check(tmp_path, run, table, reviewer)
    assert outcome["verdict"] == "REVIEW" and not outcome["checks"]["drive_table"]


def test_a_test_family_is_reported_by_pass_or_fail_only(tmp_path):
    run, table, reviewer = small_run(tmp_path, relabel_test="V1D001")
    plant(run, "V1D001", "P", lambda a: a.__setitem__("n", a["n"] * (1 - 1e-6)))
    outcome = run_check(tmp_path, run, table, reviewer)
    assert outcome["families"]["failed"] == ["V1D001"]
    mine = [r for r in outcome["reasons"] if r.startswith("V1D001")]
    assert mine and all(re.search(r"\d\.\d|e-\d", r) is None for r in mine), mine
    assert "V1D001" not in json.dumps(outcome["worst_train_validation"])


def test_a_check_is_written_once(tmp_path):
    run, table, reviewer = small_run(tmp_path)
    run_check(tmp_path, run, table, reviewer)
    with pytest.raises(FileExistsError):
        run_check(tmp_path, run, table, reviewer)


def test_unfrozen_tolerances_are_refused(tmp_path):
    with pytest.raises(RuntimeError):
        v2_check.check(tmp_path, "c", tmp_path, reference=None, reviewer_table=[], frozen_table=tmp_path,
                       tolerances=dict(v2_check.TOLERANCES, density_abs=None))


# The reviewer's reproductions of the gaps it found (review/v2_review.md, section 5.3), M01 to M05.

def test_wrong_stored_diagnostics_fail(tmp_path):
    for name, change in (("E_kin", lambda a: a.__setitem__("E_kin", a["E_kin"] + 1.0)),
                         ("X", lambda a: a.__setitem__("X", -a["X"]))):
        root = tmp_path / name
        run, table, reviewer = small_run(root)
        plant(run, "V1A002", "L", change)
        outcome = run_check(root, run, table, reviewer)
        assert outcome["verdict"] == "REVIEW" and not outcome["checks"]["diagnostics"], name
        assert outcome["checks"]["two_routes"]


@pytest.mark.parametrize("stray", ["trajectories/extra.npy", "trajectories/V1S001.1e.v2h100.Q.npz", "notes.txt"])
def test_a_file_outside_the_layout_fails(tmp_path, stray):
    run, table, reviewer = small_run(tmp_path)
    path = run / stray
    if stray.endswith(".npy"):
        np.save(path, np.random.default_rng(0).random((101, 256)))
    elif stray.endswith(".npz"):
        shutil.copy(next((run / "trajectories").glob("*.npz")), path)
    else:
        path.write_text("x")
    outcome = run_check(tmp_path, run, table, reviewer)
    assert outcome["verdict"] == "REVIEW" and not outcome["checks"]["layout"]


def test_an_archive_of_another_run_fails_integrity(tmp_path):
    run, table, reviewer = small_run(tmp_path)
    plant(run, "V1S001", "C", lambda a: a.__setitem__("run_id", np.array("v2-h100-999")))
    outcome = run_check(tmp_path, run, table, reviewer)
    assert outcome["verdict"] == "REVIEW" and not outcome["checks"]["integrity"]


def test_the_outcome_records_its_provenance(tmp_path):
    outcome = run_check(tmp_path, *small_run(tmp_path))
    assert len(outcome["provenance"]["revision"]) == 40 and "numpy" in outcome["provenance"]
    assert outcome["h_au"] == 0.1
