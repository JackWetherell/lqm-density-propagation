"""Tests of the E001 checkers on the tiny pipeline, and of what the checker says a case holds."""

import numpy as np
import pytest

import check
import recipes
import schema


def test_the_checker_and_the_generator_agree_on_every_planned_array():
    # Two statements of the brief by different authors: recipes.py and the checker's own.
    table = check.pilot_table()
    assert list(table) == list(recipes.PILOT_FAMILIES)
    for family, row in table.items():
        stated = recipes.FAMILIES[family]
        assert (row["class"], row["wells"], row["tilt"], row["m"], row["q"]) == (
            stated.cls, stated.wells, stated.tilt_ha_per_bohr, stated.pulse_intervals,
            stated.second_pulse_start)
    cases = recipes.stage_b_cases()
    assert len(cases) == 204
    for case in cases:
        x, t = check.expected_grid(case.variant)
        row = table[case.family_id]
        np.testing.assert_allclose(x, recipes.grid(case.variant), rtol=0, atol=1e-13)
        np.testing.assert_allclose(t, recipes.times(case.variant), rtol=0, atol=1e-13)
        np.testing.assert_allclose(check.expected_v0(row["wells"], x),
                                   recipes.static_potential(case.family_id, x), rtol=0, atol=1e-13)
        np.testing.assert_allclose(check.expected_pilot_drive(row, case.drive_id, case.variant),
                                   recipes.drive(case.family_id, case.drive_id, case.variant),
                                   rtol=0, atol=1e-13)


def test_planned_ids_match_between_checker_and_generator():
    def ids(cases):
        return {schema.make_trajectory_id(schema.make_system_id(c.family_id, c.sector, c.variant),
                                          c.drive_id) for c in cases}

    assert set(check.calibration_ids()) == ids(recipes.stage_a_cases())
    assert set(check.pilot_ids(None)) == ids(recipes.stage_b_cases())
    assert len(check.pilot_ids(("S1", "D1", "A1"))) == 42
    assert set(check.pilot_ids(("S3",))) == ids(recipes.stage_b_cases(("S3",)))


def test_tiny_calibration_passes_and_every_planted_fault_is_caught(tiny_runs):
    outcome = tiny_runs["calibration_outcome"]
    assert outcome["verdict"] == "PASS", outcome["failed_checks"]
    assert outcome["coverage"]["present"] == outcome["coverage"]["expected"] == 16
    assert len(outcome["faults"]) == 14
    assert all(fault["caught"] and not fault["serialised"] for fault in outcome["faults"])
    assert outcome["storage"]["state_files"] == 0


def test_tiny_pilot_passes(tiny_runs):
    outcome = tiny_runs["pilot_outcome"]
    assert outcome["verdict"] == "PASS", outcome["failed_checks"]
    assert outcome["coverage"]["present"] == outcome["coverage"]["expected"] == 204
    assert outcome["storage"]["state_files"] == 0


# ---- what each check is for, shown by damaging copies of the tiny calibration ---------------

def failed(outcome):
    return set(outcome["failed_checks"])


def test_a_missing_trajectory_is_missing_evidence_and_never_a_pass(tiny_runs, tiny_tables, copy_run):
    run_dir = copy_run(tiny_runs["calibration_dir"])
    (run_dir / "trajectories" / schema.archive_name("CAL.2e.nom.T+")).unlink()
    outcome = check.check("a", run_dir)
    assert outcome["verdict"] == "REVIEW"
    assert outcome["coverage"]["missing"] == ["CAL.2e.nom.T+"]
    assert {"coverage.missing", "storage.manifest", "independent.reference", "reflection",
            "uniform_potential"} <= failed(outcome)
    record = next(r for r in outcome["checks"] if r["id"] == "independent.reference")
    assert record["status"] == "MISSING"
    assert {"case": "CAL.2e.nom.T+", "reason": "trajectory archive not found"} in record["missing"]
    # The faults built from the missing run cannot be shown to be caught, which also fails.
    assert not all(fault["caught"] for fault in outcome["faults"] if fault["sector"] == "2e")


def test_swapped_tilt_densities_fail_the_independent_comparison_and_not_reflection(
        tiny_runs, tiny_tables, copy_run, rewrite_archive):
    run_dir = copy_run(tiny_runs["calibration_dir"])
    run = check.load_run(run_dir)
    plus, minus = run.trajectory("CAL.1e.nom.T+"), run.trajectory("CAL.1e.nom.T-")
    outputs = [key for key in plus if key not in schema.ID_FIELDS + ("x", "v0", "t", "u")]
    rewrite_archive(run_dir, "CAL.1e.nom.T+", lambda f: f.update({k: minus[k] for k in outputs}))
    rewrite_archive(run_dir, "CAL.1e.nom.T-", lambda f: f.update({k: plus[k] for k in outputs}))
    outcome = check.check("a", run_dir)
    assert {"independent.reference", "timing.switch_on", "timing.switch_off"} <= failed(outcome)
    # A pair of runs with both signs wrong is still a mirror pair: reflection cannot see it.
    assert "reflection" not in failed(outcome) and "output.number" not in failed(outcome)
    record = next(r for r in outcome["checks"] if r["id"] == "independent.reference")
    assert record["first_failure"]["case"] == "CAL.1e.nom.T+" and record["first_failure"]["step"] == 1


def test_a_drive_stored_one_row_late_fails_the_input_and_timing_checks(
        tiny_runs, tiny_tables, copy_run, rewrite_archive):
    run_dir = copy_run(tiny_runs["calibration_dir"])

    def shift(fields):
        fields["u"] = np.roll(fields["u"], 1, axis=0)

    rewrite_archive(run_dir, "CAL.2e.k40.D+", shift)
    outcome = check.check("a", run_dir)
    assert {"independent.reference.inputs", "timing.first_active", "timing.last_active"} <= failed(outcome)
    # The density itself is untouched, so the density comparison still passes.
    assert "independent.reference" not in failed(outcome)


def test_a_lost_norm_fails_only_the_norm_check(tiny_runs, tiny_tables, copy_run, rewrite_archive):
    run_dir = copy_run(tiny_runs["calibration_dir"])

    def lose(fields):
        fields["norm2"] = fields["norm2"] * (1 - 3e-8)

    rewrite_archive(run_dir, "CAL.1e.red.Z", lose)
    outcome = check.check("a", run_dir)
    assert failed(outcome) == {"output.norm", "storage.manifest"}


def test_a_stray_array_file_fails_the_storage_audit(tiny_runs, tiny_tables, copy_run):
    run_dir = copy_run(tiny_runs["calibration_dir"])
    # Random numbers, not a state: the audit cannot know that and must refuse the file.
    stand_in = np.random.default_rng(0).standard_normal((8, 8)) * (1 + 1j)
    np.save(run_dir / "trajectories" / "debug.npy", stand_in)
    outcome = check.check("a", run_dir)
    assert {"storage.state_files", "storage.problems"} <= failed(outcome)
    assert outcome["storage"]["state_files"] == 1


def test_a_second_check_never_replaces_the_first(tiny_runs, tiny_tables, copy_run):
    run_dir = copy_run(tiny_runs["calibration_dir"])
    first = check.check("a", run_dir)
    before = (run_dir / "checks" / "check-001" / "outcome.json").read_bytes()
    second = check.check("a", run_dir)
    assert (first["check_id"], second["check_id"]) == ("check-001", "check-002")
    assert (run_dir / "checks" / "check-001" / "outcome.json").read_bytes() == before
    assert second["verdict"] == "PASS"


def test_headline_numbers_are_recomputed_from_the_residual_table(tiny_runs, tiny_tables):
    import csv

    outcome = tiny_runs["calibration_outcome"]
    path = tiny_runs["calibration_dir"] / "checks" / outcome["check_id"] / "residuals.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == outcome["residual_rows"]
    distances = [row for row in rows if row["comparison_id"] == "independent.reference"]
    # One row per frame of each of the sixteen cases: K + 1 frames on each variant.
    frames = {variant: check.VARIANTS[variant][3] + 1 for variant in check.CALIBRATION_DRIVES}
    assert len(distances) == 2 * sum(frames[variant] * len(drives)
                                     for variant, drives in check.CALIBRATION_DRIVES.items())
    worst = max(distances, key=lambda row: float(row["measured"]))
    record = next(r for r in outcome["checks"] if r["id"] == "independent.reference")
    assert float(worst["measured"]) == pytest.approx(record["worst"]["value"], rel=1e-8)
    assert int(worst["step"]) == record["worst"]["step"]
    assert {row["status"] for row in distances} == {"PASS"}
    assert float(worst["threshold"]) == 1e-6


# ---- the pilot --------------------------------------------------------------------------------

def test_a_missing_family_makes_the_pilot_incomplete(tiny_runs, tiny_tables, copy_run):
    run_dir = copy_run(tiny_runs["pilot_dir"])
    removed = sorted((run_dir / "trajectories").glob("S2.*.npz"))
    assert len(removed) == 14
    for path in removed:
        path.unlink()
    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"])
    assert outcome["verdict"] == "REVIEW"
    assert len(outcome["coverage"]["missing"]) == 14
    assert {"coverage.missing", "output.number", "stationarity", "branch.density_through_q"} <= failed(outcome)


def test_a_branch_that_knows_its_future_is_caught(tiny_runs, tiny_tables, copy_run, rewrite_archive):
    # Alter the reversal run just before its drive first differs from the tilt.
    run_dir = copy_run(tiny_runs["pilot_dir"])
    q = check.pilot_table()["D1"]["q"]

    def leak(fields):
        fields["n"][q, 3] += 1e-4
        fields["n"][q, 4] -= 1e-4

    rewrite_archive(run_dir, "D1.2e.nom.B+", leak)
    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"])
    assert "branch.density_through_q" in failed(outcome)
    record = next(r for r in outcome["checks"] if r["id"] == "branch.density_through_q")
    assert record["first_failure"]["case"] == "D1.2e.nom.B+" and record["first_failure"]["step"] == q


def test_resolution_study_and_dataset_audit_are_recorded(tiny_runs):
    outcome = tiny_runs["pilot_outcome"]
    assert sorted(outcome["resolution"]) == ["A3.1e", "A3.2e", "D3.1e", "D3.2e", "S3.1e", "S3.2e"]
    study = outcome["resolution"]["S3.2e"]
    assert set(study) == {"wide.Z", "fine.Z", "hdt.Z", "wide.B+", "fine.B+", "hdt.B+"}
    assert study["wide.B+"]["response_ratio"] >= 0 and study["fine.B+"]["response_ratio"] >= 0
    assert "response_ratio" not in study["wide.Z"]
    statuses = {r["id"]: r["status"] for r in outcome["checks"]}
    assert statuses["resolution.hdt"] == "PASS" and statuses["dataset.leaks"] == "PASS"
    partition = outcome["dataset"]["partition"]
    assert [partition[f] for f in ("S1", "S2", "S3", "S4")] == ["train", "train", "validation", "test"]
    assert outcome["dataset"]["window_counts"] == {"one_step_with_stationary_start": 28,
                                                   "one_step_without": 21}


def test_response_ratio_by_hand():
    nominal = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    variant = np.array([[1.0, 1.0], [2.5, 0.0], [0.0, 2.0]])
    # Induced responses differ by 0.5 in one entry. The nominal response sums to 4.
    assert check.response_ratio(variant, nominal) == pytest.approx(0.125)
    assert np.isnan(check.response_ratio(nominal[:1], nominal[:1]))


def test_edge_population_uses_the_strip_next_to_each_wall():
    x = np.array([-0.9, -0.3, 0.3, 0.9])  # walls at 1.5 for a spacing of 0.6
    n = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 1.0, 1.0, 1.0]])
    left, right = check.edge_population(n, x, 1.5)
    # Within 1 bohr of the wall: x <= -0.5 on the left and x >= 0.5 on the right.
    assert left == pytest.approx(0.6 * 5.0) and right == pytest.approx(0.6 * 4.0)


# ---- regressions from Athena's review of PR #6 -----------------------------------------------

def quarantining(monkeypatch, target, change):
    """Make the generator reject one system's ground state, with `change` applied to its record."""
    import solver_idea

    real_build, real_ground, built = solver_idea.build_system, solver_idea.ground_state, {}

    def build(family_id, sector, variant):
        system = real_build(family_id, sector, variant)
        built[id(system)] = (family_id, sector, variant)
        return system

    def ground(system):
        state, record = real_ground(system)
        if built[id(system)] == target:
            record = {**record, **change, "admitted": False}
        return state, record

    monkeypatch.setattr(solver_idea, "build_system", build)
    monkeypatch.setattr(solver_idea, "ground_state", ground)


@pytest.mark.parametrize("change, expected", [
    # Athena's case: an ordering rejection while every other diagnostic meets its limit.
    ({"energy_error_ha": 1e-6, "reasons": ["ordering: planted for the test"]},
     {"admission.energy_error_ha", "admission.admitted"}),
    # A rejection that leaves every number inside its limit: only the decision itself fails.
    ({"reasons": ["shape: planted for the test"]}, {"admission.admitted"}),
])
def test_a_quarantined_family_can_never_give_a_pass(tiny_runs, tiny_tables, tmp_path, monkeypatch,
                                                    change, expected):
    import run

    quarantining(monkeypatch, ("S1", "2e", "nom"), change)
    run_dir = tmp_path / "pilot-q01"
    record = run.execute("b", run_dir, calibration_dir=tiny_runs["calibration_dir"],
                         family_filter=("S1",), allow_dirty=True)
    assert list(record["quarantined"]) == ["S1"] and record["trajectories"] == {}
    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"],
                          family_filter=("S1",))
    assert outcome["coverage"]["present"] == 0 and outcome["coverage"]["expected"] == 14
    assert outcome["verdict"] == "REVIEW" and failed(outcome) == expected
    decision = next(r for r in outcome["checks"] if r["id"] == "admission.admitted")
    assert decision["first_failure"]["case"] == "S1.2e.nom"
    assert decision["first_failure"]["reason"] == change["reasons"][0]


def test_an_admission_record_without_a_decision_is_not_an_admission(tiny_runs, tiny_tables, clone_run):
    import json

    run_dir = clone_run(tiny_runs["pilot_dir"], "pilot-no-decision")
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    del record["admissions"]["D2.1e.nom"]["admitted"]
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"])
    assert failed(outcome) == {"admission.admitted"}


def test_each_resolution_variant_is_checked_on_its_own_grid(tiny_runs, tiny_tables, clone_run,
                                                            rewrite_archive, refresh_manifest):
    # Athena's case: the last frame of an undriven wide-box run shifted by two sites. The
    # particle number is unchanged and the manifest agrees with the archive.
    run_dir = clone_run(tiny_runs["pilot_dir"], "pilot-shifted")

    def shift(fields):
        fields["n"][-1] = np.roll(fields["n"][-1], 2)

    rewrite_archive(run_dir, "S3.1e.wide.Z", shift)
    refresh_manifest(run_dir)
    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"])
    assert outcome["verdict"] == "REVIEW" and failed(outcome) == {"stationarity"}
    stationarity = next(r for r in outcome["checks"] if r["id"] == "stationarity")
    assert stationarity["first_failure"]["case"] == "S3.1e.wide.Z"
    assert stationarity["first_failure"]["step"] == check.VARIANTS["wide"][3]
    assert stationarity["first_failure"]["value"] > 0.1
    # Every undriven run is now a case of the check: 24 nominal and 18 resolution variants.
    assert stationarity["cases"] == 24 + 18


def test_a_rejected_resolution_variant_fails_the_check(tiny_runs, tiny_tables, clone_run):
    import json

    run_dir = clone_run(tiny_runs["pilot_dir"], "pilot-variant")
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    record["admissions"]["S3.2e.fine"].update(admitted=False, reasons=["node: planted for the test"])
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    outcome = check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"])
    assert failed(outcome) == {"admission.admitted"}
    decision = next(r for r in outcome["checks"] if r["id"] == "admission.admitted")
    assert decision["first_failure"]["case"] == "S3.2e.fine"
    # Twelve families and three sentinels with three variants each, in two sectors.
    assert decision["cases"] == 2 * (12 + 3 * 3)


def test_a_damaged_archive_is_a_failure_on_record_and_not_a_crash(tiny_runs, tiny_tables, clone_run):
    import evidence
    import run

    # Athena's case: a reduced archive truncated in a copy of a passed calibration.
    run_dir = clone_run(tiny_runs["calibration_dir"], "cal-damaged")
    assert run.passed_calibration(run_dir)["check_id"] == "check-001"
    damaged = run_dir / "trajectories" / schema.archive_name("CAL.2e.red.T+")
    damaged.write_bytes(damaged.read_bytes()[:2000])

    outcome = check.check("a", run_dir)
    assert outcome["check_id"] == "check-002" and outcome["verdict"] == "REVIEW"
    assert (run_dir / "checks" / "check-002" / "outcome.json").exists()
    assert {"storage.unreadable", "storage.manifest", "independent.reference"} <= failed(outcome)
    assert list(outcome["unreadable"]) == ["CAL.2e.red.T+"]
    latest, check_dir, problem = evidence.latest_check(run_dir)
    assert latest["check_id"] == "check-002" and problem is None
    with pytest.raises(evidence.EvidenceError, match="check-002, is not a passed stage a"):
        run.passed_calibration(run_dir)


def test_an_unfinished_check_withdraws_the_older_pass(tiny_runs, tiny_tables, clone_run):
    import evidence
    import run

    run_dir = clone_run(tiny_runs["calibration_dir"], "cal-unfinished")
    (run_dir / "checks" / "check-002").mkdir()  # an attempt that died before writing anything
    with pytest.raises(evidence.EvidenceError, match="check-002 did not finish"):
        run.passed_calibration(run_dir)
    with pytest.raises(evidence.EvidenceError):
        run.execute("b", run_dir.parent / "pilot-never", calibration_dir=run_dir, allow_dirty=True)
    assert not (run_dir.parent / "pilot-never").exists()
    # A later check that completes restores it.
    assert check.check("a", run_dir)["check_id"] == "check-003"
    assert run.passed_calibration(run_dir)["check_id"] == "check-003"


def test_the_latest_check_is_chosen_by_number(tiny_runs, tiny_tables, clone_run):
    import evidence
    import json

    run_dir = clone_run(tiny_runs["calibration_dir"], "cal-numbered")
    checks = run_dir / "checks"
    (checks / "check-001").rename(checks / "check-999")
    outcome = json.loads((checks / "check-999" / "outcome.json").read_text(encoding="utf-8"))
    (checks / "check-999" / "outcome.json").write_text(
        json.dumps({**outcome, "check_id": "check-999"}), encoding="utf-8")
    (checks / "check-1000").mkdir()
    (checks / "check-1000" / "outcome.json").write_text(
        json.dumps({**outcome, "check_id": "check-1000", "verdict": "REVIEW"}), encoding="utf-8")
    # By name "check-999" sorts after "check-1000". By number it does not.
    latest, check_dir, _ = evidence.latest_check(run_dir)
    assert check_dir.name == "check-1000" and latest["verdict"] == "REVIEW"
    with pytest.raises(evidence.EvidenceError):
        evidence.accepted_check(run_dir, "a")
    assert check.next_check_dir(run_dir).name == "check-1001"


def test_a_pass_is_withdrawn_when_the_archives_change_after_it(tiny_runs, tiny_tables, clone_run,
                                                               rewrite_archive):
    import evidence

    run_dir = clone_run(tiny_runs["calibration_dir"], "cal-changed")
    assert evidence.accepted_check(run_dir, "a")["verdict"] == "PASS"

    def touch(fields):
        fields["n"][3, 4] += 1e-9

    rewrite_archive(run_dir, "CAL.1e.nom.Z", touch)
    with pytest.raises(evidence.EvidenceError, match="no longer describes the run"):
        evidence.accepted_check(run_dir, "a")


def test_a_check_that_cannot_finish_still_writes_an_outcome(tiny_runs, tiny_tables, clone_run,
                                                           monkeypatch):
    import evidence

    run_dir = clone_run(tiny_runs["calibration_dir"], "cal-error")

    def breaks(run, check_dir):
        raise RuntimeError("planted for the test")

    monkeypatch.setattr(check, "stage_a", breaks)
    outcome = check.check("a", run_dir)
    assert outcome["verdict"] == "REVIEW" and outcome["failed_checks"] == ["checker.error"]
    assert outcome["error"] == "RuntimeError: planted for the test"
    assert evidence.latest_check(run_dir)[0]["check_id"] == "check-002"
    with pytest.raises(evidence.EvidenceError):
        evidence.accepted_check(run_dir, "a")


def test_a_pilot_checked_against_a_failed_calibration_fails(tiny_runs, tiny_tables, clone_run):
    calibration = clone_run(tiny_runs["calibration_dir"], "cal-withdrawn")
    (calibration / "checks" / "check-002").mkdir()
    pilot = clone_run(tiny_runs["pilot_dir"], "pilot-orphan")
    outcome = check.check("b", pilot, calibration_dir=calibration)
    assert failed(outcome) == {"prerequisite.calibration"} and outcome["calibration"] is None


def test_a_run_made_at_two_revisions_fails_the_provenance_check(tiny_runs, tiny_tables, clone_run):
    import json

    run_dir = clone_run(tiny_runs["calibration_dir"], "cal-two-revisions")
    record = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    record["sessions"].insert(0, {**record["sessions"][0], "code_sha": "1" * 40})
    (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
    outcome = check.check("a", run_dir)
    assert failed(outcome) == {"provenance.revisions"}
