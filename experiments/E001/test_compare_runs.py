"""Tests of the comparison between a recorded run and its reproduction."""

import numpy as np
import pytest

import check
import compare_runs
import run


@pytest.fixture
def reproduction(tiny_runs, tiny_tables, tmp_path):
    """A second calibration on the tiny tables, run and checked as a reproduction would be."""
    run_dir = tmp_path / "cal-r01"
    run.execute("a", run_dir, allow_dirty=True, command="test reproduction")
    check.check("a", run_dir)
    return run_dir


def test_a_faithful_reproduction_agrees(tiny_runs, reproduction):
    comparison = compare_runs.compare(tiny_runs["calibration_dir"], reproduction)
    assert comparison["ok"], comparison["problems"]
    assert comparison["trajectories_compared"] == 16 and not comparison["partial"]
    # A fresh eigensolve agrees to rounding, far inside the limit, and need not be bit-identical.
    assert comparison["worst"]["max_d"] < 1e-10
    assert comparison["verdict_differences"] == []
    assert comparison["state_files"] == {"recorded": 0, "reproduction": 0}
    assert max(comparison["worst"]["inputs"].values()) == 0.0


def test_a_reproduction_that_differs_is_reported(tiny_runs, tiny_tables, reproduction, rewrite_archive):
    def perturb(fields):
        fields["n"][7, 10] += 1e-4
        fields["n"][7, 11] -= 1e-4

    rewrite_archive(reproduction, "CAL.2e.nom.T+", perturb)
    comparison = compare_runs.compare(tiny_runs["calibration_dir"], reproduction)
    assert not comparison["ok"]
    assert comparison["worst"]["trajectory_id"] == "CAL.2e.nom.T+" and comparison["worst"]["frame"] == 7
    assert any("exceeds" in problem for problem in comparison["problems"])


def test_a_changed_verdict_is_reported(tiny_runs, tiny_tables, reproduction, rewrite_archive):
    def lose(fields):
        fields["norm2"] = fields["norm2"] * (1 - 3e-8)

    rewrite_archive(reproduction, "CAL.1e.red.Z", lose)
    check.check("a", reproduction)
    comparison = compare_runs.compare(tiny_runs["calibration_dir"], reproduction)
    assert not comparison["ok"]
    assert "verdict: PASS against REVIEW" in comparison["verdict_differences"]
    assert "output.norm: PASS against FAIL" in comparison["verdict_differences"]


def test_an_unchecked_reproduction_is_not_accepted(tiny_runs, tiny_tables, tmp_path):
    run_dir = tmp_path / "cal-r02"
    run.execute("a", run_dir, allow_dirty=True)
    comparison = compare_runs.compare(tiny_runs["calibration_dir"], run_dir)
    assert not comparison["ok"] and comparison["verdict_differences"] == ["a run has no check outcome"]


def test_a_partial_pilot_reproduction_is_compared_on_what_it_holds(tiny_runs, tiny_tables, tmp_path):
    run_dir = tmp_path / "pilot-r01"
    families = ("S1", "D1", "A1")
    run.execute("b", run_dir, calibration_dir=tiny_runs["calibration_dir"], family_filter=families,
                allow_dirty=True)
    check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"], family_filter=families)
    comparison = compare_runs.compare(tiny_runs["pilot_dir"], run_dir)
    assert comparison["ok"], comparison["problems"]
    assert comparison["partial"] and comparison["trajectories_compared"] == 42
    assert comparison["family_filter"] == list(families)


def test_the_command_writes_one_comparison_and_never_overwrites(tiny_runs, reproduction, tmp_path, capsys):
    out = tmp_path / "comparison"
    status = compare_runs.main([str(tiny_runs["calibration_dir"]), str(reproduction), "--out", str(out)])
    assert status == 0 and (out / "comparison.json").exists()
    assert capsys.readouterr().out.strip().endswith("PASS")
    with pytest.raises(FileExistsError):
        compare_runs.main([str(tiny_runs["calibration_dir"]), str(reproduction), "--out", str(out)])


def test_compare_trajectory_flags_a_different_grid():
    base = {"x": np.linspace(-1, 1, 5), "t": np.arange(3) * 0.05, "v0": np.zeros(5),
            "u": np.zeros((2, 5)), "n": np.ones((3, 5))}
    other = {**base, "x": np.linspace(-1, 1, 6), "v0": np.zeros(6), "u": np.zeros((2, 6)),
             "n": np.ones((3, 6))}
    entry = compare_runs.compare_trajectory(base, other, "1e")
    assert entry["max_d"] == float("inf") and entry["inputs"]["x"] == float("inf")


# ---- regressions from Athena's review of PR #6 -----------------------------------------------

def test_a_reproduction_that_lost_a_planned_archive_is_not_accepted(tiny_runs, tiny_tables, tmp_path):
    # Athena's case: one archive removed from a partial reproduction after its check passed.
    run_dir = tmp_path / "pilot-r02"
    families = ("S1", "D1", "A1")
    run.execute("b", run_dir, calibration_dir=tiny_runs["calibration_dir"], family_filter=families,
                allow_dirty=True)
    assert check.check("b", run_dir, calibration_dir=tiny_runs["calibration_dir"],
                       family_filter=families)["verdict"] == "PASS"
    whole = compare_runs.compare(tiny_runs["pilot_dir"], run_dir)
    assert whole["ok"] and whole["trajectories_planned"] == whole["trajectories_compared"] == 42

    (run_dir / "trajectories" / "S1.2e.nom.L.npz").unlink()
    comparison = compare_runs.compare(tiny_runs["pilot_dir"], run_dir)
    assert not comparison["ok"]
    assert comparison["trajectories_planned"] == 42 and comparison["trajectories_compared"] == 41
    assert any("lacks 1 planned trajectories" in problem for problem in comparison["problems"])
    assert any("no longer match the manifest" in problem for problem in comparison["problems"])


def test_a_comparison_records_what_it_compared(tiny_runs, reproduction):
    comparison = compare_runs.compare(tiny_runs["calibration_dir"], reproduction)
    recorded = tiny_runs["calibration_record"]
    assert comparison["stage"] == "a"
    assert comparison["recorded_code_sha"] == recorded["sessions"][-1]["code_sha"]
    assert comparison["recorded_manifest_sha256"] == recorded["manifest_sha256"]
    assert comparison["reproduction_manifest_sha256"] != recorded["manifest_sha256"]
    assert comparison["recorded_check_id"] == comparison["reproduction_check_id"] == "check-001"


def test_a_reproduction_whose_check_did_not_finish_is_not_accepted(tiny_runs, tiny_tables, reproduction):
    (reproduction / "checks" / "check-002").mkdir()
    comparison = compare_runs.compare(tiny_runs["calibration_dir"], reproduction)
    assert not comparison["ok"]
    assert "reproduction: check-002 did not finish: it has no outcome" in comparison["problems"]


def test_a_reproduction_holding_an_unplanned_trajectory_is_not_accepted(tiny_runs, tiny_tables,
                                                                        reproduction):
    import shutil

    source = reproduction / "trajectories" / "CAL.1e.nom.Z.npz"
    shutil.copy(source, reproduction / "trajectories" / "S1.1e.nom.Z.npz")
    comparison = compare_runs.compare(tiny_runs["calibration_dir"], reproduction)
    assert not comparison["ok"]
    assert any("its stage does not plan" in problem for problem in comparison["problems"])


def test_a_run_is_never_its_own_reproduction(tiny_runs, tiny_tables, clone_run, tmp_path):
    """Found by Athena on pull request 10: a run compared with itself returned ok for every case."""
    recorded = tiny_runs["calibration_dir"]
    with pytest.raises(ValueError, match="same directory"):
        compare_runs.compare(recorded, recorded)
    with pytest.raises(ValueError, match="same directory"):
        compare_runs.compare(recorded, recorded.parent / "." / recorded.name)
    out = tmp_path / "compare"
    with pytest.raises(SystemExit) as stopped:
        compare_runs.main([str(recorded), str(recorded), "--out", str(out)])
    assert stopped.value.code == 2 and not out.exists()
    # The same run copied to another directory: compared, and reported as no reproduction.
    comparison = compare_runs.compare(recorded, clone_run(recorded, "cal-copy"))
    assert not comparison["ok"] and comparison["bitwise_identical"] == comparison["trajectories_compared"]
    assert any("both runs are called cal-t01" in problem for problem in comparison["problems"])
    assert any("one manifest" in problem for problem in comparison["problems"])

