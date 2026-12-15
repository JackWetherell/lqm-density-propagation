"""End-to-end tests of the L and W stage (lw_protocol.md) on tiny grids: plan, run, check and
the faults the check has to catch. Nothing here writes a wavefunction."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import box
import check
import compare_runs
import evidence
import recipes
import run
import schema
from conftest import apply_tiny

SYSTEMS = [(family, sector) for family in check.SENTINELS for sector in check.SECTORS]


def rows_of(run_dir: Path) -> list[dict]:
    with (evidence.latest_check(run_dir)[1] / "residuals.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def series(rows: list[dict], comparison_id: str, family: str, sector: str, drive: str,
           grid: str) -> np.ndarray:
    held = sorted((int(row["step"]), float(row["measured"])) for row in rows
                  if (row["comparison_id"], row["family"], row["sector"], row["drive"], row["grid"])
                  == (comparison_id, family, sector, drive, grid))
    return np.array([value for _, value in held])


def status_of(outcome: dict) -> dict[str, str]:
    return {record["id"]: record["status"] for record in outcome["checks"]}


# ------------------------------------------------------------------------------------------
# The plan
# ------------------------------------------------------------------------------------------

def test_the_stage_plans_thirty_six_trajectories_on_the_two_boxes():
    cases = recipes.lw_cases()
    assert len(cases) == 36 and len(set(cases)) == 36
    assert {case.variant for case in cases} == {"g408", "g808"}
    assert {case.drive_id for case in cases} == {"Z", "L", "W"}
    assert {case.family_id for case in cases} == set(check.SENTINELS)
    assert [case.family_id for case in recipes.lw_cases(("D3", "S3"))][::12] == ["S3", "D3"]
    with pytest.raises(ValueError, match="Not sentinel families"):
        recipes.lw_cases(("S1",))
    assert run.plan("lw", None) == cases
    ids = check.lw_ids(None)
    assert len(ids) == 36 and ids[0] == "S3.1e.g408.Z" and "A3.2e.g808.W" in ids
    assert compare_runs.planned_ids({"stage": "lw", "family_filter": None}) == ids
    assert len(compare_runs.planned_ids({"stage": "lw", "family_filter": ["A3"]})) == 12


def test_the_probe_of_the_protocol_follows_from_the_speed_limit():
    """Protocol section 6, on the real grids: 18.8 a.u. and 54.9 bohr for the whole production
    grid, 16.0 a.u. and 68.9 bohr for the central 128 points."""
    assert box.return_probe(80.9, 40.9, 12.9, 0.2, 32.0) == pytest.approx((18.8, 54.9), abs=1e-9)
    assert box.return_probe(80.9, 12.9, 12.9, 0.2, 32.0) == pytest.approx((16.0, 68.9), abs=1e-9)
    # At the probe time a part still on its way out and a part already coming back are each
    # within the same distance of the wall: v (t_l - t_e) / 2.
    outer, inner, source, dx, end = 80.9, 40.9, 12.9, 0.2, 32.0
    t_p, r_p = box.return_probe(outer, inner, source, dx, end)
    speed, earliest, latest = 1 / dx, (outer - source) * dx, end - (outer - inner) * dx
    assert outer - speed * (latest - t_p) == pytest.approx(r_p)
    assert outer - speed * (t_p - earliest) == pytest.approx(r_p)
    # A run too short for anything to come back needs no probe.
    assert box.return_probe(80.9, 40.9, 12.9, 0.2, 20.0) is None
    with pytest.raises(ValueError):
        box.return_probe(40.9, 80.9, 12.9, 0.2, 32.0)


# ------------------------------------------------------------------------------------------
# The run and its check
# ------------------------------------------------------------------------------------------

def test_the_run_stores_every_trajectory_and_no_state(tiny_lw):
    record = tiny_lw["record"]
    assert (record["stage"], record["status"], record["planned_trajectories"]) == ("lw", "complete", 36)
    assert len(record["trajectories"]) == 36 and not record["quarantined"] and not record["not_admitted"]
    assert record["disk"]["wavefunction_files_written"] == 0
    assert record["protocol_sha256"] == hashlib.sha256(check.LW_PROTOCOL.read_bytes()).hexdigest()
    manifest = json.loads((tiny_lw["run_dir"] / "manifest.json").read_text())
    assert manifest["header"]["protocol_sha256"] == record["protocol_sha256"]
    assert record.get("pilot") is None


def test_the_check_passes_and_records_every_comparison(tiny_lw):
    outcome = tiny_lw["outcome"]
    assert outcome["stage"] == "lw" and outcome["verdict"] == "PASS", outcome["failed_checks"]
    assert outcome["coverage"]["present"] == outcome["coverage"]["expected"] == 36
    status = status_of(outcome)
    for name in ("storage.state_files", "storage.problems", "storage.manifest", "output.number",
                 "output.norm", "output.min_density", "stationarity", "lw.initial", "lw.undriven",
                 "lw.independent", "lw.independent_cases", "coverage.missing", "coverage.unexpected"):
        assert status[name] == "PASS", name
    assert status["lw.distance"] == status["lw.restricted"] == status["lw.escape"] == "INFO"
    assert status["lw.mass_relation"] == "PASS"
    by_id = {record["id"]: record for record in outcome["checks"]}
    assert by_id["lw.initial"]["cases"] == 18 and by_id["lw.undriven"]["cases"] == 6
    assert by_id["lw.distance"]["cases"] == 12 and by_id["lw.restricted"]["cases"] == 48
    assert by_id["lw.independent"]["cases"] == len(outcome["independent_cases"]) == len(
        outcome["independent_planned"])
    assert not by_id["lw.mass_relation"]["mandatory"] and by_id["lw.initial"]["mandatory"]
    assert outcome["protocol_sha256"] == tiny_lw["record"]["protocol_sha256"]
    table = evidence.latest_check(tiny_lw["run_dir"])[1] / "residuals.csv"
    assert outcome["residuals_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()


def test_the_distance_is_the_restricted_distance_plus_the_outside_mass(tiny_lw):
    """Recomputed from the saved rows for every system and both drives."""
    rows = rows_of(tiny_lw["run_dir"])
    for family, sector in SYSTEMS:
        n_electrons = schema.N_ELECTRONS[sector]
        for drive in check.LW_DRIVEN:
            d = series(rows, "lw.distance", family, sector, drive, "g408|g808")
            whole = series(rows, "lw.restricted", family, sector, drive, "g408|g808@g408")
            outside = series(rows, "lw.escape", family, sector, drive, "g808@g408")
            assert d.size == whole.size == outside.size > 1
            assert np.all(whole <= d + 1e-15)
            assert np.abs(d - whole - outside / (2 * n_electrons)).max() <= 2e-9 * d.max() + 1e-15
            # Fewer central points can only leave more out.
            previous = whole
            for window in ("g208", "wide", "nom"):
                inner = series(rows, "lw.restricted", family, sector, drive, f"g408|g808@{window}")
                assert np.all(inner <= previous + 1e-15)
                previous = inner


def test_the_stored_summary_follows_from_the_archives(tiny_lw):
    """One system recomputed by plain slicing from the two stored densities."""
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, tiny_lw["root"])
        stored = check.load_run(tiny_lw["run_dir"])
        small = stored.trajectory(check.tid("A3", "2e", "g408", "L"))
        large = stored.trajectory(check.tid("A3", "2e", "g808", "L"))
    pad = (large["n"].shape[1] - small["n"].shape[1]) // 2
    dx = small["x"][1] - small["x"][0]
    extended = np.zeros_like(large["n"])
    extended[:, pad: pad + small["n"].shape[1]] = small["n"]
    d = dx * np.abs(extended - large["n"]).sum(axis=1) / 4
    held = tiny_lw["outcome"]["pairs"]["A3.2e"]["L"]
    assert held["max_d"] == pytest.approx(d.max(), rel=1e-12, abs=1e-18)
    assert held["final_d"] == pytest.approx(d[-1], rel=1e-12, abs=1e-18)
    for name, level in (("1e-06", 1e-6), ("1e-04", 1e-4)):
        above = np.flatnonzero(d > level)
        assert held["crossing"][name]["step"] == (int(above[0]) if above.size else None)
    outside = dx * (large["n"][:, :pad].sum(axis=1) + large["n"][:, pad + small["n"].shape[1]:].sum(axis=1))
    assert held["outside_mass"]["g408"]["max"] == pytest.approx(outside.max(), rel=1e-12, abs=1e-18)
    assert set(held["restricted"]) == set(check.LW_WINDOWS) and set(held["allowance"]) == set(check.LW_PROBED)
    assert tiny_lw["outcome"]["pairs"]["A3.2e"]["Z"]["max_d"] <= 1e-6


# ------------------------------------------------------------------------------------------
# Faults the check has to catch
# ------------------------------------------------------------------------------------------

def test_a_missing_trajectory_fails_the_check(tiny_lw, tiny_tables, clone_run):
    run_dir = clone_run(tiny_lw["run_dir"], "lw-m01")
    (run_dir / "trajectories" / schema.archive_name("D3.2e.g808.L")).unlink()
    outcome = check.check("lw", run_dir)
    assert outcome["verdict"] == "REVIEW"
    assert {"coverage.missing", "lw.initial"} <= set(outcome["failed_checks"])
    assert "L" not in outcome["pairs"]["D3.2e"] and "W" in outcome["pairs"]["D3.2e"]


def test_an_undriven_run_that_drifts_fails_the_check(tiny_lw, tiny_tables, clone_run, rewrite_archive,
                                                     refresh_manifest):
    run_dir = clone_run(tiny_lw["run_dir"], "lw-m02")

    def change(fields: dict) -> None:
        fields["n"][3:] = np.roll(fields["n"][3:], 1, axis=1)

    rewrite_archive(run_dir, "S3.1e.g808.Z", change)
    refresh_manifest(run_dir)
    outcome = check.check("lw", run_dir)
    assert outcome["verdict"] == "REVIEW"
    assert {"stationarity", "lw.undriven"} <= set(outcome["failed_checks"])


def test_a_stored_drive_that_is_not_the_recipe_fails_the_check(tiny_lw, tiny_tables, clone_run,
                                                              rewrite_archive, refresh_manifest):
    run_dir = clone_run(tiny_lw["run_dir"], "lw-m03")

    def change(fields: dict) -> None:
        fields["u"][0] *= 1.01

    rewrite_archive(run_dir, "A3.1e.g408.W", change)
    refresh_manifest(run_dir)
    outcome = check.check("lw", run_dir)
    assert outcome["verdict"] == "REVIEW" and any(name.startswith("input") for name in outcome["failed_checks"])


def test_a_density_from_the_wrong_drive_is_caught_by_the_independent_route(tiny_lw, tiny_tables, clone_run,
                                                                          rewrite_archive, refresh_manifest):
    """The W density stored under L conserves number and starts from the same ground state,
    so only a comparison with an independent density can tell."""
    run_dir = clone_run(tiny_lw["run_dir"], "lw-m04")
    with np.load(run_dir / "trajectories" / schema.archive_name("D3.1e.g408.W"), allow_pickle=False) as other:
        wrong = {key: other[key].copy() for key in ("n", "j_link", "norm2", "X", "X2", "N_left", "E_kin")}

    def change(fields: dict) -> None:
        for key, value in wrong.items():
            if key in fields:
                fields[key] = value

    rewrite_archive(run_dir, "D3.1e.g408.L", change)
    refresh_manifest(run_dir)
    outcome = check.check("lw", run_dir)
    assert outcome["verdict"] == "REVIEW" and "lw.independent" in outcome["failed_checks"]
    assert "lw.initial" not in outcome["failed_checks"] and "output.number" not in outcome["failed_checks"]


def test_every_case_the_reviewer_froze_has_to_be_compared(tiny_lw, tiny_tables, clone_run, monkeypatch):
    """Found by the reviewer: the check asked for one compared case. With its list of cases cut
    to the one-electron half, a comparison box that was secretly the smaller one passed, the
    distance read zero and the rule accepted."""
    run_dir = clone_run(tiny_lw["run_dir"], "lw-m05")
    assert len(check.lw_frozen_ids(list(check.SENTINELS))) == 36
    assert len(check.lw_frozen_ids(["D3"])) == 12
    half = tuple(case for case in check.lw_independent.CASES if case[1] == "1e")
    monkeypatch.setattr(check.lw_independent, "CASES", half)
    outcome = check.check("lw", run_dir)
    assert outcome["verdict"] == "REVIEW" and outcome["failed_checks"] == ["lw.independent_cases"]
    record = next(entry for entry in outcome["checks"] if entry["id"] == "lw.independent_cases")
    assert record["worst"]["value"] == 18 and record["threshold"] == 36
    assert len(outcome["independent_frozen"]) == 36 and len(outcome["independent_cases"]) == 18


def test_a_repeat_of_the_stage_compares_as_a_reproduction(tiny_lw, tiny_tables, tmp_path):
    repeat = tmp_path / "lw-r01"
    run.execute("lw", repeat, allow_dirty=True, command="test")
    check.check("lw", repeat)
    comparison = compare_runs.compare(tiny_lw["run_dir"], repeat)
    assert comparison["ok"], comparison["problems"]
    assert comparison["stage"] == "lw"
    assert comparison["trajectories_planned"] == comparison["trajectories_compared"] == 36
