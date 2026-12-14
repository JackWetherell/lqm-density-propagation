"""Compare a reproduction of an E001 run with the recorded run.

Run from the project root, after both runs have been checked with check.py:

    python experiments/E001/compare_runs.py RECORDED_RUN_DIR REPRODUCTION_RUN_DIR --out DIR

A reproduction may be partial: every trajectory it holds must exist in the recorded run, on
the same grid and with the same recipe, and agree in density to the limit of section 8 of
brief.md (maximum D <= 1e-6). The control verdicts of the two checks must be identical and
neither run may hold a state file. Bitwise equality is reported and not required, because the
eigensolver's start vector cannot be seeded. Writes comparison.json to a new directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import check
import schema
import validate
from distance import density_distance

DISTANCE_TOL = 1e-6
INPUT_ATOL = 1e-12


def latest_outcome(run_dir: Path) -> dict | None:
    """Return the most recent check outcome of a run, or None when it was never checked."""
    outcomes = sorted(run_dir.glob("checks/*/outcome.json"))
    return json.loads(outcomes[-1].read_text(encoding="utf-8")) if outcomes else None


def compare_trajectory(recorded: dict, reproduced: dict, sector: str) -> dict:
    """Compare one trajectory of the two runs: inputs exactly, density through D."""
    inputs = {}
    for name in ("x", "t", "v0", "u"):
        same_shape = recorded[name].shape == reproduced[name].shape
        inputs[name] = (float(np.abs(recorded[name] - reproduced[name]).max()) if same_shape
                        else float("inf"))
    if recorded["n"].shape != reproduced["n"].shape:
        return {"inputs": inputs, "max_d": float("inf"), "frame": None,
                "max_abs_density_difference_per_bohr": float("inf")}
    dx_bohr = recorded["x"][1] - recorded["x"][0]
    d = density_distance(reproduced["n"], recorded["n"], dx_bohr, schema.N_ELECTRONS[sector])
    return {"inputs": inputs, "max_d": float(d.max()), "frame": int(d.argmax()),
            "max_abs_density_difference_per_bohr": float(
                np.abs(reproduced["n"] - recorded["n"]).max())}


def verdict_differences(recorded: dict | None, reproduced: dict | None) -> list[str]:
    """List every control whose verdict differs between the two checks.

    Checks whose scope a partial run changes (coverage and the dataset software check) are
    compared only when both runs cover the same families.
    """
    if recorded is None or reproduced is None:
        return ["a run has no check outcome"]
    same_scope = recorded.get("family_filter") == reproduced.get("family_filter")
    differences = []
    if same_scope and recorded["verdict"] != reproduced["verdict"]:
        differences.append(f"verdict: {recorded['verdict']} against {reproduced['verdict']}")
    first = {record["id"]: record["status"] for record in recorded["checks"]}
    second = {record["id"]: record["status"] for record in reproduced["checks"]}
    for check_id in sorted(set(first) | set(second)):
        scoped = check_id.startswith(("coverage.", "dataset.", "resolution."))
        if scoped and not same_scope:
            continue
        if first.get(check_id) != second.get(check_id):
            differences.append(f"{check_id}: {first.get(check_id)} against {second.get(check_id)}")
    faults_first = {(f["fault"], f["sector"]): f["caught"] for f in recorded.get("faults", [])}
    faults_second = {(f["fault"], f["sector"]): f["caught"] for f in reproduced.get("faults", [])}
    for key in sorted(set(faults_first) | set(faults_second)):
        if faults_first.get(key) != faults_second.get(key):
            differences.append(f"fault {key[0]} in {key[1]}: caught {faults_first.get(key)} "
                               f"against {faults_second.get(key)}")
    return differences


def compare(recorded_dir: Path, reproduction_dir: Path) -> dict:
    """Compare two checked runs and return the comparison record."""
    recorded, reproduced = check.load_run(recorded_dir), check.load_run(reproduction_dir)
    trajectories, problems = {}, []
    for trajectory_id, path in reproduced.archives.items():
        if trajectory_id not in recorded.archives:
            problems.append(f"{trajectory_id} is not in the recorded run")
            continue
        sector = schema.parse_trajectory_id(trajectory_id)[1]
        entry = compare_trajectory(recorded.trajectory(trajectory_id),
                                   reproduced.trajectory(trajectory_id), sector)
        entry["bitwise_identical"] = (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == hashlib.sha256(recorded.archives[trajectory_id].read_bytes()).hexdigest())
        trajectories[trajectory_id] = entry
        if max(entry["inputs"].values()) > INPUT_ATOL:
            problems.append(f"{trajectory_id}: grids or recipe differ, {entry['inputs']}")
        if not entry["max_d"] <= DISTANCE_TOL:
            problems.append(f"{trajectory_id}: max D {entry['max_d']:.3e} exceeds {DISTANCE_TOL:.0e}")
    if not trajectories:
        problems.append("the reproduction holds no trajectory")

    differences = verdict_differences(latest_outcome(recorded_dir), latest_outcome(reproduction_dir))
    problems += [f"verdict differs: {item}" for item in differences]
    state_files = {"recorded": validate.audit_run_tree(recorded_dir)["state_files"],
                   "reproduction": validate.audit_run_tree(reproduction_dir)["state_files"]}
    if any(state_files.values()):
        problems.append(f"state files present: {state_files}")

    worst_id = max(trajectories, key=lambda key: trajectories[key]["max_d"], default=None)
    reproduced_record = reproduced.record or {}
    return {
        "recorded_run": recorded.run_id, "reproduction_run": reproduced.run_id,
        "recorded_code_sha": ((recorded.record or {}).get("sessions") or [{}])[-1].get("code_sha"),
        "reproduction_code_sha": (reproduced_record.get("sessions") or [{}])[-1].get("code_sha"),
        "partial": bool(reproduced_record.get("partial")),
        "family_filter": reproduced_record.get("family_filter"),
        "trajectories_compared": len(trajectories),
        "bitwise_identical": sum(entry["bitwise_identical"] for entry in trajectories.values()),
        "worst": None if worst_id is None else {"trajectory_id": worst_id, **trajectories[worst_id]},
        "max_abs_density_difference_per_bohr": max(
            (entry["max_abs_density_difference_per_bohr"] for entry in trajectories.values()),
            default=None),
        "limit": DISTANCE_TOL, "verdict_differences": differences, "state_files": state_files,
        "problems": problems, "ok": not problems, "trajectories": trajectories,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recorded", type=Path, help="Run directory of the recorded run")
    parser.add_argument("reproduction", type=Path, help="Run directory of the reproduction")
    parser.add_argument("--out", required=True, type=Path, help="New directory for comparison.json")
    args = parser.parse_args(argv)
    comparison = compare(args.recorded, args.reproduction)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "comparison.json").open("x", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, sort_keys=True)
        handle.write("\n")
    worst = comparison["worst"]
    print(f"Compared {comparison['trajectories_compared']} trajectories of "
          f"{comparison['reproduction_run']} with {comparison['recorded_run']}"
          + (" (partial reproduction)" if comparison["partial"] else ""))
    if worst:
        print(f"Largest D {worst['max_d']:.3e} at {worst['trajectory_id']}, frame {worst['frame']} "
              f"(limit {DISTANCE_TOL:.0e}); {comparison['bitwise_identical']} files bitwise identical")
    print(f"Verdict differences: {comparison['verdict_differences'] or 'none'}")
    print(f"State files: {comparison['state_files']}")
    for problem in comparison["problems"]:
        print(f"PROBLEM {problem}", file=sys.stderr)
    print("PASS" if comparison["ok"] else "REVIEW")
    return 0 if comparison["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
