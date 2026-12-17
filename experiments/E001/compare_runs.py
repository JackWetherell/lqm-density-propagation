"""Compare a reproduction of an E001 run with the recorded run.

Run from the project root, after both runs have been checked with check.py:

    python experiments/E001/compare_runs.py RECORDED_RUN_DIR REPRODUCTION_RUN_DIR --out DIR

A reproduction may be partial, but it must be complete for what it declares: every trajectory
that its stage and family filter plan must be stored in it and in the recorded run, on the
same grid and with the same recipe, and agree in density to the limit of section 8 of brief.md
(maximum D <= 1e-6). Both runs must have a finished latest check that still describes their
archives. The control verdicts of the two checks must be identical and neither run may hold a
state file. Bitwise equality is reported and not required, because the eigensolver's start
vector cannot be seeded. A run is never a reproduction of itself: the two directories must
differ, and so must the two run IDs and manifests. Arrays that happen to be bitwise equal in
two distinct runs are accepted. Writes comparison.json to a new directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import check
import evidence
import schema
import validate
from distance import density_distance

DISTANCE_TOL = 1e-6
INPUT_ATOL = 1e-12


def current_outcome(run_dir: Path) -> tuple[dict | None, list[str]]:
    """Return a run's latest check outcome and why it cannot be relied on, if it cannot.

    The outcome must be the most recent attempt, finished, and still describe the archives
    (see evidence.py). Its verdict is not judged here: a reproduction is asked to reproduce
    the recorded verdict, whatever it was.
    """
    outcome, _, problem = evidence.latest_check(run_dir)
    if outcome is None:
        return None, [problem]
    return outcome, evidence.stale_reasons(run_dir, outcome)


def planned_ids(record: dict | None) -> list[str] | None:
    """Return the trajectory IDs a run declares it should hold, from its stage and filter."""
    if not record or record.get("stage") not in ("a", "b", "box", "lw", "v1"):
        return None
    if record["stage"] == "a":
        return check.calibration_ids()
    family_filter = tuple(record["family_filter"]) if record.get("family_filter") else None
    if record["stage"] == "box":
        return check.box_ids(family_filter)
    if record["stage"] == "lw":
        return check.lw_ids(family_filter)
    if record["stage"] == "v1":
        sectors = tuple(record["sectors"]) if record.get("sectors") else None
        return check.v1_ids(family_filter, sectors)
    return check.pilot_ids(family_filter)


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


def same_directory(first: Path, second: Path) -> bool:
    """Say whether two paths name one directory, through links and relative spellings too."""
    try:
        return first.resolve().samefile(second.resolve())
    except OSError:
        return first.resolve() == second.resolve()


def compare(recorded_dir: Path, reproduction_dir: Path) -> dict:
    """Compare two checked runs and return the comparison record.

    Raises ValueError when both paths name one directory, which compares nothing.
    """
    if same_directory(recorded_dir, reproduction_dir):
        raise ValueError(f"{recorded_dir} and {reproduction_dir} are the same directory. A run "
                         "cannot be compared with itself as its own reproduction.")
    recorded, reproduced = check.load_run(recorded_dir), check.load_run(reproduction_dir)
    trajectories, problems = {}, []
    # The ID a run was generated under, which a copied directory keeps whatever it is renamed to.
    names = [(run.record or {}).get("run_id") or run.run_id for run in (recorded, reproduced)]
    if names[0] == names[1]:
        problems.append(f"both runs are called {names[0]}: a reproduction is another run with "
                        "its own run ID")
    shared_manifest = (recorded.record or {}).get("manifest_sha256")
    if shared_manifest is not None and shared_manifest == (reproduced.record or {}).get("manifest_sha256"):
        problems.append("both runs have one manifest: the reproduction is a copy of the recorded run")

    # The scope is what the reproduction declares, not what happens to be left in its folder.
    reproduced_record = reproduced.record or {}
    expected = planned_ids(reproduced.record)
    if expected is None:
        problems.append("the reproduction has no run record that states its stage")
        expected = sorted(reproduced.archives)
    missing = [t for t in expected if t not in reproduced.archives]
    extra = sorted(set(reproduced.archives) - set(expected))
    absent_from_recorded = [t for t in expected if t not in recorded.archives]
    if missing:
        problems.append(f"the reproduction lacks {len(missing)} planned trajectories: {missing[:6]}")
    if extra:
        problems.append(f"the reproduction holds trajectories its stage does not plan: {extra[:6]}")
    if absent_from_recorded:
        problems.append(f"the recorded run lacks {len(absent_from_recorded)} of them: "
                        f"{absent_from_recorded[:6]}")

    for trajectory_id in expected:
        if trajectory_id not in reproduced.archives or trajectory_id not in recorded.archives:
            continue
        first, second = recorded.trajectory(trajectory_id), reproduced.trajectory(trajectory_id)
        if first is None or second is None:
            problems.append(f"{trajectory_id}: an archive cannot be read")
            continue
        sector = schema.parse_trajectory_id(trajectory_id)[1]
        entry = compare_trajectory(first, second, sector)
        entry["bitwise_identical"] = (
            hashlib.sha256(reproduced.archives[trajectory_id].read_bytes()).hexdigest()
            == hashlib.sha256(recorded.archives[trajectory_id].read_bytes()).hexdigest())
        trajectories[trajectory_id] = entry
        if max(entry["inputs"].values()) > INPUT_ATOL:
            problems.append(f"{trajectory_id}: grids or recipe differ, {entry['inputs']}")
        if not entry["max_d"] <= DISTANCE_TOL:
            problems.append(f"{trajectory_id}: max D {entry['max_d']:.3e} exceeds {DISTANCE_TOL:.0e}")
    if not trajectories:
        problems.append("no trajectory could be compared")

    recorded_outcome, recorded_stale = current_outcome(recorded_dir)
    reproduced_outcome, reproduced_stale = current_outcome(reproduction_dir)
    problems += [f"recorded run: {reason}" for reason in recorded_stale]
    problems += [f"reproduction: {reason}" for reason in reproduced_stale]
    differences = verdict_differences(recorded_outcome, reproduced_outcome)
    problems += [f"verdict differs: {item}" for item in differences]
    state_files = {"recorded": validate.audit_run_tree(recorded_dir)["state_files"],
                   "reproduction": validate.audit_run_tree(reproduction_dir)["state_files"]}
    if any(state_files.values()):
        problems.append(f"state files present: {state_files}")

    def revision(run: check.Run) -> str | None:
        return ((run.record or {}).get("sessions") or [{}])[-1].get("code_sha")

    def check_id(outcome: dict | None) -> str | None:
        return None if outcome is None else outcome.get("check_id")

    worst_id = max(trajectories, key=lambda key: trajectories[key]["max_d"], default=None)
    return {
        "recorded_run": recorded.run_id, "reproduction_run": reproduced.run_id,
        "stage": reproduced_record.get("stage"),
        "recorded_code_sha": revision(recorded), "reproduction_code_sha": revision(reproduced),
        "recorded_manifest_sha256": (recorded.record or {}).get("manifest_sha256"),
        "reproduction_manifest_sha256": reproduced_record.get("manifest_sha256"),
        "recorded_check_id": check_id(recorded_outcome),
        "reproduction_check_id": check_id(reproduced_outcome),
        "partial": bool(reproduced_record.get("partial")),
        "family_filter": reproduced_record.get("family_filter"),
        "trajectories_planned": len(expected), "trajectories_compared": len(trajectories),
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
    try:
        comparison = compare(args.recorded, args.reproduction)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "comparison.json").open("x", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, sort_keys=True)
        handle.write("\n")
    worst = comparison["worst"]
    print(f"Compared {comparison['trajectories_compared']} of "
          f"{comparison['trajectories_planned']} planned trajectories of "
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
