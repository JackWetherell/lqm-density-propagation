"""Generate the report of the L and W validation (lw_protocol.md) from a checked run.

Run from the project root after run.py and check.py:

    python experiments/E001/lw_report.py --run runs/E001/lw-001 --out runs/E001/lw-001/readout

Add `--reproduction DIR` for each comparison written by compare_runs.py. Without one the
verdict is BLOCKED, since no reproduction is then in evidence.

Writes report.md and report.pdf from one document model, with metrics.json, the residual
table of the accepted check, a summary of it, a compact manifest, the test log and the figure.
The numbers come from the residual table of the run's accepted check and from the measurements
that check stored in its outcome. The table is held to the hash its check recorded, and a
per-frame series must hold every sample of the run once, as in box_readout.py. Jack's rule is
applied here to the measured distance alone. The allowance for the larger box's own walls is
shown beside it as an estimate. The interpretation is the lead's, in lw_notes.md, and may
quote measured values by name only. Hartree atomic units.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import blocks
import box
import box_figures
import box_readout
import box_report
import check
import readout
import report
import schema
from readout import not_run
from report import Document, fixed, located, mebibytes, missing, note, sci

HERE = Path(__file__).resolve().parent
NOTES = HERE / "lw_notes.md"
REVIEW = HERE / "review"
REVIEW_GLOB = "scorecard-lw*.json"
# The box study's report, quoted for the same comparison under B+.
BOX_REPORT = HERE / "report-box-r2"
QUESTION = ("Under drives L and W, does the production box, with walls at ±40.9 bohr, still agree "
            "with a box twice its size for the whole 32 a.u.?")
RULE, STRICT = check.level_key(box_readout.RULE_LEVEL), check.level_key(box_readout.REPORTED_LEVEL)
LEVEL_NAME = {STRICT: "10⁻⁶", RULE: "10⁻⁴"}
PAIR = f"{check.LW_SMALL}|{check.LW_LARGE}"
DRIVE_NAME = {"L": "L, the local bump", "W": "W, the deeper wells"}
WINDOW_NAME = {"g408": "all 408 points", "g208": "central 208 points", "wide": "central 168 points",
               "nom": "central 128 points"}
# Dataset v1 as section 6 of the brief proposes it: trajectories in each electron sector.
TRAJECTORIES_PER_SECTOR = 1680
# The residual table prints ten significant digits. A value this close to a level, relatively,
# can print as the level itself.
TABLE_ROUNDING = 1e-9


def systems() -> list[str]:
    return [f"{family}.{sector}" for family in check.SENTINELS for sector in check.SECTORS]


def protocol_revision() -> str:
    match = re.search(r"Revision (\d+)", check.LW_PROTOCOL.read_text(encoding="utf-8"))
    return match.group(1) if match else "unknown"


# --------------------------------------------------------------------------------------------
# The run, its table and its series
# --------------------------------------------------------------------------------------------

def stage_of(run_dir: Path | None) -> dict:
    """Summarise the run and attach what its accepted check measured."""
    stage = readout.stage_summary(run_dir, "L and W")
    if stage.get("status") != "RUN":
        return stage
    record = check.load_run(run_dir).record or {}
    stage["protocol_sha256"] = record.get("protocol_sha256")
    stage["trajectories"] = record.get("trajectories", {})
    outcome, _, _ = readout.latest_check(run_dir)
    if outcome is not None and outcome.get("stage") != "lw":
        stage["check"] = not_run(f"{stage['run_id']}: its latest check is of stage "
                                 f"{outcome.get('stage')!r}, not 'lw'")
    elif outcome is not None:
        for key in ("pairs", "independent_cases", "independent_planned", "frozen_hashes", "kernels",
                    "residuals_sha256"):
            stage["check"][key] = outcome.get(key)
    return stage


def series_by_drive(rows: list[dict], comparison_id: str, t_au: np.ndarray) -> tuple[dict, dict]:
    """Return the per-frame series of one check that are whole, and why the others are not.

    Both are keyed (family, sector, drive, grid label), since L and W share their labels.
    Whole is as `box_readout.series_problem` defines it: every sample of the run once, at its
    time, with a finite value.
    """
    collected: dict[tuple, list] = {}
    for row in rows:
        if row["comparison_id"] != comparison_id or row["status"] == "MISSING" or row["step"] == "":
            continue
        collected.setdefault((row["family"], row["sector"], row["drive"], row["grid"]), []).append(
            (int(row["step"]), float(row["time_au"]), float(row["measured"])))
    whole, broken = {}, {}
    for key, values in collected.items():
        values.sort()
        steps, times, measured = zip(*values)
        series = {"step": np.array(steps), "time_au": np.array(times), "value": np.array(measured)}
        problem = box_readout.series_problem(series, t_au)
        if problem is None:
            whole[key] = series
        else:
            broken[key] = problem
    return whole, broken


def held_for(drive: str, label: str, whole: dict, broken: dict) -> tuple[dict, list[str]]:
    """Return the series of one drive and label for each system, and the systems without one."""
    held, absent = {}, []
    for key in systems():
        family, sector = key.split(".")
        series = whole.get((family, sector, drive, label))
        if series is None:
            reason = broken.get((family, sector, drive, label))
            absent.append(key if reason is None else f"{key} ({reason})")
        else:
            held[key] = series
    return held, absent


def level_entry(held: dict[str, dict], level: float, t_au: np.ndarray,
                stored_steps: dict[str, int | None] | None = None) -> dict:
    """Return, over the systems, the first sample above a level and the last one inside it.

    The last sample inside is the one before the first above, or the final sample of the run
    when the level is never exceeded. It is None when sample 0 is already above. Every system
    that is first above the level at that same sample is named in `limiting_systems`.

    `stored_steps` holds, for some systems, the first sample above the level as the check
    computed it from the densities at full precision. The table prints ten digits, so a value
    a hair above the level can print as the level and read as inside. Where the two differ
    and the table's value at the check's sample is the level to within its rounding, the
    check's sample is taken and the system is listed in `taken_from_outcome`. Where they
    differ by more, the two records contradict each other and ValueError is raised.
    """
    found = {key: box_readout.crossing(series, level) for key, series in held.items()}
    resolved = []
    for key, step in (stored_steps or {}).items():
        if key not in found or step == found[key]["step"]:
            continue
        value = held[key]["value"][step] if step is not None else None
        if value is None or abs(value - level) > TABLE_ROUNDING * level:
            raise ValueError(f"for {key} the check found the first sample above {level:.0e} at "
                             f"{step} and the table gives {found[key]['step']}")
        found[key] = {"status": "MEASURED", "step": int(step),
                      "time_au": float(held[key]["time_au"][step])}
        resolved.append(key)
    crossed = {key: entry["step"] for key, entry in found.items() if entry["step"] is not None}
    final = t_au.size - 1
    if not crossed:
        return {"exceeded": False, "first_above_step": None, "first_above_au": None,
                "last_inside_step": final, "inside_through_au": float(t_au[final]),
                "limiting_system": None, "limiting_systems": [], "taken_from_outcome": resolved,
                "by_system": {key: None for key in found}}
    step = min(crossed.values())
    limiting = sorted(key for key, value in crossed.items() if value == step)
    return {"exceeded": True, "first_above_step": step, "first_above_au": found[limiting[0]]["time_au"],
            "last_inside_step": step - 1 if step > 0 else None,
            "inside_through_au": float(t_au[step - 1]) if step > 0 else None,
            "limiting_system": limiting[0], "limiting_systems": limiting,
            "taken_from_outcome": resolved,
            "by_system": {key: entry["time_au"] for key, entry in found.items()}}


def largest_of(held: dict[str, dict]) -> dict:
    """Return the largest value of a set of series, with its system and time."""
    worst = max(held, key=lambda key: held[key]["value"].max())
    index = int(held[worst]["value"].argmax())
    return {"system": worst, "value": float(held[worst]["value"][index]),
            "time_au": float(held[worst]["time_au"][index])}


def rule(distances: dict, broken: dict, stage: dict, t_au: np.ndarray) -> dict:
    """Apply Jack's rule to each of L and W (lw_protocol.md, section 6).

    A drive is ACCEPTED when D(g408, g808) is at most 10⁻⁴ at every sample for all six
    systems, NOT ACCEPTED when it is exceeded, and NOT RUN when a system's series is absent or
    not whole. The decision is on the measured distance alone. The allowance for the larger
    box's own walls, read from the check outcome, is carried beside it: per system the
    largest D plus that system's allowance, and whether the largest such sum is still within
    the level.
    """
    checked = stage.get("check") or {}
    if checked.get("status") == "RUN" and checked.get("verdict") != "PASS":
        # Found by the reviewer: with the larger box's densities replaced the check failed and
        # the report still printed "accepted". A failed check supports no answer.
        return not_run("the check of the run did not pass ("
                       + ", ".join(checked.get("failed_checks") or ["no verdict"])
                       + "), so its measurements are not read as an answer")
    stored = checked.get("pairs") or {}
    result = {}
    for drive in check.LW_DRIVEN:
        held, absent = held_for(drive, PAIR, distances, broken)
        if absent:
            result[drive] = not_run("the distance is not measured at every sample for "
                                    + ", ".join(absent))
            continue
        crossings = {key: ((stored.get(key) or {}).get(drive) or {}).get("crossing") for key in held}
        try:
            levels = {check.level_key(level): level_entry(
                held, level, t_au, {key: value[check.level_key(level)]["step"]
                                    for key, value in crossings.items() if value})
                for level in box.LEVELS}
        except ValueError as error:
            result[drive] = not_run(f"the table and the check outcome contradict each other: {error}")
            continue
        entry = {"levels": levels,
                 "largest_d": largest_of(held),
                 "by_system": {key: {"max_d": float(series["value"].max()),
                                     "time_of_max_au": float(series["time_au"][int(series["value"].argmax())]),
                                     "final_d": float(series["value"][-1])}
                               for key, series in held.items()}}
        entry["status"] = "NOT ACCEPTED" if entry["levels"][RULE]["exceeded"] else "ACCEPTED"
        allowances = {}
        for inner in check.LW_PROBED:
            per_system = {key: ((stored.get(key) or {}).get(drive) or {}).get("allowance", {}).get(inner)
                          for key in systems()}
            if any(value is None for value in per_system.values()):
                allowances[inner] = not_run("the check stored no allowance for every system")
                continue
            worst = max(per_system, key=lambda key: per_system[key]["bound"])
            allowances[inner] = {"status": "ESTIMATE", "system": worst, **per_system[worst],
                                 "by_system": {key: value["bound"] for key, value in per_system.items()}}
        entry["allowance"] = allowances
        whole_grid = allowances[check.LW_SMALL]
        if whole_grid.get("status") == "ESTIMATE":
            sums = {key: entry["by_system"][key]["max_d"] + whole_grid["by_system"][key] for key in held}
            worst = max(sums, key=sums.get)
            entry["with_allowance"] = {"system": worst, "value": sums[worst],
                                       "within_rule": bool(sums[worst] <= box_readout.RULE_LEVEL)}
        else:
            entry["with_allowance"] = not_run(whole_grid["reason"])
        result[drive] = entry
    measured = [drive for drive in check.LW_DRIVEN if result[drive].get("status") != "NOT RUN"]
    if not measured:
        return not_run("; ".join(f"{drive}: {result[drive]['reason']}" for drive in check.LW_DRIVEN))
    return {"status": "MEASURED" if len(measured) == len(check.LW_DRIVEN) else "PARTIAL",
            "rule_level": box_readout.RULE_LEVEL, "final_step": int(t_au.size - 1),
            "run_end_au": float(t_au[-1]), "drives": result,
            "validated": len(measured) == len(check.LW_DRIVEN) and all(
                result[drive]["status"] == "ACCEPTED" for drive in check.LW_DRIVEN)}


def restricted_summary(restricted: dict, broken: dict, t_au: np.ndarray) -> dict:
    """Return, for each drive and set of central points, the largest restricted distance over
    the systems and the first sample above each level."""
    result = {}
    for drive in check.LW_DRIVEN:
        windows = {}
        for window in check.LW_WINDOWS:
            held, absent = held_for(drive, f"{PAIR}@{window}", restricted, broken)
            if absent:
                windows[window] = not_run("not measured at every sample for " + ", ".join(absent))
                continue
            windows[window] = {"status": "MEASURED", "points": check.VARIANTS[window][0],
                               "largest": largest_of(held),
                               "levels": {check.level_key(level): level_entry(held, level, t_au)
                                          for level in box.LEVELS}}
        result[drive] = windows
    return result


def escape_summary(stage: dict) -> dict:
    """Return, for each drive, the largest mass the larger box holds beyond ±40.9 and ±12.9
    bohr and the largest population at each box's walls, over the systems."""
    stored = (stage.get("check") or {}).get("pairs") or {}
    result = {}
    for drive in check.LW_DRIVEN:
        held = {key: (stored.get(key) or {}).get(drive) for key in systems()}
        if any(not value or "outside_mass" not in value for value in held.values()):
            result[drive] = not_run("the check stored no measurement for every system")
            continue
        entry = {"status": "MEASURED", "outside_mass": {}, "edge_population": {}}
        for inner in check.LW_PROBED:
            masses = {key: value["outside_mass"][inner]["max"] for key, value in held.items()}
            worst = max(masses, key=masses.get)
            entry["outside_mass"][inner] = {"wall_bohr": check.VARIANTS[inner][1], "system": worst,
                                            "value": masses[worst]}
        for variant in check.LW_VARIANTS:
            edges = {key: value["edge_population"][variant] for key, value in held.items()}
            worst = max(edges, key=edges.get)
            entry["edge_population"][variant] = {"system": worst, "value": edges[worst]}
        result[drive] = entry
    return result


def costs(stage: dict) -> dict:
    """Return the measured cost per trajectory of each box and sector, from the run record."""
    records = stage.get("trajectories") or {}
    boxes = {}
    for variant in check.LW_VARIANTS:
        per_sector = {}
        for sector in check.SECTORS:
            held = [entry for key, entry in records.items()
                    if schema.parse_trajectory_id(key)[1:3] == (sector, variant) and "wall_s" in entry]
            if held:
                per_sector[sector] = {"trajectories": len(held),
                                      "wall_s": float(np.mean([e["wall_s"] for e in held])),
                                      "bytes": float(np.mean([e["n_bytes"] for e in held]))}
        if per_sector:
            boxes[variant] = per_sector
    return {"status": "MEASURED", "boxes": boxes} if boxes else not_run("no run record holds a timing")


def box_study() -> dict:
    """Quote the same comparison under B+ from revision 2 of the box report, if it is here."""
    path = BOX_REPORT / "metrics.json"
    if not path.exists():
        return not_run("the report of the box study is not in this checkout")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    pair = ((metrics.get("pairs") or {}).get(PAIR) or {}).get("extremes") or {}
    window = (((metrics.get("agreement") or {}).get("windows") or {}).get("nom") or {}).get("largest")
    if not pair.get("max_d") or not window:
        return not_run("the report of the box study holds no such comparison")
    return {"status": "QUOTED", "run_id": (metrics.get("box") or {}).get("run_id"),
            "largest_d": pair["max_d"], "largest_central_128": window,
            "first_above_strict": (pair.get(f"crossing_{STRICT}") or {}).get("earliest")}


def reproduction_counts(comparison: dict, stage: dict) -> tuple[bool, str]:
    """Say whether a comparison is an agreeing, complete reproduction of the run shown, by
    another run. The rules are those of `box_readout.reproduction_counts`, for this stage."""
    if stage.get("status") != "RUN" or comparison.get("recorded_run") != stage["run_id"]:
        return False, "compares a run that is not the run shown here"
    if comparison.get("recorded_manifest_sha256") != stage["manifest_sha256"]:
        return False, f"compares a different run that is also called {stage['run_id']}"
    if comparison.get("stage") != "lw":
        return False, f"its stage is {comparison.get('stage')!r}, not 'lw'"
    if comparison.get("recorded_check_id") != (stage.get("check") or {}).get("check_id"):
        return False, f"was made against {comparison.get('recorded_check_id')}, not the check shown here"
    if len({comparison.get("recorded_code_sha"), comparison.get("reproduction_code_sha"),
            stage["code_sha"]}) != 1:
        return False, (f"the repeat ran at {str(comparison.get('reproduction_code_sha'))[:7]}, the "
                       f"recorded run at {str(stage['code_sha'])[:7]}")
    repeat, repeat_manifest = comparison.get("reproduction_run"), comparison.get("reproduction_manifest_sha256")
    if not repeat or not repeat_manifest:
        return False, "does not say which run and manifest the reproduction is"
    if repeat == comparison.get("recorded_run"):
        return False, f"compares {stage['run_id']} with itself, not with another run"
    if repeat_manifest == comparison.get("recorded_manifest_sha256"):
        return False, "compares the run with a copy of itself: both sides have one manifest"
    planned = len(check.lw_ids(None))
    if (comparison.get("partial") or comparison.get("family_filter")
            or comparison.get("trajectories_planned") != planned
            or comparison.get("trajectories_compared") != planned):
        return False, f"does not cover every one of the {planned} trajectories of the stage"
    worst, limit = (comparison.get("worst") or {}).get("max_d"), comparison.get("limit")
    agrees = (bool(comparison.get("ok")) and not comparison.get("problems")
              and not comparison.get("verdict_differences")
              and worst is not None and limit is not None and worst <= limit)
    return agrees, "counts" if agrees else "the comparison failed"


def conditions(stage: dict, applied: dict, restricted: dict, table: dict, reproductions: list[dict],
               review: dict, tests: dict) -> dict:
    """Evaluate what must hold before the measurements can be relied on, one condition a row.

    These are conditions on the evidence. Whether the box is accepted is the rule's answer,
    and whether to generate Dataset v1 is Jack's.
    """
    checked = (stage.get("check") or {}).get("status") == "RUN"
    records = {record["id"]: record for record in (stage.get("check") or {}).get("checks", [])}

    def passed(*ids: str) -> bool | None:
        if not checked or any(name not in records for name in ids):
            return None
        return all(records[name]["status"] == "PASS" for name in ids)

    intact = None if table.get("status") != "READ" else not table["problems"]
    measured = applied.get("status") == "MEASURED" and all(
        window.get("status") == "MEASURED" for windows in restricted.values() for window in windows.values())
    not_measured = "; ".join(
        [f"{drive}: {entry['reason']}" for drive, entry in (applied.get("drives") or {}).items()
         if entry.get("status") == "NOT RUN"] + ([applied["reason"]] if applied.get("status") == "NOT RUN" else []))
    planned = len(check.lw_ids(None))
    compared = len((stage.get("check") or {}).get("independent_cases") or []) if checked else 0
    failed = [c for c in reproductions if c.get("recorded_run") == stage.get("run_id")
              and c.get("count_note") == "the comparison failed"]
    if failed:
        reproduced, reproduced_note = False, "a reproduction of the run did not agree: " + ", ".join(
            str(c.get("reproduction_run")) for c in failed)
    elif any(c.get("counts") for c in reproductions):
        reproduced, reproduced_note = True, "a clean-clone reproduction of the run agrees"
    else:
        reproduced = None
        reproduced_note = "; ".join(c["count_note"] for c in reproductions
                                    if c.get("recorded_run") == stage.get("run_id")
                                    ) or "no reproduction of the run was given"
    if review.get("status") == "NOT RUN":
        reviewed, reviewed_note = None, review.get("reason", "")
    elif not review.get("complete"):
        reviewed, reviewed_note = False, "the review is recorded as incomplete"
    else:
        reviewed = review.get("recommendation") == "pass"
        reviewed_note = f"the reviewer recommends: {review.get('recommendation')}"
    rows = [
        ("storage", "No state file and a clean storage audit",
         passed("storage.state_files", "storage.problems", "storage.manifest"), ""),
        ("numerical", "Every mandatory check of the run passes",
         None if not checked else stage["check"]["verdict"] == "PASS",
         ", ".join(stage["check"]["failed_checks"]) if checked else ""),
        ("table", "The residual table is the file its check hashed, with the rows it recorded", intact,
         "; ".join(table.get("problems") or []) or table.get("reason", "")),
        ("coverage", "Both drives are measured for all six systems at every sample",
         None if not checked else measured, "" if measured else not_measured),
        ("independent", "Every case the reviewer froze agrees with its independent route",
         passed("lw.independent", "lw.independent_cases"),
         f"{compared} of the {planned} trajectories were compared" if checked else ""),
        ("reproducibility", "A clean-clone reproduction of the run agrees", reproduced, reproduced_note),
        ("independent_review", "The independent review of this run and check recommends a pass",
         reviewed, reviewed_note),
        ("tests", "The test suite passes",
         None if tests.get("status") != "RUN" else tests["exit_status"] == 0, tests.get("summary", "")),
    ]
    listed = [{"id": key, "condition": text, "note": text_note,
               "status": "NOT RUN" if met is None else ("MET" if met else "NOT MET")}
              for key, text, met, text_note in rows]
    return {"conditions": listed, "all_met": all(row["status"] == "MET" for row in listed)}


def verdict(stage: dict, evidence_rule: dict) -> tuple[str, list[str]]:
    """Choose one of READY FOR REVIEW, REVISE or BLOCKED on the evidence, with the reasons."""
    def named(rows: list[dict]) -> str:
        return ", ".join(row["id"] + (f" ({row['note']})" if row.get("note") else "") for row in rows)

    reasons = []
    if stage.get("status") != "RUN":
        reasons.append("the run has not been made")
    elif stage["check"].get("status") != "RUN":
        reasons.append("the run has no check that can be relied on: "
                       + stage["check"].get("reason", "no reason recorded"))
    absent = [row for row in evidence_rule["conditions"] if row["status"] == "NOT RUN"]
    if reasons or absent:
        return "BLOCKED", reasons + ([f"no evidence yet for: {named(absent)}"] if absent else [])
    failed = [row for row in evidence_rule["conditions"] if row["status"] == "NOT MET"]
    if failed:
        return "REVISE", [f"not met: {named(failed)}"]
    return "READY FOR REVIEW", ["every condition on the evidence is met"]


def build(run_dir: Path | None, reproduction_dirs: list[Path], review_path: Path | None,
          tests: dict) -> dict:
    """Compute everything the report shows. `tests` is the record of the test command."""
    stage = stage_of(run_dir)
    _, check_dir, _ = readout.latest_check(run_dir)
    checked = (stage.get("check") or {}) if stage.get("status") == "RUN" else {}
    rows, table = box_readout.read_table(check_dir if checked.get("status") == "RUN" else None, checked)
    t_au = np.round(check.expected_grid(check.LW_SMALL)[1], 9)
    distances, broken = series_by_drive(rows, "lw.distance", t_au)
    restricted_series, broken_restricted = series_by_drive(rows, "lw.restricted", t_au)
    table["series_not_whole"] = {
        f"{name} {'.'.join(key)}": reason for name, held in (
            ("lw.distance", broken), ("lw.restricted", broken_restricted)) for key, reason in held.items()}
    applied = rule(distances, broken, stage, t_au)
    restricted = restricted_summary(restricted_series, broken_restricted, t_au)

    reproductions = []
    for directory in reproduction_dirs:
        comparison = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
        comparison.pop("trajectories", None)
        comparison["counts"], comparison["count_note"] = reproduction_counts(comparison, stage)
        reproductions.append(comparison)
    review = not_run("no scorecard of this study has been recorded", "claude-numerics")
    if review_path is not None and review_path.is_dir():
        for path in reversed(sorted(review_path.glob(REVIEW_GLOB))):
            review = readout.load_review(path, stage)
            if review.get("status") != "NOT RUN":
                break
    elif review_path is not None:
        review = readout.load_review(review_path, stage)

    evidence_rule = conditions(stage, applied, restricted, table, reproductions, review, tests)
    decided, reasons = verdict(stage, evidence_rule)
    return {
        "experiment": "E001", "title": "L and W on the production box",
        "brief_sha256": check.generator.sha256_file(check.BRIEF),
        "protocol_sha256": check.generator.sha256_file(check.LW_PROTOCOL),
        "report_code_sha": check.generator.git("rev-parse", "HEAD"),
        "report_code_dirty": bool(check.generator.git("status", "--porcelain")),
        "author": readout.LEAD, "independent_reviewer": readout.REVIEWER,
        "verdict": decided, "verdict_reasons": reasons, "conditions": evidence_rule,
        "run": stage, "table": table, "rule": applied, "restricted": restricted,
        "escape": escape_summary(stage), "costs": costs(stage), "box_study": box_study(),
        "comparison_box": comparison_box(review),
        "reliability": {
            "independent_route": readout.worst_row(rows, ("lw.independent",)) or not_run(
                "no trajectory was compared with the independent route", "claude-numerics"),
            "number_drift": readout.worst_row(rows, ("output.number",)),
            "minimum_density": readout.worst_row(rows, ("output.min_density",), smallest=True),
            "undriven": readout.worst_row(rows, ("stationarity", "lw.undriven")),
            "at_rest": readout.worst_row(rows, ("lw.initial",)),
            "mass_relation": readout.worst_row(rows, ("lw.mass_relation",)),
        },
        "reproductions": reproductions or not_run("no clean-clone reproduction was given", "claude-repro"),
        "review": review, "tests": tests,
    }


# --------------------------------------------------------------------------------------------
# Words
# --------------------------------------------------------------------------------------------

def where(entry: dict) -> str:
    return f"{sci(entry['value'])} ({entry['system']}, t = {entry['time_au']:.2f} a.u.)"


def first_above_text(held: dict) -> str:
    """Write when a level is first exceeded, or that it never is."""
    if not held["exceeded"]:
        return "never"
    return f"{held['first_above_au']:.2f} a.u. ({', '.join(held['limiting_systems'])})"


def result_text(entry: dict) -> str:
    """Write the answer of the rule for one drive as a clause."""
    if entry.get("status") == "NOT RUN":
        return "not measured"
    worst = entry["largest_d"]
    if entry["status"] == "ACCEPTED":
        return (f"accepted: D stays within 10⁻⁴ at every sample, with a largest value of "
                f"{sci(worst['value'])} ({worst['system']} at {worst['time_au']:.2f} a.u.)")
    held = entry["levels"][RULE]
    through = ("no sample" if held["inside_through_au"] is None
               else f"{held['inside_through_au']:.2f} a.u.")
    return (f"not accepted: D is first above 10⁻⁴ at {held['first_above_au']:.2f} a.u. "
            f"({', '.join(held['limiting_systems'])}), so the box agrees through {through}, and D reaches "
            f"{sci(worst['value'])} ({worst['system']} at {worst['time_au']:.2f} a.u.)")


def facts_text_validated(applied: dict) -> str:
    """Write the answer of the rule for the production box as a whole."""
    if applied.get("status") == "NOT RUN":
        return "not measured"
    drives = applied["drives"]
    if any(drives[drive].get("status") == "NOT RUN" for drive in check.LW_DRIVEN):
        return "not measured for both L and W"
    accepted = [drive for drive in check.LW_DRIVEN if drives[drive]["status"] == "ACCEPTED"]
    if len(accepted) == len(check.LW_DRIVEN):
        return "accepted for both L and W"
    if not accepted:
        return "accepted for neither L nor W"
    refused = next(drive for drive in check.LW_DRIVEN if drive not in accepted)
    return f"accepted for {accepted[0]} and not for {refused}"


def comparison_box(review: dict) -> dict:
    """Return the reviewer's direct measurement of the comparison box, if its scorecard has one.

    The reviewer compares the ±80.9 bohr run, and the ±40.9 bohr run, with a box large enough
    that its walls cannot matter within the run, by its independent route. It is outside the
    protocol and decides nothing. It is the evidence on how good the comparison box was.
    """
    held = review.get("comparison_box") if review.get("status") == "RUN" else None
    if not held:
        return not_run("the reviewer's scorecard holds no direct comparison with a larger box",
                       "claude-numerics")
    try:
        drives = {drive: {
            "g808_error_central_408": held["largest_error_of_g808_on_the_central_408_points"][drive],
            "g808_error_central_128": held["largest_error_of_g808_on_the_central_128_points"][drive],
            "rule": held["rule_read_against_the_larger_box"][drive]} for drive in check.LW_DRIVEN}
    except (KeyError, TypeError) as error:
        return not_run(f"the scorecard's comparison lacks {error}", "claude-numerics")
    return {"status": "MEASURED BY THE REVIEWER", "larger_box": held.get("larger_box"),
            "largest_change_of_any_d": held.get("largest_change_of_any_D_g408"), "drives": drives}


def planning_facts(metrics: dict) -> dict[str, str]:
    """Return the named values that bear on what to generate: the duration the box supports for
    the drives tested here, what Dataset v1 would cost at that duration and at the full one,
    in this box and in the larger one, and the reviewer's measurement of the comparison box.

    The costs are estimates: the measured mean cost per trajectory of this run, one process,
    in proportion to the number of intervals, for 1,680 trajectories per sector.
    """
    named: dict[str, str] = {}
    applied, held = metrics["rule"], (metrics["costs"].get("boxes") or {})
    drives = applied.get("drives") or {}
    usable = [drives[drive]["levels"][RULE]["last_inside_step"] for drive in check.LW_DRIVEN
              if drives.get(drive, {}).get("status") not in (None, "NOT RUN")]
    n_intervals, dt_au = check.VARIANTS[check.LW_SMALL][3], check.VARIANTS[check.LW_SMALL][2]
    measured = len(usable) == len(check.LW_DRIVEN) and None not in usable
    supported = min(usable) if measured else None
    named["supported_intervals"] = str(supported) if measured else "not measured"
    named["supported_au"] = f"{supported * dt_au:.2f}" if measured else "not measured"
    hours = {}
    for name, variant in (("small", check.LW_SMALL), ("large", check.LW_LARGE)):
        sectors = held.get(variant) or {}
        complete = len(sectors) == len(check.SECTORS)
        hours[name] = (TRAJECTORIES_PER_SECTOR * sum(entry["wall_s"] for entry in sectors.values()) / 3600
                       if complete else None)
        named[f"wall_2e_{name}"] = fixed(sectors["2e"]["wall_s"], 1) if "2e" in sectors else "not measured"
    named["hours_full"] = fixed(hours["small"], 1) if hours["small"] is not None else "not measured"
    named["hours_large"] = fixed(hours["large"], 0) if hours["large"] is not None else "not measured"
    named["hours_supported"] = (fixed(hours["small"] * supported / n_intervals, 1)
                                if measured and hours["small"] is not None else "not measured")
    quoted, worst = metrics["box_study"], (drives.get("L") or {}).get("largest_d")
    named["ratio_L_bplus"] = (f"{worst['value'] / quoted['largest_d']['value']:.0f}"
                              if worst and quoted.get("status") == "QUOTED" else "not measured")
    larger = metrics["comparison_box"]
    for drive in check.LW_DRIVEN:
        entry = (larger.get("drives") or {}).get(drive)
        named[f"g808_error_{drive}"] = sci(entry["g808_error_central_408"]["value"]) if entry else "not measured"
    named["larger_box_answer"] = (
        "not measured" if larger.get("status") == "NOT RUN" else
        "the same answer at the same samples" if all(
            entry["rule"].get("same_crossing_samples_as_against_g808") for entry in larger["drives"].values())
        else "a different answer or different samples")
    return named


def facts(metrics: dict) -> dict[str, str]:
    """Return the named, formatted measured values that lw_notes.md may quote."""
    named: dict[str, str] = {}
    applied, restricted, escape = metrics["rule"], metrics["restricted"], metrics["escape"]
    drives = applied.get("drives") or {}
    named["validated"] = facts_text_validated(applied)
    for drive in check.LW_DRIVEN:
        entry = drives.get(drive) or {"status": "NOT RUN"}
        measured = entry.get("status") != "NOT RUN"
        named[f"status_{drive}"] = entry["status"] if measured else "NOT RUN"
        named[f"result_{drive}"] = result_text(entry)
        named[f"max_d_{drive}"] = sci(entry["largest_d"]["value"]) if measured else "not measured"
        named[f"max_d_{drive}_where"] = (f"{entry['largest_d']['system']} at "
                                         f"{entry['largest_d']['time_au']:.2f} a.u." if measured else "not measured")
        named[f"first_strict_{drive}"] = first_above_text(entry["levels"][STRICT]) if measured else "not measured"
        named[f"first_rule_{drive}"] = first_above_text(entry["levels"][RULE]) if measured else "not measured"
        for name, level in (("rule", RULE), ("strict", STRICT)):
            through = entry["levels"][level]["inside_through_au"] if measured else None
            named[f"through_{name}_{drive}"] = ("not measured" if not measured else
                                                "no sample" if through is None else f"{through:.2f}")
        named[f"over_{drive}"] = (str(sum(time is not None for time in entry["levels"][RULE]["by_system"].values()))
                                  if measured else "not measured")
        for inner, name in ((check.LW_SMALL, "full"), ("nom", "128")):
            held = (entry.get("allowance") or {}).get(inner) if measured else None
            estimated = bool(held) and held.get("status") == "ESTIMATE"
            named[f"allowance_{name}_{drive}"] = sci(held["bound"]) if estimated else "not measured"
            named[f"allowance_mass_{name}_{drive}"] = sci(held["mass"]) if estimated else "not measured"
        combined = entry.get("with_allowance") if measured else None
        named[f"with_allowance_{drive}"] = (
            "not measured" if not combined or combined.get("status") == "NOT RUN" else
            f"{sci(combined['value'])}, which is {'within' if combined['within_rule'] else 'above'} 10⁻⁴")
        window = (restricted.get(drive) or {}).get("nom") or {}
        named[f"central_128_{drive}"] = (sci(window["largest"]["value"]) if window.get("status") == "MEASURED"
                                         else "not measured")
        leaves = escape.get(drive) or {}
        for inner, name in ((check.LW_SMALL, "g408"), ("nom", "nom")):
            named[f"escaped_{name}_{drive}"] = (sci(leaves["outside_mass"][inner]["value"])
                                                if leaves.get("status") == "MEASURED" else "not measured")
    named.update(planning_facts(metrics))
    quoted = metrics["box_study"]
    named["bplus_max_d"] = sci(quoted["largest_d"]["value"]) if quoted.get("status") == "QUOTED" else "not quoted"
    named["bplus_central_128"] = (sci(quoted["largest_central_128"]["value"])
                                  if quoted.get("status") == "QUOTED" else "not quoted")
    stage = metrics["run"]
    resources = stage.get("resources") or {} if stage.get("status") == "RUN" else {}
    named["run_minutes"] = fixed(resources["wall_s"] / 60, 0) if resources.get("wall_s") else "not measured"
    named["run_peak_gib"] = (fixed(resources["peak_rss_mib"] / 1024, 1) if resources.get("peak_rss_mib")
                             else "not measured")
    named["trajectories"] = (f"{stage['stored_trajectories']} of {stage['planned_trajectories']}"
                             if stage.get("status") == "RUN" else "not measured")
    named["independent_d"] = located(metrics["reliability"]["independent_route"])
    named["tests"] = metrics["tests"].get("summary", "not run")
    return named


# --------------------------------------------------------------------------------------------
# The document
# --------------------------------------------------------------------------------------------

def readout_page(document: Document, metrics: dict, notes: dict[str, str], captions: dict[str, str],
                 generated_utc: str) -> None:
    """Page 1: the answer first, then the evidence, on one sheet."""
    stage, applied = metrics["run"], metrics["rule"]
    document.page_break(single_sheet=True)
    document.h(1, "E001 · L and W on the production box · Experimental readout")
    document.p(f"Protocol Revision {protocol_revision()}, SHA-256 {metrics['protocol_sha256'][:12]}. Brief "
               f"Revision 1, SHA-256 {metrics['brief_sha256'][:12]}. Report generated {generated_utc} UTC "
               f"at report code {str(metrics['report_code_sha'])[:7]}"
               f"{' WITH UNCOMMITTED CHANGES' if metrics.get('report_code_dirty') else ''}. Run: "
               f"{report.stage_line(stage)}. Author: {metrics['author']}. Independent reviewer: "
               f"{metrics['independent_reviewer']}.")
    document.h(2, f"Verdict: {metrics['verdict']}")
    document.p("Reason: " + "; ".join(metrics["verdict_reasons"]) + ". The verdict is about the evidence. "
               "Whether the box is accepted is the rule's answer below, and whether to generate Dataset v1 "
               "is Jack's decision.")

    if stage.get("status") == "RUN":
        r = stage["resources"]
        sample = (f"{stage['stored_trajectories']} of {stage['planned_trajectories']} trajectories stored "
                  "(three sentinels, two sectors, walls ±40.9 and ±80.9 bohr, drives Z, L and W), "
                  f"{len(stage['quarantined'])} families quarantined, {len(stage['not_admitted'])} "
                  "trajectories not admitted.")
        resources = (f"Wall {fixed(r['wall_s'], 0)} s, CPU {fixed(r['cpu_s'], 0)} s, peak RAM "
                     f"{fixed(r['peak_rss_mib'], 0)} MiB, {mebibytes(r.get('run_dir_bytes'))} on disk, "
                     f"{r.get('wavefunction_files_written', 'not measured')} wavefunction files written.")
    else:
        sample = resources = missing(stage)
    reliability = metrics["reliability"]
    reliability_text = (
        f"Worst D against the independent route {located(reliability['independent_route'])}, limit 10⁻⁶. "
        f"Largest particle-number error {located(reliability['number_drift'])}, limit 10⁻⁸. Undriven "
        f"runs, on their own grid and between the boxes: largest D {located(reliability['undriven'])}, "
        "limit 10⁻⁶.")

    if applied.get("status") == "NOT RUN":
        answer = estimate = points = missing(applied)
    else:
        parts, estimates, inner = [], [], []
        for drive in check.LW_DRIVEN:
            entry = applied["drives"][drive]
            if entry.get("status") == "NOT RUN":
                parts.append(f"{drive}: {missing(entry)}")
                continue
            parts.append(f"{drive}: {entry['status']}. Largest D {where(entry['largest_d'])}. First sample "
                         f"above 10⁻⁶: {first_above_text(entry['levels'][STRICT])}. Above 10⁻⁴: "
                         f"{first_above_text(entry['levels'][RULE])}")
            held, combined = entry["allowance"][check.LW_SMALL], entry["with_allowance"]
            if held.get("status") == "ESTIMATE" and not held["needed"]:
                estimates.append(f"{drive}: nothing can return within the run, so no allowance is needed")
            elif held.get("status") == "ESTIMATE":
                estimates.append(
                    f"{drive}: at most {sci(held['mass'])} electrons beyond ±{abs(held['from_bohr']):g} bohr "
                    f"at {held['time_au']:g} a.u. ({held['system']}), an allowance of {sci(held['bound'])}. "
                    f"Largest sum of a system's D and its own allowance {sci(combined['value'])} "
                    f"({combined['system']}), {'within' if combined['within_rule'] else 'ABOVE'} 10⁻⁴")
            window = metrics["restricted"][drive]["nom"]
            if window.get("status") == "MEASURED":
                inner.append(f"{drive}: {where(window['largest'])}")
        answer = ("Jack's rule: accepted for a drive if D between the two boxes is at most 10⁻⁴ at every "
                  "sample for all six systems. " + ". ".join(parts) + ".")
        estimate = ("ESTIMATE of what the ±80.9 bohr box's own walls could add, from the speed limit of the "
                    "lattice. It decides nothing. " + ". ".join(estimates) + "." if estimates else
                    "The check stored no allowance.")
        larger = metrics["comparison_box"]
        if larger.get("status") != "NOT RUN":
            estimate += (" MEASURED by the reviewer against a still larger box, outside the protocol: the "
                         "±80.9 bohr run is within " + " and ".join(
                             f"{sci(larger['drives'][drive]['g808_error_central_408']['value'])} ({drive})"
                             for drive in check.LW_DRIVEN) + " on the production grid.")
        points = ("Largest D between the two boxes on the central 128 points, where a first model would "
                  "look. " + ". ".join(inner) + "." if inner else "Not measured.")

    failures = []
    if stage.get("status") == "RUN" and stage["check"].get("status") == "RUN":
        failures += [f"run: {name}" for name in stage["check"]["failed_checks"]]
    elif stage.get("status") == "RUN":
        failures.append(f"run: {stage['check'].get('reason')}")
    failures += [f"{row['id']}: {row['note'] or row['condition']}"
                 for row in metrics["conditions"]["conditions"] if row["status"] == "NOT MET"]
    shown = failures[:report.MAX_READOUT_FAILURES]
    failure_text = "; ".join(item if len(item) <= 220 else item[:217] + "..." for item in shown)

    document.table(["Readout row", "Measured"], [
        ["Question", QUESTION],
        ["Finding", note(notes, "finding")],
        ["The rule applied", answer],
        ["On the model's points", points],
        ["Estimate", estimate],
        ["Completed sample", sample],
        ["Numerical reliability", reliability_text],
        ["Cost", resources],
        ["Failures", failure_text if failures else "No mandatory check failed in the run shown."],
        ["Recommendation", note(notes, "recommendation")],
    ], [1, 5.2])
    if "distance.png" in captions:
        document.figure("distance.png", captions["distance.png"])


def evidence_pages(document: Document, metrics: dict, notes: dict[str, str]) -> None:
    """The pages after the readout."""
    stage, applied = metrics["run"], metrics["rule"]
    document.page_break()
    document.h(2, "1. Aim and method")
    box_report.add_note(document, note(notes, "aim_and_method"))

    document.h(2, "2. Validation")
    document.table(["Condition on the evidence", "Status", "Note"],
                   [[row["condition"], row["status"], row["note"]]
                    for row in metrics["conditions"]["conditions"]], [3.6, 1.0, 3.6])
    if stage.get("status") == "RUN" and stage["check"].get("status") == "RUN":
        document.p(f"Checks of {stage['run_id']}, {stage['check']['check_id']}: "
                   f"{stage['check']['coverage']['present']} of {stage['check']['coverage']['expected']} "
                   f"planned trajectories present, {stage['check']['residual_rows']:,} residual rows.")
        report.checks_table(document, stage)
        compared = stage["check"].get("independent_cases") or []
        planned = set(check.lw_ids(None))
        left = sorted(planned - set(compared))
        hashes = stage["check"].get("frozen_hashes") or {}
        states = list((hashes.get("files") or {}).values())
        document.p(f"The independent route was written by the reviewer from the equations before this run "
                   f"existed. It was recomputed here for {len(compared)} of the {len(planned)} trajectories. "
                   + ("None was left out." if not left else "Not compared: " + ", ".join(left) + ".")
                   + (f" Of its outputs, {states.count('match')} reproduce bit for bit the hashes the "
                      f"reviewer committed before the run, {states.count('differs')} differ and "
                      f"{states.count('not frozen')} are not in the committed list." if states else ""))
    else:
        document.p(missing(stage.get("check") if stage.get("status") == "RUN" else stage))
    if metrics["table"].get("status") == "READ":
        document.p(box_report.table_paragraph(metrics["table"]))
    else:
        document.p("Residual table: " + missing(metrics["table"]))
    box_report.add_note(document, note(notes, "validation"))
    document.h(3, "Clean-clone reproduction")
    reproductions = metrics["reproductions"]
    if isinstance(reproductions, dict):
        document.p(missing(reproductions))
    else:
        document.table(
            ["Recorded run", "Reproduction", "Revisions", "Compared", "Bitwise identical files",
             "Largest D", "Verdicts", "Counts"],
            [[c["recorded_run"], c["reproduction_run"],
              f"{str(c.get('recorded_code_sha'))[:7]} and {str(c.get('reproduction_code_sha'))[:7]}",
              f"{c['trajectories_compared']} of {c.get('trajectories_planned', '?')}",
              str(c.get("bitwise_identical", "not recorded")),
              sci(c["worst"]["max_d"]) if c.get("worst") else "not measured",
              "identical" if not c["verdict_differences"] else "; ".join(c["verdict_differences"]),
              "yes" if c["counts"] else f"no: {c['count_note']}"] for c in reproductions],
            [1.1, 1.1, 1.4, 0.9, 0.9, 1.0, 0.9, 2.0])
    report.review_section(document, metrics["review"])

    document.page_break()
    document.h(2, "3. The two boxes compared")
    box_report.add_note(document, note(notes, "results"))
    if applied.get("status") == "NOT RUN":
        document.p(missing(applied))
    else:
        rows = []
        for drive in check.LW_DRIVEN:
            entry = applied["drives"][drive]
            if entry.get("status") == "NOT RUN":
                rows.append([drive, missing(entry), "", "", "", ""])
                continue
            for key, held in entry["by_system"].items():
                times = [entry["levels"][level]["by_system"][key] for level in (STRICT, RULE)]
                rows.append([drive, key, f"{sci(held['max_d'])} at {held['time_of_max_au']:.2f} a.u.",
                             sci(held["final_d"]),
                             *("never" if time is None else f"{time:.2f} a.u." for time in times)])
        document.table(["Drive", "System", "Largest D between the boxes", "D at 32 a.u.",
                        "First sample above 10⁻⁶", "First sample above 10⁻⁴"], rows,
                       [0.6, 0.9, 2.4, 1.3, 1.6, 1.6])
        rows = []
        for drive in check.LW_DRIVEN:
            for window, held in metrics["restricted"][drive].items():
                if held.get("status") != "MEASURED":
                    rows.append([drive, WINDOW_NAME[window], missing(held), "", ""])
                    continue
                rows.append([drive, WINDOW_NAME[window], where(held["largest"]),
                             first_above_text(held["levels"][STRICT]), first_above_text(held["levels"][RULE])])
        document.p("The same comparison on central points only, leaving out what lies beyond them.")
        document.table(["Drive", "Points compared", "Largest D between the boxes",
                        "First sample above 10⁻⁶", "First sample above 10⁻⁴"], rows,
                       [0.6, 1.8, 3.0, 1.7, 1.7])
    quoted = metrics["box_study"]
    if quoted.get("status") == "QUOTED":
        document.p(f"For comparison, drive B+ in {quoted['run_id']}, from revision 2 of the box report: largest "
                   f"D between the same two boxes {where(quoted['largest_d'])}, and "
                   f"{where(quoted['largest_central_128'])} on the central 128 points.")
    rows = []
    for drive in check.LW_DRIVEN:
        held = metrics["escape"].get(drive) or {}
        if held.get("status") != "MEASURED":
            rows.append([drive, missing(held), "", "", ""])
            continue
        rows.append([drive,
                     *(f"{sci(held['outside_mass'][inner]['value'])} ({held['outside_mass'][inner]['system']})"
                       for inner in ("nom", check.LW_SMALL)),
                     *(f"{sci(held['edge_population'][variant]['value'])} "
                       f"({held['edge_population'][variant]['system']})" for variant in check.LW_VARIANTS)])
    document.p("What leaves, measured in the ±80.9 bohr run, and the largest population within 1 bohr of "
               "each box's walls at any time. In electrons.")
    document.table(["Drive", "Largest mass beyond ±12.9 bohr", "Largest mass beyond ±40.9 bohr",
                    "At the walls of the ±40.9 box", "At the walls of the ±80.9 box"], rows,
                   [0.6, 2.0, 2.0, 2.0, 2.0])

    document.h(2, "4. Estimate: the larger box's own walls")
    box_report.add_note(document, note(notes, "estimate"))
    if applied.get("status") != "NOT RUN":
        rows = []
        for drive in check.LW_DRIVEN:
            entry = applied["drives"][drive]
            if entry.get("status") == "NOT RUN":
                continue
            for inner in check.LW_PROBED:
                held = entry["allowance"][inner]
                if held.get("status") != "ESTIMATE":
                    rows.append([drive, WINDOW_NAME[inner], missing(held), "", "", ""])
                    continue
                largest = (entry["largest_d"]["value"] if inner == check.LW_SMALL
                           else metrics["restricted"][drive][inner]["largest"]["value"])
                rows.append([drive, WINDOW_NAME[inner],
                             f"{held['time_au']:g} a.u., beyond ±{abs(held['from_bohr']):g} bohr"
                             if held.get("needed") else "not needed",
                             f"{sci(held['mass'])} ({held['system']})" if held.get("needed") else "0",
                             sci(held["bound"]), sci(largest)])
        document.table(["Drive", "Points", "Probe", "Largest mass there (electrons)",
                        "Allowance 2√(M/N)", "Largest measured D on those points"], rows,
                       [0.6, 1.6, 2.2, 2.0, 1.4, 1.8])

    larger = metrics["comparison_box"]
    document.h(3, "Measured by the reviewer: the comparison box against a larger one")
    if larger.get("status") == "NOT RUN":
        document.p(missing(larger))
    else:
        box_report.add_note(document, note(notes, "larger_box"))
        dt_au = check.VARIANTS[check.LW_SMALL][2]
        rows = []
        for drive in check.LW_DRIVEN:
            entry = larger["drives"][drive]
            held = entry["rule"]
            inside = held.get("last_sample_inside_1e-4")
            rows.append([drive,
                         f"{sci(entry['g808_error_central_408']['value'])} "
                         f"({entry['g808_error_central_408']['system']})",
                         sci(entry["g808_error_central_128"]),
                         "accepted" if held["accepted"] else "not accepted",
                         "the whole run" if held["accepted"] else
                         "no sample" if inside is None else f"{inside * dt_au:.2f} a.u.",
                         f"{sci(held['largest_D'])} ({held['largest_system']})",
                         "yes" if held.get("same_crossing_samples_as_against_g808") else "NO"])
        document.table(["Drive", "±80.9 against the larger box, all 408 points",
                        "The same, central 128 points", "Rule read against the larger box",
                        "±40.9 agrees with the larger box through", "Largest D of ±40.9 against it",
                        "Same samples as against ±80.9"], rows, [0.6, 1.9, 1.3, 1.3, 1.5, 1.8, 1.1])

    document.h(2, "5. Discussion and conclusion")
    box_report.add_note(document, note(notes, "discussion"))
    document.h(3, "Conclusion")
    box_report.add_note(document, note(notes, "conclusion"))
    document.h(3, "Commands and hashes")
    box_report.add_note(document, note(notes, "commands"))
    if metrics.get("command"):
        document.p(f"This report was made with: {metrics['command']}")
    if stage.get("status") == "RUN":
        document.p(f"Run {stage['run_id']}: source revision {stage['code_sha']}, manifest "
                   f"{stage['manifest_sha256']}, protocol {stage.get('protocol_sha256')}. Tests: "
                   f"{metrics['tests'].get('summary', missing(metrics['tests']))}.")


def make_figure(metrics: dict, run_dir: Path | None, figure_dir: Path) -> dict[str, str]:
    """Draw D between the two boxes against time, one panel per drive and sector."""
    stage = metrics["run"]
    if stage.get("status") != "RUN" or (stage.get("check") or {}).get("status") != "RUN":
        return {}
    _, check_dir, _ = readout.latest_check(run_dir)
    rows, _ = box_readout.read_table(check_dir, stage["check"])
    t_au = np.round(check.expected_grid(check.LW_SMALL)[1], 9)
    distances, _ = series_by_drive(rows, "lw.distance", t_au)
    if not distances:
        return {}
    panels = [[{"title": f"Drive {drive}, {box_figures.SECTOR_LABEL[sector].lower()}",
                "series": {family: distances[family, sector, drive, PAIR]["value"]
                           for family in check.SENTINELS if (family, sector, drive, PAIR) in distances}}
               for sector in check.SECTORS] for drive in check.LW_DRIVEN]
    pulse_au = check.pilot_table()[check.SENTINELS[0]]["m"] * check.VARIANTS[check.LW_SMALL][2]
    box_figures.distance_grid(figure_dir / "distance.png", t_au=t_au, panels=panels, levels=box.LEVELS,
                              switches=[(pulse_au, "pulse ends")], legend_title="Sentinel")
    return {"distance.png": (
        "Figure 1. Distance D between the ±40.9 bohr box and the ±80.9 bohr box under L (top) and W "
        "(bottom), one panel per sector, shared logarithmic axes. Dashed rules at D = 10⁻⁶ and 10⁻⁴, "
        "the rule's level. The vertical rule marks the end of the pulse. Values below the lower edge "
        "are round-off.")}


def write_tables(metrics: dict, out: Path, run_dir: Path | None) -> None:
    """Copy the residual table into the readout and write its summary and the compact manifest."""
    stage = metrics["run"]
    summary_rows, manifest_rows = [], []
    if stage.get("status") == "RUN" and stage["check"].get("status") == "RUN" and stage["check"].get(
            "residuals"):
        shutil.copyfile(run_dir / stage["check"]["residuals"], out / "residuals.csv")
        for record in stage["check"]["checks"]:
            for kind in ("worst", "first_failure"):
                entry = record[kind]
                if entry is not None and entry["value"] is not None:
                    summary_rows.append([stage["run_id"], record["id"], kind, entry["case"],
                                         "" if entry["step"] is None else entry["step"],
                                         "" if entry["time_au"] is None else f"{entry['time_au']:.6f}",
                                         f"{entry['value']:.9e}",
                                         "" if record["threshold"] is None else f"{record['threshold']:.6e}",
                                         record["status"], record["mandatory"]])
        for row in (check.load_run(run_dir).manifest or {}).get("trajectories", []):
            manifest_rows.append({"run_id": stage["run_id"], "trajectory_id": row["trajectory_id"],
                                  "role": row["role"], "sha256": row["sha256"], "n_bytes": row["n_bytes"]})
    with (out / "residuals_summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer_ = csv.writer(handle, lineterminator="\n")
        writer_.writerow(["run_id", "comparison_id", "kind", "case", "step", "time_au", "measured",
                          "threshold", "status", "mandatory"])
        writer_.writerows(summary_rows)
    (out / "manifest_compact.json").write_text(json.dumps(manifest_rows, indent=1) + "\n", encoding="utf-8")


def command_line(run_dir: Path | None, reproduction_dirs: list[Path], out: Path, skip_tests: bool) -> str:
    """Return the command that makes this report, as typed from the project root, with no
    directory outside the project spelled out."""
    def shown(path: Path) -> str:
        try:
            return path.resolve().relative_to(report.PROJECT_ROOT).as_posix()
        except ValueError:
            return path.name

    parts = ["python experiments/E001/lw_report.py"]
    if run_dir is not None:
        parts.append(f"--run {shown(run_dir)}")
    parts += [f"--reproduction {shown(directory)}" for directory in reproduction_dirs]
    parts.append(f"--out {shown(out)}")
    if skip_tests:
        parts.append("--skip-tests")
    return " ".join(parts)


def generate(run_dir: Path | None, out: Path, *, reproduction_dirs: list[Path] = (),
             review_path: Path | None = REVIEW, notes_path: Path = NOTES,
             skip_tests: bool = False) -> dict:
    """Build the readout, the figure and both reports into a new directory."""
    command = command_line(run_dir, list(reproduction_dirs), out, skip_tests)
    out.mkdir(parents=True, exist_ok=False)
    figure_dir = out / "figures"
    figure_dir.mkdir()
    tests = not_run("skipped by --skip-tests") if skip_tests else report.run_tests(out)
    metrics = build(run_dir, list(reproduction_dirs), review_path, tests)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    metrics.update({"generated_utc": generated_utc, "command": command})
    captions = make_figure(metrics, run_dir, figure_dir)
    metrics["figures"] = captions
    notes = report.load_notes(notes_path, facts(metrics))
    metrics["notes"] = notes

    document = Document()
    readout_page(document, metrics, notes, captions, generated_utc)
    evidence_pages(document, metrics, notes)
    write_tables(metrics, out, run_dir)
    (out / "report.md").write_text(report.to_markdown(document), encoding="utf-8")
    footer = (f"E001 L and W on the production box · {generated_utc} UTC · report code "
              f"{str(metrics['report_code_sha'])[:7]} · verdict {metrics['verdict']}")
    metrics["pdf_pages"] = report.to_pdf(box_report.plain(document), out / "report.pdf", figure_dir, footer)
    (out / "metrics.json").write_text(json.dumps(blocks.strict_json(metrics), indent=1, sort_keys=True,
                                                 allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="Run directory of the L and W run")
    parser.add_argument("--out", required=True, type=Path, help="New directory for the readout")
    parser.add_argument("--reproduction", type=Path, action="append", default=[],
                        help="Directory holding a comparison.json from compare_runs.py. Repeatable")
    parser.add_argument("--skip-tests", action="store_true", help="Do not run the test command")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = argument_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    metrics = generate(args.run, args.out, reproduction_dirs=args.reproduction, skip_tests=args.skip_tests)
    print(f"Verdict {metrics['verdict']}: {'; '.join(metrics['verdict_reasons'])}")
    applied = metrics["rule"]
    if applied.get("status") != "NOT RUN":
        print("Rule: " + ", ".join(f"{drive} {entry['status']}" for drive, entry in applied["drives"].items()))
    print(f"Wrote report.md and report.pdf ({metrics['pdf_pages']} pages) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
