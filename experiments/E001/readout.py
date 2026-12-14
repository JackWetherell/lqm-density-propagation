"""Assemble the measured content of the E001 lab report from run directories.

Everything the report shows is computed here, once, into one dictionary that is saved as
metrics.json. The Markdown and PDF renderers only format that dictionary, so the two reports
cannot disagree with each other or with the machine-readable results. Evidence that does not
exist is recorded as NOT RUN with a reason and an owner. It is never filled in.

Scores follow section 7 of brief.md. For frames 1 to h,

    S = mean_t D(n[t], n[0])            the size of the true response
    E = mean_t D(prediction[t], n[t])   the forecast error
    R = E / S                           quoted only when S > 10 x the numerical floor

Hartree atomic units.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

import baselines
import check
import metrics
import rollout
import schema

DRIVEN = tuple(drive for drive in check.PILOT_DRIVES if drive != "Z")
HORIZONS_AU = (1.0, 4.0, 8.0, 16.0, 32.0)
FINAL_HORIZON_AU = 32.0
RESOLVED_NEEDED, DRIVEN_PER_CLASS = 20, 24
DATASET_V1_TRAJECTORIES_PER_SECTOR = 1680
CLASSES = ("single", "symmetric", "asymmetric")
LEAD, REVIEWER = "Claude Code, lead developer", "claude-numerics, independent numerical reviewer"


def not_run(reason: str, owner: str = "Claude Code") -> dict:
    """Return the explicit record of evidence that does not exist."""
    return {"status": "NOT RUN", "reason": reason, "owner": owner}


def latest_check(run_dir: Path | None) -> tuple[dict | None, Path | None]:
    """Return the most recent check outcome of a run and its directory."""
    if run_dir is None:
        return None, None
    outcomes = sorted(run_dir.glob("checks/*/outcome.json"))
    if not outcomes:
        return None, None
    return json.loads(outcomes[-1].read_text(encoding="utf-8")), outcomes[-1].parent


def read_residuals(check_dir: Path | None) -> list[dict]:
    """Return the rows of a check's residual table."""
    if check_dir is None:
        return []
    with (check_dir / "residuals.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def worst_row(rows: list[dict], comparison_ids: tuple[str, ...], *, sector: str | None = None,
              smallest: bool = False) -> dict | None:
    """Return the most extreme measured row among some checks, recomputed from the table."""
    chosen = [row for row in rows if row["comparison_id"] in comparison_ids and row["measured"]
              and row["measured"] != "nan" and (sector is None or row["sector"] == sector)]
    if not chosen:
        return None
    pick = min if smallest else max
    row = pick(chosen, key=lambda r: float(r["measured"]))
    case = ".".join(part for part in (row["family"], row["sector"], row["grid"], row["drive"])
                    if part)
    return {"value": float(row["measured"]), "case": case,
            "time_au": float(row["time_au"]) if row["time_au"] else None,
            "threshold": float(row["threshold"]) if row["threshold"] else None,
            "comparison_id": row["comparison_id"], "units": row["units"]}


def numerical_floors(calibration_rows: list[dict]) -> dict[str, dict]:
    """Return the fixed-grid numerical floor of each sector, from the calibration.

    Section 7: the largest observed anchor disagreement and zero-drive drift, bounded below
    by 1e-12. Without a calibration there is no floor and no R can be quoted.
    """
    floors = {}
    for sector in check.SECTORS:
        anchor = worst_row(calibration_rows, ("independent.reference", "independent.cross_check"),
                           sector=sector)
        drift = worst_row(calibration_rows, ("stationarity",), sector=sector)
        if anchor is None or drift is None:
            floors[sector] = not_run("the calibration has no anchor comparison for this sector")
            continue
        floors[sector] = {"status": "MEASURED", "anchor_disagreement": anchor, "zero_drive_drift": drift,
                          "floor": metrics.numerical_floor(anchor["value"], drift["value"])}
    return floors


def stage_summary(run_dir: Path | None, name: str) -> dict:
    """Summarise one run: identity, completion, check verdict and resources."""
    if run_dir is None or not run_dir.exists():
        return not_run(f"no {name} run directory was given")
    run = check.load_run(run_dir)
    outcome, check_dir = latest_check(run_dir)
    record = run.record or {}
    sessions = record.get("sessions") or []
    summary = {
        "status": "RUN", "run_id": run.run_id, "run_status": record.get("status", "no run record"),
        "code_sha": sessions[-1].get("code_sha") if sessions else None,
        "code_dirty": sessions[-1].get("code_dirty") if sessions else None,
        "sessions": len(sessions), "partial": bool(record.get("partial")),
        "planned_trajectories": record.get("planned_trajectories"),
        "stored_trajectories": len(run.archives),
        "quarantined": record.get("quarantined", {}), "not_admitted": record.get("not_admitted", {}),
        "admissions": record.get("admissions", {}),
        "manifest_sha256": record.get("manifest_sha256"),
        "resources": {
            "wall_s": sum(s.get("wall_s", 0.0) for s in sessions),
            "cpu_s": sum(s.get("cpu_s", 0.0) for s in sessions),
            "peak_rss_mib": max((s.get("peak_rss_mib", 0.0) for s in sessions), default=None),
            **record.get("disk", {}),
        },
        "environment": {key: sessions[-1].get(key) for key in
                        ("python", "packages", "platform", "cpu_count", "thread_env")} if sessions else {},
    }
    if outcome is None:
        summary["check"] = not_run(f"check.py has not been run on {run.run_id}")
    else:
        summary["check"] = {"status": "RUN", "check_id": outcome["check_id"],
                            "verdict": outcome["verdict"], "failed_checks": outcome["failed_checks"],
                            "checker_code_sha": outcome["checker_code_sha"],
                            "coverage": outcome["coverage"], "checks": outcome["checks"],
                            "residual_rows": outcome["residual_rows"],
                            "residuals": str((check_dir / "residuals.csv").relative_to(run_dir))}
        for key in ("faults", "diagnostics", "frozen_hashes", "kernels", "resolution", "separation",
                    "dataset", "storage"):
            if key in outcome:
                summary["check"][key] = outcome[key]
    return summary


def score_trajectory(trajectory: dict, sector: str, drive: str, floor: float | None) -> dict:
    """Score the simple forecasts of section 7 on one stored trajectory.

    Exact history: each next frame is predicted from true past frames. Free rollout from rest:
    the predictor receives the initial density and the drive schedule and feeds on its own
    output. Both baselines ignore the drive and so stay at the initial density from rest; they
    are confirmed equal there and reported as one comparator.

    An undriven trajectory has no response to be relative to. Its absolute errors are kept
    and its R is withheld by its drive label, whatever its drift happens to be.
    """
    n, u, x, t = trajectory["n"], trajectory["u"], trajectory["x"], trajectory["t"]
    dt_au = float(t[1] - t[0])
    n_electrons = schema.N_ELECTRONS[sector]
    result = {"sector": sector, "drive": drive, "n_frames": int(n.shape[0])}

    def scored(prediction: np.ndarray) -> list[dict]:
        entries = metrics.score(prediction, n, x, n_electrons, dt_au, floor, HORIZONS_AU)
        if drive == "Z":
            entries = [{**entry, "R": None, "resolved": False} for entry in entries]
        return entries

    forecasts, rest = {}, {}
    for name, (predictor, history) in baselines.BASELINES.items():
        forecasts[f"{name}_exact_history"] = scored(
            rollout.exact_history(n, u, predictor, history=history, dt_au=dt_au))
        rest[name] = rollout.rollout(n[:1], u, predictor, history=history, dt_au=dt_au)
    names = list(rest)
    result["baselines_coincide_from_rest"] = bool(
        all(np.array_equal(rest[names[0]], rest[name]) for name in names[1:]))
    result["rest_equals_initial_density"] = bool(np.array_equal(rest[names[0]],
                                                                np.broadcast_to(n[0], n.shape)))
    forecasts["free_rollout_from_rest"] = scored(rest[names[0]])
    result["forecasts"] = forecasts
    # The response size does not depend on the forecast, so take it from any of them.
    result["response"] = [{key: entry[key] for key in ("horizon_au", "frames", "S", "resolved")}
                          for entry in forecasts["free_rollout_from_rest"]]
    return result


def at_horizon(entries: list[dict], horizon_au: float) -> dict:
    """Return the entry of a score list at one horizon."""
    return next(entry for entry in entries if entry["horizon_au"] == horizon_au)


def pilot_scores(pilot_dir: Path, floors: dict[str, dict]) -> dict:
    """Score every stored nominal pilot trajectory. Returns trajectory ID -> scores."""
    run, table = check.load_run(pilot_dir), check.pilot_table()
    scores = {}
    for family, row in table.items():
        for sector in check.SECTORS:
            floor = floors[sector].get("floor")
            for drive in check.PILOT_DRIVES:
                trajectory_id = check.tid(family, sector, "nom", drive)
                trajectory = run.trajectory(trajectory_id)
                if trajectory is None:
                    continue
                scores[trajectory_id] = {"family": family, "class": row["class"],
                                         **score_trajectory(trajectory, sector, drive, floor)}
    return scores


def class_summary(scores: dict, table: dict) -> list[dict]:
    """Summarise the driven trajectories of each class and sector.

    Families are the independent samples, not windows: each family contributes its median
    over the six driven trajectories, and the class reports the median, the range and the
    worst of those. Unresolved and missing trajectories are counted, never dropped.
    """
    summaries = []
    for sector in check.SECTORS:
        for cls in CLASSES:
            family_ids = [f for f, row in table.items() if row["class"] == cls]
            driven = {f: [scores[t] for d in DRIVEN
                          if (t := check.tid(f, sector, "nom", d)) in scores] for f in family_ids}
            stored = sum(len(entries) for entries in driven.values())
            response = {f: [at_horizon(e["response"], FINAL_HORIZON_AU) for e in entries]
                        for f, entries in driven.items()}
            resolved = sum(bool(entry["resolved"]) for entries in response.values() for entry in entries)
            every = [(entry["S"], f, e["drive"]) for f, entries in driven.items()
                     for e, entry in zip(entries, response[f])]
            summary = {"sector": sector, "class": cls, "families": len(family_ids),
                       "driven_planned": len(family_ids) * len(DRIVEN), "driven_stored": stored,
                       "resolved": resolved, "resolved_needed": RESOLVED_NEEDED,
                       "meets_rule": resolved >= RESOLVED_NEEDED}
            if every:
                weakest = min(every)
                family_medians = {f: median(entry["S"] for entry in entries)
                                  for f, entries in response.items() if entries}
                summary.update({
                    "median_response": median(family_medians.values()),
                    "response_range": [min(family_medians.values()), max(family_medians.values())],
                    "weakest": {"S": weakest[0], "family": weakest[1], "drive": weakest[2]},
                    "forecast": forecast_summary(driven),
                })
            summaries.append(summary)
    return summaries


def forecast_summary(driven: dict[str, list[dict]]) -> dict:
    """Median, range and worst family of R at the final horizon for each forecast, by family.

    A family's value is the median R over its resolved driven trajectories. Families with no
    resolved trajectory are counted separately.
    """
    result = {}
    names = sorted({name for entries in driven.values() for e in entries for name in e["forecasts"]})
    for name in names:
        by_family = {}
        for family, entries in driven.items():
            ratios = [at_horizon(e["forecasts"][name], FINAL_HORIZON_AU)["R"] for e in entries]
            ratios = [r for r in ratios if r is not None]
            if ratios:
                by_family[family] = median(ratios)
        if not by_family:
            result[name] = {"families_with_resolved_cases": 0}
            continue
        worst = max(by_family, key=by_family.get)
        result[name] = {"families_with_resolved_cases": len(by_family),
                        "median_R": median(by_family.values()),
                        "range_R": [min(by_family.values()), max(by_family.values())],
                        "worst_family": worst, "worst_R": by_family[worst]}
    return result


def sample_counts(pilot: dict, table: dict) -> dict:
    """Count attempted, accepted and quarantined families and trajectories by sector."""
    if pilot.get("status") != "RUN":
        return not_run("the pilot has not been run")
    run = check.load_run(Path(pilot["run_dir"]))
    quarantined = sorted(pilot["quarantined"])
    counts = {}
    for sector in check.SECTORS:
        planned = [check.tid(f, sector, "nom", d) for f in table for d in check.PILOT_DRIVES]
        stored = [t for t in planned if t in run.archives]
        accepted = sorted({schema.parse_trajectory_id(t)[0] for t in stored})
        counts[sector] = {"families_attempted": len(table), "families_accepted": len(accepted),
                          "families_quarantined": quarantined,
                          "trajectories_planned": len(planned), "trajectories_stored": len(stored)}
    return counts


def projection(pilot: dict) -> dict:
    """Project the cost of Dataset v1 from the pilot's measured per-trajectory averages.

    An estimate: one process, the same machine and thread setting, nominal grid only.
    """
    record_path = Path(pilot["run_dir"]) / "run.json"
    if not record_path.exists():
        return not_run("the pilot has no run record")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    result = {"status": "ESTIMATE", "basis": "mean of the pilot's nominal trajectories, one process",
              "trajectories_per_sector": DATASET_V1_TRAJECTORIES_PER_SECTOR}
    total_s, total_bytes = 0.0, 0
    for sector in check.SECTORS:
        entries = [entry for trajectory_id, entry in record["trajectories"].items()
                   if entry.get("role") == "pilot" and "wall_s" in entry
                   and schema.parse_trajectory_id(trajectory_id)[1] == sector]
        if not entries:
            return not_run("the pilot recorded no timed nominal trajectories")
        mean_s = sum(entry["wall_s"] for entry in entries) / len(entries)
        mean_bytes = sum(entry["n_bytes"] for entry in entries) / len(entries)
        result[sector] = {"mean_wall_s": mean_s, "mean_bytes": mean_bytes, "sampled": len(entries)}
        total_s += mean_s * DATASET_V1_TRAJECTORIES_PER_SECTOR
        total_bytes += mean_bytes * DATASET_V1_TRAJECTORIES_PER_SECTOR
    result.update({"wall_hours": total_s / 3600, "disk_gib": total_bytes / 2**30})
    return result


def sentinel_summary(pilot: dict) -> dict:
    """Collect the box and grid response ratios and the time-step distance of each sentinel."""
    resolution = (pilot.get("check") or {}).get("resolution")
    if not resolution:
        return not_run("the pilot check recorded no resolution study")
    rows, worst = [], {"wide": None, "fine": None}
    for system, study in sorted(resolution.items()):
        entry = {"system": system}
        for variant in ("wide", "fine"):
            ratio = (study.get(f"{variant}.B+") or {}).get("response_ratio")
            entry[f"{variant}_ratio"] = ratio
            if ratio is not None and (worst[variant] is None or ratio > worst[variant]["ratio"]):
                worst[variant] = {"ratio": ratio, "system": system}
        entry["details"] = study
        rows.append(entry)
    ratios = [entry[key] for entry in rows for key in ("wide_ratio", "fine_ratio")]
    complete = all(ratio is not None and np.isfinite(ratio) for ratio in ratios)
    return {"status": "MEASURED", "criterion": check.READINESS_RATIO, "rows": rows, "worst": worst,
            "complete": complete,
            "meets_criterion": complete and all(r <= check.READINESS_RATIO for r in ratios)}


def add_end_densities(sentinels: dict, pilot_dir: Path) -> None:
    """Record, for each sentinel under B+, the largest density at the outermost grid points.

    The reviewer saw driven tails reach the walls in the calibration, so the box study reports
    this beside the edge populations: over all frames, the larger of the first and last grid
    point, in bohr^-1, on the nominal grid and on the wider one.
    """
    if sentinels.get("status") != "MEASURED":
        return
    run = check.load_run(pilot_dir)
    for row in sentinels["rows"]:
        family, sector = row["system"].split(".")
        for variant in ("nom", "wide"):
            stored = run.trajectory(check.tid(family, sector, variant, "B+"))
            row[f"end_density_{variant}"] = None if stored is None else float(
                max(stored["n"][:, 0].max(), stored["n"][:, -1].max()))
            if stored is not None and variant == "nom":
                row["end_density_initial"] = float(max(stored["n"][0, 0], stored["n"][0, -1]))


DEPARTURE_LEVELS = (1e-6, 1e-4)


def add_box_departure_times(sentinels: dict, pilot_rows: list[dict]) -> None:
    """Record when each sentinel's nominal run first differs from its wider-box run.

    For drive B+, the first time at which D between the two exceeds each of DEPARTURE_LEVELS,
    read from the residual rows, or None if it never does. This says up to what time the
    nominal box is free of its walls at that level.
    """
    if sentinels.get("status") != "MEASURED":
        return
    for row in sentinels["rows"]:
        family, sector = row["system"].split(".")
        series = sorted((float(r["time_au"]), float(r["measured"])) for r in pilot_rows
                        if r["comparison_id"] == "resolution.wide.raw" and r["family"] == family
                        and r["sector"] == sector and r["drive"] == "B+")
        row["wide_first_above"] = {
            f"{level:g}": next((time for time, d in series if d > level), None)
            for level in DEPARTURE_LEVELS}


def admission_extremes(pilot: dict) -> dict:
    """Return the smallest gaps and the largest exchange asymmetry among admitted pilot systems."""
    records = {system: record for system, record in pilot.get("admissions", {}).items()
               if record.get("admitted")}
    result = {}
    for key, smallest in (("gap_ha", True), ("singlet_triplet_gap_ha", True),
                          ("exchange_asymmetry", False)):
        values = {system: record[key] for system, record in records.items()
                  if record.get(key) is not None}
        if values:
            system = (min if smallest else max)(values, key=values.get)
            result[key] = {"system": system, "value": values[system]}
    return result


REVIEW_KEYS = ("status", "complete", "reviewer", "reviewed_code_sha", "run_id", "check_id", "blind",
               "disclosures", "predictions", "corruptions", "blind_spots", "recommendation", "summary")


def load_review(review_path: Path | None) -> dict:
    """Read the reviewer's scorecard. A missing or incomplete scorecard is evidence not run."""
    if review_path is None or not review_path.exists():
        return not_run("the independent review has not been recorded", "claude-numerics")
    review = json.loads(review_path.read_text(encoding="utf-8"))
    absent = [key for key in REVIEW_KEYS if key not in review]
    if absent:
        return not_run(f"the reviewer's scorecard lacks {', '.join(absent)}", "claude-numerics")
    return review


def scale_up_rule(calibration: dict, pilot: dict, classes: list[dict], sentinels: dict,
                  reproductions: list[dict], review: dict) -> dict:
    """Evaluate the proposed dataset-readiness rule of section 7, condition by condition.

    A condition whose evidence is missing is not met. The rule is Athena's proposal and the
    decision is Jack's.
    """
    def check_status(stage: dict, prefix: str) -> bool | None:
        records = [r for r in (stage.get("check") or {}).get("checks", []) if r["id"].startswith(prefix)]
        return None if not records else all(r["status"] in ("PASS", "INFO") for r in records)

    def verdict(stage: dict) -> bool | None:
        return None if (stage.get("check") or {}).get("status") != "RUN" else (
            stage["check"]["verdict"] == "PASS")

    storage = [check_status(calibration, "storage."), check_status(pilot, "storage.")]
    conditions = [
        ("storage", "No state file and a clean storage audit in both runs",
         None if None in storage else all(storage)),
        ("reproducibility", "Clean-clone reproductions agree for both stages",
         None if len(reproductions) < 2 else all(r.get("ok") for r in reproductions)),
        ("numerical", "Every mandatory check passes in both stages",
         None if None in (verdict(calibration), verdict(pilot)) else (
             verdict(calibration) and verdict(pilot))),
        ("independent_review", "The independent review of the calibration is complete",
         None if review.get("status") == "NOT RUN" else bool(review.get("complete"))),
        ("leakage", "The split and leak checks find nothing shared", check_status(pilot, "dataset.")),
        ("sentinels", f"Box and grid response ratios at most {check.READINESS_RATIO:g}",
         None if sentinels.get("status") != "MEASURED" else sentinels["meets_criterion"]),
        ("resolved", f"At least {RESOLVED_NEEDED} of {DRIVEN_PER_CLASS} driven trajectories resolved "
                     "in every class and sector",
         None if not classes else all(c["meets_rule"] for c in classes)),
    ]
    rows = [{"id": key, "condition": text,
             "status": "NOT RUN" if met is None else ("MET" if met else "NOT MET")}
            for key, text, met in conditions]
    return {"conditions": rows, "all_met": all(row["status"] == "MET" for row in rows),
            "evidence_complete": all(row["status"] != "NOT RUN" for row in rows)}


def overall_verdict(calibration: dict, pilot: dict, rule: dict) -> tuple[str, list[str]]:
    """Choose one of READY FOR REVIEW, REVISE or BLOCKED, with the reasons."""
    reasons = []
    for name, stage in (("calibration", calibration), ("pilot", pilot)):
        if stage.get("status") != "RUN":
            reasons.append(f"the {name} has not been run")
        elif stage["check"].get("status") != "RUN":
            reasons.append(f"the {name} has not been checked")
    missing = [row["id"] for row in rule["conditions"] if row["status"] == "NOT RUN"]
    if reasons or missing:
        reasons += [f"no evidence yet for: {', '.join(missing)}"] if missing else []
        return "BLOCKED", reasons
    failed = [row["id"] for row in rule["conditions"] if row["status"] == "NOT MET"]
    if failed:
        return "REVISE", [f"not met: {', '.join(failed)}"]
    return "READY FOR REVIEW", ["every condition of the proposed readiness rule is met"]


def build(calibration_dir: Path | None, pilot_dir: Path | None, reproduction_dirs: list[Path],
          review_path: Path | None) -> dict:
    """Compute everything the report shows."""
    table = check.pilot_table()
    calibration = stage_summary(calibration_dir, "calibration")
    pilot = stage_summary(pilot_dir, "pilot")
    for stage, run_dir in ((calibration, calibration_dir), (pilot, pilot_dir)):
        if stage.get("status") == "RUN":
            stage["run_dir"] = str(run_dir)
    _, calibration_check_dir = latest_check(calibration_dir)
    _, pilot_check_dir = latest_check(pilot_dir)
    calibration_rows = read_residuals(calibration_check_dir)
    pilot_rows = read_residuals(pilot_check_dir)
    floors = numerical_floors(calibration_rows)

    scores, classes = {}, []
    if pilot.get("status") == "RUN":
        scores = pilot_scores(pilot_dir, floors)
        classes = class_summary(scores, table)
    sentinels = sentinel_summary(pilot) if pilot.get("status") == "RUN" else not_run(
        "the pilot has not been run")
    if pilot.get("status") == "RUN":
        add_end_densities(sentinels, pilot_dir)
        add_box_departure_times(sentinels, pilot_rows)

    reproductions = []
    for directory in reproduction_dirs:
        comparison = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
        comparison.pop("trajectories", None)
        reproductions.append(comparison)
    review = load_review(review_path)

    rule = scale_up_rule(calibration, pilot, classes, sentinels, reproductions, review)
    verdict, reasons = overall_verdict(calibration, pilot, rule)
    reliability = {
        "independent_route": worst_row(calibration_rows, ("independent.reference",
                                                          "independent.cross_check")) or not_run(
            "no calibration check"),
        "number_drift": worst_row(calibration_rows + pilot_rows, ("output.number",)),
        "norm_drift": worst_row(calibration_rows + pilot_rows, ("output.norm",)),
        "minimum_density": worst_row(calibration_rows + pilot_rows, ("output.min_density",),
                                     smallest=True),
        "half_time_step": worst_row(pilot_rows, ("resolution.hdt",)),
        "sentinels": sentinels,
    }
    return {
        "experiment": "E001", "title": "Ground-truth electron density trajectories",
        "brief_sha256": check.generator.sha256_file(check.BRIEF),
        "report_code_sha": check.generator.git("rev-parse", "HEAD"),
        "report_code_dirty": bool(check.generator.git("status", "--porcelain")),
        "author": LEAD, "independent_reviewer": REVIEWER,
        "verdict": verdict, "verdict_reasons": reasons,
        "calibration": calibration, "pilot": pilot, "floors": floors,
        "sample": sample_counts(pilot, table), "reliability": reliability,
        "class_summary": classes, "scores": scores, "scale_up_rule": rule,
        "admission_extremes": admission_extremes(pilot) if pilot.get("status") == "RUN" else {},
        "reproductions": reproductions or not_run("no clean-clone reproduction was given",
                                                  "claude-repro"),
        "review": review,
        "projection": projection(pilot) if pilot.get("status") == "RUN" else not_run(
            "the pilot has not been run"),
        "pilot_table": {family: {**row, "wells": [list(w) for w in row["wells"]]}
                        for family, row in table.items()},
    }
