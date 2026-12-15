"""Compute everything the report of the E001 box study shows (box_protocol.md).

The numbers come from three places, in this order of preference: the residual table of the
box run's accepted check, the measurements that check stored in its outcome, and the run
records. Extrema and first crossings are recomputed here from the residual rows, so the report
cannot quote a headline that its own table does not hold. A value whose evidence is missing is
recorded as NOT RUN with the reason. Hartree atomic units.

Nothing is read on trust. The table must have the rows its check recorded, a per-frame series
must hold every frame of the run once, the pilot must be the one the box check accepted, and a
reproduction must be another run. Where one of these fails, what depends on it is withheld.

A level of D is exceeded at a first stored sample. The sample before it is the last one inside
the level, and durations, intervals and counts are taken from that last sample: the first
failing sample is never part of a usable run.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import box
import box_dataset
import check
import diversity
import evidence
import model_budget
import readout
import repeats
import schema
import windows
from readout import not_run

# The level of D that decides adequacy (Jack, 14 December 2026) and the one reported beside it.
RULE_LEVEL, REPORTED_LEVEL = 1e-4, 1e-6
WALL_LABEL = {variant: f"±{check.VARIANTS[variant][1]:g}" for variant in check.BOX_ORDER}
# Dataset v1 as section 6 of brief.md proposes it.
TRAJECTORIES_PER_SECTOR = 1680
SPLIT_TRAJECTORIES_PER_SECTOR = {"train": 1176, "validation": 252, "sealed test": 252}
DURATIONS_AU = (16.0, 24.0, 32.0)
HISTORY, TARGETS, PAIR_TARGETS = 8, 8, 9
PATCH_POINTS = 8
REVIEW_GLOB = "scorecard-box*.json"
# Revision 1 of the report, which committed the SHA-256 of the residual table it read.
EARLIER_REPORT = Path(__file__).resolve().parent / "report-box"
# Times in the residual table are written to six decimals.
TIME_ATOL_AU = 1e-6


def system_key(family: str, sector: str) -> str:
    return f"{family}.{sector}"


def systems() -> list[str]:
    return [system_key(family, sector) for family in check.SENTINELS for sector in check.SECTORS]


# --------------------------------------------------------------------------------------------
# The box run and its residual rows
# --------------------------------------------------------------------------------------------

def box_stage(box_dir: Path | None) -> dict:
    """Summarise the box run and attach the measurements its accepted check stored."""
    stage = readout.stage_summary(box_dir, "box")
    if stage.get("status") != "RUN":
        return stage
    record = check.load_run(box_dir).record or {}
    stage["pilot"] = record.get("pilot")
    stage["protocol_sha256"] = record.get("protocol_sha256")
    stage["trajectories"] = record.get("trajectories", {})
    outcome, _, _ = readout.latest_check(box_dir)
    if outcome is not None:
        for key in ("pairs", "certificate", "escape", "pilot", "independent_cases",
                    "frozen_hashes", "kernels", "residuals_sha256"):
            stage["check"][key] = outcome.get(key)
    return stage


def run_times() -> np.ndarray:
    """Return the time in a.u. of every stored frame of the box run, frames 0 to K."""
    return np.round(check.expected_grid(check.BOX_REFERENCE)[1], 9)


def committed_table_hash(stage: dict) -> tuple[str | None, str | None]:
    """Return the table hash that revision 1 of the report committed for this run, and any
    reason the run cannot be matched to it.

    Revision 1 committed the SHA-256 of the residual table it read, before this revision
    existed, so it holds the table of a check that recorded none of its own. It applies to
    the run revision 1 reported: the same run ID, check ID and manifest hash. A run with that
    run ID and check ID but another manifest is not released from the hash. It is refused,
    because the manifest hash comes from a run record that nothing else binds. A run under
    another name or check has no committed hash: (None, None).
    """
    hash_path, metrics_path = EARLIER_REPORT / "residuals.sha256", EARLIER_REPORT / "metrics.json"
    if stage.get("status") != "RUN" or not hash_path.exists() or not metrics_path.exists():
        return None, None
    earlier = json.loads(metrics_path.read_text(encoding="utf-8")).get("box") or {}
    if (earlier.get("run_id") != stage.get("run_id")
            or (earlier.get("check") or {}).get("check_id") != (stage.get("check") or {}).get("check_id")):
        return None, None
    if earlier.get("manifest_sha256") != stage.get("manifest_sha256"):
        return None, (f"the run is called {stage.get('run_id')} and was checked as "
                      f"{stage['check'].get('check_id')}, like the run revision 1 of the report read, "
                      "but its record gives another manifest")
    recorded = hash_path.read_text(encoding="utf-8").split()
    return (recorded[0] if recorded else None), None


def read_table(check_dir: Path | None, checked: dict, committed_sha256: str | None = None,
               identity_problem: str | None = None) -> tuple[list[dict], dict]:
    """Read the residual table and hold it to what was recorded of it.

    The check records how many rows it wrote, in total and for each comparison, and, from the
    revision that added it, the SHA-256 of the file. `committed_sha256` is a hash of the same
    table committed earlier with a report (`committed_table_hash`). Returns the rows that can
    be used and a record of the comparison. Rows of a comparison whose count differs are
    withheld. If the file's hash differs from the check's or from the committed one, nothing
    says which rows changed and every row is withheld, and the counts are not compared. The
    same holds for `identity_problem`, a reason the run could not be matched to its committed
    hash. A table with neither hash is held to the counts alone, which cannot see a changed
    value, and the record says so. `hashes` lists each hash on record and whether the file
    has it. `counts_compared` says whether the row counts were reached.
    """
    record = {"status": "NOT RUN", "problems": [], "withheld": [], "rows_read": 0,
              "rows_recorded": checked.get("residual_rows"), "sha256": None,
              "sha256_recorded": checked.get("residuals_sha256"),
              "sha256_committed": committed_sha256, "hashes": [], "counts_compared": False}
    if check_dir is None or checked.get("status") != "RUN":
        record["reason"] = "the run has no check with a residual table"
        return [], record
    rows = readout.read_residuals(check_dir)
    record.update({"status": "READ", "rows_read": len(rows), "sha256": hashlib.sha256(
        (check_dir / "residuals.csv").read_bytes()).hexdigest()})
    for holder, name, held in (
            ("the check", "the check hashed", record["sha256_recorded"]),
            ("revision 1 of the report", "revision 1 of the report committed the hash of",
             committed_sha256)):
        if held is not None:
            record["hashes"].append({"held_by": holder, "equal": record["sha256"] == held})
            if record["sha256"] != held:
                record["problems"].append(f"the table is not the file {name}")
    if identity_problem is not None:
        record["problems"].append(identity_problem)
    if record["problems"]:
        record["withheld"] = "all"
        return [], record
    record["counts_compared"] = True
    found = Counter(row["comparison_id"] for row in rows)
    expected = {entry["id"]: entry["rows"] + len(entry["missing"]) for entry in checked["checks"]}
    for name in sorted(set(found) | set(expected)):
        if found.get(name, 0) != expected.get(name, 0):
            record["problems"].append(f"{name} has {found.get(name, 0):,} rows where the check "
                                      f"recorded {expected.get(name, 0):,}")
            record["withheld"].append(name)
    if len(rows) != record["rows_recorded"] and not record["problems"]:
        record["problems"].append(f"the table has {len(rows):,} rows where the check recorded "
                                  f"{record['rows_recorded']:,}")
        record["withheld"] = "all"
        return [], record
    return [row for row in rows if row["comparison_id"] not in record["withheld"]], record


def series_problem(series: dict, t_au: np.ndarray) -> str | None:
    """Say why a per-frame series is not the whole series of a run, or None when it is.

    Whole means one finite value for each of the frames 0 to K, each frame once, at the time
    the run's grid gives it. Anything less cannot support a statement about the whole run,
    and a first crossing read from it would be an index into the wrong frames.
    """
    steps, frames = series["step"], np.arange(t_au.size)
    if steps.size != frames.size or not np.array_equal(steps, frames):
        parts = []
        absent = np.setdiff1d(frames, steps)
        repeated = np.unique(steps[1:][np.diff(steps) == 0])
        outside = np.setdiff1d(steps, frames)
        if absent.size:
            parts.append(f"{absent.size} of {frames.size} frames absent, the first is frame {absent[0]}")
        if repeated.size:
            parts.append(f"frame {repeated[0]} is given more than once")
        if outside.size:
            parts.append(f"frame {outside[0]} is not a frame of the run")
        return "; ".join(parts)
    late = np.flatnonzero(~(np.abs(series["time_au"] - t_au) <= TIME_ATOL_AU))
    if late.size:
        return (f"frame {late[0]} carries the time {series['time_au'][late[0]]:g} a.u. where the "
                f"run has {t_au[late[0]]:g}")
    unmeasured = np.flatnonzero(~np.isfinite(series["value"]))
    if unmeasured.size:
        return f"frame {unmeasured[0]} holds no finite value"
    return None


def whole_series(rows: list[dict], comparison_id: str, t_au: np.ndarray) -> tuple[dict, dict]:
    """Return the per-frame series of one check that are whole, and why the others are not.

    Both are keyed (family, sector, grid label). A series is in exactly one of the two.
    """
    whole, broken = {}, {}
    for key, series in distance_series(rows, comparison_id).items():
        problem = series_problem(series, t_au)
        if problem is None:
            whole[key] = series
        else:
            broken[key] = problem
    return whole, broken


def distance_series(rows: list[dict], comparison_id: str = "box.distance") -> dict[tuple, dict]:
    """Return every per-frame series of one check from the residual rows, as stored.

    Keys are (family, sector, grid label). Each value holds `step`, `time_au` and `value` as
    arrays ordered by frame. A frame given twice appears twice and an absent frame is absent:
    `whole_series` decides what may be used.
    """
    collected: dict[tuple, list] = {}
    for row in rows:
        if row["comparison_id"] != comparison_id or row["status"] == "MISSING" or row["step"] == "":
            continue
        collected.setdefault((row["family"], row["sector"], row["grid"]), []).append(
            (int(row["step"]), float(row["time_au"]), float(row["measured"])))
    series = {}
    for key, values in collected.items():
        values.sort()
        steps, times, measured = zip(*values)
        series[key] = {"step": np.array(steps), "time_au": np.array(times), "value": np.array(measured)}
    return series


def scalar_rows(rows: list[dict], comparison_id: str) -> dict[tuple, float | None]:
    """Return the single values of one check, keyed like `distance_series`. NaN becomes None."""
    found = {}
    for row in rows:
        if row["comparison_id"] == comparison_id and row["status"] != "MISSING":
            value = float(row["measured"])
            found[row["family"], row["sector"], row["grid"]] = value if np.isfinite(value) else None
    return found


def pair_label(small: str, large: str) -> str:
    return f"{small}|{large}"


def crossing(series: dict | None, level: float) -> dict:
    """Return the first stored sample of one distance series above a level.

    `step` is the stored frame number of that sample, not its place in the array.
    """
    if series is None:
        return not_run("this pair was not measured")
    index, time_au = box.first_crossing(series["value"], series["time_au"], level)
    return {"status": "MEASURED", "step": None if index is None else int(series["step"][index]),
            "time_au": time_au}


def pair_tables(stage: dict, distances: dict[tuple, dict], ratios: dict[tuple, float | None],
                broken: dict[tuple, str] | None = None) -> dict:
    """Return, for every pair of boxes, the measurements of each system and their extremes.

    Distances, their maxima and first crossings come from the residual rows. The pointwise
    difference, the first-moment difference and the outside mass come from the check outcome.
    `distances` holds whole series only. A system whose series is in `broken` is listed under
    `incomplete` with the reason, a system with no series under `missing`, and either leaves
    the pair incomplete.
    """
    stored = (stage.get("check") or {}).get("pairs") or {}
    broken = broken or {}
    tables = {}
    for small, large in check.BOX_PAIRS:
        label = pair_label(small, large)
        per_system, missing, incomplete = {}, [], {}
        for family in check.SENTINELS:
            for sector in check.SECTORS:
                key = system_key(family, sector)
                series = distances.get((family, sector, label))
                if (family, sector, label) in broken:
                    incomplete[key] = broken[family, sector, label]
                    continue
                if series is None:
                    missing.append(key)
                    continue
                extra = (stored.get(key) or {}).get(label) or {}
                worst = int(series["value"].argmax())
                per_system[key] = {
                    "max_d": float(series["value"][worst]),
                    "time_of_max_au": float(series["time_au"][worst]),
                    "final_d": float(series["value"][-1]),
                    "crossing": {check.level_key(level): crossing(series, level)
                                 for level in box.LEVELS},
                    "bracket_au": {check.level_key(level): [
                        crossing(series, (1 - box.CERTIFICATE_MARGIN) * level)["time_au"],
                        crossing(series, (1 + box.CERTIFICATE_MARGIN) * level)["time_au"]]
                        for level in box.LEVELS},
                    "response_ratio": ratios.get((family, sector, label)),
                    "first_departure_au": (crossing(series, box.EARLY_LEVEL) or {}).get("time_au"),
                    "undriven_max_d": extra.get("undriven_max_d"),
                    "largest_pointwise": extra.get("largest_pointwise"),
                    "max_first_moment_difference_bohr": extra.get("max_first_moment_difference_bohr"),
                    "max_outside_mass": extra.get("max_outside_mass"),
                }
        tables[label] = {"small": small, "large": large, "systems": per_system, "missing": missing,
                         "incomplete": incomplete, "complete": not missing and not incomplete,
                         "extremes": pair_extremes(per_system)}
    return tables


def unmeasured(table: dict) -> str:
    """Name the systems a pair is not measured for at every frame, with the reasons."""
    parts = list(table.get("missing") or [])
    parts += [f"{key} ({reason})" for key, reason in (table.get("incomplete") or {}).items()]
    return ", ".join(parts)


def pair_extremes(per_system: dict) -> dict:
    """Return the worst case of each measure over the systems of one pair."""
    if not per_system:
        return {}

    def largest(name: str) -> dict | None:
        held = {key: entry[name] for key, entry in per_system.items() if entry.get(name) is not None}
        if not held:
            return None
        key = max(held, key=held.get)
        return {"system": key, "value": held[key]}

    extremes = {name: largest(name) for name in (
        "max_d", "response_ratio", "max_first_moment_difference_bohr", "max_outside_mass",
        "undriven_max_d")}
    extremes["max_d"]["time_au"] = per_system[extremes["max_d"]["system"]]["time_of_max_au"]
    pointwise = {key: entry["largest_pointwise"] for key, entry in per_system.items()
                 if entry.get("largest_pointwise")}
    if pointwise:
        key = max(pointwise, key=lambda k: pointwise[k]["value_per_bohr"])
        extremes["largest_pointwise"] = {"system": key, **pointwise[key]}
    departures = {key: entry["first_departure_au"] for key, entry in per_system.items()
                  if entry["first_departure_au"] is not None}
    extremes["first_departure"] = None if not departures else {
        "system": min(departures, key=departures.get), "time_au": min(departures.values())}
    for level in box.LEVELS:
        name = check.level_key(level)
        steps = {key: entry["crossing"][name]["step"] for key, entry in per_system.items()}
        crossed = {key: step for key, step in steps.items() if step is not None}

        def found(key: str) -> dict:
            return {"system": key, "step": crossed[key],
                    "time_au": per_system[key]["crossing"][name]["time_au"]}

        extremes[f"crossing_{name}"] = {
            "earliest": None if not crossed else found(min(crossed, key=crossed.get)),
            "latest": None if not crossed else found(max(crossed, key=crossed.get)),
            "not_crossed": sorted(key for key, step in steps.items() if step is None),
        }
    return extremes


# --------------------------------------------------------------------------------------------
# The reference certificate and the adequacy rule (section 5 of the protocol)
# --------------------------------------------------------------------------------------------

def certificate(bounds: dict[tuple, dict], broken: dict[tuple, str] | None = None) -> dict:
    """Return, for each candidate, through which sample the reference is certified at each level.

    `bounds` holds the certificate bound of every system at every frame, as whole series read
    from the residual rows (`whole_series(rows, "box.certificate", t_au)`): twice the distance
    between the reference and the certifier, restricted to the candidate's grid, plus the
    protocol's allowance for the certifier. The reference is certified for a candidate at a
    level while the bound is at most a tenth of the level. The lapse is the first sample at
    which it is not, the earliest over the six systems, and the reference is certified through
    the sample before it. A system with no series, or with a series that is not whole, leaves
    that candidate's certificate NOT RUN, since an unmeasured reference certifies nothing.
    """
    broken = broken or {}
    result = {}
    for candidate in check.BOX_CANDIDATES:
        label = f"{check.BOX_REFERENCE}|{check.BOX_CERTIFIER}@{candidate}"
        held = {key: bounds.get((*key.split("."), label)) for key in systems()}
        absent = [key if (*key.split("."), label) not in broken
                  else f"{key} ({broken[(*key.split('.'), label)]})"
                  for key, series in held.items() if series is None]
        if absent:
            result[candidate] = not_run("the certificate was not measured at every frame for "
                                        + ", ".join(absent))
            continue
        largest = {key: float(series["value"].max()) for key, series in held.items()}
        worst = max(largest, key=largest.get)
        levels = {}
        for level in box.LEVELS:
            lapses = {key: crossing(series, box.CERTIFICATE_MARGIN * level)
                      for key, series in held.items()}
            lapsed = {key: found["step"] for key, found in lapses.items() if found["step"] is not None}
            first = min(lapsed, key=lapsed.get) if lapsed else None
            series = held[first] if first else next(iter(held.values()))
            through = lapsed[first] - 1 if first else int(series["step"][-1])
            levels[check.level_key(level)] = {
                "certified_throughout": not lapsed,
                "lapses_at_step": lapsed[first] if first else None,
                "lapses_at_au": lapses[first]["time_au"] if first else None,
                "last_certified_step": through if through >= 0 else None,
                "certified_through_au": float(series["time_au"][through]) if through >= 0 else None,
                "limiting_system": first,
                "by_system": {key: found["time_au"] for key, found in lapses.items()}}
        result[candidate] = {
            "status": "MEASURED", "levels": levels,
            "largest_bound": {"system": worst, "value": largest[worst], "time_au": float(
                held[worst]["time_au"][int(held[worst]["value"].argmax())])}}
    measured = [c for c in check.BOX_CANDIDATES if result[c].get("status") == "MEASURED"]
    if not measured:
        return not_run("; ".join(sorted({entry["reason"] for entry in result.values()})))
    return {"status": "MEASURED" if len(measured) == len(check.BOX_CANDIDATES) else "PARTIAL",
            "margin": box.CERTIFICATE_MARGIN, "candidates": result}


def certifier_support(stage: dict) -> dict:
    """Return what supports taking the certifier itself as free of its own walls.

    Two things, both from the check outcome. The time before which the certifier's walls
    cannot be felt inside each candidate, at the lattice's largest speed. And the probe: the
    mass far out in the certifier at a time before anything has come back, with the bound on
    D that it implies once it has. The largest over the six systems is reported. The edge
    population and the flux check are recorded beside them and certify nothing.
    """
    measured = (stage.get("check") or {}).get("certificate") or {}
    escape = (stage.get("check") or {}).get("escape") or {}
    held = {key: measured[key] for key in systems() if (measured.get(key) or {}).get("probe")}
    if len(held) != len(systems()):
        return not_run("the certifier run was not measured for every system")
    bounds = {key: entry["probe"]["bound"] for key, entry in held.items()}
    worst = max(bounds, key=bounds.get)
    probe = held[worst]["probe"]
    first = next(iter(held.values()))
    edges = {key: (escape.get(key) or {}).get("certifier", {}).get("edge_population") for key in systems()}
    edges = {key: value for key, value in edges.items() if value is not None}
    return {
        "status": "MEASURED", "wall_bohr": check.VARIANTS[check.BOX_CERTIFIER][1],
        "walls_felt_from_au": {candidate: first["candidates"][candidate]["certifier_walls_felt_from_au"]
                               for candidate in check.BOX_CANDIDATES},
        "probe": {"system": worst, "time_au": probe["time_au"], "from_bohr": probe["from_bohr"],
                  "mass": probe["mass"], "bound": probe["bound"]},
        "probe_by_system": {key: entry["probe"]["bound"] for key, entry in held.items()},
        "largest_edge_population": None if not edges else {
            "system": max(edges, key=edges.get), "value": max(edges.values())},
        "largest_flux_continuity_error": max(
            ((escape.get(key) or {}).get("flux_continuity") or {}).get("max_abs_error") or 0.0
            for key in systems()),
        "largest_reference_edge_population": max(
            (escape.get(key) or {}).get("reference_edge_population") or 0.0 for key in systems()),
    }


def adequacy(tables: dict, certified: dict, t_au: np.ndarray) -> dict:
    """Apply the adequacy rule to each candidate box at each level.

    `t_au` is the time of every stored sample of the run. For each candidate and level three
    samples are kept apart, each with its frame number and its time:

    first_excluded   the first sample that cannot be used. It is the earliest sample, over the
                     six systems, at which the distance to the reference is above the level
                     (`excluded_by` is "crossing"), or the first sample at which the reference
                     is no longer certified, when that comes first or in the same frame
                     ("lapse"). None when neither happens in the run.
    last_adequate    the sample before it, or the final sample of the run. The box is adequate
                     through this sample, and durations, intervals and counts are taken from
                     it. None when the first sample of the run is already excluded.
    departure_seen   the earliest sample above the level, wherever it falls.

    The status says which case holds:

    CROSSED         the distance exceeds the level inside the certified span
    NOT CROSSED     it never does, and the reference is certified throughout
    UNCERTIFIED     the certificate lapses first, or in the very frame of the departure.
                    Nothing is established from the lapse on.

    A CROSSED entry carries a bracket for the first sample above the level. The certificate
    holds each system's distance to within a tenth of the level, so each system's true
    crossing lies between the first times its distance passes 0.9 and 1.1 of the level. The
    earliest crossing over the systems then lies between the earliest lower end and the
    earliest upper end over the systems, which need not belong to the system that crosses the
    level itself first.

    `against_certifier_au` gives the first sample above the level measured against the
    certifier box directly, as a second reading that does not pass through the reference.
    """
    if certified.get("status") == "NOT RUN":
        return not_run("the reference has no certificate: " + certified.get("reason", ""))
    t_au = np.asarray(t_au, dtype=np.float64)
    final = t_au.size - 1
    result = {}
    for candidate in check.BOX_CANDIDATES:
        table = tables[pair_label(candidate, check.BOX_REFERENCE)]
        direct = tables[pair_label(candidate, check.BOX_CERTIFIER)]
        held = certified["candidates"][candidate]
        if not table["complete"]:
            result[candidate] = not_run("not compared with the reference at every frame for "
                                        + unmeasured(table))
            continue
        if held.get("status") != "MEASURED":
            result[candidate] = not_run(held.get("reason", "the reference has no certificate"))
            continue
        by_level = {}
        for level in box.LEVELS:
            name = check.level_key(level)
            earliest = table["extremes"][f"crossing_{name}"]["earliest"]
            lapse = held["levels"][name]["lapses_at_step"]
            departs = None if earliest is None else earliest["step"]
            if lapse is not None and (departs is None or departs >= lapse):
                status, excluded, cause = "UNCERTIFIED", lapse, "lapse"
                system = held["levels"][name]["limiting_system"]
            elif departs is None:
                status, excluded, cause, system = "NOT CROSSED", None, None, None
            else:
                status, excluded, cause, system = "CROSSED", departs, "crossing", earliest["system"]
            usable = final if excluded is None else excluded - 1
            entry = {
                "status": status, "limiting_system": system, "excluded_by": cause,
                "first_excluded_step": excluded,
                "first_excluded_au": None if excluded is None else float(t_au[excluded]),
                "last_adequate_step": usable if usable >= 0 else None,
                "adequate_through_au": float(t_au[usable]) if usable >= 0 else None,
                "departure_seen_step": departs,
                "departure_seen_au": None if earliest is None else earliest["time_au"]}
            if status == "CROSSED":
                ends = [(held_system.get("bracket_au") or {}).get(name) or [None, None]
                        for held_system in (table.get("systems") or {}).values()]
                lower = [end[0] for end in ends if end[0] is not None]
                upper = [end[1] for end in ends if end[1] is not None]
                entry["bracket_au"] = [min(lower), min(upper)] if lower and upper else None
            entry["whole_run"] = status == "NOT CROSSED"
            second = (direct.get("extremes") or {}).get(f"crossing_{name}") if direct["complete"] else None
            entry["against_certifier_au"] = (
                None if second is None else
                "not crossed" if second["earliest"] is None else second["earliest"]["time_au"])
            by_level[name] = entry
        result[candidate] = {"status": "MEASURED", "wall_bohr": check.VARIANTS[candidate][1],
                             "points": check.VARIANTS[candidate][0], "levels": by_level}
    measured = [c for c in check.BOX_CANDIDATES if result[c].get("status") == "MEASURED"]
    if not measured:
        return not_run("; ".join(f"{WALL_LABEL[c]} bohr: {result[c]['reason']}"
                                 for c in check.BOX_CANDIDATES))
    rule = check.level_key(RULE_LEVEL)
    whole = [c for c in measured if result[c]["levels"][rule]["whole_run"]]
    return {"status": "MEASURED" if len(measured) == len(check.BOX_CANDIDATES) else "PARTIAL",
            "rule_level": RULE_LEVEL, "run_end_au": float(t_au[-1]), "final_step": final,
            "candidates": result, "smallest_adequate_for_whole_run": whole[0] if whole else None}


def finite_box_agreement(box_dir: Path | None, measured: dict[tuple, dict]) -> dict:
    """Return how far the reference and the certifier agree inside each candidate's grid.

    Read here from the stored densities of the two runs under B+: the restricted distance
    dx sum_a |n_R - n_C| / (2 N) over the grid of candidate a at every frame, its largest
    value and when, its value at the end, and the first sample above each level. This is the
    measured agreement of two finite boxes on those points. It is not a bound on the error of
    either against an unbounded domain.

    The archives and the table are also held to each other: twice that distance plus the
    number slack is the stored `box.certificate.measured` series (`measured`, whole series
    only), and the largest difference between the two is returned.
    """
    if box_dir is None or not box_dir.exists():
        return not_run("no box run directory was given")
    run = check.load_run(box_dir)
    grids = {variant: check.expected_grid(variant)[0] for variant in check.BOX_ORDER}
    dx_bohr = grids[check.BOX_REFERENCE][1] - grids[check.BOX_REFERENCE][0]
    windows_, differences, absent = {c: {} for c in check.BOX_CANDIDATES}, [], []
    for family in check.SENTINELS:
        for sector in check.SECTORS:
            key = system_key(family, sector)
            reference = run.trajectory(check.tid(family, sector, check.BOX_REFERENCE, "B+"))
            certifier = run.trajectory(check.tid(family, sector, check.BOX_CERTIFIER, "B+"))
            if reference is None or certifier is None:
                absent.append(key)
                continue
            n_electrons = schema.N_ELECTRONS[sector]
            slack = np.abs(dx_bohr * (reference["n"].sum(axis=1) - certifier["n"].sum(axis=1))) / (
                2 * n_electrons)
            for candidate in check.BOX_CANDIDATES:
                d = box.restricted_distance(
                    reference["n"], certifier["n"],
                    box.padding(grids[candidate], grids[check.BOX_REFERENCE]),
                    box.padding(grids[candidate], grids[check.BOX_CERTIFIER]), dx_bohr, n_electrons)
                worst = int(d.argmax())
                windows_[candidate][key] = {
                    "max": float(d[worst]), "time_of_max_au": float(reference["t"][worst]),
                    "final": float(d[-1]),
                    "first_above_au": {check.level_key(level): box.first_crossing(
                        d, reference["t"], level)[1] for level in box.LEVELS}}
                stored = measured.get((family, sector, f"{check.BOX_REFERENCE}|"
                                       f"{check.BOX_CERTIFIER}@{candidate}"))
                if stored is not None and stored["value"].shape == d.shape:
                    differences.append(float(np.abs(stored["value"] - (2 * d + slack)).max()))
    if absent:
        return not_run("the reference or the certifier run is not stored for " + ", ".join(absent))
    result = {}
    for candidate, held in windows_.items():
        worst = max(held, key=lambda key: held[key]["max"])
        above = {}
        for level in box.LEVELS:
            name = check.level_key(level)
            times = {key: entry["first_above_au"][name] for key, entry in held.items()
                     if entry["first_above_au"][name] is not None}
            above[name] = None if not times else {"system": min(times, key=times.get),
                                                  "time_au": min(times.values())}
        result[candidate] = {
            "points": check.VARIANTS[candidate][0], "wall_bohr": check.VARIANTS[candidate][1],
            "largest": {"system": worst, "value": held[worst]["max"],
                        "time_au": held[worst]["time_of_max_au"]},
            "first_above": above, "by_system": held}
    return {"status": "MEASURED", "windows": result, "source": "stored densities of the box run",
            "largest_difference_from_table": max(differences) if differences else None,
            "series_compared_with_table": len(differences)}


def speed_limit_radius(probe_time_au: float) -> float:
    """Return the radius beyond which the certifier's mass at the probe time can still return.

    From the lattice's largest speed alone, 1 / dx: to be back inside the largest candidate by
    the end of the run, a wave moving outward at the probe time must already be at least this
    far out, since it has to reach the certifier's wall and come back. No assumption is made
    about when it was emitted. In bohr.
    """
    n_points, wall_bohr, dt_au, n_intervals = check.VARIANTS[check.BOX_CERTIFIER]
    dx_bohr = 2 * wall_bohr / (n_points + 1)
    reach_bohr = (n_intervals * dt_au - probe_time_au) / dx_bohr
    return 2 * wall_bohr - check.VARIANTS[check.BOX_CANDIDATES[-1]][1] - reach_bohr


def probe_sensitivity(box_dir: Path | None, stage: dict, measured: dict[tuple, dict],
                      broken: dict[tuple, str], tables: dict, certified_by_protocol: dict,
                      protocol: dict, t_au: np.ndarray) -> dict:
    """Return what the certificate and the adequacy become with a more cautious probe.

    The protocol bounds what the certifier's own walls can send back by the mass it holds
    beyond a radius at the probe time, and its radius assumes emission when the pulse starts.
    Here the radius is the one the speed limit alone gives (`speed_limit_radius`), the mass
    beyond it is read from the stored certifier densities, and the certificate and the
    adequacy rule are applied again with that allowance in place of the protocol's.
    `certified_by_protocol` and `protocol` are the certificate and the adequacy as the
    protocol gives them, for comparison. A sensitivity test: it replaces nothing in the
    protocol's result.
    """
    if box_dir is None or not box_dir.exists():
        return not_run("no box run directory was given")
    stored = (stage.get("check") or {}).get("certificate") or {}
    if any(not (stored.get(key) or {}).get("probe") for key in systems()):
        return not_run("the check measured no probe for every system")
    run = check.load_run(box_dir)
    x_bohr = check.expected_grid(check.BOX_CERTIFIER)[0]
    first = stored[systems()[0]]
    radius_bohr = speed_limit_radius(first["probe"]["time_au"])
    bounds, probes = {}, {}
    for family in check.SENTINELS:
        for sector in check.SECTORS:
            key = system_key(family, sector)
            certifier = run.trajectory(check.tid(family, sector, check.BOX_CERTIFIER, "B+"))
            if certifier is None:
                return not_run(f"the certifier run is not stored for {key}")
            frame = stored[key]["probe"]["step"]
            mass = float(box.mass_beyond(certifier["n"][frame: frame + 1], x_bohr, radius_bohr)[0])
            probes[key] = {"mass": mass, "bound": box.return_bound(mass, schema.N_ELECTRONS[sector])}
            for candidate in check.BOX_CANDIDATES:
                label = f"{check.BOX_REFERENCE}|{check.BOX_CERTIFIER}@{candidate}"
                series = measured.get((family, sector, label))
                if series is None:
                    continue
                felt_from = stored[key]["candidates"][candidate]["certifier_walls_felt_from_au"]
                bounds[family, sector, label] = {
                    **series, "value": series["value"] + np.where(
                        series["time_au"] >= felt_from, probes[key]["bound"], 0.0)}
    certified = certificate(bounds, broken)
    again = adequacy(tables, certified, t_au)
    if again.get("status") == "NOT RUN" or protocol.get("status") == "NOT RUN":
        return not_run("the certificate could not be applied again: "
                       + (again.get("reason") or protocol.get("reason") or ""))
    changes = []
    for candidate in check.BOX_CANDIDATES:
        for level in box.LEVELS:
            name = check.level_key(level)
            held = [(result["candidates"][candidate].get("levels") or {}).get(name)
                    for result in (protocol, again)]
            if None in held:
                continue
            lapses = [(source["candidates"][candidate].get("levels") or {}).get(name, {}).get("lapses_at_au")
                      for source in (certified_by_protocol, certified)]
            changes.append({
                "candidate": candidate, "level": name,
                "lapse_au": {"protocol": lapses[0], "sensitivity": lapses[1]},
                "last_adequate_step": {"protocol": held[0]["last_adequate_step"],
                                       "sensitivity": held[1]["last_adequate_step"]},
                "status": {"protocol": held[0]["status"], "sensitivity": held[1]["status"]}})
    worst = max(probes, key=lambda key: probes[key]["bound"])
    recorded = max(systems(), key=lambda key: stored[key]["probe"]["bound"])
    return {
        "status": "MEASURED", "radius_bohr": radius_bohr, "probe_time_au": first["probe"]["time_au"],
        "protocol_radius_bohr": abs(first["probe"]["from_bohr"]),
        "probe": {"system": worst, **probes[worst]},
        "protocol_probe": {"system": recorded, "mass": stored[recorded]["probe"]["mass"],
                           "bound": stored[recorded]["probe"]["bound"]},
        "changes": changes,
        "lapses_moved": [c for c in changes if c["lapse_au"]["protocol"] != c["lapse_au"]["sensitivity"]],
        "adequacy_unchanged": all(
            c["last_adequate_step"]["protocol"] == c["last_adequate_step"]["sensitivity"]
            and c["status"]["protocol"] == c["status"]["sensitivity"] for c in changes)}


# --------------------------------------------------------------------------------------------
# What leaves, what it costs
# --------------------------------------------------------------------------------------------

def escape_summary(stage: dict) -> dict:
    """Return, for the wall of each candidate and of the reference, the mass that passes it.

    Measured in the certifier run: the largest escaped mass over the systems, the earliest
    arrival of each mass level, and the front speed between neighbouring walls that those
    arrivals imply.
    """
    measured = (stage.get("check") or {}).get("escape") or {}
    held = [key for key in systems() if (measured.get(key) or {}).get("walls")]
    if not held:
        return not_run("the certifier run was not measured")
    order = check.BOX_CANDIDATES + (check.BOX_REFERENCE,)
    walls = {}
    for inner in order:
        masses = {key: measured[key]["walls"][inner]["max_mass"] for key in held}
        worst = max(masses, key=masses.get)
        arrivals = {}
        for level in check.BOX_MASS_LEVELS:
            name = check.level_key(level)
            times = {key: measured[key]["walls"][inner]["arrival_time_au"][name] for key in held}
            arrived = {key: time for key, time in times.items() if time is not None}
            arrivals[name] = None if not arrived else {"system": min(arrived, key=arrived.get),
                                                       "time_au": min(arrived.values())}
        walls[inner] = {"wall_bohr": check.VARIANTS[inner][1],
                        "largest_mass": {"system": worst, "value": masses[worst]},
                        "by_system": masses, "earliest_arrival": arrivals}
    speeds = {}
    for level in check.BOX_MASS_LEVELS:
        name = check.level_key(level)
        segments = []
        for inner, outer in zip(order, order[1:]):
            first, second = walls[inner]["earliest_arrival"][name], walls[outer]["earliest_arrival"][name]
            if first and second and second["time_au"] > first["time_au"]:
                segments.append({"from_bohr": walls[inner]["wall_bohr"], "to_bohr": walls[outer]["wall_bohr"],
                                 "speed_bohr_per_au": (walls[outer]["wall_bohr"] - walls[inner]["wall_bohr"])
                                 / (second["time_au"] - first["time_au"])})
        speeds[name] = segments
    return {"status": "MEASURED" if len(held) == len(systems()) else "PARTIAL", "walls": walls,
            "front_speed": speeds, "systems": held}


def pilot_edges(pilot_dir: Path | None) -> dict:
    """Return the largest population next to the nominal walls for each pilot drive.

    Over the 168 nominal pilot trajectories, the largest population within one bohr of either
    wall at any time, by drive and sector. It shows whether B+, the only driven case of the
    box study, is the most demanding drive in the pilot.
    """
    if pilot_dir is None or not pilot_dir.exists():
        return not_run("no pilot run directory was given")
    run = check.load_run(pilot_dir)
    table, wall = check.pilot_table(), check.VARIANTS["nom"][1]
    by_drive: dict[str, dict] = {}
    for sector in check.SECTORS:
        for drive in check.PILOT_DRIVES:
            values = {}
            for family in table:
                stored = run.trajectory(check.tid(family, sector, "nom", drive))
                if stored is not None:
                    values[family] = max(check.edge_population(stored["n"], stored["x"], wall))
            if values:
                worst = max(values, key=values.get)
                by_drive.setdefault(sector, {})[drive] = {
                    "largest": values[worst], "family": worst,
                    "median": float(np.median(list(values.values()))), "families": len(values)}
    if not by_drive:
        return not_run("the pilot holds no nominal trajectory")
    ranking = {sector: sorted(drives, key=lambda d: -drives[d]["largest"])
               for sector, drives in by_drive.items()}
    return {"status": "MEASURED", "by_drive": by_drive, "ranking": ranking,
            "sentinels": list(check.SENTINELS)}


def costs(stage: dict, pilot_dir: Path | None) -> dict:
    """Return the measured cost per trajectory of each box, and the projection to Dataset v1.

    Wall time, CPU time and bytes are means over the stored trajectories of that box and
    sector: the pilot's for the two reused boxes, the box run's for the new ones. The
    projection assumes cost in proportion to the number of intervals, one process and the
    trajectory counts of section 6 of the brief. It is an estimate and is labelled so.
    """
    records = {}
    if pilot_dir is not None and pilot_dir.exists():
        records.update((check.load_run(pilot_dir).record or {}).get("trajectories", {}))
    records.update(stage.get("trajectories") or {})
    boxes = {}
    for variant in check.BOX_ORDER:
        per_sector = {}
        for sector in check.SECTORS:
            held = [entry for key, entry in records.items()
                    if schema.parse_trajectory_id(key)[1:3] == (sector, variant) and "wall_s" in entry]
            if held:
                per_sector[sector] = {
                    "trajectories": len(held),
                    "wall_s": float(np.mean([e["wall_s"] for e in held])),
                    "cpu_s": float(np.mean([e["cpu_s"] for e in held])),
                    "bytes": float(np.mean([e["n_bytes"] for e in held]))}
        if len(per_sector) == len(check.SECTORS):
            boxes[variant] = {"points": check.VARIANTS[variant][0],
                              "wall_bohr": check.VARIANTS[variant][1], "sectors": per_sector}
    if not boxes:
        return not_run("no run record holds a timing")
    full_au = check.VARIANTS["nom"][2] * check.VARIANTS["nom"][3]
    projection = {}
    for variant in check.BOX_CANDIDATES:
        if variant not in boxes:
            continue
        wall_s = sum(boxes[variant]["sectors"][s]["wall_s"] for s in check.SECTORS)
        n_bytes = sum(boxes[variant]["sectors"][s]["bytes"] for s in check.SECTORS)
        projection[variant] = {
            f"{duration:g}": {"wall_hours": TRAJECTORIES_PER_SECTOR * wall_s * duration / full_au / 3600,
                              "disk_gib": TRAJECTORIES_PER_SECTOR * n_bytes * duration / full_au / 2**30}
            for duration in DURATIONS_AU}
    # The reference box as a production box: simulated whole, stored whole or as its central
    # block on the nominal grid, which is the size of a nominal archive.
    wide_simulation = None
    if check.BOX_REFERENCE in boxes and "nom" in boxes:
        held = boxes[check.BOX_REFERENCE]["sectors"]
        wide_simulation = {
            "box": check.BOX_REFERENCE,
            "wall_hours": TRAJECTORIES_PER_SECTOR * sum(held[s]["wall_s"] for s in check.SECTORS) / 3600,
            "disk_gib_whole": TRAJECTORIES_PER_SECTOR * sum(held[s]["bytes"] for s in check.SECTORS) / 2**30,
            "disk_gib_central_block": TRAJECTORIES_PER_SECTOR * sum(
                boxes["nom"]["sectors"][s]["bytes"] for s in check.SECTORS) / 2**30}
    return {"status": "ESTIMATE", "boxes": boxes, "projection": projection,
            "wide_simulation": wide_simulation,
            "basis": "mean measured cost per trajectory, one process, cost in proportion to the "
                     "number of intervals, 1,680 trajectories per sector",
            "peak_rss_mib": (stage.get("resources") or {}).get("peak_rss_mib")}


def window_counts() -> dict:
    """Return the number of training starts per trajectory and per split, by duration.

    A start k has eight input frames, padded before frame 0, and needs eight later frames, or
    nine for a full pair of passes. Counts come from `windows.valid_intervals`, the function
    the training side will use, at stride one with a stationary start.
    """
    dt_au = check.VARIANTS["nom"][2]
    counts = {}
    for duration in DURATIONS_AU:
        intervals = int(round(duration / dt_au))
        per_trajectory = {
            "eight_targets": len(windows.valid_intervals(intervals, HISTORY, TARGETS)),
            "nine_targets": len(windows.valid_intervals(intervals, HISTORY, PAIR_TARGETS)),
            "padded": HISTORY - 1}
        counts[f"{duration:g}"] = {
            "intervals": intervals, "per_trajectory": per_trajectory,
            "per_split_and_sector": {split: {name: number * value
                                             for name, value in per_trajectory.items()}
                                     for split, number in SPLIT_TRAJECTORIES_PER_SECTOR.items()}}
    return counts


def tokens() -> dict:
    """Return patches per frame and tokens per eight-frame window for each candidate box."""
    result = {}
    for variant in check.BOX_CANDIDATES:
        points = check.VARIANTS[variant][0]
        result[variant] = {"points": points, "divides_into_patches": points % PATCH_POINTS == 0,
                           "patches_per_frame": points // PATCH_POINTS,
                           "tokens_per_window": HISTORY * (points // PATCH_POINTS)}
    return result


# --------------------------------------------------------------------------------------------
# The pilot as a sample of the proposed dataset
# --------------------------------------------------------------------------------------------

def pilot_trajectories(pilot_dir: Path | None) -> dict[str, dict]:
    """Load the 168 nominal pilot trajectories, keyed by trajectory ID. Reduced arrays only."""
    if pilot_dir is None or not pilot_dir.exists():
        return {}
    run, loaded = check.load_run(pilot_dir), {}
    for family in check.pilot_table():
        for sector in check.SECTORS:
            for drive in check.PILOT_DRIVES:
                trajectory_id = check.tid(family, sector, "nom", drive)
                stored = run.trajectory(trajectory_id)
                if stored is not None:
                    loaded[trajectory_id] = {**stored, "family_id": family, "sector": sector,
                                             "drive_id": drive}
    return loaded


def design_points(trajectories: dict[str, dict]) -> dict:
    """Return two numbers about the training examples that bear on the design of the loss.

    `driven_share` is the share of eight-target starts whose input window holds a nonzero
    drive row, from `windows.census`. `change_rms` is the root mean square of the target
    change n[k + h] - n[k] for h = 1 and h = 8, pooled over every start of every trajectory of
    a sector, with their ratio. An unscaled squared error weights a horizon by the square of
    its scale.
    """
    driven = starts = 0
    sums = {sector: {1: 0.0, TARGETS: 0.0, "count": 0} for sector in check.SECTORS}
    for trajectory in trajectories.values():
        counted = windows.census(trajectory["u"], HISTORY, TARGETS)
        driven, starts = driven + counted["driven"], starts + counted["windows"]
        n, last = trajectory["n"], counted["windows"]
        held = sums[trajectory["sector"]]
        for horizon in (1, TARGETS):
            held[horizon] += float(np.square(n[horizon: horizon + last] - n[:last]).sum())
        held["count"] += last * n.shape[1]
    change = {}
    for sector, held in sums.items():
        if held["count"]:
            first, eighth = (float(np.sqrt(held[h] / held["count"])) for h in (1, TARGETS))
            change[sector] = {"first": first, "eighth": eighth,
                              "ratio": eighth / first if first else None}
    return {"driven_share": driven / starts if starts else None, "starts": starts,
            "change_rms": change}


def dataset_assessment(pilot_dir: Path | None) -> dict:
    """Run the workers' measures of repetition and diversity on the nominal pilot trajectories."""
    trajectories = pilot_trajectories(pilot_dir)
    if not trajectories:
        reason = not_run("the pilot holds no nominal trajectory to assess")
        return {"repeats": reason, "diversity": reason, "trajectories": 0, "design": reason}
    class_of = {family: row["class"] for family, row in check.pilot_table().items()}
    eight = repeats.summarise(trajectories, class_of=class_of, n_targets=TARGETS)
    nine = repeats.summarise(trajectories, class_of=class_of, n_targets=PAIR_TARGETS)
    measured = diversity.summarise(trajectories, class_of=class_of)
    return {"trajectories": len(trajectories),
            "design": {"status": "MEASURED", **design_points(trajectories)},
            "repeats": {"status": "MEASURED", **box_dataset.repeats_view(eight, nine)},
            "diversity": {"status": "MEASURED", **box_dataset.diversity_view(measured)}}


# --------------------------------------------------------------------------------------------
# Reproduction, review and the verdict
# --------------------------------------------------------------------------------------------

def reproduction_counts(comparison: dict, stage: dict) -> tuple[bool, str]:
    """Say whether a comparison is an agreeing, complete reproduction of the box run shown."""
    if stage.get("status") != "RUN" or comparison.get("recorded_run") != stage["run_id"]:
        return False, "compares a run that is not the box run shown here"
    if comparison.get("recorded_manifest_sha256") != stage["manifest_sha256"]:
        return False, f"compares a different run that is also called {stage['run_id']}"
    if comparison.get("stage") != "box":
        return False, f"its stage is {comparison.get('stage')!r}, not 'box'"
    if comparison.get("recorded_check_id") != (stage.get("check") or {}).get("check_id"):
        return False, f"was made against {comparison.get('recorded_check_id')}, not the check shown here"
    revisions = {comparison.get("recorded_code_sha"), comparison.get("reproduction_code_sha"),
                 stage["code_sha"]}
    if len(revisions) != 1:
        return False, (f"the repeat ran at {str(comparison.get('reproduction_code_sha'))[:7]}, the "
                       f"recorded run at {str(stage['code_sha'])[:7]}")
    repeat, repeat_manifest = comparison.get("reproduction_run"), comparison.get("reproduction_manifest_sha256")
    if not repeat or not repeat_manifest:
        return False, "does not say which run and manifest the reproduction is"
    if repeat == comparison.get("recorded_run"):
        return False, f"compares {stage['run_id']} with itself, not with another run"
    if repeat_manifest == comparison.get("recorded_manifest_sha256"):
        return False, "compares the run with a copy of itself: both sides have one manifest"
    planned = len(check.box_ids(None))
    if (comparison.get("partial") or comparison.get("family_filter")
            or comparison.get("trajectories_planned") != planned
            or comparison.get("trajectories_compared") != planned):
        return False, f"does not cover every one of the {planned} trajectories of the stage"
    worst = (comparison.get("worst") or {}).get("max_d")
    limit = comparison.get("limit")
    agrees = (bool(comparison.get("ok")) and not comparison.get("problems")
              and not comparison.get("verdict_differences")
              and worst is not None and limit is not None and worst <= limit)
    return agrees, "counts" if agrees else "the comparison failed"


def bound_pilot(pilot_dir: Path | None, stage: dict) -> dict:
    """Say whether the pilot given to the report is the pilot the box check accepted.

    The box check records the pilot it accepted: its run ID, its manifest hash and the check
    that passed it. The directory given here must hold that run with that manifest, and its
    latest check must be that same check, finished, passed and still describing the archives
    (see evidence.py). Otherwise nothing is read from the directory: BOUND is the only status
    under which the report uses the pilot's arrays. NOT RUN means no pilot could be matched,
    REFUSED that the one given is another pilot or no longer stands.
    """
    accepted = (stage.get("check") or {}).get("pilot") if stage.get("status") == "RUN" else None
    if pilot_dir is None or not pilot_dir.exists():
        return not_run("no pilot run directory was given to the report")
    if not accepted:
        return not_run("the box check accepted no pilot, so the one given cannot be matched to it")
    try:
        outcome = evidence.accepted_check(pilot_dir, "b")
    except evidence.EvidenceError as error:
        # The message begins with the directory as it was typed. Only its name is kept.
        said, typed = str(error), str(pilot_dir)
        if said.startswith(typed):
            said = pilot_dir.resolve().name + said[len(typed):]
        return {"status": "REFUSED", "owner": "Claude Code",
                "reason": f"the pilot given no longer stands: {said}"}
    found = {key: outcome.get(key) for key in ("run_id", "manifest_sha256", "check_id")}
    differing = [f"{key} is {str(found[key])[:12]} where the box check accepted {str(accepted.get(key))[:12]}"
                 for key in found if found[key] != accepted.get(key)]
    if differing:
        return {"status": "REFUSED", "owner": "Claude Code",
                "reason": "the pilot given is not the one the box check accepted: " + "; ".join(differing)}
    return {"status": "BOUND", **found}


def conditions(stage: dict, tables: dict, certified: dict, reproductions: list[dict], review: dict,
               tests: dict, table: dict, binding: dict) -> dict:
    """Evaluate what must hold before the measurements can be relied on, one condition a row.

    These are conditions on the evidence. Which box and duration to use is a separate matter
    that the adequacy rule and Jack decide. `table` is the record of `read_table` and
    `binding` that of `bound_pilot`.
    """
    checked = (stage.get("check") or {}).get("status") == "RUN"
    records = {record["id"]: record for record in (stage.get("check") or {}).get("checks", [])}

    def passed(*ids: str) -> bool | None:
        if not checked or any(name not in records for name in ids):
            return None
        return all(records[name]["status"] == "PASS" for name in ids)

    counting = [c for c in reproductions if c.get("counts")]
    made = [c for c in reproductions if c.get("recorded_run") == stage.get("run_id")]
    failed = [c for c in made if c.get("count_note") == "the comparison failed"]
    if failed:
        # A reproduction that disagrees is not outvoted by another that agrees.
        reproduced, reproduced_note = False, "a reproduction of the box run did not agree: " + ", ".join(
            str(c.get("reproduction_run")) for c in failed)
    elif counting:
        reproduced, reproduced_note = True, "a clean-clone reproduction of the box run agrees"
    else:
        reproduced = None
        reproduced_note = "; ".join(c["count_note"] for c in made) or "no reproduction of the box run was given"
    if review.get("status") == "NOT RUN":
        reviewed, reviewed_note = None, review.get("reason", "")
    elif not review.get("complete"):
        reviewed, reviewed_note = False, "the review is recorded as incomplete"
    else:
        reviewed = review.get("recommendation") == "pass"
        reviewed_note = f"the reviewer recommends: {review.get('recommendation')}"
    complete = all(pair["complete"] for pair in tables.values()) if tables else None
    reused = passed("prerequisite.pilot", "reuse.sha256")
    if reused and binding.get("status") != "BOUND":
        reused = None if binding.get("status") == "NOT RUN" else False
    intact = None if table.get("status") != "READ" else not table["problems"]
    intact_note = "; ".join(table.get("problems") or []) or table.get("reason", "")
    if intact:
        held_by = [name for name, key in (("the hash its check recorded", "sha256_recorded"),
                                          ("the hash committed with revision 1 of the report",
                                           "sha256_committed")) if table.get(key)]
        intact_note = ("row counts match, and the file has " + " and ".join(held_by) if held_by else
                       "row counts match; no hash of this table was recorded, so a changed value "
                       "would not be seen")
    certificate_note = "; ".join(
        f"{candidate}: {entry['reason']}" for candidate, entry in (certified.get("candidates") or {}).items()
        if entry.get("status") == "NOT RUN") or certified.get("reason", "")
    rows = [
        ("storage", "No state file and a clean storage audit",
         passed("storage.state_files", "storage.problems", "storage.manifest"), ""),
        ("numerical", "Every mandatory check of the box run passes",
         None if not checked else stage["check"]["verdict"] == "PASS",
         ", ".join(stage["check"]["failed_checks"]) if checked else ""),
        ("reused_evidence", "The pilot stands, it is the one the box check accepted, and every "
         "reused archive matches its manifest", reused,
         "" if binding.get("status") == "BOUND" else binding.get("reason", "")),
        ("table", "The residual table has the rows its check recorded", intact, intact_note),
        ("coverage", "Every pair of boxes is measured for all six systems at every frame", complete,
         "" if complete else "not measured: " + "; ".join(
             f"{label} for {unmeasured(pair)}" for label, pair in tables.items()
             if not pair["complete"])),
        ("reference", "The reference is compared with the certifier for every candidate and "
         "system, at every frame",
         None if certified.get("status") != "MEASURED" else True, certificate_note),
        ("reproducibility", "A clean-clone reproduction of the box run agrees", reproduced,
         reproduced_note),
        ("independent_review", "The independent review of this run and check recommends a pass",
         reviewed, reviewed_note),
        ("tests", "The test suite passes",
         None if tests.get("status") != "RUN" else tests["exit_status"] == 0, tests.get("summary", "")),
    ]
    listed = [{"id": key, "condition": text, "note": note,
               "status": "NOT RUN" if met is None else ("MET" if met else "NOT MET")}
              for key, text, met, note in rows]
    return {"conditions": listed, "all_met": all(row["status"] == "MET" for row in listed)}


def verdict(stage: dict, rule: dict) -> tuple[str, list[str]]:
    """Choose one of READY FOR REVIEW, REVISE or BLOCKED, with the reasons."""
    def named(rows: list[dict]) -> str:
        return ", ".join(row["id"] + (f" ({row['note']})" if row.get("note") else "") for row in rows)

    reasons = []
    if stage.get("status") != "RUN":
        reasons.append("the box run has not been made")
    elif stage["check"].get("status") != "RUN":
        reasons.append("the box run has no check that can be relied on: "
                       + stage["check"].get("reason", "no reason recorded"))
    missing = [row for row in rule["conditions"] if row["status"] == "NOT RUN"]
    if reasons or missing:
        return "BLOCKED", reasons + ([f"no evidence yet for: {named(missing)}"] if missing else [])
    failed = [row for row in rule["conditions"] if row["status"] == "NOT MET"]
    if failed:
        return "REVISE", [f"not met: {named(failed)}"]
    return "READY FOR REVIEW", ["every condition on the evidence is met"]


def build(box_dir: Path | None, pilot_dir: Path | None, reproduction_dirs: list[Path],
          review_path: Path | None, tests: dict) -> dict:
    """Compute everything the report shows. `tests` is the record of the test command."""
    stage = box_stage(box_dir)
    _, check_dir, _ = readout.latest_check(box_dir)
    rows, table = read_table(check_dir, stage.get("check") or {}, *committed_table_hash(stage))
    t_au = run_times()
    distances, broken = whole_series(rows, "box.distance", t_au)
    tables = pair_tables(stage, distances, scalar_rows(rows, "box.response_ratio"), broken)
    bounds, broken_bounds = whole_series(rows, "box.certificate", t_au)
    certified = certificate(bounds, broken_bounds)
    measured, broken_measured = whole_series(rows, "box.certificate.measured", t_au)
    table["series_not_whole"] = {
        f"{name} {'.'.join(key)}": reason for name, held in (
            ("box.distance", broken), ("box.certificate", broken_bounds),
            ("box.certificate.measured", broken_measured)) for key, reason in held.items()}
    rule_applied = adequacy(tables, certified, t_au)

    # The pilot is matched to the box check before anything is read from it or decided.
    binding = bound_pilot(pilot_dir, stage)
    pilot = readout.stage_summary(pilot_dir, "pilot")
    usable_pilot = pilot_dir if binding["status"] == "BOUND" else None
    unusable = None if usable_pilot is not None else not_run(
        "the pilot cannot be used: " + binding["reason"])

    reproductions = []
    for directory in reproduction_dirs:
        comparison = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
        comparison.pop("trajectories", None)
        comparison["counts"], comparison["count_note"] = reproduction_counts(comparison, stage)
        reproductions.append(comparison)
    if review_path is not None and review_path.is_dir():
        scorecards = sorted(review_path.glob(REVIEW_GLOB))
        review = not_run("no scorecard of the box study has been recorded", "claude-numerics")
        for path in reversed(scorecards):
            review = readout.load_review(path, stage)
            if review.get("status") != "NOT RUN":
                break
    else:
        review = readout.load_review(review_path, stage)

    rule = conditions(stage, tables, certified, reproductions, review, tests, table, binding)
    decided, reasons = verdict(stage, rule)
    return {
        "experiment": "E001", "title": "Box study",
        "brief_sha256": check.generator.sha256_file(check.BRIEF),
        "protocol_sha256": check.generator.sha256_file(check.PROTOCOL),
        "report_code_sha": check.generator.git("rev-parse", "HEAD"),
        "report_code_dirty": bool(check.generator.git("status", "--porcelain")),
        "author": readout.LEAD, "independent_reviewer": readout.REVIEWER,
        "verdict": decided, "verdict_reasons": reasons, "conditions": rule,
        "box": stage, "table": table,
        "pilot": {key: pilot.get(key) for key in ("status", "run_id", "code_sha", "manifest_sha256",
                                                  "reason")} | {
            "binding": binding,
            "check": {key: (pilot.get("check") or {}).get(key) for key in
                      ("status", "check_id", "verdict", "checker_code_sha", "reason")}},
        "pairs": tables, "certificate": certified, "certifier": certifier_support(stage),
        "adequacy": rule_applied,
        "agreement": finite_box_agreement(box_dir, measured),
        "sensitivity": probe_sensitivity(box_dir, stage, measured, broken_measured, tables,
                                         certified, rule_applied, t_au),
        "escape": escape_summary(stage), "pilot_edges": unusable or pilot_edges(usable_pilot),
        "reliability": {
            "independent_route": readout.worst_row(rows, ("box.independent",)) or not_run(
                "no trajectory was compared with the independent route", "claude-numerics"),
            "number_drift": readout.worst_row(rows, ("output.number",)),
            "norm_drift": readout.worst_row(rows, ("output.norm",)),
            "minimum_density": readout.worst_row(rows, ("output.min_density",), smallest=True),
            "undriven": readout.worst_row(rows, ("stationarity", "box.undriven")),
            "at_rest": readout.worst_row(rows, ("box.initial",)),
            "triangle": readout.worst_row(rows, ("box.triangle",)),
            "mass_bound": readout.worst_row(rows, ("box.mass_bound",)),
        },
        "costs": costs(stage, usable_pilot), "tokens": tokens(), "windows": window_counts(),
        "model_budget": box_dataset.budget_view(model_budget.summarise()),
        "dataset": ({"trajectories": 0, "design": unusable, "repeats": unusable, "diversity": unusable}
                    if unusable else dataset_assessment(usable_pilot)),
        "reproductions": reproductions or not_run("no clean-clone reproduction was given",
                                                  "claude-repro"),
        "review": review, "tests": tests,
        "walls": WALL_LABEL,
    }
