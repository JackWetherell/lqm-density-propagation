"""Compute everything the report of the E001 box study shows (box_protocol.md).

The numbers come from three places, in this order of preference: the residual table of the
box run's accepted check, the measurements that check stored in its outcome, and the run
records. Extrema and first crossings are recomputed here from the residual rows, so the report
cannot quote a headline that its own table does not hold. A value whose evidence is missing is
recorded as NOT RUN with the reason. Hartree atomic units.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import box
import box_dataset
import check
import diversity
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
    stage["run_dir"] = str(box_dir)
    record = check.load_run(box_dir).record or {}
    stage["pilot"] = record.get("pilot")
    stage["protocol_sha256"] = record.get("protocol_sha256")
    stage["trajectories"] = record.get("trajectories", {})
    outcome, _, _ = readout.latest_check(box_dir)
    if outcome is not None:
        for key in ("pairs", "certificate", "escape", "pilot", "independent_cases",
                    "frozen_hashes", "kernels"):
            stage["check"][key] = outcome.get(key)
    return stage


def distance_series(rows: list[dict], comparison_id: str = "box.distance") -> dict[tuple, dict]:
    """Return every per-frame series of one check from the residual rows.

    Keys are (family, sector, grid label). Each value holds `step`, `time_au` and `value` as
    arrays ordered by frame.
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
    """Return the first crossing of a level by one stored distance series."""
    if series is None:
        return not_run("this pair was not measured")
    step, time_au = box.first_crossing(series["value"], series["time_au"], level)
    return {"status": "MEASURED", "step": step, "time_au": time_au}


def pair_tables(stage: dict, distances: dict[tuple, dict], ratios: dict[tuple, float | None]) -> dict:
    """Return, for every pair of boxes, the measurements of each system and their extremes.

    Distances, their maxima and first crossings come from the residual rows. The pointwise
    difference, the first-moment difference and the outside mass come from the check outcome.
    """
    stored = (stage.get("check") or {}).get("pairs") or {}
    tables = {}
    for small, large in check.BOX_PAIRS:
        label = pair_label(small, large)
        per_system, missing = {}, []
        for family in check.SENTINELS:
            for sector in check.SECTORS:
                key = system_key(family, sector)
                series = distances.get((family, sector, label))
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
                         "complete": not missing, "extremes": pair_extremes(per_system)}
    return tables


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
        times = {key: entry["crossing"][name]["time_au"] for key, entry in per_system.items()}
        crossed = {key: time for key, time in times.items() if time is not None}
        extremes[f"crossing_{name}"] = {
            "earliest": None if not crossed else {"system": min(crossed, key=crossed.get),
                                                  "time_au": min(crossed.values())},
            "latest": None if not crossed else {"system": max(crossed, key=crossed.get),
                                                "time_au": max(crossed.values())},
            "not_crossed": sorted(key for key, time in times.items() if time is None),
        }
    return extremes


# --------------------------------------------------------------------------------------------
# The reference certificate and the adequacy rule (section 5 of the protocol)
# --------------------------------------------------------------------------------------------

def certificate(bounds: dict[tuple, dict]) -> dict:
    """Return, for each candidate, until when the reference is certified at each level.

    `bounds` holds the certificate bound of every system at every frame, read from the
    residual rows (`distance_series(rows, "box.certificate")`): twice the distance between the
    reference and the certifier, restricted to the candidate's grid. The reference is
    certified for a candidate at a level while the bound is at most a tenth of the level, and
    the earliest lapse over the six systems counts. A system with no measurement leaves that
    candidate's certificate NOT RUN, since an unmeasured reference certifies nothing.
    """
    result = {}
    for candidate in check.BOX_CANDIDATES:
        label = f"{check.BOX_REFERENCE}|{check.BOX_CERTIFIER}@{candidate}"
        held = {key: bounds.get((*key.split("."), label)) for key in systems()}
        absent = [key for key, series in held.items() if series is None]
        if absent:
            result[candidate] = not_run("the certificate was not measured for " + ", ".join(absent))
            continue
        largest = {key: float(series["value"].max()) for key, series in held.items()}
        worst = max(largest, key=largest.get)
        levels = {}
        for level in box.LEVELS:
            lapses = {key: box.certificate_lapse(series["value"], series["time_au"], level)[1]
                      for key, series in held.items()}
            lapsed = {key: time for key, time in lapses.items() if time is not None}
            levels[check.level_key(level)] = {
                "certified_throughout": not lapsed,
                "lapses_at_au": min(lapsed.values()) if lapsed else None,
                "limiting_system": min(lapsed, key=lapsed.get) if lapsed else None,
                "by_system": lapses}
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


def adequacy(tables: dict, certified: dict, run_end_au: float) -> dict:
    """Apply the adequacy rule to each candidate box at each level.

    A candidate is adequate up to the earliest first crossing, over the six systems, of its
    distance to the reference. The statement holds only as far as the reference is certified
    for that candidate at that level:

    CROSSED         departs at `adequate_until_au`, inside the certified span
    NOT CROSSED     never departs, and the reference is certified throughout
    UNCERTIFIED     the certificate lapses first, or in the very frame of the departure. The
                    box is adequate at least until `adequate_until_au`, the time of the lapse,
                    and nothing is established after it. A departure seen at or after the
                    lapse is in `departure_seen_au`.

    A CROSSED entry carries a bracket. The certificate holds each system's distance to within
    a tenth of the level, so each system's true crossing lies between the first times its
    distance passes 0.9 and 1.1 of the level. The earliest crossing over the systems then
    lies between the earliest lower end and the earliest upper end over the systems, which
    need not belong to the system that crosses the level itself first.

    `against_certifier_au` gives the same first crossing measured against the certifier box
    directly, as a second reading that does not pass through the reference.
    """
    if certified.get("status") == "NOT RUN":
        return not_run("the reference has no certificate: " + certified.get("reason", ""))
    result = {}
    for candidate in check.BOX_CANDIDATES:
        table = tables[pair_label(candidate, check.BOX_REFERENCE)]
        direct = tables[pair_label(candidate, check.BOX_CERTIFIER)]
        held = certified["candidates"][candidate]
        if not table["complete"]:
            result[candidate] = not_run("not compared with the reference for "
                                        + ", ".join(table["missing"]))
            continue
        if held.get("status") != "MEASURED":
            result[candidate] = not_run(held.get("reason", "the reference has no certificate"))
            continue
        by_level = {}
        for level in box.LEVELS:
            name = check.level_key(level)
            earliest = table["extremes"][f"crossing_{name}"]["earliest"]
            lapse = held["levels"][name]["lapses_at_au"]
            departs = None if earliest is None else earliest["time_au"]
            if lapse is not None and (departs is None or departs >= lapse):
                entry = {"status": "UNCERTIFIED", "adequate_until_au": lapse,
                         "departure_seen_au": departs,
                         "limiting_system": held["levels"][name]["limiting_system"]}
            elif departs is None:
                entry = {"status": "NOT CROSSED", "adequate_until_au": run_end_au,
                         "departure_seen_au": None, "limiting_system": None}
            else:
                entry = {"status": "CROSSED", "adequate_until_au": departs,
                         "departure_seen_au": departs, "limiting_system": earliest["system"]}
                ends = [(held_system.get("bracket_au") or {}).get(name) or [None, None]
                        for held_system in (table.get("systems") or {}).values()]
                lower = [end[0] for end in ends if end[0] is not None]
                upper = [end[1] for end in ends if end[1] is not None]
                entry["bracket_au"] = [min(lower), min(upper)] if lower and upper else None
            entry["whole_run"] = entry["status"] == "NOT CROSSED"
            second = (direct.get("extremes") or {}).get(f"crossing_{name}") if direct["complete"] else None
            entry["against_certifier_au"] = (
                None if second is None else
                "not crossed" if second["earliest"] is None else second["earliest"]["time_au"])
            by_level[name] = entry
        result[candidate] = {"status": "MEASURED", "wall_bohr": check.VARIANTS[candidate][1],
                             "points": check.VARIANTS[candidate][0], "levels": by_level}
    measured = [c for c in check.BOX_CANDIDATES if result[c].get("status") == "MEASURED"]
    rule = check.level_key(RULE_LEVEL)
    whole = [c for c in measured if result[c]["levels"][rule]["whole_run"]]
    return {"status": "MEASURED" if len(measured) == len(check.BOX_CANDIDATES) else "PARTIAL",
            "rule_level": RULE_LEVEL, "run_end_au": run_end_au, "candidates": result,
            "smallest_adequate_for_whole_run": whole[0] if whole else None}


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
    if comparison.get("partial") or comparison.get("trajectories_compared") != comparison.get(
            "trajectories_planned"):
        return False, "does not cover every trajectory of the stage"
    return bool(comparison.get("ok")), "counts" if comparison.get("ok") else "the comparison failed"


def conditions(stage: dict, tables: dict, certified: dict, reproductions: list[dict], review: dict,
               tests: dict) -> dict:
    """Evaluate what must hold before the measurements can be relied on, one condition a row.

    These are conditions on the evidence. Which box and duration to use is a separate matter
    that the adequacy rule and Jack decide.
    """
    checked = (stage.get("check") or {}).get("status") == "RUN"
    records = {record["id"]: record for record in (stage.get("check") or {}).get("checks", [])}

    def passed(*ids: str) -> bool | None:
        if not checked or any(name not in records for name in ids):
            return None
        return all(records[name]["status"] == "PASS" for name in ids)

    counting = [c for c in reproductions if c.get("counts")]
    made = [c for c in reproductions if c.get("recorded_run") == stage.get("run_id")]
    if counting:
        reproduced, reproduced_note = True, "a clean-clone reproduction of the box run agrees"
    elif any(c.get("count_note") == "the comparison failed" for c in made):
        reproduced, reproduced_note = False, "the reproduction of the box run did not agree"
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
    complete = all(table["complete"] for table in tables.values()) if tables else None
    certificate_note = "; ".join(
        f"{candidate}: {entry['reason']}" for candidate, entry in (certified.get("candidates") or {}).items()
        if entry.get("status") == "NOT RUN") or certified.get("reason", "")
    rows = [
        ("storage", "No state file and a clean storage audit",
         passed("storage.state_files", "storage.problems", "storage.manifest"), ""),
        ("numerical", "Every mandatory check of the box run passes",
         None if not checked else stage["check"]["verdict"] == "PASS",
         ", ".join(stage["check"]["failed_checks"]) if checked else ""),
        ("reused_evidence", "The pilot stands and every reused archive matches its manifest",
         passed("prerequisite.pilot", "reuse.sha256"), ""),
        ("coverage", "Every pair of boxes is measured for all six systems", complete,
         "" if complete else "missing: " + "; ".join(
             f"{label} for {', '.join(table['missing'])}" for label, table in tables.items()
             if table["missing"])),
        ("reference", "The reference's error is measured for every candidate and system",
         None if certified.get("status") != "MEASURED" else True, certificate_note),
        ("reproducibility", "A clean-clone reproduction of the box run agrees", reproduced,
         reproduced_note),
        ("independent_review", "The independent review of this run and check recommends a pass",
         reviewed, reviewed_note),
        ("tests", "The test suite passes",
         None if tests.get("status") != "RUN" else tests["exit_status"] == 0, tests.get("summary", "")),
    ]
    table = [{"id": key, "condition": text, "note": note,
              "status": "NOT RUN" if met is None else ("MET" if met else "NOT MET")}
             for key, text, met, note in rows]
    return {"conditions": table, "all_met": all(row["status"] == "MET" for row in table)}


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
    rows = readout.read_residuals(check_dir)
    distances = distance_series(rows)
    tables = pair_tables(stage, distances, scalar_rows(rows, "box.response_ratio"))
    certified = certificate(distance_series(rows, "box.certificate"))
    run_end_au = check.VARIANTS["nom"][2] * check.VARIANTS["nom"][3]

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

    rule = conditions(stage, tables, certified, reproductions, review, tests)
    decided, reasons = verdict(stage, rule)
    pilot = readout.stage_summary(pilot_dir, "pilot")
    return {
        "experiment": "E001", "title": "Box study",
        "brief_sha256": check.generator.sha256_file(check.BRIEF),
        "protocol_sha256": check.generator.sha256_file(check.PROTOCOL),
        "report_code_sha": check.generator.git("rev-parse", "HEAD"),
        "report_code_dirty": bool(check.generator.git("status", "--porcelain")),
        "author": readout.LEAD, "independent_reviewer": readout.REVIEWER,
        "verdict": decided, "verdict_reasons": reasons, "conditions": rule,
        "box": stage,
        "pilot": {key: pilot.get(key) for key in ("status", "run_id", "code_sha", "manifest_sha256",
                                                  "reason")} | {
            "check": {key: (pilot.get("check") or {}).get(key) for key in
                      ("status", "check_id", "verdict", "checker_code_sha", "reason")}},
        "pairs": tables, "certificate": certified, "certifier": certifier_support(stage),
        "adequacy": adequacy(tables, certified, run_end_au),
        "escape": escape_summary(stage), "pilot_edges": pilot_edges(pilot_dir),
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
        "costs": costs(stage, pilot_dir), "tokens": tokens(), "windows": window_counts(),
        "model_budget": box_dataset.budget_view(model_budget.summarise()),
        "dataset": dataset_assessment(pilot_dir),
        "reproductions": reproductions or not_run("no clean-clone reproduction was given",
                                                  "claude-repro"),
        "review": review, "tests": tests,
        "walls": WALL_LABEL,
    }
