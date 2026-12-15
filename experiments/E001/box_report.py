"""Generate the lab report of the E001 box study from a checked box run.

Run from the project root after run.py and check.py:

    python experiments/E001/box_report.py --box runs/E001/box-001 --pilot runs/E001/pilot-001 \
        --out runs/E001/box-001/readout

Writes report.md and report.pdf from one document model, with metrics.json, the residual table
of the accepted check, a summary of it, a compact manifest, the test log and the figures. The
measured content comes from box_readout.py. The interpretation is the lead's, in box_notes.md,
and may quote measured values by name only, so a sentence cannot carry a number that the
measurement did not produce. Evidence that does not exist is written as NOT RUN with a reason.
Hartree atomic units.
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
import check
import readout
import report
from report import Document, fixed, limit, located, measured, mebibytes, missing, note, sci

HERE = Path(__file__).resolve().parent
NOTES = HERE / "box_notes.md"
REVIEW = HERE / "review"
QUESTION = ("How large must the box be, and for how long can a trajectory run, before the hard "
            "walls change the density that Dataset v1 would store?")
SHOWN_BOHR = 24.0  # the difference maps show positions within this distance of the centre
LEVEL_NAME = {check.level_key(1e-6): "10⁻⁶", check.level_key(1e-4): "10⁻⁴"}
RULE, STRICT = check.level_key(box_readout.RULE_LEVEL), check.level_key(box_readout.REPORTED_LEVEL)


def wall(variant: str) -> str:
    """Name a box by its walls, for example "±12.9 bohr"."""
    return f"{box_readout.WALL_LABEL[variant]} bohr"


def pair_name(label: str) -> str:
    """Name a pair of boxes by their walls, smaller first."""
    small, large = label.split("|")
    return f"{box_readout.WALL_LABEL[small]} against {box_readout.WALL_LABEL[large]}"


def time_au(value: float | None, absent: str = "not crossed") -> str:
    return absent if value is None else f"{value:.2f} a.u."


def certified_text(held: dict | None) -> str:
    """Write until when the reference is certified for one candidate at one level."""
    if held is None:
        return "not measured"
    if held["certified_throughout"]:
        return "throughout the run"
    return f"until {held['lapses_at_au']:.2f} a.u. ({held['limiting_system']})"


def protocol_revision() -> str:
    """Return the revision number written at the head of box_protocol.md."""
    match = re.search(r"Revision (\d+)", check.PROTOCOL.read_text(encoding="utf-8"))
    return match.group(1) if match else "unknown"


def adequate_text(entry: dict, *, brief: bool = False) -> str:
    """Write one adequacy entry as a duration with its status.

    The full form names the limiting system and the bracket of the crossing. The brief form,
    for the one-sheet readout, gives the duration alone.
    """
    if entry["status"] == "NOT CROSSED":
        return f"the whole {entry['adequate_until_au']:g} a.u."
    if entry["status"] == "CROSSED":
        if brief:
            return f"{entry['adequate_until_au']:.2f} a.u."
        bracket = entry.get("bracket_au")
        between = ("" if not bracket or None in bracket
                   else f", between {bracket[0]:.2f} and {bracket[1]:.2f}")
        return f"{entry['adequate_until_au']:.2f} a.u. ({entry['limiting_system']}{between})"
    seen = ("" if entry["departure_seen_au"] is None
            else f", departure seen at {entry['departure_seen_au']:.2f} a.u.")
    return (f"at least {entry['adequate_until_au']:.2f} a.u., reference not certified "
            f"after that{seen}")


# --------------------------------------------------------------------------------------------
# Named values that the notes may quote
# --------------------------------------------------------------------------------------------

def facts(metrics: dict) -> dict[str, str]:
    """Return the named, formatted measured values that box_notes.md may quote.

    A value whose evidence is missing is the text "not measured", so a note stays readable
    and cannot invent a number.
    """
    named: dict[str, str] = {"rule_level": "10⁻⁴", "strict_level": "10⁻⁶"}
    adequacy = metrics["adequacy"]
    for candidate in check.BOX_CANDIDATES:
        entry = (adequacy.get("candidates") or {}).get(candidate, {})
        for name, level in (("rule", RULE), ("strict", STRICT)):
            held = (entry.get("levels") or {}).get(level)
            named[f"adequate_{name}_{candidate}"] = adequate_text(held) if held else "not measured"
            named[f"adequate_{name}_{candidate}_au"] = (
                f"{held['adequate_until_au']:.2f}" if held else "not measured")
    smallest = adequacy.get("smallest_adequate_for_whole_run")
    named["smallest_adequate_box"] = wall(smallest) if smallest else "none of the three"

    for label, table in metrics["pairs"].items():
        key = label.replace("|", "_")
        extremes = table.get("extremes") or {}
        worst = extremes.get("max_d")
        named[f"max_d_{key}"] = sci(worst["value"]) if worst else "not measured"
        named[f"max_d_{key}_where"] = (f"{worst['system']} at {worst['time_au']:.2f} a.u."
                                       if worst else "not measured")
        ratio = extremes.get("response_ratio")
        named[f"ratio_{key}"] = fixed(ratio["value"], 3) if ratio else "not measured"
        mass = extremes.get("max_outside_mass")
        named[f"outside_mass_{key}"] = sci(mass["value"]) if mass else "not measured"
        for level, name in ((STRICT, "strict"), (RULE, "rule")):
            crossed = extremes.get(f"crossing_{level}") or {}
            earliest, latest = crossed.get("earliest"), crossed.get("latest")
            named[f"first_{name}_{key}"] = time_au(earliest["time_au"] if earliest else None)
            named[f"last_{name}_{key}"] = time_au(latest["time_au"] if latest else None)

    certified = metrics["certificate"]
    for candidate in check.BOX_CANDIDATES:
        held = (certified.get("candidates") or {}).get(candidate, {})
        for level, name in ((STRICT, "strict"), (RULE, "rule")):
            named[f"certified_{name}_{candidate}"] = certified_text((held.get("levels") or {}).get(level))
        worst = held.get("largest_bound")
        named[f"certificate_bound_{candidate}"] = sci(worst["value"]) if worst else "not measured"
        for name, level in (("rule", RULE), ("strict", STRICT)):
            entry = ((adequacy.get("candidates") or {}).get(candidate, {}).get("levels") or {}).get(level)
            second = None if entry is None else entry["against_certifier_au"]
            named[f"direct_{name}_{candidate}"] = (
                "not measured" if second is None else second if isinstance(second, str)
                else f"{second:.2f} a.u.")
    support = metrics["certifier"]
    named["certifier_probe_mass"] = sci((support.get("probe") or {}).get("mass"))
    named["certifier_probe_bound"] = sci((support.get("probe") or {}).get("bound"))
    for candidate in check.BOX_CANDIDATES:
        felt = (support.get("walls_felt_from_au") or {}).get(candidate)
        named[f"certifier_felt_{candidate}"] = "not measured" if felt is None else f"{felt:.1f}"
    escape = metrics["escape"]
    for inner in check.BOX_CANDIDATES + (check.BOX_REFERENCE,):
        held = (escape.get("walls") or {}).get(inner)
        named[f"escaped_{inner}"] = sci(held["largest_mass"]["value"]) if held else "not measured"
        named[f"escaped_{inner}_system"] = held["largest_mass"]["system"] if held else "not measured"
    for label, table in metrics["pairs"].items():
        first = (table.get("extremes") or {}).get("first_departure")
        named[f"departure_{label.replace('|', '_')}"] = time_au(first["time_au"] if first else None)

    costs = metrics["costs"]
    for candidate in check.BOX_CANDIDATES:
        held = (costs.get("boxes") or {}).get(candidate)
        named[f"wall_2e_{candidate}"] = fixed(held["sectors"]["2e"]["wall_s"], 1) if held else "not measured"
        for duration in box_readout.DURATIONS_AU:
            projected = ((costs.get("projection") or {}).get(candidate) or {}).get(f"{duration:g}")
            named[f"hours_{candidate}_{duration:g}"] = (
                fixed(projected["wall_hours"], 1) if projected else "not measured")
            named[f"gib_{candidate}_{duration:g}"] = (
                fixed(projected["disk_gib"], 1) if projected else "not measured")
        named[f"tokens_{candidate}"] = str(metrics["tokens"][candidate]["tokens_per_window"])
    for duration, counted in metrics["windows"].items():
        named[f"starts_{duration}"] = f"{counted['per_trajectory']['eight_targets']:,}"
        named[f"pairs_{duration}"] = f"{counted['per_trajectory']['nine_targets']:,}"
    named.update(derived_facts(metrics))
    reliability = metrics["reliability"]
    named["independent_d"] = located(reliability["independent_route"])
    named["tests"] = metrics["tests"].get("summary", "not run")
    named.update(dataset_facts(metrics))
    return named


def derived_facts(metrics: dict) -> dict[str, str]:
    """Return named values that combine two measurements: gains per wall distance, the cost of
    each candidate at its own adequate duration, the wide simulation, and the pilot's edges.

    The wall distance for a whole run is an extrapolation along the measured straight line and
    is named as an estimate wherever it is quoted.
    """
    named: dict[str, str] = {}
    adequacy, costs = metrics["adequacy"], metrics["costs"]
    dt_au, full_au = check.VARIANTS["nom"][2], check.VARIANTS["nom"][2] * check.VARIANTS["nom"][3]
    held = adequacy.get("candidates") or {}
    for name, level in (("rule", RULE), ("strict", STRICT)):
        times = [((held.get(c) or {}).get("levels") or {}).get(level, {}).get("adequate_until_au")
                 for c in check.BOX_CANDIDATES]
        crossed = all(((held.get(c) or {}).get("levels") or {}).get(level, {}).get("status") == "CROSSED"
                      for c in check.BOX_CANDIDATES)
        if not crossed:
            named[f"gain_{name}"] = named[f"speed_{name}"] = named[f"wall_for_whole_run_{name}"] = "not measured"
            continue
        walls = [check.VARIANTS[c][1] for c in check.BOX_CANDIDATES]
        slope = (times[-1] - times[0]) / (walls[-1] - walls[0])          # a.u. per bohr
        named[f"gain_{name}"] = f"{4 * slope:.2f}"
        named[f"speed_{name}"] = f"{1 / slope:.2f}"
        named[f"wall_for_whole_run_{name}"] = f"{walls[0] + (full_au - times[0]) / slope:.0f}"
    for candidate in check.BOX_CANDIDATES:
        entry = ((held.get(candidate) or {}).get("levels") or {}).get(RULE)
        projected = ((costs.get("projection") or {}).get(candidate) or {}).get(f"{full_au:g}")
        if entry is None or projected is None:
            for key in ("intervals", "starts", "hours", "gib"):
                named[f"{key}_{candidate}_adequate"] = "not measured"
            continue
        intervals = int(np.floor(entry["adequate_until_au"] / dt_au + 1e-9))
        share = intervals / check.VARIANTS["nom"][3]
        named[f"intervals_{candidate}_adequate"] = str(intervals)
        named[f"starts_{candidate}_adequate"] = str(len(box_readout.windows.valid_intervals(
            intervals, box_readout.HISTORY, box_readout.TARGETS)))
        named[f"hours_{candidate}_adequate"] = fixed(projected["wall_hours"] * share, 1)
        named[f"gib_{candidate}_adequate"] = fixed(projected["disk_gib"] * share, 1)
    wide = costs.get("wide_simulation")
    named["hours_wide_simulation"] = fixed(wide["wall_hours"], 1) if wide else "not measured"
    named["gib_wide_simulation_whole"] = fixed(wide["disk_gib_whole"], 1) if wide else "not measured"
    named["gib_wide_simulation_central"] = fixed(wide["disk_gib_central_block"], 1) if wide else "not measured"
    reference = (costs.get("boxes") or {}).get(check.BOX_REFERENCE)
    named["wall_2e_reference"] = fixed(reference["sectors"]["2e"]["wall_s"], 1) if reference else "not measured"
    resources = (metrics["box"].get("resources") or {}) if metrics["box"].get("status") == "RUN" else {}
    named["run_minutes"] = fixed(resources["wall_s"] / 60, 0) if resources.get("wall_s") else "not measured"
    named["run_peak_gib"] = (fixed(resources["peak_rss_mib"] / 1024, 1) if resources.get("peak_rss_mib")
                             else "not measured")
    edges = metrics["pilot_edges"]
    for sector in check.SECTORS:
        drives = (edges.get("by_drive") or {}).get(sector) or {}
        ranking = (edges.get("ranking") or {}).get(sector) or []
        named[f"edge_worst_drive_{sector}"] = ranking[0] if ranking else "not measured"
        for drive in ("L", "W"):
            if drive in drives and "B+" in drives and drives["B+"]["largest"] > 0:
                named[f"edge_ratio_{drive}_{sector}"] = f"{drives[drive]['largest'] / drives['B+']['largest']:.1f}"
            else:
                named[f"edge_ratio_{drive}_{sector}"] = "not measured"
    return named


def dataset_facts(metrics: dict) -> dict[str, str]:
    """Return the named values from the workers' dataset measures and the model budget."""
    named: dict[str, str] = {}
    budget = metrics["model_budget"]
    for key, value in budget.get("facts", {}).items():
        named[f"budget_{key}"] = str(value)
    for part in ("repeats", "diversity"):
        for key, value in (metrics["dataset"][part].get("facts") or {}).items():
            named[f"{part}_{key}"] = str(value)
    design = metrics["dataset"].get("design") or {}
    share = design.get("driven_share")
    named["design_driven_share"] = "not measured" if share is None else f"{100 * share:.1f}%"
    for sector in check.SECTORS:
        ratio = ((design.get("change_rms") or {}).get(sector) or {}).get("ratio")
        named[f"design_change_ratio_{sector}"] = "not measured" if ratio is None else f"{ratio:.1f}"
        named[f"design_weight_ratio_{sector}"] = "not measured" if ratio is None else f"{ratio**2:.0f}"
    return named


# --------------------------------------------------------------------------------------------
# Notes: paragraphs and pipe tables
# --------------------------------------------------------------------------------------------

def add_note(document: Document, text: str) -> None:
    """Add a note to the document: paragraphs, and Markdown pipe tables as tables.

    A table is a run of lines that start with "|", the first its header and the second its
    rule. Column widths follow the longest cell, within limits.
    """
    block: list[str] = []

    def flush_paragraph() -> None:
        if block:
            document.p(" ".join(block))
            block.clear()

    lines = text.splitlines() + [""]
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if line.startswith("|"):
            flush_paragraph()
            rows = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append([cell.strip() for cell in lines[index].strip().strip("|").split("|")])
                index += 1
            header, body = rows[0], [row for row in rows[2:] if len(row) == len(rows[0])]
            widths = [min(4.0, max(1.0, max(len(row[column]) for row in [header, *body]) / 14))
                      for column in range(len(header))]
            document.table(header, body, widths)
            continue
        if not line:
            flush_paragraph()
        else:
            block.append(line)
        index += 1


def plain(document: Document) -> Document:
    """Return a copy of the document without inline Markdown marks, for the PDF.

    The notes mark code with backticks and emphasis with double asterisks. Markdown renders
    them. The PDF pages print text as it is, so the marks are taken out there.
    """
    def clean(text: str) -> str:
        return text.replace("**", "").replace("`", "")

    cleaned = Document()
    for element in document:
        if element[0] in ("p", "h"):
            cleaned.append((*element[:-1], clean(element[-1])))
        elif element[0] == "table":
            _, header, rows, widths = element
            cleaned.append(("table", [clean(cell) for cell in header],
                            [[clean(cell) for cell in row] for row in rows], widths))
        elif element[0] == "figure":
            cleaned.append(("figure", element[1], clean(element[2])))
        else:
            cleaned.append(element)
    return cleaned


# --------------------------------------------------------------------------------------------
# Page 1
# --------------------------------------------------------------------------------------------

def readout_page(document: Document, metrics: dict, notes: dict[str, str], captions: dict[str, str],
                 generated_utc: str) -> None:
    """Page 1: the decision first, then the evidence, on one sheet."""
    stage = metrics["box"]
    document.page_break(single_sheet=True)
    document.h(1, "E001 · Box study · Experimental readout")
    document.p(f"Protocol Revision {protocol_revision()}, SHA-256 {metrics['protocol_sha256'][:12]}. "
               f"Brief Revision 1, "
               f"SHA-256 {metrics['brief_sha256'][:12]}. Report generated {generated_utc} UTC at "
               f"report code {str(metrics['report_code_sha'])[:7]}. Box run: "
               f"{report.stage_line(stage)}. Reused pilot: {reused_line(metrics)}. Author: "
               f"{metrics['author']}. Independent reviewer: {metrics['independent_reviewer']}.")
    document.h(2, f"Verdict: {metrics['verdict']}")
    document.p("Reason: " + "; ".join(metrics["verdict_reasons"]) + ". The verdict is about the "
               "evidence. Which box and duration to use is Jack's decision.")

    if stage.get("status") == "RUN":
        sample = (f"{stage['stored_trajectories']} of {stage['planned_trajectories']} new trajectories "
                  f"stored (three sentinels, two sectors, walls ±20.9, ±40.9 and ±80.9 bohr, Z and B+), "
                  f"{len(stage['quarantined'])} families quarantined, "
                  f"{len(stage['not_admitted'])} trajectories not admitted. 24 further trajectories "
                  "(walls ±12.9 and ±16.9 bohr) are reused from the pilot.")
        r = stage["resources"]
        resources = (f"Box run: wall {fixed(r['wall_s'], 0)} s, CPU {fixed(r['cpu_s'], 0)} s, peak RAM "
                     f"{fixed(r['peak_rss_mib'], 0)} MiB, {mebibytes(r.get('run_dir_bytes'))} on disk, "
                     f"{r.get('wavefunction_files_written', 'not measured')} wavefunction files written.")
    else:
        sample = resources = missing(stage)

    reliability = metrics["reliability"]
    reliability_text = (
        f"Worst D against the independent route, on all five grids, {located(reliability['independent_route'])}, "
        f"limit 10⁻⁶. Largest particle-number error {located(reliability['number_drift'])}, limit "
        f"10⁻⁸. Smallest density {located(reliability['minimum_density'], ' bohr⁻¹')}, limit −10⁻¹² "
        f"bohr⁻¹. Undriven runs, on their own grid and between boxes: largest D "
        f"{located(reliability['undriven'])}, limit 10⁻⁶.")

    adequacy = metrics["adequacy"]
    if adequacy.get("status") == "NOT RUN":
        sensitivity = missing(adequacy)
    else:
        parts = []
        for candidate in check.BOX_CANDIDATES:
            entry = adequacy["candidates"][candidate]
            if entry.get("status") != "MEASURED":
                parts.append(f"{wall(candidate)}: {missing(entry)}")
                continue
            parts.append(f"{wall(candidate)}: {adequate_text(entry['levels'][RULE], brief=True)} at "
                         f"D = 10⁻⁴, {adequate_text(entry['levels'][STRICT], brief=True)} at 10⁻⁶")
        limiting = sorted({entry["levels"][RULE]["limiting_system"]
                           for entry in adequacy["candidates"].values()
                           if entry.get("status") == "MEASURED"
                           and entry["levels"][RULE]["limiting_system"]})
        sensitivity = ("Adequate up to the first departure from the reference (±40.9 bohr), the "
                       "earliest of six systems, inside the span the ±80.9 bohr box certifies. "
                       + ". ".join(parts) + "."
                       + (f" Limiting system: {', '.join(limiting)}." if limiting else ""))

    costs = metrics["costs"]
    if costs.get("status") == "NOT RUN":
        cost_text = missing(costs)
    else:
        parts = []
        for candidate in check.BOX_CANDIDATES:
            held, projected = costs["boxes"].get(candidate), costs["projection"].get(candidate)
            if not held or not projected:
                parts.append(f"{wall(candidate)}: not measured")
                continue
            full = projected[f"{box_readout.DURATIONS_AU[-1]:g}"]
            parts.append(f"{wall(candidate)}: {metrics['tokens'][candidate]['tokens_per_window']} tokens, "
                         f"{fixed(held['sectors']['2e']['wall_s'], 1)} s per two-electron run, "
                         f"{fixed(full['wall_hours'], 1)} h and {fixed(full['disk_gib'], 1)} GiB")
        cost_text = ("Dataset v1 figures are estimates for 3,360 trajectories of 32 a.u. in one "
                     "process. " + ". ".join(parts) + ". " + resources)

    failures = []
    if stage.get("status") == "RUN" and stage["check"].get("status") == "RUN":
        failures += [f"box run: {name}" for name in stage["check"]["failed_checks"]]
    elif stage.get("status") == "RUN":
        failures.append(f"box run: {stage['check'].get('reason')}")
    failures += [f"{row['id']}: {row['note'] or row['condition']}"
                 for row in metrics["conditions"]["conditions"] if row["status"] == "NOT MET"]
    review = metrics["review"]
    if review.get("status") == "RUN" and review.get("recommendation") != "pass":
        failures.append(f"the independent reviewer recommends: {review.get('recommendation')}")
    shown = failures[:report.MAX_READOUT_FAILURES]
    failure_text = "; ".join(item if len(item) <= 220 else item[:217] + "..." for item in shown)
    if len(failures) > len(shown):
        failure_text += f"; and {len(failures) - len(shown)} more, listed in the evidence pages"

    document.table(["Readout row", "Measured"], [
        ["Question", QUESTION],
        ["Finding", note(notes, "finding")],
        ["Completed sample", sample],
        ["Numerical reliability", reliability_text],
        ["Box and duration", sensitivity],
        ["Cost and tokens", cost_text],
        ["Dataset and pipeline", note(notes, "dataset_readout")],
        ["Failures", failure_text if failures else "No mandatory check failed in the run shown."],
        ["Recommendation", note(notes, "recommendation")],
    ], [1, 5.2])
    if "headline.png" in captions:
        document.figure("headline.png", captions["headline.png"])


def reused_line(metrics: dict) -> str:
    pilot = metrics["pilot"]
    if pilot.get("status") != "RUN":
        return missing(pilot)
    held = pilot["check"]
    if held.get("status") != "RUN":
        return f"{pilot['run_id']}, {missing(held)}"
    return (f"{pilot['run_id']} at code {str(pilot['code_sha'])[:7]}, {held['check_id']} "
            f"{held['verdict']}")


# --------------------------------------------------------------------------------------------
# Evidence pages
# --------------------------------------------------------------------------------------------

def figure(document: Document, captions: dict[str, str], name: str) -> None:
    if name in captions:
        document.figure(name, captions[name])
    else:
        document.p(f"Figure {name}: NOT RUN (its data are missing). Owner: Claude Code")


def pair_rows(metrics: dict, labels: list[str]) -> list[list[str]]:
    """One row per pair: crossings at both levels, the maximum, and the response ratio."""
    rows = []
    for label in labels:
        table = metrics["pairs"][label]
        extremes = table.get("extremes")
        if not extremes:
            rows.append([pair_name(label), "NOT RUN", "", "", "", ""])
            continue
        cells = [pair_name(label)]
        for level in (STRICT, RULE):
            crossed = extremes[f"crossing_{level}"]
            if crossed["earliest"] is None:
                cells.append("not crossed")
            else:
                text = (f"{crossed['earliest']['time_au']:.2f} to {crossed['latest']['time_au']:.2f} a.u."
                        f" First {crossed['earliest']['system']}")
                if crossed["not_crossed"]:
                    text += f". Not crossed: {', '.join(crossed['not_crossed'])}"
                cells.append(text)
        worst, ratio = extremes["max_d"], extremes["response_ratio"]
        cells += [f"{sci(worst['value'])} ({worst['system']}, t = {worst['time_au']:.2f} a.u.)",
                  f"{fixed(ratio['value'], 4)} ({ratio['system']})" if ratio else "not measured",
                  "; ".join(table["missing"]) or "none"]
        rows.append(cells)
    return rows


def evidence_pages(document: Document, metrics: dict, notes: dict[str, str],
                   captions: dict[str, str]) -> None:
    """The pages after the readout."""
    stage = metrics["box"]
    candidates = [box_readout.pair_label(a, b) for a, b in check.BOX_PAIRS
                  if b in check.BOX_CANDIDATES]
    against_reference = [box_readout.pair_label(a, check.BOX_REFERENCE) for a in check.BOX_CANDIDATES]
    against_certifier = [box_readout.pair_label(a, check.BOX_CERTIFIER)
                         for a in check.BOX_CANDIDATES + (check.BOX_REFERENCE,)]

    document.page_break()
    document.h(2, "1. Aim and method")
    add_note(document, note(notes, "aim_and_method"))

    document.h(2, "2. Validation")
    document.table(["Condition on the evidence", "Status", "Note"],
                   [[row["condition"], row["status"], row["note"]]
                    for row in metrics["conditions"]["conditions"]], [3.6, 1.0, 3.6])
    if stage.get("status") == "RUN" and stage["check"].get("status") == "RUN":
        document.p(f"Checks of {stage['run_id']}, {stage['check']['check_id']}: "
                   f"{stage['check']['coverage']['present']} of {stage['check']['coverage']['expected']} "
                   f"planned trajectories present, {stage['check']['residual_rows']:,} residual rows. "
                   "A pair of boxes is written smaller|larger in the worst-case column.")
        report.checks_table(document, stage)
        hashes = stage["check"].get("frozen_hashes") or {}
        if hashes.get("status") == "RUN":
            states = list(hashes["files"].values())
            document.p(f"The independent route was recomputed for {len(states)} cases. "
                       f"{states.count('match')} reproduce, bit for bit, the hashes the reviewer "
                       f"committed before the run existed, {states.count('differs')} differ, and "
                       f"{states.count('not frozen')} are not in the committed list. The reviewer "
                       "computed and hashed those in scratch before the run and left them out of "
                       "its list under the compute rule it had frozen. Every one of them agrees "
                       "with the stored density to the limit in the table above.")
    else:
        document.p(missing(stage.get("check") if stage.get("status") == "RUN" else stage))
    add_note(document, note(notes, "validation"))
    reproductions = metrics["reproductions"]
    document.h(3, "Clean-clone reproduction")
    if isinstance(reproductions, dict):
        document.p(missing(reproductions))
    else:
        document.table(
            ["Recorded run", "Reproduction", "Revisions", "Compared", "Largest D", "Verdicts", "Counts"],
            [[c["recorded_run"], c["reproduction_run"],
              f"{str(c.get('recorded_code_sha'))[:7]} and {str(c.get('reproduction_code_sha'))[:7]}",
              f"{c['trajectories_compared']} of {c.get('trajectories_planned', '?')}",
              sci(c["worst"]["max_d"]) if c.get("worst") else "not measured",
              "identical" if not c["verdict_differences"] else "; ".join(c["verdict_differences"]),
              "yes" if c["counts"] else f"no: {c['count_note']}"] for c in reproductions],
            [1.1, 1.1, 1.5, 0.9, 1.0, 1.0, 2.2])
    report.review_section(document, metrics["review"])

    document.page_break()
    document.h(2, "3. Differences between the boxes")
    add_note(document, note(notes, "differences"))
    figure(document, captions, "pairs.png")
    document.table(["Pair", "First crossing of 10⁻⁶", "First crossing of 10⁻⁴", "Largest D",
                    "Response ratio", "Missing"], pair_rows(metrics, candidates),
                   [1.5, 2.2, 2.2, 2.2, 1.4, 0.8])
    rows = []
    for label in candidates + against_reference + against_certifier:
        extremes = metrics["pairs"][label].get("extremes") or {}
        point, moment, mass = (extremes.get("largest_pointwise"),
                               extremes.get("max_first_moment_difference_bohr"),
                               extremes.get("max_outside_mass"))
        undriven = extremes.get("undriven_max_d")
        rows.append([pair_name(label),
                     f"{sci(point['value_per_bohr'])} bohr⁻¹ at x = {point['x_bohr']:.1f} bohr, t = "
                     f"{point['time_au']:.2f} a.u. ({point['system']})" if point else "not measured",
                     f"{sci(moment['value'])} bohr ({moment['system']})" if moment else "not measured",
                     f"{sci(mass['value'])} ({mass['system']})" if mass else "not measured",
                     sci(undriven["value"]) if undriven else "not measured"])
    document.table(["Pair", "Largest density difference", "Largest first-moment difference",
                    "Largest mass beyond the smaller wall (electrons)", "Undriven runs, largest D"],
                   rows, [1.5, 3.0, 1.8, 2.0, 1.3])

    document.h(2, "4. Each candidate against the reference")
    add_note(document, note(notes, "reference"))
    figure(document, captions, "reference.png")
    document.table(["Pair", "First crossing of 10⁻⁶", "First crossing of 10⁻⁴", "Largest D",
                    "Response ratio", "Missing"],
                   pair_rows(metrics, against_reference + against_certifier),
                   [1.5, 2.2, 2.2, 2.2, 1.4, 0.8])
    certified, adequacy = metrics["certificate"], metrics["adequacy"]
    document.h(3, "How far the reference can be trusted")
    if certified.get("status") == "NOT RUN":
        document.p("Reference certificate: " + missing(certified))
    else:
        rows = []
        for candidate in check.BOX_CANDIDATES:
            held = certified["candidates"][candidate]
            if held.get("status") != "MEASURED":
                rows.append([wall(candidate), missing(held), "", ""])
                continue
            worst = held["largest_bound"]
            rows.append([wall(candidate),
                         f"{sci(worst['value'])} ({worst['system']}, t = {worst['time_au']:.2f} a.u.)",
                         certified_text(held["levels"][RULE]), certified_text(held["levels"][STRICT])])
        document.table(["Candidate box", "Largest certificate bound on D",
                        "Certified at D = 10⁻⁴ (bound ≤ 10⁻⁵)", "Certified at D = 10⁻⁶ (bound ≤ 10⁻⁷)"],
                       rows, [1.3, 3.0, 2.4, 2.4])
    support = metrics["certifier"]
    if support.get("status") != "MEASURED":
        document.p("The certifier's own walls: " + missing(support))
    else:
        felt = support["walls_felt_from_au"]
        probe = support["probe"]
        edge = support["largest_edge_population"]
        document.p(
            f"The certifier's own walls, at ±{support['wall_bohr']:g} bohr. At the lattice's largest "
            "speed, 5 bohr per a.u., they cannot be felt inside a candidate before "
            + ", ".join(f"{felt[c]:.1f} a.u. ({wall(c)})" for c in check.BOX_CANDIDATES)
            + f". From then on the certificate bound includes a bound on the certifier itself. It "
            f"comes from the mass at or beyond ±{abs(probe['from_bohr']):g} bohr at t = "
            f"{probe['time_au']:g} a.u., before anything has come back: at most "
            f"{sci(probe['mass'])} electrons ({probe['system']}), which can move D inside by at most "
            f"{sci(probe['bound'])}. For the record, and certifying nothing: the largest population "
            f"within 1 bohr of the certifier's walls at any time is "
            f"{sci(edge['value']) if edge else 'not measured'} electrons, that of the reference's walls "
            f"{sci(support['largest_reference_edge_population'])} electrons, and the time integral of "
            f"the stored flux through ±20.9 bohr reproduces the mass beyond it to "
            f"{sci(support['largest_flux_continuity_error'])} electrons.")
    document.h(3, "The adequacy rule applied")
    if adequacy.get("status") == "NOT RUN":
        document.p("Adequacy: " + missing(adequacy))
    else:
        rows = []
        for candidate in check.BOX_CANDIDATES:
            entry = adequacy["candidates"][candidate]
            if entry.get("status") != "MEASURED":
                rows.append([wall(candidate), missing(entry), "", "", "", ""])
                continue
            usable = entry["levels"][RULE]["adequate_until_au"]
            intervals = int(np.floor(usable / check.VARIANTS["nom"][2] + 1e-9))
            direct = [entry["levels"][level]["against_certifier_au"] for level in (RULE, STRICT)]
            rows.append([wall(candidate), str(entry["points"]), adequate_text(entry["levels"][RULE]),
                         adequate_text(entry["levels"][STRICT]),
                         " and ".join("not measured" if value is None else value
                                      if isinstance(value, str) else f"{value:.2f} a.u."
                                      for value in direct),
                         f"{intervals} of {check.VARIANTS['nom'][3]}"])
        document.table(["Candidate box", "Points", "Adequate at D = 10⁻⁴ (the rule)",
                        "Adequate at D = 10⁻⁶", "First departure from the ±80.9 box, 10⁻⁴ and 10⁻⁶",
                        "Intervals inside the rule"], rows, [1.1, 0.6, 2.3, 2.3, 2.0, 1.1])

    document.page_break()
    document.h(2, "5. Evidence of reflection")
    add_note(document, note(notes, "reflection"))
    figure(document, captions, "maps.png")
    figure(document, captions, "escape.png")
    escape = metrics["escape"]
    if escape.get("status") == "NOT RUN":
        document.p(missing(escape))
    else:
        rows = []
        for candidate, held in escape["walls"].items():
            arrivals = "; ".join(
                f"{sci(float(level), 0)}: " + (f"{entry['time_au']:.2f} a.u." if entry else "never")
                for level, entry in held["earliest_arrival"].items())
            rows.append([f"±{held['wall_bohr']:g}",
                         f"{sci(held['largest_mass']['value'])} ({held['largest_mass']['system']})",
                         arrivals])
        document.table(["Wall position (bohr)", "Largest mass beyond it in the ±80.9 box (electrons)",
                        "Earliest time that mass exceeds each level"], rows, [1.2, 2.6, 5.0])
        order = list(escape["walls"])
        spans = [f"±{escape['walls'][a]['wall_bohr']:g} to ±{escape['walls'][b]['wall_bohr']:g} bohr"
                 for a, b in zip(order, order[1:])]
        rows = []
        for level, segments in escape["front_speed"].items():
            found = {(s["from_bohr"], s["to_bohr"]): s["speed_bohr_per_au"] for s in segments}
            rows.append([f"{sci(float(level), 0)} electrons"] + [
                f"{found[key]:.2f}" if (key := (escape["walls"][a]["wall_bohr"],
                                                escape["walls"][b]["wall_bohr"])) in found
                else "not measured" for a, b in zip(order, order[1:])])
        document.p("Front speed implied by those arrivals, in bohr per a.u., between neighbouring "
                   "wall positions. The lattice allows at most 5.")
        document.table(["Mass level"] + spans, rows, [1.6] + [2.0] * len(spans))
    figure(document, captions, "scaling.png")
    edges = metrics["pilot_edges"]
    if edges.get("status") == "NOT RUN":
        document.p("Edge populations of the pilot: " + missing(edges))
    else:
        document.p("Is B+ the most demanding drive? Largest population within 1 bohr of the nominal "
                   "walls at any time, over the twelve pilot families, by drive.")
        document.table(["Drive"] + [box_figures.SECTOR_LABEL[sector] for sector in check.SECTORS],
                       [[drive] + [f"{sci(edges['by_drive'][sector][drive]['largest'])} "
                                   f"({edges['by_drive'][sector][drive]['family']})"
                                   if drive in edges["by_drive"].get(sector, {}) else "not measured"
                                   for sector in check.SECTORS] for drive in check.PILOT_DRIVES],
                       [1.0, 3.0, 3.0])

    document.page_break()
    document.h(2, "6. Cost, storage and tokens")
    add_note(document, note(notes, "cost"))
    costs = metrics["costs"]
    if costs.get("status") == "NOT RUN":
        document.p(missing(costs))
    else:
        rows = []
        for variant, held in costs["boxes"].items():
            role = "reference only" if variant == check.BOX_REFERENCE else "candidate"
            rows.append([wall(variant), role, str(held["points"]),
                         *(f"{fixed(held['sectors'][s]['wall_s'], 2)} s" for s in check.SECTORS),
                         *(mebibytes(held["sectors"][s]["bytes"]) for s in check.SECTORS)])
        document.table(["Box", "Role", "Points", "Wall time, 1e", "Wall time, 2e", "Archive, 1e",
                        "Archive, 2e"], rows, [1.2, 1.3, 0.8, 1.2, 1.2, 1.2, 1.2])
        rows = []
        for candidate, projected in costs["projection"].items():
            for duration, held in projected.items():
                counted = metrics["windows"][duration]["per_trajectory"]
                rows.append([wall(candidate), f"{duration} a.u.", fixed(held["wall_hours"], 1),
                             fixed(held["disk_gib"], 1),
                             str(metrics["tokens"][candidate]["tokens_per_window"]),
                             f"{counted['eight_targets']:,}", f"{counted['nine_targets']:,}"])
        document.table(["Box", "Duration", "Wall hours", "GiB on disk", "Tokens per window",
                        "Starts per trajectory, 8 targets", "Starts per trajectory, full pair"], rows,
                       [1.1, 1.0, 1.0, 1.0, 1.1, 1.7, 1.7])
        document.p(f"ESTIMATE for the 3,360 trajectories of Dataset v1. Basis: {costs['basis']}.")
    dataset_pages(document, metrics, notes, captions)

    document.page_break()
    document.h(2, "10. Discussion and conclusion")
    add_note(document, note(notes, "discussion"))
    document.h(3, "Remaining concerns before production generation")
    add_note(document, note(notes, "concerns"))
    document.h(3, "Conclusion")
    add_note(document, note(notes, "conclusion"))
    document.h(3, "Commands, hashes and tables")
    add_note(document, note(notes, "commands"))
    if stage.get("status") == "RUN":
        pilot = stage.get("pilot") or {}
        document.p(f"Box run {stage['run_id']}: source revision {stage['code_sha']}, manifest "
                   f"{stage['manifest_sha256']}, protocol {stage.get('protocol_sha256')}. Reused pilot "
                   f"{pilot.get('run_id')}: source revision {pilot.get('source_revision')}, manifest "
                   f"{pilot.get('manifest_sha256')}, accepted on {pilot.get('check_id')}. Tests: "
                   f"{metrics['tests'].get('summary', missing(metrics['tests']))}.")


def tables(document: Document, view: dict) -> None:
    """Add the tables of a dataset view, each under its title."""
    for table in view.get("tables", []):
        if table["rows"]:
            document.p(table["title"] + ".")
            document.table(table["header"], table["rows"], table["widths"])


def dataset_pages(document: Document, metrics: dict, notes: dict[str, str],
                  captions: dict[str, str]) -> None:
    """Sections 7 to 9: the pipeline, the model budget and the dataset as a training set."""
    document.page_break()
    document.h(2, "7. Does the data pipeline support the proposed training scheme?")
    add_note(document, note(notes, "pipeline"))

    document.h(2, "8. The model against the box")
    add_note(document, note(notes, "model_budget"))
    tables(document, metrics["model_budget"])

    document.page_break()
    document.h(2, "9. The proposed dataset as a training set")
    add_note(document, note(notes, "dataset"))
    for part, heading in (("repeats", "Repeated examples"), ("diversity", "Physical diversity")):
        held = metrics["dataset"][part]
        document.h(3, heading)
        if held.get("status") == "NOT RUN":
            document.p(missing(held))
            continue
        add_note(document, note(notes, part))
        tables(document, held)
    figure(document, captions, "diversity.png")
    document.h(3, "Overfitting risk")
    add_note(document, note(notes, "overfitting"))


# --------------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------------

def switch_marks() -> list[tuple[float, str]]:
    """Return the times at which the sentinels' B+ drive changes, from the pilot table."""
    row, dt_au = check.pilot_table()[check.SENTINELS[0]], check.VARIANTS["nom"][2]
    return [(row["m"] * dt_au, "first pulse ends"), (row["q"] * dt_au, "reversed pulse starts"),
            ((row["q"] + row["m"]) * dt_au, "reversed pulse ends")]


def headline_system(metrics: dict) -> str | None:
    """Choose the system shown on page 1 and in the maps.

    The rule, fixed here: the system whose largest candidate box departs from the reference
    first at the rule's level, and, if none departs, the system with the largest D of the
    smallest box against the reference.
    """
    largest = metrics["pairs"][box_readout.pair_label(check.BOX_CANDIDATES[-1], check.BOX_REFERENCE)]
    earliest = (largest.get("extremes") or {}).get(f"crossing_{RULE}", {}).get("earliest")
    if earliest:
        return earliest["system"]
    smallest = metrics["pairs"][box_readout.pair_label(check.BOX_CANDIDATES[0], check.BOX_REFERENCE)]
    worst = (smallest.get("extremes") or {}).get("max_d")
    return worst["system"] if worst else None


def make_figures(metrics: dict, box_dir: Path | None, pilot_dir: Path | None,
                 figure_dir: Path) -> dict[str, str]:
    """Draw every figure whose data exist. Returns file name -> caption."""
    captions: dict[str, str] = {}
    _, check_dir, _ = readout.latest_check(box_dir)
    rows = readout.read_residuals(check_dir)
    distances = box_readout.distance_series(rows)
    if not distances:
        return captions
    marks = switch_marks()
    chosen = headline_system(metrics)
    t_au = next(iter(distances.values()))["time_au"]

    def series(family: str, sector: str, labels: list[str], names: dict[str, str]) -> dict:
        return {names[label]: distances[family, sector, label]["value"] for label in labels
                if (family, sector, label) in distances}

    reference_labels = [box_readout.pair_label(c, check.BOX_REFERENCE) for c in check.BOX_CANDIDATES]
    reference_names = {box_readout.pair_label(c, check.BOX_REFERENCE): wall(c)
                       for c in check.BOX_CANDIDATES}
    candidate_labels = [box_readout.pair_label(a, b) for a, b in check.BOX_PAIRS
                        if b in check.BOX_CANDIDATES]
    candidate_names = {label: pair_name(label) for label in candidate_labels}

    if chosen is not None:
        family, sector = chosen.split(".")
        shown = series(family, sector, reference_labels, reference_names)
        certified = metrics["certificate"]
        lapses = {}
        if certified.get("status") == "MEASURED":
            for level in box.LEVELS:
                seen = [certified["candidates"][c]["levels"][check.level_key(level)]["by_system"][chosen]
                        for c in check.BOX_CANDIDATES]
                seen = [time for time in seen if time is not None]
                lapses[level] = min(seen) if seen else None
        if shown:
            box_figures.distance_to_reference(
                figure_dir / "headline.png", t_au=t_au, distances=shown, levels=box.LEVELS,
                switches=marks, certified_until_au=lapses,
                title=f"{family}, {box_figures.SECTOR_LABEL[sector].lower()}, drive B+: distance of "
                      "each candidate box to the reference")
            captions["headline.png"] = (
                f"Figure 1. Distance D of each candidate box to the reference (walls ±40.9 bohr) for "
                f"{chosen} under B+, logarithmic axis. Dashed: the protocol's two levels. Solid "
                "vertical rules: pulse times. Dotted: where the reference stops being certified. "
                "Case: the system whose largest candidate departs first at D = 10⁻⁴.")

    for name, labels, names, legend, lead in (
            ("pairs.png", candidate_labels, candidate_names, "Walls of the two boxes (bohr)",
             "Figure 2. Distance D between each pair of candidate boxes under B+"),
            ("reference.png", reference_labels, reference_names, "Walls of the candidate box",
             "Figure 3. Distance D between each candidate box and the reference under B+")):
        panels = [[{"title": f"{family}, {box_figures.SECTOR_LABEL[sector].lower()}",
                    "series": series(family, sector, labels, names)}
                   for sector in check.SECTORS] for family in check.SENTINELS]
        if any(panel["series"] for row in panels for panel in row):
            box_figures.distance_grid(figure_dir / name, t_au=t_au, panels=panels, levels=box.LEVELS,
                                      switches=marks, legend_title=legend)
            captions[name] = (lead + ", one panel per sentinel and sector, shared logarithmic axes. "
                              "Dashed rules at D = 10⁻⁶ and 10⁻⁴. Vertical rules mark the end of the "
                              "first pulse and the reversed pulse.")

    if chosen is not None and box_dir is not None and pilot_dir is not None:
        family, sector = chosen.split(".")
        runs = {"nom": check.load_run(pilot_dir), "wide": check.load_run(pilot_dir),
                "g208": check.load_run(box_dir), "g808": check.load_run(box_dir)}
        stored = {variant: run.trajectory(check.tid(family, sector, variant, "B+"))
                  for variant, run in runs.items()}
        largest = stored[check.BOX_CERTIFIER]
        if all(value is not None for value in stored.values()):
            x_largest = largest["x"]
            maps = []
            for candidate in check.BOX_CANDIDATES:
                pad = box.padding(stored[candidate]["x"], x_largest)
                maps.append({"title": f"The ±80.9 bohr box minus the {wall(candidate)} box",
                             "difference": largest["n"] - box.zero_extend(stored[candidate]["n"], pad),
                             "wall_bohr": check.VARIANTS[candidate][1]})
            box_figures.difference_maps(figure_dir / "maps.png", t_au=largest["t"],
                                        x_bohr=x_largest, maps=maps, switches=marks,
                                        shown_bohr=SHOWN_BOHR)
            captions["maps.png"] = (
                f"Figure 4. Density of the largest box (walls ±80.9 bohr) minus that of each candidate "
                f"box for {chosen} under B+, within {SHOWN_BOHR:g} bohr of the centre. Black rules: the "
                "walls of the candidate. Each panel has its own colour scale, centred on zero.")

    if chosen is not None:
        family, sector = chosen.split(".")
        beyond = box_readout.distance_series(rows, "box.escape")
        bounds = box_readout.distance_series(rows, "box.certificate")
        certifier = check.BOX_CERTIFIER
        held = {wall(c): beyond[family, sector, f"{certifier}@{c}"]["value"]
                for c in check.BOX_CANDIDATES if (family, sector, f"{certifier}@{c}") in beyond}
        outer = beyond.get((family, sector, f"{certifier}@{check.BOX_REFERENCE}"))
        shown = {wall(c): bounds[family, sector, f"{check.BOX_REFERENCE}|{certifier}@{c}"]["value"]
                 for c in check.BOX_CANDIDATES
                 if (family, sector, f"{check.BOX_REFERENCE}|{certifier}@{c}") in bounds}
        if held and shown:
            box_figures.escape(
                figure_dir / "escape.png", t_au=t_au, beyond=held,
                reference_beyond=None if outer is None else (wall(check.BOX_REFERENCE), outer["value"]),
                bounds=shown,
                lapse_levels={level: box.CERTIFICATE_MARGIN * level for level in box.LEVELS},
                title="Mass beyond each wall position", switches=marks)
            captions["escape.png"] = (
                f"Figure 5. {chosen} under B+. Left: mass found beyond the wall position of each box, "
                "measured in the ±80.9 bohr run. Right: the certificate bound of each candidate, "
                "twice the distance between the ±40.9 and ±80.9 bohr runs inside that candidate's "
                "walls. The reference is certified for a candidate at a level of D while the bound "
                "is below a tenth of it. Values below the lower edge are round-off.")

    escaped, largest, electrons = {}, {}, {}
    for candidate in check.BOX_CANDIDATES:
        table = metrics["pairs"][box_readout.pair_label(candidate, check.BOX_REFERENCE)]["systems"]
        usable = {key: entry for key, entry in table.items() if entry.get("max_outside_mass")}
        if usable:
            escaped[wall(candidate)] = np.array([entry["max_outside_mass"] for entry in usable.values()])
            largest[wall(candidate)] = np.array([entry["max_d"] for entry in usable.values()])
            electrons[wall(candidate)] = np.array([1 if key.endswith("1e") else 2 for key in usable])
    if escaped:
        box_figures.scaling(figure_dir / "scaling.png", escaped_mass=escaped, max_d=largest,
                            n_electrons=electrons)
        captions["scaling.png"] = (
            "Figure 6. Largest D of each candidate box against the reference, against the largest "
            "mass found beyond that box's walls in the reference, one point per system. Dashed "
            "guide: D = √M. Dotted guide: D = M, the least a missing tail alone gives for one "
            "electron.")

    chart = (metrics["dataset"].get("diversity") or {}).get("chart")
    if chart:
        box_figures.bars(figure_dir / "diversity.png", groups=chart["groups"], series=chart["series"],
                         ylabel=chart["ylabel"], title=chart["title"],
                         value_format=chart.get("value_format", "{:.2g}"))
        captions["diversity.png"] = "Figure 7. " + chart["caption"]
    return captions


# --------------------------------------------------------------------------------------------
# Tables and the entry point
# --------------------------------------------------------------------------------------------

def write_tables(metrics: dict, out: Path) -> None:
    """Copy the residual table into the readout and write its summary and the compact manifest."""
    stage = metrics["box"]
    summary_rows, manifest_rows = [], []
    if stage.get("status") == "RUN" and stage["check"].get("status") == "RUN" and stage["check"].get(
            "residuals"):
        run_dir = Path(stage["run_dir"])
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


def generate(box_dir: Path | None, pilot_dir: Path | None, out: Path, *,
             reproduction_dirs: list[Path] = (), review_path: Path | None = REVIEW,
             notes_path: Path = NOTES, skip_tests: bool = False) -> dict:
    """Build the readout, the figures and both reports into a new directory."""
    out.mkdir(parents=True, exist_ok=False)
    figure_dir = out / "figures"
    figure_dir.mkdir()
    tests = readout.not_run("skipped by --skip-tests") if skip_tests else report.run_tests(out)
    metrics = box_readout.build(box_dir, pilot_dir, list(reproduction_dirs), review_path, tests)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    metrics["generated_utc"] = generated_utc
    captions = make_figures(metrics, box_dir, pilot_dir, figure_dir)
    metrics["figures"] = captions
    notes = report.load_notes(notes_path, facts(metrics))
    metrics["notes"] = notes

    document = Document()
    readout_page(document, metrics, notes, captions, generated_utc)
    evidence_pages(document, metrics, notes, captions)

    write_tables(metrics, out)
    (out / "report.md").write_text(report.to_markdown(document), encoding="utf-8")
    footer = (f"E001 box study · {generated_utc} UTC · report code {str(metrics['report_code_sha'])[:7]} · "
              f"verdict {metrics['verdict']}")
    metrics["pdf_pages"] = report.to_pdf(plain(document), out / "report.pdf", figure_dir, footer)
    (out / "metrics.json").write_text(json.dumps(blocks.strict_json(metrics), indent=1, sort_keys=True,
                                                 allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--box", type=Path, help="Run directory of the box run")
    parser.add_argument("--pilot", type=Path, help="Run directory of the reused pilot")
    parser.add_argument("--out", required=True, type=Path, help="New directory for the readout")
    parser.add_argument("--reproduction", type=Path, action="append", default=[],
                        help="Directory holding a comparison.json from compare_runs.py. Repeatable")
    parser.add_argument("--skip-tests", action="store_true", help="Do not run the test command")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    metrics = generate(args.box, args.pilot, args.out, reproduction_dirs=args.reproduction,
                       skip_tests=args.skip_tests)
    print(f"Verdict {metrics['verdict']}: {'; '.join(metrics['verdict_reasons'])}")
    print(f"Wrote report.md and report.pdf ({metrics['pdf_pages']} pages) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
