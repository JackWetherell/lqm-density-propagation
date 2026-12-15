"""Generate the lab report of the E001 box study from a checked box run.

Run from the project root after run.py and check.py:

    python experiments/E001/box_report.py --box runs/E001/box-001 --pilot runs/E001/pilot-001 \
        --reproduction runs/E001/box-r01-compare-2 --out runs/E001/box-001/readout-r2b

Each --reproduction names a directory written by compare_runs.py. Without one the verdict is
BLOCKED, since no reproduction is then in evidence. The command a report was made with is
printed in the report itself.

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
import model_budget
import readout
import report
from report import Document, fixed, limit, located, measured, mebibytes, missing, note, sci

HERE = Path(__file__).resolve().parent
READOUT_REVISION = 2  # of the report of box-001. Revision 1 is kept in report-box/.
# The code that turns checked evidence into the report's numbers and words: every module of
# the experiment that is not a test, and the notes. A review of the reader names the revision
# it read, and counts only while these files are as they were then.
READER_FILES = (*sorted(path.name for path in HERE.glob("*.py") if not path.name.startswith("test_")),
                "box_notes.md")
READER_REVIEW_KEYS = ("reviewer", "reviewed_code_sha", "recommendation", "summary")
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
    """Write through which sample the reference is certified for one candidate at one level."""
    if held is None:
        return "not measured"
    if held["certified_throughout"]:
        return "throughout the run"
    through = held["certified_through_au"]
    return (("at no sample" if through is None else f"through {through:.2f} a.u.")
            + f" (first sample not certified at {held['lapses_at_au']:.2f} a.u., {held['limiting_system']})")


def protocol_revision() -> str:
    """Return the revision number written at the head of box_protocol.md."""
    match = re.search(r"Revision (\d+)", check.PROTOCOL.read_text(encoding="utf-8"))
    return match.group(1) if match else "unknown"


def through_text(entry: dict) -> str:
    """Write the last sample a box is adequate through, as a time."""
    through = entry["adequate_through_au"]
    return "no sample" if through is None else f"{through:.2f} a.u."


def adequate_text(entry: dict, *, brief: bool = False) -> str:
    """Write one adequacy entry: the last sample the box is adequate through, and what ends it.

    The duration is always that of the last sample inside the level. The first sample above
    it, or the first one the reference is not certified for, is named beside it and is never
    part of the duration. The brief form, for the one-sheet readout, gives the duration alone.
    """
    if entry["status"] == "NOT CROSSED":
        return f"the whole {entry['adequate_through_au']:g} a.u."
    if entry["status"] == "CROSSED":
        if brief:
            return through_text(entry)
        bracket = entry.get("bracket_au")
        between = ("" if not bracket or None in bracket else
                   f"; 0.9 and 1.1 of the level first passed at {bracket[0]:.2f} and {bracket[1]:.2f}")
        return (f"{through_text(entry)} (first sample above at {entry['first_excluded_au']:.2f} a.u., "
                f"{entry['limiting_system']}{between})")
    seen = ("" if entry["departure_seen_au"] is None
            else f", departure seen at {entry['departure_seen_au']:.2f} a.u.")
    span = "no sample" if entry["adequate_through_au"] is None else f"at least {through_text(entry)}"
    return f"{span}, reference not certified from {entry['first_excluded_au']:.2f} a.u.{seen}"


def reader_review(review_dir: Path | None) -> dict:
    """Return the independent review of this revision's reader, or why there is none.

    The scorecard of the box study reviews the run and its check. A revision of the report
    changes only the code that reads them, and a review of that code is recorded separately,
    in `readout-box-rN.json` beside the scorecards. It names the commit it read.
    `reader_unchanged` says whether the reader files, as they are in the working tree that
    makes the report, are the files of that commit. An uncommitted edit counts as a change.
    """
    path = None if review_dir is None else review_dir / f"readout-box-r{READOUT_REVISION}.json"
    if path is None or not path.exists():
        return readout.not_run("the reader of this revision has not been reviewed independently",
                               "claude-numerics")
    record = json.loads(path.read_text(encoding="utf-8"))
    absent = [key for key in READER_REVIEW_KEYS if key not in record]
    if absent:
        return readout.not_run(f"{path.name} lacks {', '.join(absent)}", "claude-numerics")
    unchanged = check.generator.git("diff", "--quiet", str(record["reviewed_code_sha"]), "--",
                                    *(f"experiments/E001/{name}" for name in READER_FILES)) is not None
    return {"status": "RUN", **{key: record[key] for key in READER_REVIEW_KEYS},
            "file": path.name, "reader_unchanged": unchanged}


def reader_review_text(review: dict) -> str:
    """Write the state of the reader's review as one or two sentences."""
    if review.get("status") != "RUN":
        return "Revision 2's reader has not been reviewed by it."
    text = (f"It then reviewed the reader of this revision at {str(review['reviewed_code_sha'])[:7]} "
            f"and recommends: {review['recommendation']}. {review['summary']}")
    return text if review["reader_unchanged"] else (
        text + " The reader files have changed since that review, which therefore does not cover them.")


def table_paragraph(table: dict) -> str:
    """Write what the residual table was held to and how it fared, one statement per test.

    Row counts are compared only when no hash refused the file, so a refused table is never
    described by its counts. Each hash on record is named with its own result.
    """
    text = (f"Residual table as read: {table['rows_read']:,} rows, where the check recorded "
            f"{table['rows_recorded']:,}. SHA-256 {table['sha256']}.")
    for held in table["hashes"]:
        text += (f" It {'equals' if held['equal'] else 'DIFFERS from'} the hash that "
                 f"{held['held_by']} recorded.")
    if not table["hashes"]:
        text += (" No record holds a hash of this table: its check was made before checks recorded "
                 "one, so only the row counts hold it and a changed value would not be seen.")
    elif not any(held["held_by"] == "the check" for held in table["hashes"]):
        text += " The check itself was made before checks recorded a hash of their table."
    if table["counts_compared"]:
        text += (" The row count of every comparison equals the check's." if not table["problems"]
                 else " Row counts that differ from the check's: " + "; ".join(table["problems"]) + ".")
    else:
        text += (" The table was refused before its row counts were compared: "
                 + "; ".join(table["problems"]) + ". Nothing was read from it.")
    return text + " Per-frame series that are not whole: " + (
        "none." if not table["series_not_whole"] else "; ".join(
            f"{name} ({reason})" for name, reason in table["series_not_whole"].items()) + ".")


def command_line(box_dir: Path | None, pilot_dir: Path | None, reproduction_dirs: list[Path],
                 out: Path, skip_tests: bool) -> str:
    """Return the command that makes this report, as it would be typed from the project root.

    Paths inside the project are written relative to it. A path outside it is written as its
    last component only, so a report never carries a machine's directory layout.
    """
    def shown(path: Path) -> str:
        try:
            return path.resolve().relative_to(report.PROJECT_ROOT).as_posix()
        except ValueError:
            return path.name

    parts = ["python experiments/E001/box_report.py"]
    if box_dir is not None:
        parts.append(f"--box {shown(box_dir)}")
    if pilot_dir is not None:
        parts.append(f"--pilot {shown(pilot_dir)}")
    parts += [f"--reproduction {shown(directory)}" for directory in reproduction_dirs]
    parts.append(f"--out {shown(out)}")
    if skip_tests:
        parts.append("--skip-tests")
    return " ".join(parts)


# --------------------------------------------------------------------------------------------
# Named values that the notes may quote
# --------------------------------------------------------------------------------------------

class Facts(dict):
    """Named values for the notes. An unknown name is an error, with one exception: the names
    of a worker's measure that was not made read "not measured", since their list comes from
    the measure itself and is not known without it."""

    def __init__(self, named: dict[str, str], unmeasured: tuple[str, ...] = ()) -> None:
        super().__init__(named)
        self.unmeasured = unmeasured

    def __missing__(self, key: str) -> str:
        if self.unmeasured and key.startswith(self.unmeasured):
            return "not measured"
        raise KeyError(key)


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
                "not measured" if not held else "no sample" if held["adequate_through_au"] is None
                else f"{held['adequate_through_au']:.2f}")
            named[f"first_above_{name}_{candidate}_au"] = (
                "not measured" if not held else "not crossed" if held["first_excluded_au"] is None
                else f"{held['first_excluded_au']:.2f}")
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
    named.update(finite_box_facts(metrics))
    reliability = metrics["reliability"]
    named["independent_d"] = located(reliability["independent_route"])
    named["tests"] = metrics["tests"].get("summary", "not run")
    named.update(dataset_facts(metrics))
    return Facts(named, tuple(f"{part}_" for part in ("repeats", "diversity")
                              if metrics["dataset"][part].get("status") == "NOT RUN"))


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
        times = [((held.get(c) or {}).get("levels") or {}).get(level, {}).get("adequate_through_au")
                 for c in check.BOX_CANDIDATES]
        crossed = all(((held.get(c) or {}).get("levels") or {}).get(level, {}).get("status") == "CROSSED"
                      for c in check.BOX_CANDIDATES) and None not in times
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
        for key in ("intervals", "starts", "hours", "gib"):
            named[f"{key}_{candidate}_adequate"] = "not measured"
        if entry is None:
            continue
        intervals = usable_intervals(entry)
        named[f"intervals_{candidate}_adequate"] = str(intervals)
        named[f"starts_{candidate}_adequate"] = str(usable_starts(entry))
        if projected is not None:
            share = intervals / check.VARIANTS["nom"][3]
            named[f"hours_{candidate}_adequate"] = fixed(projected["wall_hours"] * share, 1)
            named[f"gib_{candidate}_adequate"] = fixed(projected["disk_gib"] * share, 1)
    wide = costs.get("wide_simulation")
    named["hours_wide_simulation"] = fixed(wide["wall_hours"], 1) if wide else "not measured"
    named["gib_wide_simulation_whole"] = fixed(wide["disk_gib_whole"], 1) if wide else "not measured"
    named["gib_wide_simulation_central"] = fixed(wide["disk_gib_central_block"], 1) if wide else "not measured"
    reference = (costs.get("boxes") or {}).get(check.BOX_REFERENCE)
    named["wall_2e_reference"] = fixed(reference["sectors"]["2e"]["wall_s"], 1) if reference else "not measured"
    # The same driven case for L and W on the reference and the certifier: what it would cost.
    certifier = (costs.get("boxes") or {}).get(check.BOX_CERTIFIER)
    named["lw_trajectories"] = str(len(check.SENTINELS) * len(check.SECTORS) * 2 * 2)
    named["lw_minutes"] = "not measured" if not reference or not certifier else fixed(
        len(check.SENTINELS) * 2 * sum(held["sectors"][sector]["wall_s"] for held in (reference, certifier)
                                       for sector in check.SECTORS) / 60, 0)
    whole = model_budget.grid_budget(check.VARIANTS[check.BOX_REFERENCE][0])
    nominal = model_budget.grid_budget(check.VARIANTS["nom"][0])
    named["tokens_reference"] = str(whole["tokens"])
    named["budget_cost_reference"] = (
        f"{whole['multiply_adds']['total'] / nominal['multiply_adds']['total']:.1f}")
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


def usable_intervals(entry: dict) -> int:
    """Return the number of intervals a box is adequate for: the frame number of the last
    sample inside the level, since a run of K intervals ends at frame K."""
    return entry["last_adequate_step"] or 0


def usable_starts(entry: dict) -> int:
    """Return the training starts with eight targets that fit inside the adequate samples."""
    intervals = usable_intervals(entry)
    if intervals < 1:
        return 0
    return len(box_readout.windows.valid_intervals(intervals, box_readout.HISTORY, box_readout.TARGETS))


def finite_box_facts(metrics: dict) -> dict[str, str]:
    """Return the named values on the agreement of the two largest boxes, on the probe
    sensitivity and on the residual table."""
    named: dict[str, str] = {}
    agreement = metrics["agreement"]
    for candidate in check.BOX_CANDIDATES:
        held = (agreement.get("windows") or {}).get(candidate)
        worst = held["largest"] if held else None
        named[f"agreement_{candidate}"] = sci(worst["value"]) if worst else "not measured"
        named[f"agreement_{candidate}_where"] = (
            f"{worst['system']} at {worst['time_au']:.2f} a.u." if worst else "not measured")
        for name, level in (("strict", STRICT), ("rule", RULE)):
            first = held["first_above"].get(level) if held else None
            named[f"agreement_{candidate}_first_{name}"] = (
                "not measured" if not held else "at no time in the run" if first is None
                else f"at {first['time_au']:.2f} a.u. ({first['system']})")
    named["agreement_table_difference"] = sci(agreement.get("largest_difference_from_table"))
    sensitivity = metrics["sensitivity"]
    measured = sensitivity.get("status") == "MEASURED"
    named["sensitivity_radius"] = f"{sensitivity['radius_bohr']:.1f}" if measured else "not measured"
    named["sensitivity_probe_mass"] = sci(sensitivity["probe"]["mass"]) if measured else "not measured"
    named["sensitivity_probe_bound"] = sci(sensitivity["probe"]["bound"]) if measured else "not measured"
    if measured:
        moved = sensitivity["lapses_moved"]
        shifts = [abs(c["lapse_au"]["sensitivity"] - c["lapse_au"]["protocol"]) for c in moved
                  if None not in c["lapse_au"].values()]
        named["sensitivity_lapses"] = (
            "no lapse of the certificate moves" if not moved else
            f"{len(moved)} of {len(sensitivity['changes'])} lapses of the certificate move"
            + (f", by at most {max(shifts):.2f} a.u." if len(shifts) == len(moved) else ""))
        named["sensitivity_adequacy"] = ("no adequate duration changes" if sensitivity["adequacy_unchanged"]
                                         else "an adequate duration changes")
    else:
        named["sensitivity_lapses"] = named["sensitivity_adequacy"] = "not measured"
    table = metrics["table"]
    named["table_rows"] = f"{table['rows_read']:,}" if table.get("status") == "READ" else "not measured"
    named["planned_trajectories"] = str(len(check.box_ids(None)))
    named["readout_review"] = reader_review_text(metrics.get("reader_review") or {})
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
    document.h(1, f"E001 · Box study · Experimental readout · Revision {READOUT_REVISION}")
    document.p(f"Readout revision {READOUT_REVISION} of the same run and check, after Athena's review "
               f"of revision 1, which is kept unchanged. "
               f"Protocol Revision {protocol_revision()}, SHA-256 {metrics['protocol_sha256'][:12]}. "
               f"Brief Revision 1, "
               f"SHA-256 {metrics['brief_sha256'][:12]}. Report generated {generated_utc} UTC at "
               f"report code {str(metrics['report_code_sha'])[:7]}"
               f"{' WITH UNCOMMITTED CHANGES' if metrics.get('report_code_dirty') else ''}. Box run: "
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
        sensitivity = ("Adequate through the last sample inside the level of the reference (±40.9 "
                       "bohr), over six systems. The first sample above it is not counted. "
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
                  box_readout.unmeasured(table) or "none"]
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
    document.h(2, "Revision note")
    add_note(document, note(notes, "revision"))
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
    table, binding = metrics["table"], metrics["pilot"]["binding"]
    if table.get("status") == "READ":
        document.p(table_paragraph(table))
    else:
        document.p("Residual table: " + missing(table))
    document.p("Pilot given to the report: " + (
        f"{binding['run_id']}, manifest {binding['manifest_sha256'][:12]}, {binding['check_id']}, the "
        "one the box check accepted, and still a current PASS." if binding["status"] == "BOUND"
        else f"{binding['status']} ({binding['reason']}). Nothing was read from it."))
    add_note(document, note(notes, "validation"))
    reproductions = metrics["reproductions"]
    document.h(3, "Clean-clone reproduction")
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
        document.p("Two independent solves are not expected to store the same bytes, because the "
                   "eigensolver's start vector cannot be seeded. A reproduction whose files are all "
                   "bitwise identical to the recorded run's deserves a second look.")
    report.review_section(document, metrics["review"])

    document.page_break()
    document.h(2, "3. Differences between the boxes")
    add_note(document, note(notes, "differences"))
    figure(document, captions, "pairs.png")
    document.table(["Pair", "First sample above 10⁻⁶, range over the systems",
                    "First sample above 10⁻⁴, range over the systems", "Largest D",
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
    document.table(["Pair", "First sample above 10⁻⁶, range over the systems",
                    "First sample above 10⁻⁴, range over the systems", "Largest D",
                    "Response ratio", "Missing"],
                   pair_rows(metrics, against_reference + against_certifier),
                   [1.5, 2.2, 2.2, 2.2, 1.4, 0.8])
    certified, adequacy = metrics["certificate"], metrics["adequacy"]
    agreement = metrics["agreement"]
    document.h(3, "Measured: how far the two largest boxes agree")
    if agreement.get("status") != "MEASURED":
        document.p(missing(agreement))
    else:
        add_note(document, note(notes, "agreement"))
        rows = []
        for candidate, held in agreement["windows"].items():
            worst = held["largest"]
            first = [held["first_above"][level] for level in (STRICT, RULE)]
            rows.append([f"central {held['points']} points (within {wall(candidate)})",
                         f"{sci(worst['value'])} ({worst['system']}, t = {worst['time_au']:.2f} a.u.)",
                         *("never" if entry is None else f"{entry['time_au']:.2f} a.u. ({entry['system']})"
                           for entry in first)])
        document.table(["Points compared", "Largest D between the ±40.9 and ±80.9 bohr runs",
                        "First sample above 10⁻⁶", "First sample above 10⁻⁴"], rows,
                       [2.2, 3.0, 1.8, 1.4])
    document.h(3, "The protocol's certificate, and the estimate it rests on")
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
            f"ESTIMATE, not a measurement: the certifier's own walls, at ±{support['wall_bohr']:g} bohr. "
            "A wave packet on this lattice travels at 5 bohr per a.u. at most, so the bulk of "
            "anything they reflect arrives inside a candidate no earlier than "
            + ", ".join(f"{felt[c]:.1f} a.u. ({wall(c)})" for c in check.BOX_CANDIDATES)
            + ". The propagator is not exactly zero ahead of that front. Its tail falls off faster "
            "than exponentially but is there: for the free three-point lattice at dx = 0.2 bohr the "
            "amplitude 26 sites out after 1 a.u. is |J₂₆(25)|, which is not zero although the front "
            "has covered 25 sites. From those times on the protocol adds an allowance for the "
            f"certifier itself, from the mass at or beyond ±{abs(probe['from_bohr']):g} bohr at t = "
            f"{probe['time_au']:g} a.u.: at most {sci(probe['mass'])} electrons ({probe['system']}), "
            f"taken to move D inside by at most {sci(probe['bound'])}. That allowance is 2√(M/N). It is "
            "exact for one electron and leaves out a term linear in M for two, and its radius "
            "assumes emission when the pulse starts. For the record, and certifying nothing: the "
            "largest population within 1 bohr of the certifier's walls at any time is "
            f"{sci(edge['value']) if edge else 'not measured'} electrons, that of the reference's walls "
            f"{sci(support['largest_reference_edge_population'])} electrons, and the time integral of "
            f"the stored flux through ±20.9 bohr reproduces the mass beyond it to "
            f"{sci(support['largest_flux_continuity_error'])} electrons.")
    sensitivity = metrics["sensitivity"]
    document.h(3, "Sensitivity of the certificate to the probe radius")
    if sensitivity.get("status") != "MEASURED":
        document.p(missing(sensitivity))
    else:
        add_note(document, note(notes, "sensitivity"))
        rows = []
        for change in sensitivity["changes"]:
            lapse, last = change["lapse_au"], change["last_adequate_step"]
            dt_au = check.VARIANTS["nom"][2]
            rows.append([wall(change["candidate"]), LEVEL_NAME[change["level"]],
                         *(time_au(lapse[key], "never") for key in ("protocol", "sensitivity")),
                         *("no sample" if last[key] is None else f"{last[key] * dt_au:.2f} a.u."
                           for key in ("protocol", "sensitivity"))])
        document.table(
            ["Candidate box", "Level of D",
             f"First sample not certified, probe at ±{sensitivity['protocol_radius_bohr']:g} bohr (protocol)",
             f"The same, probe at ±{sensitivity['radius_bohr']:g} bohr",
             "Adequate through, protocol", f"Adequate through, probe at ±{sensitivity['radius_bohr']:g} bohr"],
            rows, [1.2, 0.9, 2.2, 1.8, 1.5, 1.8])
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
            direct = [entry["levels"][level]["against_certifier_au"] for level in (RULE, STRICT)]
            rows.append([wall(candidate), str(entry["points"]), adequate_text(entry["levels"][RULE]),
                         adequate_text(entry["levels"][STRICT]),
                         " and ".join("not measured" if value is None else value
                                      if isinstance(value, str) else f"{value:.2f} a.u."
                                      for value in direct),
                         f"{usable_intervals(entry['levels'][RULE])} of {check.VARIANTS['nom'][3]} "
                         f"intervals, {usable_starts(entry['levels'][RULE])} starts"])
        document.table(["Candidate box", "Points", "Adequate through, at D = 10⁻⁴ (the rule)",
                        "Adequate through, at D = 10⁻⁶",
                        "First sample above, against the ±80.9 box, 10⁻⁴ and 10⁻⁶",
                        "Inside the rule: intervals and starts with eight targets"],
                       rows, [1.0, 0.6, 2.5, 2.5, 1.6, 1.4])
        document.p("Adequate through: the time of the last stored sample inside the level, over the "
                   "six systems. The first sample above the level is one step of 0.05 a.u. later and "
                   "is not part of the duration, of the intervals or of the starts.")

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
            role = {check.BOX_REFERENCE: "reference only",
                    check.BOX_CERTIFIER: "certifies the reference only"}.get(variant, "candidate")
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
    if metrics.get("command"):
        document.p(f"This report was made with: {metrics['command']}")
    if not isinstance(metrics["reproductions"], dict):
        document.p("Comparisons given to it: " + "; ".join(
            f"{c['reproduction_run']} against {c['recorded_run']}" for c in metrics["reproductions"]) + ".")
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
    rows, _ = box_readout.read_table(check_dir, (metrics["box"].get("check") or {})
                                     if metrics["box"].get("status") == "RUN" else {})
    frames = box_readout.run_times()
    distances, _ = box_readout.whole_series(rows, "box.distance", frames)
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
        beyond, _ = box_readout.whole_series(rows, "box.escape", frames)
        bounds, _ = box_readout.whole_series(rows, "box.certificate", frames)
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

def write_tables(metrics: dict, out: Path, box_dir: Path | None) -> None:
    """Copy the residual table into the readout and write its summary and the compact manifest."""
    stage = metrics["box"]
    summary_rows, manifest_rows = [], []
    if stage.get("status") == "RUN" and stage["check"].get("status") == "RUN" and stage["check"].get(
            "residuals"):
        run_dir = box_dir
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
    command = command_line(box_dir, pilot_dir, list(reproduction_dirs), out, skip_tests)
    out.mkdir(parents=True, exist_ok=False)
    figure_dir = out / "figures"
    figure_dir.mkdir()
    tests = readout.not_run("skipped by --skip-tests") if skip_tests else report.run_tests(out)
    metrics = box_readout.build(box_dir, pilot_dir, list(reproduction_dirs), review_path, tests)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    metrics["generated_utc"] = generated_utc
    metrics["readout_revision"], metrics["command"] = READOUT_REVISION, command
    metrics["reader_review"] = reader_review(review_path if review_path and review_path.is_dir() else None)
    # Figures read the pilot only when it is the pilot the box check accepted.
    bound = metrics["pilot"]["binding"]["status"] == "BOUND"
    captions = make_figures(metrics, box_dir, pilot_dir if bound else None, figure_dir)
    metrics["figures"] = captions
    notes = report.load_notes(notes_path, facts(metrics))
    metrics["notes"] = notes

    document = Document()
    readout_page(document, metrics, notes, captions, generated_utc)
    evidence_pages(document, metrics, notes, captions)

    write_tables(metrics, out, box_dir)
    (out / "report.md").write_text(report.to_markdown(document), encoding="utf-8")
    footer = (f"E001 box study, readout revision {READOUT_REVISION} · {generated_utc} UTC · report code "
              f"{str(metrics['report_code_sha'])[:7]} · verdict {metrics['verdict']}")
    metrics["pdf_pages"] = report.to_pdf(plain(document), out / "report.pdf", figure_dir, footer)
    (out / "metrics.json").write_text(json.dumps(blocks.strict_json(metrics), indent=1, sort_keys=True,
                                                 allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def argument_parser() -> argparse.ArgumentParser:
    """Return the parser of the report command."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--box", type=Path, help="Run directory of the box run")
    parser.add_argument("--pilot", type=Path, help="Run directory of the reused pilot")
    parser.add_argument("--out", required=True, type=Path, help="New directory for the readout")
    parser.add_argument("--reproduction", type=Path, action="append", default=[],
                        help="Directory holding a comparison.json from compare_runs.py. Repeatable")
    parser.add_argument("--skip-tests", action="store_true", help="Do not run the test command")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = argument_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    metrics = generate(args.box, args.pilot, args.out, reproduction_dirs=args.reproduction,
                       skip_tests=args.skip_tests)
    print(f"Verdict {metrics['verdict']}: {'; '.join(metrics['verdict_reasons'])}")
    print(f"Wrote report.md and report.pdf ({metrics['pdf_pages']} pages) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
