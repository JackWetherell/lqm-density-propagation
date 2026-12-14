"""Write the E001 lab report for Jack from measured results.

Run from the project root after the runs have been checked:

    python experiments/E001/report.py --calibration runs/E001/cal-001 --pilot runs/E001/pilot-001 --out runs/E001/pilot-001/readout

Writes report.md and report.pdf from one document model, with metrics.json, residuals.csv,
residuals_summary.csv, a compact manifest, the test log and the figures. If the pilot has not
run, omit --pilot and the report covers what exists. Evidence that is missing is shown as NOT
RUN with a reason and an owner. Nothing is simulated and no number is typed by hand: the
interpretation in report_notes.md may only quote measured values by name.

Section 9 of brief.md is the specification. Hartree atomic units.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import blocks
import check
import figures
import pages
import readout
import schema
from distance import density_distance

log = logging.getLogger("e001.report")

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
NOTES = HERE / "report_notes.md"
REVIEW = HERE / "review"  # searched for the scorecard that reviewed the calibration shown
QUESTION = ("Can we generate reproducible, numerically resolved density responses across unseen "
            "one-dimensional potentials, and how hard are they to forecast from a ground-state start?")
SCOPE = ("This pilot can establish that the implementation agrees with an independent route, how "
         "well twelve development families are resolved, and how hard drive-blind baselines find "
         "them. It cannot establish accuracy on unseen systems or any learned predictability: no "
         "model has been trained.")
SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
TEST_COMMAND = ("-m", "pytest", "-q", "experiments/E001", "agent_connection")
MIN_READOUT_FIGURE = 0.20  # smallest height of the page-1 figure, as a fraction of the page
SHOWN_BOHR = 8.0  # the heat maps show positions within this distance of the centre
MAX_READOUT_FAILURES = 6  # entries of the page-1 failures row before it points to the evidence


# --------------------------------------------------------------------------------------------
# Formatting. Every number in either report goes through these.
# --------------------------------------------------------------------------------------------

def sci(value: float | None, digits: int = 1) -> str:
    """Format a number as, for example, 6.0 × 10⁻¹⁴. None and NaN become "not measured"."""
    if value is None or not np.isfinite(value):
        return "not measured"
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return f"{mantissa} × 10{str(int(exponent)).translate(SUPERSCRIPT)}"


COUNT_UNITS = frozenset({"checks", "files", "problems", "trajectories", "intervals", "frames",
                         "rows", "arrays", "findings", "windows", "pairs", "1 = yes"})


def measured(value: float | None, units: str) -> str:
    """Format a measured value for a table: a whole number for a count, otherwise as `sci`."""
    if value is not None and np.isfinite(value):
        if units in COUNT_UNITS:
            return f"{value:g}"
        if 1e-3 <= abs(value) < 1e4:
            return f"{value:.4g}"
    return sci(value, 2)


def limit(value: float | None, direction: str, units: str) -> str:
    """Format a threshold with its direction, writing an exact power of ten as 10⁻⁶."""
    if value is None:
        return "none"
    sign = "≥ " if direction == "min" else "≤ "
    if value == 0 or units in COUNT_UNITS:
        return sign + f"{value:g}"
    mantissa, exponent = f"{abs(value):.6e}".split("e")
    if float(mantissa) == 1.0:
        return sign + ("−" if value < 0 else "") + "10" + str(int(exponent)).translate(SUPERSCRIPT)
    return sign + sci(value, 1)


def fixed(value: float | None, digits: int = 2) -> str:
    """Format a number with fixed decimals. None and NaN become "not measured"."""
    if value is None or not np.isfinite(value):
        return "not measured"
    return f"{value:.{digits}f}"


def located(entry: dict | None, units: str = "") -> str:
    """Format a worst-case record as value, case and time."""
    if not entry or entry.get("status") == "NOT RUN":
        return missing(entry)
    where = entry["case"] + ("" if entry.get("time_au") is None else f", t = {entry['time_au']:.2f} a.u.")
    return f"{sci(entry['value'])}{units} at {where}"


def missing(entry: dict | None) -> str:
    """Format the explicit record of evidence that does not exist."""
    if not entry:
        return "NOT RUN (no record). Owner: Claude Code"
    return f"NOT RUN ({entry.get('reason', 'no reason recorded')}). Owner: {entry.get('owner', 'Claude Code')}"


def mebibytes(n_bytes: float | None) -> str:
    return "not measured" if n_bytes is None else f"{n_bytes / 2**20:.1f} MiB"


# --------------------------------------------------------------------------------------------
# Document model: one list of elements, rendered twice.
# --------------------------------------------------------------------------------------------

class Document(list):
    """A report as a list of elements. Markdown and PDF are both rendered from this list."""

    def h(self, level: int, text: str) -> None:
        self.append(("h", level, text))

    def p(self, text: str) -> None:
        self.append(("p", text))

    def table(self, header: list[str], rows: list[list[str]], widths: list[float]) -> None:
        self.append(("table", header, [[str(cell) for cell in row] for row in rows], widths))

    def figure(self, name: str, caption: str) -> None:
        self.append(("figure", name, caption))

    def page_break(self, *, single_sheet: bool = False) -> None:
        self.append(("page", single_sheet))


def to_markdown(document: Document) -> str:
    """Render the document as Markdown. Figures are linked from the figures folder."""
    lines = []
    for element in document:
        kind = element[0]
        if kind == "h":
            lines += ["#" * element[1] + " " + element[2], ""]
        elif kind == "p":
            lines += [element[1], ""]
        elif kind == "table":
            _, header, rows, _ = element
            lines.append("| " + " | ".join(header) + " |")
            lines.append("| " + " | ".join("---" for _ in header) + " |")
            lines += ["| " + " | ".join(cell.replace("|", "\\|").replace("\n", "<br>") for cell in row)
                      + " |" for row in rows]
            lines.append("")
        elif kind == "figure":
            lines += [f"![{element[2]}](figures/{element[1]})", "", f"*{element[2]}*", ""]
    return "\n".join(lines).rstrip() + "\n"


def to_pdf(document: Document, path: Path, figure_dir: Path, footer: str) -> int:
    """Render the document as a PDF. Returns the number of pages.

    Raises pages.Overflow if a page declared single-sheet does not fit: the experimental
    readout has to fit on one sheet.
    """
    pdf = pages.Document(path, footer=footer)
    started = False
    for element in document:
        kind = element[0]
        if kind == "page":
            pdf.new_page(single_sheet=element[1])
            started = True
            continue
        if not started:
            pdf.new_page()
            started = True
        if kind == "h":
            pdf.heading(element[2], element[1])
        elif kind == "p":
            pdf.paragraph(element[1])
        elif kind == "table":
            pdf.table(element[1], element[2], element[3], bold_first_column=True)
        elif kind == "figure":
            if pdf.single_sheet:
                # On the one-sheet readout the figure takes the room that is left. Below a
                # fifth of the page it would no longer be legible, and that is an overflow.
                room = pdf.remaining() - len(pdf.wrap(element[2], 1 - 2 * pages.MARGIN, 7.5)) * 0.012 - 0.02
                if room < MIN_READOUT_FIGURE:
                    # A readout with many failures to list keeps the failures on the sheet and
                    # says where its figure went. It never fails to render for that reason.
                    pdf.paragraph("Figure 1 is on the next page. The entries above leave no room "
                                  "for a legible figure on this sheet.")
                    pdf.new_page()
                    pdf.image(figure_dir / element[1], element[2], max_height=0.55)
                else:
                    pdf.image(figure_dir / element[1], element[2], max_height=room)
            else:
                pdf.image(figure_dir / element[1], element[2], max_height=0.55)
    return pdf.close()


# --------------------------------------------------------------------------------------------
# Interpretation supplied by the lead, quoting measured values by name only.
# --------------------------------------------------------------------------------------------

def facts(metrics: dict) -> dict[str, str]:
    """Return the named, formatted measured values that the notes may quote.

    Every check of both stages is here under `cal_<id>` or `pilot_<id>`, with the dots of the
    ID written as underscores: the worst value with its case and time, and `..._value` for the
    number alone. The rest are the totals and extremes the discussion needs.
    """
    reliability = metrics["reliability"]
    values = {
        "verdict": metrics["verdict"],
        "worst_independent_d": located(reliability["independent_route"]),
        "worst_number_drift": located(reliability["number_drift"]),
        "min_density": located(reliability["minimum_density"], " bohr⁻¹"),
        "worst_half_time_step_d": located(reliability["half_time_step"]),
    }
    for prefix, stage in (("cal", metrics["calibration"]), ("pilot", metrics["pilot"])):
        if stage.get("status") != "RUN":
            continue
        resources = stage["resources"]
        values[f"{prefix}_run"] = stage["run_id"]
        values[f"{prefix}_code"] = str(stage["code_sha"])[:7]
        values[f"{prefix}_wall_s"] = fixed(resources.get("wall_s"), 0)
        values[f"{prefix}_peak_mib"] = fixed(resources.get("peak_rss_mib"), 0)
        values[f"{prefix}_disk"] = mebibytes(resources.get("run_dir_bytes"))
        values[f"{prefix}_state_files"] = str(resources.get("wavefunction_files_written"))
        if stage["check"].get("status") != "RUN":
            continue
        covered = stage["check"]["coverage"]
        values[f"{prefix}_stored"] = f"{covered['present']} of {covered['expected']}"
        values[f"{prefix}_verdict"] = stage["check"]["verdict"]
        for record in stage["check"]["checks"]:
            key = f"{prefix}_{record['id'].replace('.', '_')}"
            worst = record["worst"]
            values[key] = "no value" if worst is None else (
                f"{measured(worst['value'], record['units'])} at {worst['case']}"
                + ("" if worst["time_au"] is None else f", t = {worst['time_au']:.2f} a.u."))
            values[key + "_value"] = "no value" if worst is None else measured(worst["value"],
                                                                              record["units"])
    calibration_check = metrics["calibration"].get("check", {})
    if "faults" in calibration_check:
        caught = [fault["caught"] for fault in calibration_check["faults"]]
        values["cal_faults_caught"] = f"{sum(caught)} of {len(caught)}"
    frozen = calibration_check.get("frozen_hashes", {})
    if frozen.get("status") == "RUN":
        states = list(frozen["files"].values())
        values["cal_frozen_match"] = f"{states.count('match')} of {len(states)}"

    review = metrics["review"]
    if review.get("status") == "RUN":
        for key, count in review["predictions"].items():
            values[f"predictions_{key}"] = str(count)
        expected = [c["as_expected"] for c in review["corruptions"]]
        values["corruptions_as_predicted"] = f"{sum(expected)} of {len(expected)}"
        values["review_recommendation"] = review["recommendation"]
    if isinstance(metrics["reproductions"], list):
        for comparison in metrics["reproductions"]:
            key = "repro_" + comparison["reproduction_run"].replace("-", "_")
            values[key + "_d"] = sci((comparison["worst"] or {}).get("max_d"))
            values[key + "_n"] = str(comparison["trajectories_compared"])
            values[key + "_identical"] = str(comparison["bitwise_identical"])

    for sector, floor in metrics["floors"].items():
        if "floor" in floor:
            values[f"floor_{sector}"] = sci(floor["floor"], 0)
    sentinels = reliability["sentinels"]
    if sentinels.get("status") == "MEASURED":
        for variant, name in (("wide", "box"), ("fine", "grid")):
            worst = sentinels["worst"][variant]
            values[f"worst_{name}_ratio"] = ("not measured" if worst is None else
                                             f"{fixed(worst['ratio'], 3)} for {worst['system']}")
            raw = [(row["details"].get(f"{variant}.B+") or {}).get("max_raw_d")
                   for row in sentinels["rows"]]
            raw = [value for value in raw if value is not None]
            values[f"largest_{name}_d"] = sci(max(raw)) if raw else "not measured"
        outside = [(row["details"].get("wide.B+") or {}).get("max_mass_outside_nominal_box", 0.0)
                   for row in sentinels["rows"]]
        values["largest_mass_outside"] = sci(max(outside))
        ends = [row["end_density_nom"] for row in sentinels["rows"]
                if row.get("end_density_nom") is not None]
        starts = [row["end_density_initial"] for row in sentinels["rows"]
                  if row.get("end_density_initial") is not None]
        if ends and starts:
            values["largest_end_density"] = sci(max(ends))
            values["largest_initial_end_density"] = sci(max(starts))
        values["readiness_ratio"] = f"{sentinels['criterion']:g}"
        for level in readout.DEPARTURE_LEVELS:
            times = [(row.get("wide_first_above") or {}).get(f"{level:g}") for row in sentinels["rows"]]
            times = [time for time in times if time is not None]
            if times:
                # d6 and d4: the times at which D first exceeds 1e-6 and 1e-4.
                name = f"box_departure_d{round(-np.log10(level))}"
                values[name + "_earliest"] = fixed(min(times), 2)
                values[name + "_latest"] = fixed(max(times), 2)
    for key, entry in metrics.get("admission_extremes", {}).items():
        unit = " Ha" if key.endswith("_ha") else ""
        values[f"extreme_{key}"] = f"{measured(entry['value'], 'hartree')}{unit} ({entry['system']})"
    projection = metrics["projection"]
    if projection.get("status") == "ESTIMATE":
        values["dataset_v1_hours"] = fixed(projection["wall_hours"], 1)
        values["dataset_v1_gib"] = fixed(projection["disk_gib"], 2)
        for sector in check.SECTORS:
            values[f"seconds_per_trajectory_{sector}"] = fixed(projection[sector]["mean_wall_s"], 2)

    classes = metrics["class_summary"]
    if classes:
        values["resolved_total"] = (f"{sum(c['resolved'] for c in classes)} of "
                                    f"{sum(c['driven_planned'] for c in classes)}")
        medians = [c["median_response"] for c in classes if "median_response" in c]
        values["median_response_low"], values["median_response_high"] = sci(min(medians)), sci(max(medians))
        weakest = min((c["weakest"] for c in classes if "weakest" in c), key=lambda w: w["S"])
        values["weakest_case"] = f"{weakest['family']} {weakest['drive']}"
        values["weakest_response"] = sci(weakest["S"])
        for name, label in (("copy_exact_history", "copy"), ("linear_exact_history", "linear")):
            ratios = [c["forecast"][name]["median_R"] for c in classes
                      if "median_R" in c.get("forecast", {}).get(name, {})]
            worst = [c["forecast"][name]["worst_R"] for c in classes
                     if "worst_R" in c.get("forecast", {}).get(name, {})]
            if ratios:
                values[f"{label}_R_low"], values[f"{label}_R_high"] = (fixed(min(ratios), 4),
                                                                      fixed(max(ratios), 4))
                values[f"{label}_R_worst_family"] = fixed(max(worst), 4)
    for summary in classes:
        key = f"{summary['sector']}_{summary['class']}"
        values[f"resolved_{key}"] = f"{summary['resolved']} of {summary['driven_planned']}"
        if "median_response" in summary:
            values[f"median_response_{key}"] = sci(summary["median_response"])
    return values


def load_notes(path: Path, named: dict[str, str]) -> dict[str, str]:
    """Read the lead's interpretation: `## key` headings, each followed by its text.

    Text may quote measured values as {name}. An unknown name is an error, so a sentence
    cannot carry a number that the measurement did not produce.
    """
    if not path.exists():
        return {}
    notes, key = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            key = line[3:].strip()
            notes[key] = []
        elif key is not None:
            notes[key].append(line)
    return {key: "\n".join(lines).strip().format_map(named) for key, lines in notes.items()}


def note(notes: dict[str, str], key: str) -> str:
    """Return one note, or the explicit statement that the lead has not written it."""
    return notes.get(key) or "NOT WRITTEN. Owner: Claude Code"


# --------------------------------------------------------------------------------------------
# Building the document
# --------------------------------------------------------------------------------------------

def stage_line(stage: dict) -> str:
    if stage.get("status") != "RUN":
        return missing(stage)
    if stage["check"].get("status") != "RUN":
        return f"{stage['run_id']} at code {str(stage['code_sha'])[:7]}, {missing(stage['check'])}"
    return (f"{stage['run_id']} at code {str(stage['code_sha'])[:7]}, {stage['check']['check_id']} "
            f"{stage['check']['verdict']} by the checker at "
            f"{str(stage['check']['checker_code_sha'])[:7]}")


def readout_page(document: Document, metrics: dict, notes: dict[str, str], has_headline: bool,
                 headline_caption: str, generated_utc: str) -> None:
    """Page 1: the decision first, then the evidence, on one sheet."""
    calibration, pilot = metrics["calibration"], metrics["pilot"]
    document.page_break(single_sheet=True)
    document.h(1, "E001 · Ground-truth electron density trajectories · Experimental readout")
    document.p(f"Brief Revision 1, SHA-256 {metrics['brief_sha256'][:12]}. Report generated "
               f"{generated_utc} UTC at report code {str(metrics['report_code_sha'])[:7]}. "
               f"Calibration: {stage_line(calibration)}. Pilot: {stage_line(pilot)}. "
               f"Author: {metrics['author']}. Independent reviewer: {metrics['independent_reviewer']}.")
    document.h(2, f"Verdict: {metrics['verdict']}")
    document.p("Reason: " + "; ".join(metrics["verdict_reasons"]) + ". Jack makes the scientific decision.")

    sample = metrics["sample"]
    if sample.get("status") == "NOT RUN":
        sample_text = missing(sample)
    else:
        sample_text = " ".join(
            f"{figures.SECTOR_LABEL[sector]}: {c['families_accepted']} of {c['families_attempted']} "
            f"families accepted, {len(c['families_quarantined'])} quarantined"
            f"{' (' + ', '.join(c['families_quarantined']) + ')' if c['families_quarantined'] else ''}; "
            f"{c['trajectories_stored']} of {c['trajectories_planned']} trajectories stored."
            for sector, c in sample.items())

    reliability = metrics["reliability"]
    sentinels = reliability["sentinels"]
    if sentinels.get("status") == "MEASURED":
        worst = sentinels["worst"]
        sensitivity = (f"Largest induced-response discrepancy against the wider box "
                       f"{fixed(worst['wide']['ratio'], 3) if worst['wide'] else 'not measured'}"
                       f"{' (' + worst['wide']['system'] + ')' if worst['wide'] else ''} and the finer grid "
                       f"{fixed(worst['fine']['ratio'], 3) if worst['fine'] else 'not measured'}"
                       f"{' (' + worst['fine']['system'] + ')' if worst['fine'] else ''}, proposed limit "
                       f"{sentinels['criterion']:g}. Half time step: D {located(reliability['half_time_step'])}, "
                       f"limit 10⁻⁶.")
    else:
        sensitivity = "Grid and box sensitivities: " + missing(sentinels)
    reliability_text = (
        f"Worst D against the independent route {located(reliability['independent_route'])}, limit 10⁻⁶. "
        f"Largest particle-number error {located(reliability['number_drift'])}, limit 10⁻⁸. "
        f"Smallest density {located(reliability['minimum_density'], ' bohr⁻¹')}, limit −10⁻¹² bohr⁻¹. "
        + sensitivity)

    classes = metrics["class_summary"]
    final = readout.FINAL_HORIZON_AU
    if classes:
        signal_parts, forecast_parts = [], []
        for sector in check.SECTORS:
            rows = [c for c in classes if c["sector"] == sector]
            resolved = ", ".join(f"{c['class']} {c['resolved']}/{c['driven_planned']}" for c in rows)
            weakest = min((c["weakest"] for c in rows if "weakest" in c), key=lambda w: w["S"],
                          default=None)
            medians = [c["median_response"] for c in rows if "median_response" in c]
            signal_parts.append(
                f"{figures.SECTOR_LABEL[sector]}: resolved at {final:g} a.u. {resolved}; median S by class "
                f"{', '.join(sci(m) for m in medians)}; weakest driven case "
                + (f"{weakest['family']} {weakest['drive']} with S = {sci(weakest['S'])}." if weakest
                   else "not measured."))
            parts = []
            for name, label in (("copy_exact_history", "copy"), ("linear_exact_history", "linear"),
                                ("free_rollout_from_rest", "free rollout from rest")):
                ratios = [c["forecast"][name]["median_R"] for c in rows
                          if "forecast" in c and "median_R" in c["forecast"].get(name, {})]
                parts.append(f"{label} R = {fixed(float(np.median(ratios)), 4) if ratios else 'not quoted'}")
            forecast_parts.append(f"{figures.SECTOR_LABEL[sector]}, median over classes at {final:g} a.u.: "
                                  + ", ".join(parts) + ".")
        signal_text = " ".join(signal_parts)
        forecast_text = (" ".join(forecast_parts) + " Copy and linear use exact histories one step "
                         "ahead. From rest both stay at the initial density, so they are one comparator "
                         "with R = 1 by construction.")
    else:
        signal_text = forecast_text = missing(pilot if pilot.get("status") != "RUN" else None)

    resource_parts = []
    for name, stage in (("Calibration", calibration), ("Pilot", pilot)):
        if stage.get("status") != "RUN":
            resource_parts.append(f"{name}: {missing(stage)}.")
            continue
        r = stage["resources"]
        resource_parts.append(
            f"{name}: wall {fixed(r['wall_s'], 0)} s, CPU {fixed(r['cpu_s'], 0)} s, peak RAM "
            f"{fixed(r['peak_rss_mib'], 0)} MiB, {mebibytes(r.get('run_dir_bytes'))} on disk, "
            f"{r.get('wavefunction_files_written', 'not measured')} wavefunction files written.")
    projection = metrics["projection"]
    if projection.get("status") == "ESTIMATE":
        resource_parts.append(f"Estimate for Dataset v1 (3,360 trajectories, one process): "
                              f"{fixed(projection['wall_hours'], 1)} h and "
                              f"{fixed(projection['disk_gib'], 2)} GiB.")
    failures = [f"{name}: {', '.join(stage['check']['failed_checks'])}"
                for name, stage in (("calibration", calibration), ("pilot", pilot))
                if stage.get("status") == "RUN" and stage["check"].get("failed_checks")]
    failures += [f"{name}: {stage['check']['reason']}"
                 for name, stage in (("calibration", calibration), ("pilot", pilot))
                 if stage.get("status") == "RUN" and stage["check"].get("status") == "NOT RUN"]
    review = metrics["review"]
    if review.get("status") == "RUN" and review.get("recommendation") != "pass":
        failures.append(f"the independent reviewer recommends: {review.get('recommendation')}")
    failures += [f"{row['id']}: {row['note']}" for row in metrics["scale_up_rule"]["conditions"]
                 if row["status"] == "NOT MET" and row.get("note")]

    shown, more = failures[:MAX_READOUT_FAILURES], len(failures) - MAX_READOUT_FAILURES
    failure_text = "; ".join(item if len(item) <= 220 else item[:217] + "..." for item in shown)
    if more > 0:
        failure_text += f"; and {more} more, listed in the evidence pages"
    document.table(["Readout row", "Measured"], [
        ["Question", QUESTION],
        ["Finding", note(notes, "finding") + " " + SCOPE],
        ["Completed sample", sample_text],
        ["Numerical reliability", reliability_text],
        ["Physical signal", signal_text],
        ["Forecast difficulty", forecast_text],
        ["Resources", " ".join(resource_parts)],
        ["Failures", failure_text if failures else "No mandatory check failed in the runs shown."],
        ["Recommendation", note(notes, "recommendation")],
    ], [1, 5.2])
    if has_headline:
        document.figure("headline.png", headline_caption)


def checks_table(document: Document, stage: dict) -> None:
    """One row per check: measured worst value, limit, status and worst case."""
    if stage["check"].get("error"):
        document.p(f"The check could not be completed and decided nothing: {stage['check']['error']}")
    rows = []
    for record in stage["check"]["checks"]:
        worst = record["worst"]
        shown = "no value" if worst is None else measured(worst["value"], record["units"])
        where = "" if worst is None else worst["case"] + (
            "" if worst["step"] is None else f", t = {worst['time_au']:.2f} a.u.")
        if record["first_failure"]:
            first = record["first_failure"]
            where += f". First failure {measured(first['value'], record['units'])} at {first['case']}" + (
                "" if first["step"] is None else f", t = {first['time_au']:.2f} a.u.")
        for item in record["missing"]:
            where += f". Missing {item['case']}: {item['reason']}"
        advisory = not record["mandatory"] and record["status"] != "INFO"
        rows.append([record["id"], f"{record['quantity']} ({record['units']})", shown,
                     limit(record["threshold"], record["direction"], record["units"]),
                     record["status"] + (" (advisory)" if advisory else ""), where])
    document.table(["Check", "Quantity", "Worst measured", "Limit", "Status", "Worst case"], rows,
                   [2.1, 2.2, 1.2, 0.9, 1.1, 3.2])
    document.p("INFO rows are recorded diagnostics with no limit. Advisory rows have a proposed "
               "limit that informs the decision and does not fail the check.")


def review_section(document: Document, review: dict) -> None:
    """The independent reviewer's scorecard: predictions, own corruptions and remaining gaps."""
    document.h(3, "Independent review")
    if review.get("status") != "RUN":
        document.p(missing(review))
        return
    predictions = review["predictions"]
    if review["recommendation"] != "pass":
        document.p(f"THE REVIEWER DOES NOT RECOMMEND A PASS. Its recommendation is: "
                   f"{review['recommendation']}.")
    scorecard = review.get("scorecard_file", "the scorecard given")
    document.p(f"Scorecard {scorecard}. Reviewer {review['reviewer']}, on run {review['run_id']}, "
               f"{review['check_id']}, measured at code {str(review['reviewed_code_sha'])[:7]} and "
               "checked by the checker at "
               f"{str(review.get('checker_code_sha', review['reviewed_code_sha']))[:7]}. "
               f"Recommendation: {review['recommendation']} (a recommendation: the decision is "
               "Jack's). Predictions frozen before any implementation existed: "
               f"{predictions['held']} held, {predictions['missed']} missed, "
               f"{predictions['not_testable']} not testable.")
    document.p(f"The scorecard records blind as {'yes' if review['blind'] else 'no'} and lists "
               f"{len(review['disclosures'])} disclosures beside it. The first, in the reviewer's "
               f"words: {review['disclosures'][0] if review['disclosures'] else 'none given'}")
    planted = [c for c in review["corruptions"] if not c["name"].startswith("evidence:")]
    direct = [c for c in review["corruptions"] if c["name"].startswith("evidence:")]
    document.p("The reviewer's own corruptions, each planted on a scratch copy of the run, with the "
               "expected failing checks written down and hashed before the first check ran. Every "
               "rewritten archive also fails storage.manifest, which is left out of the table.")
    document.table(["Corruption", "Mandatory checks that failed", "As predicted"],
                   [[c["name"], ", ".join(f for f in c["failed_checks"] if f != "storage.manifest")
                     or "none", "yes" if c["as_expected"] else "NO"] for c in planted],
                   [3.2, 4.2, 0.9])
    if direct:
        document.p("The reviewer's direct tests of the rule for which check counts as a run's "
                   "evidence, and of the guard on resuming a run. \"Accepted\" means the rule let "
                   "the case through, which for some cases is the gap the reviewer was showing.")
        document.table(["Case", "Refused by", "As predicted"],
                       [[c["name"].removeprefix("evidence:").strip(),
                         ", ".join(c["failed_checks"]) or "accepted",
                         "yes" if c["as_expected"] else "NO"] for c in direct], [4.2, 3.2, 0.9])
    document.h(3, "Gaps the reviewer found in the checks")
    document.p("In the reviewer's own words, where \"my route\" is its independent route:")
    for gap in review["blind_spots"]:
        document.p("• " + gap)


def evidence_pages(document: Document, metrics: dict, notes: dict[str, str], shown: set[str],
                   captions: dict[str, str]) -> None:
    """The pages after the readout, in the order section 9 gives."""
    calibration, pilot = metrics["calibration"], metrics["pilot"]

    document.page_break()
    if notes.get("revision"):
        document.h(2, "Revision note")
        document.p(notes["revision"])
    document.h(2, "1. Aim and method")
    document.p(note(notes, "aim_and_method"))

    document.h(2, "2. Calibration")
    if calibration.get("status") != "RUN" or calibration["check"].get("status") != "RUN":
        document.p(missing(calibration if calibration.get("status") != "RUN" else calibration["check"]))
    else:
        document.p(f"Run {calibration['run_id']}, {calibration['check']['check_id']}, verdict "
                   f"{calibration['check']['verdict']}. Each row gives the worst value over every "
                   "case and frame of the check, derived from the residual table.")
        checks_table(document, calibration)
        faults = calibration["check"].get("faults", [])
        document.h(3, "Planted faults")
        document.table(["Fault", "Sector", "Filed as", "Rejected by", "Caught", "Serialised"],
                       [[f["fault"], f["sector"], f["claims_to_be"],
                         ", ".join(f["failed_checks"]) or f.get("reason", "nothing"),
                         "yes" if f["caught"] else "NO", "yes" if f["serialised"] else "no"]
                        for f in faults], [2.2, 0.7, 1.6, 3.4, 0.8, 1.1])
        frozen = calibration["check"].get("frozen_hashes", {})
        if frozen.get("status") == "RUN":
            states = list(frozen["files"].values())
            matched = (f"{states.count('match')} of {len(states)} files reproduce the frozen hashes bit "
                       "for bit" + ("." if frozen["all_match"] else
                                    f"; {states.count('differs')} differ and "
                                    f"{states.count('not frozen')} were not frozen."))
        else:
            matched = missing(frozen)
        document.p("Independent outputs recomputed by the checker against the hashes the reviewer "
                   "froze before seeing the implementation: " + matched)
        review_section(document, metrics["review"])
        document.p(note(notes, "calibration"))
        if "calibration.png" in shown:
            document.figure("calibration.png", captions["calibration.png"])

    document.h(2, "3. Pilot physics")
    if pilot.get("status") != "RUN" or pilot["check"].get("status") != "RUN":
        document.p(missing(pilot if pilot.get("status") != "RUN" else pilot["check"]))
    else:
        document.p(f"Run {pilot['run_id']}, {pilot['check']['check_id']}, verdict "
                   f"{pilot['check']['verdict']}.")
        checks_table(document, pilot)
        document.p(note(notes, "pilot_physics"))
        for name in ("matched.png", "branch.png", "resolution.png", "signal.png"):
            if name in shown:
                document.figure(name, captions[name])
        sentinels = metrics["reliability"]["sentinels"]
        if sentinels.get("status") == "MEASURED":
            document.h(3, "Resolution study")
            document.table(
                ["Sentinel", "Wider box: ratio", "Wider box: largest D", "Finer grid: ratio",
                 "Finer grid: largest D", "Mass beyond the nominal walls",
                 "End-point density, nominal: start, largest (bohr⁻¹)",
                 "Wider box: D first above 10⁻⁶, 10⁻⁴ (a.u.)"],
                [[row["system"], fixed(row["wide_ratio"], 4),
                  sci((row["details"].get("wide.B+") or {}).get("max_raw_d")),
                  fixed(row["fine_ratio"], 4),
                  sci((row["details"].get("fine.B+") or {}).get("max_raw_d")),
                  sci((row["details"].get("wide.B+") or {}).get("max_mass_outside_nominal_box")),
                  f"{sci(row.get('end_density_initial'))}, {sci(row.get('end_density_nom'))}",
                  ", ".join("never" if time is None else f"{time:.2f}"
                            for time in (row.get("wide_first_above") or {}).values())]
                 for row in sentinels["rows"]],
                [0.9, 0.8, 1.0, 0.8, 1.0, 1.1, 1.8, 1.3])
            document.p("Drive B+ in every row. A ratio is the summed absolute difference of the "
                       "induced responses over the summed absolute nominal response, over space and "
                       f"time, against a proposed limit of {sentinels['criterion']:g}. The largest D "
                       "is taken over frames. The mass beyond the nominal walls is the largest "
                       "population, over time, that the wider run holds outside ±12.9 bohr. These "
                       "comparisons estimate sensitivity and are not an error bound.")

    document.h(2, "4. Dataset audit and prediction")
    if metrics["class_summary"]:
        document.table(
            ["Sector", "Class", "Driven stored", f"Resolved at {readout.FINAL_HORIZON_AU:g} a.u.",
             "Median S", "Weakest case",
             "Copy R", "Linear R"],
            [[c["sector"], c["class"], f"{c['driven_stored']} of {c['driven_planned']}",
              f"{c['resolved']} (rule: {c['resolved_needed']})", sci(c.get("median_response")),
              (f"{c['weakest']['family']} {c['weakest']['drive']}, {sci(c['weakest']['S'])}"
               if "weakest" in c else "none"),
              fixed((c.get("forecast", {}).get("copy_exact_history") or {}).get("median_R"), 4),
              fixed((c.get("forecast", {}).get("linear_exact_history") or {}).get("median_R"), 4)]
             for c in metrics["class_summary"]], [0.7, 1.2, 1.2, 1.5, 1.1, 1.8, 0.8, 0.8])
        document.p("R is the median over families of each family's median over its resolved driven "
                   "trajectories, for one-step forecasts from exact histories averaged over "
                   f"{readout.FINAL_HORIZON_AU:g} a.u. "
                   "Families are the independent samples. Consecutive windows share history and are "
                   "not counted as samples.")
    else:
        document.p("Scores: " + missing(pilot if pilot.get("status") != "RUN" else None))
    if "forecast.png" in shown:
        document.figure("forecast.png", captions["forecast.png"])
    dataset = (pilot.get("check") or {}).get("dataset") if pilot.get("status") == "RUN" else None
    if dataset:
        document.h(3, "Missing and rejected cases")
        coverage = pilot["check"]["coverage"]
        rejected = [[family, "quarantined", "; ".join(f"{system}: {', '.join(reasons)}"
                                                      for system, reasons in systems.items())]
                    for family, systems in pilot["quarantined"].items()]
        rejected += [[trajectory_id, "not admitted", ", ".join(reasons)]
                     for trajectory_id, reasons in pilot["not_admitted"].items()]
        rejected += [[trajectory_id, "missing", "planned and not stored"]
                     for trajectory_id in coverage["missing"]]
        if rejected:
            document.table(["Case", "Status", "Reason"], rejected, [1.5, 1, 5])
        else:
            document.p(f"None. All {coverage['expected']} planned trajectories are stored and no "
                       "family was quarantined.")
        document.h(3, "Dry partition and leak check")
        leaks = dataset["leak_report"]
        document.p(f"The partition is a {dataset['label']}. Rows 1 and 2 of each class are train, "
                   f"row 3 validation and row 4 test. Identifier overlaps: {len(leaks['overlap'])}. "
                   f"Duplicates at D {limit(leaks['duplicate_tol'], 'max', '1')}: "
                   f"{len(leaks['duplicates'])}. "
                   f"Pairs for manual review up to D {limit(leaks['review_tol'], 'max', '1')}: "
                   f"{len(leaks['review'])}. Initial densities are compared within a sector, "
                   "directly and mirrored, and the smaller distance is kept.")
        document.table(["Sector", "Partitions", "Pairs", "Smallest D", "Closest pair"],
                       [[c["sector"], " and ".join(c["partitions"]), c["n_pairs"],
                         sci(c["min_distance"], 2),
                         f"{c['closest']['a']['family_id']} and {c['closest']['b']['family_id']}"
                         + (" (mirrored)" if c["closest"]["mirrored"] else "")]
                        for c in leaks["comparisons"]], [0.8, 2.2, 0.8, 1.4, 2.2])
        counts = dataset["window_counts"]
        storage = pilot["check"].get("storage", {})
        document.p(f"One nominal trajectory gives {counts['one_step_with_stationary_start']} one-step "
                   f"windows with a stationary start and {counts['one_step_without']} without it, for "
                   "eight frames of history. Storage audit of the pilot directory: "
                   f"{storage.get('files', 'not measured')} files, {mebibytes(storage.get('bytes'))}, "
                   f"{storage.get('trajectory_archives', 'not measured')} trajectory archives that pass "
                   f"their audit, {storage.get('state_files', 'not measured')} files that hold or could "
                   "hold a state.")
    reproductions = metrics["reproductions"]
    document.h(3, "Reproducibility and storage")
    if isinstance(reproductions, dict):
        document.p("Clean-clone reproduction: " + missing(reproductions))
    else:
        document.table(["Recorded run, at", "Repeat, at", "Compared of planned", "Largest D",
                        "Bitwise identical", "Verdict differences", "State files", "Result",
                        "Counts towards the rule"],
                       [[f"{r['recorded_run']}, {str(r.get('recorded_code_sha'))[:7]}",
                         f"{r['reproduction_run']}{' (partial)' if r['partial'] else ''}, "
                         f"{str(r.get('reproduction_code_sha'))[:7]}",
                         f"{r['trajectories_compared']} of {r.get('trajectories_planned', 'not recorded')}",
                         sci((r["worst"] or {}).get("max_d"), 2), r["bitwise_identical"],
                         "; ".join(r["verdict_differences"]) or "none",
                         f"{r['state_files']['recorded']}, {r['state_files']['reproduction']}",
                         "PASS" if r["ok"] else "REVIEW",
                         (f"yes, {r['counts_for']}" if r.get("counts_for") and r["ok"]
                          else f"no: {r.get('count_note', 'not assessed')}")] for r in reproductions],
                       [1.3, 1.6, 1.0, 1.1, 0.8, 1.2, 0.7, 0.8, 1.9])
        document.p("Each repeat ran the brief's commands from a clean clone. The seven characters "
                   "after a run are the source revision it was measured at. A repeat counts towards "
                   "the rule only if it was measured at the recorded run's revision, covers what it "
                   "planned and was compared against the check shown in this report. State files are "
                   "given for the recorded run and then the repeat. Bitwise identity is not expected, "
                   "because iDEA's eigensolver cannot be seeded.")
    review = metrics["review"]
    document.p("Independent review: " + (missing(review) if review.get("status") == "NOT RUN"
                                         else review.get("summary", "recorded")))
    document.h(3, "Proposed readiness rule")
    document.table(["Condition", "Status", "Note"],
                   [[row["condition"], row["status"], row.get("note", "")]
                    for row in metrics["scale_up_rule"]["conditions"]], [3.6, 0.8, 3.2])
    document.p(note(notes, "strongest_counterexample"))

    document.h(2, "5. Discussion and conclusion")
    document.p(note(notes, "discussion"))
    document.p(note(notes, "conclusion"))

    document.h(2, "Appendix A. Every pilot family")
    scores = metrics["scores"]
    if scores:
        rows = []
        for trajectory_id, entry in sorted(scores.items()):
            final = readout.at_horizon(entry["forecasts"]["free_rollout_from_rest"],
                                       readout.FINAL_HORIZON_AU)
            copy = readout.at_horizon(entry["forecasts"]["copy_exact_history"], readout.FINAL_HORIZON_AU)
            linear = readout.at_horizon(entry["forecasts"]["linear_exact_history"],
                                        readout.FINAL_HORIZON_AU)
            rows.append([trajectory_id, sci(final["S"], 2), "yes" if final["resolved"] else "no",
                         sci(final["max_d"], 2), sci(copy["E"], 2), sci(linear["E"], 2),
                         "not quoted" if copy["R"] is None else fixed(copy["R"], 4),
                         "not quoted" if linear["R"] is None else fixed(linear["R"], 4)])
        document.table(["Trajectory", f"S ({readout.FINAL_HORIZON_AU:g} a.u.)", "Resolved",
                        "Max D from n₀", "Copy E", "Linear E",
                        "Copy R", "Linear R"], rows, [1.8, 1.1, 0.95, 1.2, 1.1, 1.1, 0.95, 0.95])
    else:
        document.p(missing(pilot if pilot.get("status") != "RUN" else None))

    document.h(2, "Appendix B. Commands, hashes and tables")
    document.p(note(notes, "commands"))
    lines = [f"Brief SHA-256 {metrics['brief_sha256']}."]
    for name, stage in (("Calibration", calibration), ("Pilot", pilot)):
        if stage.get("status") == "RUN":
            lines.append(f"{name} {stage['run_id']}: code {stage['code_sha']}, manifest SHA-256 "
                         f"{stage['manifest_sha256']}.")
    document.p(" ".join(lines) + " Machine-readable results: metrics.json, residuals.csv, "
               "residuals_summary.csv, manifest_compact.json and test_log.txt beside this report.")


# --------------------------------------------------------------------------------------------
# Figures and tables from the runs
# --------------------------------------------------------------------------------------------

def make_figures(metrics: dict, figure_dir: Path) -> dict[str, str]:
    """Draw every figure the evidence allows. Returns file name -> caption."""
    captions = {}
    calibration, pilot = metrics["calibration"], metrics["pilot"]
    if calibration.get("status") == "RUN":
        run = check.load_run(Path(calibration["run_dir"]))
        check_dir = Path(calibration["run_dir"]) / "checks" / calibration["check"].get("check_id", "")
        moments, distances, t = {}, {}, None
        for sector in check.SECTORS:
            moments[sector], distances[sector] = {}, {}
            for drive in ("Z", "T+", "T-"):
                stored = run.trajectory(check.tid("CAL", sector, "nom", drive))
                reference_path = check_dir / "independent" / check.reference_name(sector, "nom", drive,
                                                                                  "reference")
                if stored is None or not reference_path.exists():
                    continue
                with np.load(reference_path, allow_pickle=False) as archive:
                    reference_n = archive["n"]
                t = stored["t"]
                moments[sector][drive] = stored["X"]
                distances[sector][drive] = density_distance(
                    stored["n"], reference_n, stored["x"][1] - stored["x"][0], schema.N_ELECTRONS[sector])
        if t is not None and all(len(moments[s]) == 3 for s in check.SECTORS):
            figures.calibration(figure_dir / "calibration.png", t_au=t, moments=moments,
                                distances=distances, pulse_au=(0.0, 1.0), limit=check.DISTANCE_TOL,
                                shown_until_au=float(t[-1]))
            captions["calibration.png"] = (
                "Figure 2. Calibration on the anchor, nominal grid. Top: first moment for no drive and "
                "both tilts. Bottom: distance D between the iDEA trajectory and the independent route "
                "at every frame, logarithmic axis, against the limit of 10⁻⁶. The shaded band is the "
                "pulse, intervals 0 to 19. Frames where D is exactly zero are not drawn.")

    if pilot.get("status") != "RUN" or not metrics["scores"]:
        return captions
    run, table, scores = check.load_run(Path(pilot["run_dir"])), check.pilot_table(), metrics["scores"]

    # Headline: the two-electron reversal drive with the largest response. Rule fixed in code.
    candidates = [(readout.at_horizon(entry["response"], readout.FINAL_HORIZON_AU)["S"], trajectory_id)
                  for trajectory_id, entry in scores.items()
                  if entry["sector"] == "2e" and entry["drive"] == "B+"]
    if candidates:
        _, chosen = max(candidates)
        family = schema.parse_trajectory_id(chosen)[0]
        driven, zero = run.trajectory(chosen), run.trajectory(check.tid(family, "2e", "nom", "Z"))
        row = table[family]
        dt = float(driven["t"][1] - driven["t"][0])
        switches = [(0.0, "tilt on"), (row["m"] * dt, "tilt off"), (row["q"] * dt, "reversed tilt on"),
                    ((row["q"] + row["m"]) * dt, "off")]
        if zero is not None:
            figures.headline(figure_dir / "headline.png", title=f"{chosen}: density change and first moment",
                             x_bohr=driven["x"], t_au=driven["t"], dn_driven=driven["n"] - driven["n"][0],
                             moment_driven=driven["X"], moment_zero=zero["X"], switches=switches,
                             shown_bohr=SHOWN_BOHR)
            captions["headline.png"] = (
                f"Figure 1. {chosen}, chosen by rule: the two-electron reversal drive (B+) with the "
                f"largest response size S over {readout.FINAL_HORIZON_AU:g} a.u. Top: density change "
                "from the initial density. "
                "Bottom: first moment of the driven run and of its undriven counterpart. Vertical "
                f"rules mark the four drive switch times. Positions beyond ±{SHOWN_BOHR:g} bohr are "
                "not drawn.")

    examples = []
    for family in ("S3", "D3", "A3"):
        pair = {sector: run.trajectory(check.tid(family, sector, "nom", "T+")) for sector in check.SECTORS}
        if all(value is not None for value in pair.values()):
            examples.append({"label": f"{family} ({table[family]['class']}), tilt +",
                             "x_bohr": pair["1e"]["x"], "t_au": pair["1e"]["t"],
                             "dn": {sector: (pair[sector]["n"] - pair[sector]["n"][0])
                                    / schema.N_ELECTRONS[sector] for sector in check.SECTORS}})
    if examples:
        figures.matched_responses(figure_dir / "matched.png", examples=examples, shown_bohr=SHOWN_BOHR)
        captions["matched.png"] = (
            "Figure 3. Matched one- and two-electron responses to the same tilt in the three "
            "sentinel families, one per class. Density change per electron from the initial "
            "density. The two panels of a row share one colour scale centred on zero. Positions "
            f"beyond ±{SHOWN_BOHR:g} bohr are not drawn.")

    family = "D3"
    branch = {s: (run.trajectory(check.tid(family, s, "nom", "B+")),
                  run.trajectory(check.tid(family, s, "nom", "T+"))) for s in check.SECTORS}
    breathing = {s: run.trajectory(check.tid(family, s, "nom", "W")) for s in check.SECTORS}
    if all(b is not None and tt is not None for b, tt in branch.values()) and all(
            w is not None for w in breathing.values()):
        any_run = branch["1e"][0]
        dt = float(any_run["t"][1] - any_run["t"][0])
        figures.branch_and_breathing(
            figure_dir / "branch.png", t_au=any_run["t"],
            branch_title=f"{family}: reversal against tilt, distance D",
            separation={s: density_distance(b["n"], tt["n"], b["x"][1] - b["x"][0], schema.N_ELECTRONS[s])
                        for s, (b, tt) in branch.items()},
            branch_time_au=table[family]["q"] * dt,
            breathing_title=f"{family}: wells deepened together",
            second_moment={s: (w["X2"] - w["X2"][0]) / schema.N_ELECTRONS[s] for s, w in breathing.items()},
            pulse_end_au=table[family]["m"] * dt)
        captions["branch.png"] = (
            f"Figure 4. Family {family}. Left: distance D between the reversal drive B+ and the tilt T+, "
            "which share their past until the marked time. Frames where D is exactly zero are not "
            "drawn. Right: change of the second moment per electron under the drive W, which deepens "
            "both wells. The first moment stays near zero for this symmetric system while the density "
            "breathes.")

    sentinels = metrics["reliability"]["sentinels"]
    if sentinels.get("status") == "MEASURED" and sentinels["worst"]["fine"] is not None:
        worst_family, worst_sector = max(
            ((row["fine_ratio"] or 0) + (row["wide_ratio"] or 0), row["system"]) for row in sentinels["rows"]
        )[1].split(".")
        nominal = run.trajectory(check.tid(worst_family, worst_sector, "nom", "B+"))
        variants = {v: run.trajectory(check.tid(worst_family, worst_sector, v, "B+"))
                    for v in ("wide", "fine", "hdt")}
        if nominal is not None and all(v is not None for v in variants.values()):
            n_electrons = schema.N_ELECTRONS[worst_sector]
            dx = nominal["x"][1] - nominal["x"][0]
            pad = (variants["wide"]["n"].shape[1] - nominal["n"].shape[1]) // 2
            figures.resolution(
                figure_dir / "resolution.png", t_au=nominal["t"],
                title=f"{worst_family}.{worst_sector}, drive B+: distance to the nominal run",
                distances={
                    "Wider box": density_distance(variants["wide"]["n"],
                                                  np.pad(nominal["n"], ((0, 0), (pad, pad))), dx, n_electrons),
                    "Finer grid": density_distance(variants["fine"]["n"][:, 1::2], nominal["n"], dx, n_electrons),
                    "Half time step": density_distance(variants["hdt"]["n"][::2], nominal["n"], dx, n_electrons)},
                limit=check.DISTANCE_TOL)
            captions["resolution.png"] = (
                f"Figure 5. The worst convergence case, {worst_family}.{worst_sector} under B+, chosen "
                "as the sentinel with the largest sum of box and grid response ratios. Distance D "
                "between the nominal run and each variant at every frame. The limit applies to the "
                "half time step only.")

    families = list(table)
    response, threshold = {}, {}
    for sector in check.SECTORS:
        floor = metrics["floors"][sector].get("floor")
        if floor is None:
            continue
        threshold[sector] = 10 * floor
        response[sector] = np.array([[
            readout.at_horizon(scores[t]["response"], readout.FINAL_HORIZON_AU)["S"]
            if (t := check.tid(f, sector, "nom", d)) in scores else np.nan
            for d in readout.DRIVEN] for f in families])
    if len(response) == len(check.SECTORS):
        figures.signal(figure_dir / "signal.png", families=families, response=response,
                       threshold=threshold, horizon_au=readout.FINAL_HORIZON_AU)
        captions["signal.png"] = (
            f"Figure 6. Response size S over {readout.FINAL_HORIZON_AU:g} a.u. for the six driven "
            "trajectories of every pilot "
            "family, one row per family and one dot per drive. A filled dot is resolved: above ten "
            "times the sector's numerical floor. A hollow dot is not. The resolved threshold is "
            + " and ".join(f"{sci(threshold[s], 0)} for {figures.SECTOR_LABEL[s].lower()}"
                           for s in check.SECTORS)
            + ". Where that lies below the axis it is not drawn.")

    methods = {"Copy, exact history": "copy_exact_history", "Linear, exact history": "linear_exact_history",
               "Free rollout from rest": "free_rollout_from_rest"}
    errors = {sector: {label: np.array([[readout.at_horizon(entry["forecasts"][key], h)["E"]
                                         for h in readout.HORIZONS_AU]
                                        for entry in scores.values()
                                        if entry["sector"] == sector and entry["drive"] != "Z"])
                       for label, key in methods.items()} for sector in check.SECTORS}
    if all(values.size for by_method in errors.values() for values in by_method.values()):
        figures.forecast(figure_dir / "forecast.png", horizons_au=list(readout.HORIZONS_AU), errors=errors)
        captions["forecast.png"] = (
            "Figure 7. Forecast error E, the mean distance to the true density over the horizon, for "
            "every driven pilot trajectory. Lines are medians and bands run from the smallest to the "
            "largest. Copy and linear extrapolation predict one step ahead from exact histories. The "
            "free rollout from rest receives only the initial density and the drive schedule, and "
            "both baselines then stay at the initial density.")
    return captions


def write_tables(metrics: dict, out: Path) -> None:
    """Copy the residual tables into the readout and write the summary and compact manifest."""
    summary_rows, manifest_rows = [], []
    with (out / "residuals.csv").open("x", newline="", encoding="utf-8") as combined:
        writer_ = csv.writer(combined, lineterminator="\n")
        header_written = False
        for stage in (metrics["calibration"], metrics["pilot"]):
            if (stage.get("status") != "RUN" or stage["check"].get("status") != "RUN"
                    or not stage["check"].get("residuals")):
                continue
            run_dir = Path(stage["run_dir"])
            with (run_dir / stage["check"]["residuals"]).open(newline="", encoding="utf-8") as handle:
                rows = csv.reader(handle)
                header = next(rows)
                if not header_written:
                    writer_.writerow(header)
                    header_written = True
                writer_.writerows(rows)
            for record in stage["check"]["checks"]:
                for kind in ("worst", "first_failure"):
                    entry = record[kind]
                    if entry is not None:
                        summary_rows.append([stage["run_id"], record["id"], kind, entry["case"],
                                             "" if entry["step"] is None else entry["step"],
                                             "" if entry["time_au"] is None else f"{entry['time_au']:.6f}",
                                             f"{entry['value']:.9e}",
                                             "" if record["threshold"] is None else f"{record['threshold']:.6e}",
                                             record["status"], record["mandatory"]])
            document = check.load_run(run_dir).manifest
            for row in (document or {}).get("trajectories", []):
                manifest_rows.append({"run_id": stage["run_id"], "trajectory_id": row["trajectory_id"],
                                      "role": row["role"], "sha256": row["sha256"],
                                      "n_bytes": row["n_bytes"]})
    with (out / "residuals_summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer_ = csv.writer(handle, lineterminator="\n")
        writer_.writerow(["run_id", "comparison_id", "kind", "case", "step", "time_au", "measured",
                          "threshold", "status", "mandatory"])
        writer_.writerows(summary_rows)
    (out / "manifest_compact.json").write_text(json.dumps(manifest_rows, indent=1) + "\n", encoding="utf-8")


def run_tests(out: Path) -> dict:
    """Run the documented test command and keep its output as the test log."""
    result = subprocess.run([sys.executable, *TEST_COMMAND], cwd=PROJECT_ROOT, capture_output=True,
                            text=True)
    tail = (result.stdout + result.stderr).strip().splitlines()
    (out / "test_log.txt").write_text(
        f"$ python {' '.join(TEST_COMMAND)}\nexit status {result.returncode}\n\n"
        + result.stdout + result.stderr, encoding="utf-8")
    return {"status": "RUN", "exit_status": result.returncode, "summary": tail[-1] if tail else ""}


def generate(calibration_dir: Path | None, pilot_dir: Path | None, out: Path, *,
             reproduction_dirs: list[Path] = (), review_path: Path | None = REVIEW,
             notes_path: Path = NOTES, skip_tests: bool = False) -> dict:
    """Build the readout, the figures and both reports into a new directory."""
    out.mkdir(parents=True, exist_ok=False)
    figure_dir = out / "figures"
    figure_dir.mkdir()
    metrics = readout.build(calibration_dir, pilot_dir, list(reproduction_dirs), review_path)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    metrics["generated_utc"] = generated_utc
    metrics["tests"] = (readout.not_run("skipped by --skip-tests") if skip_tests else run_tests(out))
    captions = make_figures(metrics, figure_dir)
    metrics["figures"] = captions
    notes = load_notes(notes_path, facts(metrics))
    metrics["notes"] = notes

    document = Document()
    readout_page(document, metrics, notes, "headline.png" in captions,
                 captions.get("headline.png", ""), generated_utc)
    evidence_pages(document, metrics, notes, set(captions), captions)

    write_tables(metrics, out)
    (out / "report.md").write_text(to_markdown(document), encoding="utf-8")
    footer = (f"E001 lab report · {generated_utc} UTC · report code {str(metrics['report_code_sha'])[:7]} · "
              f"verdict {metrics['verdict']}")
    metrics["pdf_pages"] = to_pdf(document, out / "report.pdf", figure_dir, footer)
    (out / "metrics.json").write_text(json.dumps(blocks.strict_json(metrics), indent=1, sort_keys=True,
                                                 allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path, help="Run directory of the calibration")
    parser.add_argument("--pilot", type=Path, help="Run directory of the pilot, if it ran")
    parser.add_argument("--out", required=True, type=Path, help="New directory for the readout")
    parser.add_argument("--reproduction", type=Path, action="append", default=[],
                        help="Directory holding a comparison.json from compare_runs.py. Repeatable")
    parser.add_argument("--skip-tests", action="store_true", help="Do not run the test command")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    metrics = generate(args.calibration, args.pilot, args.out, reproduction_dirs=args.reproduction,
                       skip_tests=args.skip_tests)
    print(f"Verdict {metrics['verdict']}: {'; '.join(metrics['verdict_reasons'])}")
    print(f"Wrote report.md and report.pdf ({metrics['pdf_pages']} pages) to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
