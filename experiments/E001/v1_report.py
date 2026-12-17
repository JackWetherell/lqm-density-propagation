"""Lab report of the one-electron part of Dataset v1 (v1_protocol.md), in Markdown and PDF.

    python experiments/E001/v1_report.py --run runs/E001/v1-1e-001 \\
        --reproduction runs/E001/v1-1e-r01-compare --out runs/E001/v1-1e-001-readout

Everything the report states is computed here from the run directory, its latest check, the
frozen family table, the reviewer's scorecard and the comparison with a clean-clone repeat.
The exploratory parts, which are the figures, the response sizes, the timescales, the
baselines and the diversity measures, use the training and validation families only. The
analysis module refuses a test family, and the window module reads no density of one.

The verdict is on the evidence: READY FOR REVIEW when every condition is met, REVISE when one
is not, BLOCKED when evidence is missing. Whether the data is ready for training is a
recommendation for Jack and Athena, stated apart from the verdict. Hartree atomic units.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import blocks  # noqa: E402
import box_report  # noqa: E402
import check  # noqa: E402
import readout  # noqa: E402
import recipes  # noqa: E402
import report  # noqa: E402
import v1_analysis  # noqa: E402
import v1_figures  # noqa: E402
import v1_index  # noqa: E402
import v1_sampling  # noqa: E402
import v1_windows  # noqa: E402
from figures import AQUA, BLUE, INK, INK_SECONDARY, ORANGE, SURFACE, _save, _style, _title  # noqa: E402
from readout import not_run  # noqa: E402
from report import Document, fixed, mebibytes, sci  # noqa: E402

HERE = Path(__file__).resolve().parent
REVIEW = HERE / "review"
REVIEW_GLOB = "scorecard-v1-1e*.json"
SECTOR = "1e"
SPLITS = ("train", "validation")
# The points the first model reads, and the horizons of the free rollout. Tests shrink both.
CENTRAL_POINTS = 128
HORIZONS_AU = (1.0, 4.0, 8.0, 16.0, 32.0)
DRIVES = ("T+", "T-", "B+", "B-", "L", "W")
DRIVE_NAME = {"Z": "Z", "T+": "T+", "T-": "T−", "B+": "B+", "B-": "B−", "L": "L", "W": "W"}
CLASS_NAME = {"single": "Single well", "symmetric": "Symmetric double well",
              "asymmetric": "Asymmetric double well"}
CLASS_COLOUR = {"single": BLUE, "symmetric": ORANGE, "asymmetric": AQUA}
AFTER_REVIEW = (
    "After the review the checker was changed, with a test for each change, and the protocol "
    "became Revision 3. Fixed: the measures that only describe the physics are no longer taken "
    "for test families (finding 3); every planned one-electron trajectory must be compared with "
    "the independent route and be one the reviewer froze, whatever the hash list in the checkout "
    "holds (finding 2); a check asked for no sectors takes those the run declares (finding 5); the "
    "stored moments are held to the stored density (part of finding 6); a resume that finds an "
    "archive the run does not plan says so (finding 7); the protocol text has its own revision "
    "number (finding 8). Left open: an incomplete pairing still cannot enter the index without a "
    "person accepting a REVIEW, which matters when the two-electron sector is generated and is "
    "Jack's to decide (finding 1); the evidence rule accepts a check made from a dirty checkout "
    "(finding 4), though this run's check was made from a clean one; the stored energies and flux "
    "are held to nothing (rest of finding 6). The check shown here is the first one, made before "
    "these changes. Its outcome and residual table hold measures of the 36 test families that "
    "nobody used, and section 10 of the protocol records that.")
QUESTION = ("Is the one-electron part of Dataset v1 complete, numerically sound and ready for "
            "the first transformer, with eight frames in and eight frames out?")
RELIABILITY = (("output.number", "Particle number, every sample", "abs(number − 1)"),
               ("output.norm", "Norm, every sample", "abs(norm² − 1)"),
               ("output.min_density", "Smallest density", "bohr⁻¹"),
               ("input.v0", "Stored potential against the table", "hartree"),
               ("input.u", "Stored drive against the table", "hartree"),
               ("stationarity", "Undriven run against its first sample", "D"),
               ("reflection", "Symmetric wells: T+ against reflected T−", "D"),
               ("reflection.reversal", "Symmetric wells: B+ against reflected B−", "D"),
               ("branch.density_through_q", "B against its T through the reversal sample", "D"),
               ("v1.independent", "Every trajectory against the reviewer's independent route", "D"),
               ("v1.sum_rule", "First driven step against the lattice sum rule (not a limit)",
                "relative"))


def protocol_revision() -> str:
    match = re.search(r"Revision (\d+)", check.V1_PROTOCOL.read_text(encoding="utf-8"))
    return match.group(1) if match else "unknown"


# --------------------------------------------------------------------------------------------
# The evidence
# --------------------------------------------------------------------------------------------

def stage_of(run_dir: Path | None) -> dict:
    """Summarise the run and attach what its latest check measured."""
    stage = readout.stage_summary(run_dir, "one-electron Dataset v1")
    if stage.get("status") != "RUN":
        return stage
    record = check.load_run(run_dir).record or {}
    stage.update({"sectors": record.get("sectors"), "protocol_sha256": record.get("protocol_sha256"),
                  "families_sha256": record.get("families_sha256"),
                  "timings": timings(record.get("trajectories") or {})})
    outcome, _, _ = readout.latest_check(run_dir)
    if outcome is not None and outcome.get("stage") != "v1":
        stage["check"] = not_run(f"{stage['run_id']}: its latest check is of stage "
                                 f"{outcome.get('stage')!r}, not 'v1'")
    elif outcome is not None:
        for key in ("sectors", "independent_frozen", "frozen_hashes", "kernels", "residuals_sha256",
                    "checker_code_dirty", "protocol_sha256"):
            stage["check"][key] = outcome.get(key)
        stage["check"]["independent_compared"] = len(outcome.get("independent_cases") or [])
    return stage


def timings(trajectories: dict) -> dict:
    """Return the measured cost of a stored trajectory, from the run record."""
    walls = [entry["wall_s"] for entry in trajectories.values() if "wall_s" in entry]
    sizes = [entry["n_bytes"] for entry in trajectories.values()]
    if not walls:
        return not_run("no run record holds a timing")
    return {"status": "MEASURED", "trajectories": len(walls), "wall_s_mean": float(np.mean(walls)),
            "wall_s_max": float(np.max(walls)), "bytes_mean": float(np.mean(sizes)),
            "bytes_total": int(np.sum(sizes))}


def check_row(stage: dict, comparison_id: str) -> dict | None:
    """Return the summary of one comparison of the run's check, or None."""
    for item in (stage.get("check") or {}).get("checks") or []:
        if item["id"] == comparison_id:
            return item
    return None


def reproduction_counts(comparison: dict, stage: dict) -> tuple[bool, str]:
    """Say whether a comparison is an agreeing, complete repeat of the run shown, by another run."""
    if stage.get("status") != "RUN" or comparison.get("recorded_run") != stage["run_id"]:
        return False, "compares a run that is not the run shown here"
    if comparison.get("recorded_manifest_sha256") != stage["manifest_sha256"]:
        return False, f"compares a different run that is also called {stage['run_id']}"
    if comparison.get("stage") != "v1":
        return False, f"its stage is {comparison.get('stage')!r}, not 'v1'"
    if comparison.get("recorded_check_id") != (stage.get("check") or {}).get("check_id"):
        return False, f"was made against {comparison.get('recorded_check_id')}, not the check shown here"
    if len({comparison.get("recorded_code_sha"), comparison.get("reproduction_code_sha"),
            stage["code_sha"]}) != 1:
        return False, (f"the repeat ran at {str(comparison.get('reproduction_code_sha'))[:7]}, the "
                       f"recorded run at {str(stage['code_sha'])[:7]}")
    repeat, manifest_sha = comparison.get("reproduction_run"), comparison.get("reproduction_manifest_sha256")
    if not repeat or not manifest_sha or repeat == comparison.get("recorded_run"):
        return False, "does not compare the run with another run"
    if manifest_sha == comparison.get("recorded_manifest_sha256"):
        return False, "compares the run with a copy of itself: both sides have one manifest"
    planned = len(check.v1_ids(None, tuple(stage.get("sectors") or ())))
    if (comparison.get("partial") or comparison.get("family_filter")
            or comparison.get("trajectories_planned") != planned
            or comparison.get("trajectories_compared") != planned):
        return False, f"does not cover every one of the {planned} trajectories of the phase"
    worst, limit = (comparison.get("worst") or {}).get("max_d"), comparison.get("limit")
    agrees = (bool(comparison.get("ok")) and not comparison.get("problems")
              and not comparison.get("verdict_differences")
              and worst is not None and limit is not None and worst <= limit)
    return agrees, "counts" if agrees else "the comparison failed"


def moments_evidence(moments: dict | None, stage: dict) -> tuple[str, str]:
    """Say whether a record of the moments verification is evidence about the run shown.

    The first check of this run did not hold the stored moments to the density, so a separate
    record supplies it. To count, the record must name this run, cover every stored archive,
    and report a finite worst difference inside `check.MOMENT_ATOL`. Returns the status, MET,
    NOT MET or NOT RUN, and a note. A record of another run, of fewer archives or of a failed
    measurement is NOT MET: it is not silently read as support (found by Athena's review).
    """
    if moments is None:
        return "NOT RUN", "no record of the moments verification was given"
    if stage.get("status") != "RUN":
        return "NOT RUN", "there is no run to match the record to"
    worst = moments.get("worst")
    problems = []
    if moments.get("run_id") != stage["run_id"]:
        problems.append(f"it is about run {moments.get('run_id')!r}, not {stage['run_id']!r}")
    if moments.get("archives") != stage["stored_trajectories"]:
        problems.append(f"it covers {moments.get('archives')} archives, not "
                        f"{stage['stored_trajectories']}")
    if not isinstance(worst, (int, float)) or isinstance(worst, bool) or not np.isfinite(worst):
        problems.append("its worst difference is not a finite number")
    elif worst > check.MOMENT_ATOL:
        problems.append(f"its worst difference {worst:.3e} is above the limit {check.MOMENT_ATOL:.0e}")
    if problems:
        return "NOT MET", "; ".join(problems)
    return "MET", f"{moments['archives']} archives, worst difference {worst:.1e}"


def conditions(stage: dict, windows: dict, analysis: dict, index: dict, reproductions: list[dict],
               review: dict, tests: dict, moments: dict | None = None) -> list[dict]:
    """Return the conditions on the evidence, each MET, NOT MET or NOT RUN, with a note."""
    def row(name: str, status: str, note: str = "") -> dict:
        return {"id": name, "status": status, "note": note}

    if stage.get("status") != "RUN":
        return [row("the run exists", "NOT RUN", stage.get("reason", ""))]
    checked = stage.get("check") or {}
    ran = checked.get("status") == "RUN"
    planned = len(check.v1_ids(None, (SECTOR,)))
    rows = [
        row("run complete, one sector, from a clean commit",
            "MET" if stage["run_status"] == "complete" and stage["code_dirty"] is False
            and stage.get("sectors") == [SECTOR] and not stage["partial"] else "NOT MET",
            f"status {stage['run_status']}, sectors {stage.get('sectors')}, dirty {stage['code_dirty']}"),
        row("check passed, by the checker at the run's revision",
            "NOT RUN" if not ran else
            "MET" if checked["verdict"] == "PASS" and checked.get("checker_code_dirty") is False
            and checked["checker_code_sha"] == stage["code_sha"] else "NOT MET",
            checked.get("reason", "") if not ran else
            f"{checked['check_id']} {checked['verdict']}, failed {checked['failed_checks'] or 'none'}"),
        row("every planned trajectory stored, none not admitted",
            "NOT RUN" if not ran else
            "MET" if checked["coverage"]["present"] == planned and not checked["coverage"]["missing"]
            and not stage["not_admitted"] and not stage["quarantined"] else "NOT MET",
            "" if not ran else f"{checked['coverage']['present']} of {planned}"),
        row("no file that holds or could hold a state",
            "MET" if stage["resources"].get("wavefunction_files_written") == 0 else "NOT MET",
            f"{stage['resources'].get('wavefunction_files_written')} files"),
        row("every trajectory compared with the independent route",
            "NOT RUN" if not ran or not checked.get("independent_frozen") else
            "MET" if checked["independent_compared"] == checked["independent_frozen"] == planned
            and (check_row(stage, "v1.independent") or {}).get("status") == "PASS" else "NOT MET",
            "" if not ran else f"{checked.get('independent_compared')} compared, "
                               f"{checked.get('independent_frozen')} frozen"),
    ]
    rows.append(row("stored moments equal the same sums over the stored density",
                    *moments_evidence(moments, stage)))
    rows.append(row("window pipeline compatible with eight in, eight out",
                    "NOT RUN" if windows.get("status") == "NOT RUN" else
                    "MET" if windows["verdict"] == "PASS" else "NOT MET",
                    windows.get("reason", "") if windows.get("status") == "NOT RUN"
                    else f"verdict {windows['verdict']}"))
    sealed = (analysis.get("selection") or {}) if analysis.get("status") != "NOT RUN" else {}
    rows.append(row("test split left out of every exploratory analysis",
                    "NOT RUN" if analysis.get("status") == "NOT RUN" else
                    "MET" if set(sealed.get("splits", ["test"])) <= set(SPLITS)
                    and sealed.get("n_families", {}).get("test", 0) == 0 else "NOT MET",
                    "" if not sealed else f"{sealed.get('n_sealed_archives_passed_over')} test "
                                          "archives passed over unopened"))
    rows.append(row("index over the phase built for this table",
                    "NOT RUN" if index.get("status") == "NOT RUN" else
                    "MET" if index["families_sha256"] == stage.get("families_sha256")
                    and index["counts"]["trajectories"] == planned else "NOT MET",
                    index.get("reason", "")))
    counted = [item for item in reproductions if item.get("counts")]
    rows.append(row("reproduced in a clean clone",
                    "NOT RUN" if not reproductions else "MET" if counted else "NOT MET",
                    "no comparison was given" if not reproductions
                    else "; ".join(item["count_note"] for item in reproductions)))
    rows.append(row("reviewed independently",
                    "NOT RUN" if review.get("status") != "RUN" else
                    "MET" if review.get("complete") and str(review.get("recommendation", "")).startswith("pass")
                    else "NOT MET",
                    review.get("reason", "") if review.get("status") != "RUN"
                    else f"recommendation: {review.get('recommendation')}"))
    rows.append(row("tests pass",
                    "NOT RUN" if tests.get("status") != "RUN" else
                    "MET" if tests["exit_status"] == 0 else "NOT MET", tests.get("summary", "")))
    return rows


def verdict(rows: list[dict]) -> tuple[str, list[str]]:
    """Choose READY FOR REVIEW, REVISE or BLOCKED on the evidence, with the reasons."""
    failed = [row["id"] for row in rows if row["status"] == "NOT MET"]
    absent = [row["id"] for row in rows if row["status"] == "NOT RUN"]
    if failed:
        return "REVISE", [f"not met: {', '.join(failed)}"]
    if absent:
        return "BLOCKED", [f"no evidence yet for: {', '.join(absent)}"]
    return "READY FOR REVIEW", ["every condition on the evidence is met"]


def build(run_dir: Path | None, reproduction_dirs: list[Path], review_path: Path | None,
          tests: dict, moments: dict | None = None) -> tuple[dict, dict]:
    """Compute everything the report shows. Returns the metrics and the arrays for figures."""
    stage = stage_of(run_dir)
    ran = stage.get("status") == "RUN"
    arrays: dict = {}
    if ran:
        gaps = {system_id: record.get("gap_ha") for system_id, record in stage["admissions"].items()}
        analysis, arrays = v1_analysis.analyse([run_dir], recipes.V1_TABLE, sector=SECTOR,
                                               splits=SPLITS, gaps=gaps,
                                               central_points=CENTRAL_POINTS,
                                               horizons_au=HORIZONS_AU)
        windows = v1_windows.report([run_dir], recipes.V1_TABLE, sector=SECTOR,
                                    n_points=CENTRAL_POINTS)
        try:
            index = v1_index.build([run_dir])
        except ValueError as error:
            index = not_run(str(error))
    else:
        analysis = windows = index = not_run("the run has not been made")

    reproductions = []
    for directory in reproduction_dirs:
        comparison = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
        comparison.pop("trajectories", None)
        comparison["counts"], comparison["count_note"] = reproduction_counts(comparison, stage)
        reproductions.append(comparison)
    review = not_run("no scorecard of this phase has been recorded", "claude-numerics")
    if review_path is not None and review_path.is_dir():
        for path in reversed(sorted(review_path.glob(REVIEW_GLOB))):
            review = readout.load_review(path, stage)
            if review.get("status") != "NOT RUN":
                break
    elif review_path is not None:
        review = readout.load_review(review_path, stage)

    rows = conditions(stage, windows, analysis, index, reproductions, review, tests, moments)
    decided, reasons = verdict(rows)
    table_rows, split_of = v1_sampling.read_table(recipes.V1_TABLE)
    metrics = {
        "experiment": "E001", "title": "Dataset v1, the one-electron sector",
        "brief_sha256": check.generator.sha256_file(check.BRIEF),
        "protocol_sha256": check.generator.sha256_file(check.V1_PROTOCOL),
        "protocol_revision": protocol_revision(),
        "families_sha256": check.generator.sha256_file(recipes.V1_TABLE),
        "report_code_sha": check.generator.git("rev-parse", "HEAD"),
        "report_code_dirty": bool(check.generator.git("status", "--porcelain")),
        "author": readout.LEAD, "independent_reviewer": readout.REVIEWER,
        "verdict": decided, "verdict_reasons": reasons, "conditions": rows,
        "run": stage, "analysis": analysis, "windows": windows,
        "index": index if index.get("status") == "NOT RUN" else {
            key: index[key] for key in ("index_version", "families_sha256", "runs", "pairing", "counts")},
        "reliability": [] if not ran else [
            {"id": comparison_id, "label": label, "units": units, **(check_row(stage, comparison_id) or {})}
            for comparison_id, label, units in RELIABILITY],
        "reproductions": reproductions or not_run("no clean-clone reproduction was given", "claude-repro"),
        "review": review, "tests": tests,
        "splits": {split: sum(1 for row in table_rows if split_of[row.family_id] == split)
                   for split in ("train", "validation", "test")},
    }
    if ran and index.get("status") != "NOT RUN":
        arrays["index_text"] = v1_index.text(index)
    return metrics, arrays


# --------------------------------------------------------------------------------------------
# Figures: training and validation families only
# --------------------------------------------------------------------------------------------

def representative(analysis: dict) -> list[str]:
    """Return the first two training families of each class among those analysed."""
    families = analysis["timescales"]["families"]
    chosen = []
    for cls in recipes.V1_CLASSES:
        chosen += [family_id for family_id in recipes.V1_FAMILIES
                   if family_id in families and families[family_id]["class"] == cls
                   and families[family_id]["split"] == "train"][:2]
    return chosen


def headline_figure(path: Path, analysis: dict, arrays: dict) -> None:
    """Draw how large the responses are, and what a model has to beat, on one sheet."""
    response = analysis["response"]["trajectories"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.0, 3.9), layout="constrained",
                                      facecolor=SURFACE)
    _style(left)
    generator = np.random.Generator(np.random.PCG64(0))  # jitter only, so points do not hide
    for position, drive in enumerate(DRIVES):
        for cls in recipes.V1_CLASSES:
            values = [item["max_d_central"] for item in response.values()
                      if item["drive"] == drive and item["class"] == cls]
            offsets = position + generator.uniform(-0.3, 0.3, len(values))
            left.plot(offsets, values, "o", markersize=2.6, color=CLASS_COLOUR[cls], alpha=0.75,
                      markeredgewidth=0)
    left.set_yscale("log")
    left.set_xticks(range(len(DRIVES)), [DRIVE_NAME[drive] for drive in DRIVES])
    left.set_ylabel("largest D(n(t), n(0)), central 128 points", color=INK, fontsize=8.5)
    _title(left, "How far each driven density moves")
    left.legend(handles=[Line2D([], [], marker="o", linestyle="", color=CLASS_COLOUR[cls],
                                markersize=5, label=CLASS_NAME[cls]) for cls in recipes.V1_CLASSES],
                loc="lower left", frameon=False, fontsize=7.5, labelcolor=INK)

    _style(right)
    steps = np.arange(1, 9)
    driven = analysis["baselines"]["forecast"]["train"]["driven"]
    for name, colour in (("copy", BLUE), ("linear", ORANGE)):
        right.plot(steps, driven[name]["D"]["median"], color=colour, linewidth=2.0,
                   label=f"{'Copy' if name == 'copy' else 'Linear extrapolation'}: median")
        right.plot(steps, driven[name]["D"]["p99"], color=colour, linewidth=1.4,
                   linestyle=(0, (4, 2)), label="99th percentile")
    right.set_yscale("log")
    right.set_xlabel("forecast step h (each 0.05 a.u.)", color=INK, fontsize=8.5)
    right.set_ylabel("D(forecast, stored), central 128 points", color=INK, fontsize=8.5)
    _title(right, "What a model has to beat: two baselines, training windows")
    right.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK, ncols=2)
    _save(fig, path)


def distributions_figure(path: Path, analysis: dict, arrays: dict) -> None:
    """Draw the response sizes by class and the timescales against the excitation gap."""
    response = analysis["response"]["trajectories"]
    times = analysis["timescales"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained", facecolor=SURFACE)
    ax = axes[0]
    _style(ax)
    bins = np.logspace(-4, 0, 41)
    for cls in recipes.V1_CLASSES:
        values = [item["max_d_central"] for item in response.values()
                  if item["driven"] and item["class"] == cls]
        ax.hist(values, bins=bins, histtype="step", color=CLASS_COLOUR[cls], linewidth=1.8,
                label=CLASS_NAME[cls])
    ax.set_xscale("log")
    ax.set_xlabel("largest D(n(t), n(0)), central 128 points", color=INK, fontsize=8.5)
    ax.set_ylabel("driven trajectories", color=INK, fontsize=8.5)
    _title(ax, "Response size")

    ax = axes[1]
    _style(ax)
    for cls in recipes.V1_CLASSES:
        gap_period = [family["gap_period_au"] for family in times["families"].values()
                      if family["class"] == cls and family["gap_period_au"]]
        ax.hist(gap_period, bins=np.logspace(0.5, 2.6, 36), histtype="step",
                color=CLASS_COLOUR[cls], linewidth=1.8)
    ax.axvline(32.0, color=INK_SECONDARY, linewidth=0.9, linestyle=(0, (3, 3)))
    ax.annotate("length of a run, 32 a.u.", (32.0, 1.0), xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", va="top", fontsize=7.5, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("slowest period, 2π / (E₁ − E₀) (a.u.)", color=INK, fontsize=8.5)
    ax.set_ylabel("families", color=INK, fontsize=8.5)
    _title(ax, "Slowest timescale of each system")

    ax = axes[2]
    _style(ax)
    for cls in recipes.V1_CLASSES:
        pairs = [(family["gap_period_au"], family["periods_au"]["X"].get("T+"))
                 for family in times["families"].values() if family["class"] == cls]
        pairs = [(gap, seen) for gap, seen in pairs if gap and seen]
        if pairs:
            ax.plot(*zip(*pairs), "o", markersize=3.4, color=CLASS_COLOUR[cls], alpha=0.8,
                    markeredgewidth=0)
    low, high = 3.0, 40.0
    ax.plot([low, high], [low, high], color=INK_SECONDARY, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [3, 5, 10, 20, 40]
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.set_yticks(ticks, [str(tick) for tick in ticks])
    ax.minorticks_off()
    ax.set_xlabel("2π / (E₁ − E₀) (a.u.)", color=INK, fontsize=8.5)
    ax.set_ylabel("period found in X(t) after T+ (a.u.)", color=INK, fontsize=8.5)
    _title(ax, "Period found against the gap's")
    fig.legend(handles=[Line2D([], [], color=CLASS_COLOUR[cls], linewidth=1.8, label=CLASS_NAME[cls])
                        for cls in recipes.V1_CLASSES],
               loc="outside lower center", ncols=3, frameon=False, fontsize=8, labelcolor=INK)
    _save(fig, path)


def escape_figure(path: Path, windows: dict) -> None:
    """Draw the largest share of the electron outside the central 128 points, by drive."""
    by_trajectory = windows["outside_share"]["by_trajectory"]
    fig, ax = plt.subplots(figsize=(7.4, 3.7), layout="constrained", facecolor=SURFACE)
    _style(ax)
    generator = np.random.Generator(np.random.PCG64(1))
    for position, drive in enumerate(DRIVES):
        for cls in recipes.V1_CLASSES:
            values = [item["largest"] for trajectory_id, item in by_trajectory.items()
                      if trajectory_id.endswith("." + drive)
                      and recipes.V1_FAMILIES[trajectory_id.split(".")[0]].cls == cls]
            ax.plot(position + generator.uniform(-0.3, 0.3, len(values)), values, "o",
                    markersize=2.6, color=CLASS_COLOUR[cls], alpha=0.75, markeredgewidth=0)
    ax.set_yscale("log")
    ax.set_xticks(range(len(DRIVES)), [DRIVE_NAME[drive] for drive in DRIVES])
    ax.set_ylabel("largest share of the electron outside\nthe central 128 points", color=INK,
                  fontsize=8.5)
    _title(ax, "Density leaving the window the model reads")
    ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=CLASS_COLOUR[cls],
                              markersize=5, label=CLASS_NAME[cls]) for cls in recipes.V1_CLASSES],
              loc="lower left", frameon=False, fontsize=7.5, labelcolor=INK)
    _save(fig, path)


def baselines_figure(path: Path, analysis: dict) -> None:
    """Draw both baselines against the forecast step, by split and by kind of window."""
    forecast = analysis["baselines"]["forecast"]
    steps = np.arange(1, 9)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained", facecolor=SURFACE)
    ax = axes[0]
    _style(ax)
    for split, dashes in (("train", "-"), ("validation", (0, (4, 2)))):
        if split not in forecast:
            continue
        for name, colour in (("copy", BLUE), ("linear", ORANGE)):
            ax.plot(steps, forecast[split]["driven"][name]["D"]["median"], color=colour,
                    linestyle=dashes, linewidth=1.9, label=f"{name}, {split}")
    ax.set_yscale("log")
    ax.set_xlabel("forecast step h", color=INK, fontsize=8.5)
    ax.set_ylabel("median D(forecast, stored)", color=INK, fontsize=8.5)
    _title(ax, "Median error, driven trajectories")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK)

    ax = axes[1]
    _style(ax)
    for name, colour in (("copy", BLUE), ("linear", ORANGE)):
        ax.plot(steps, forecast["train"]["driven"][name]["ratio_of_means"], color=colour,
                linewidth=1.9, label=name)
    ax.set_xlabel("forecast step h", color=INK, fontsize=8.5)
    ax.set_ylabel("mean error / mean true change", color=INK, fontsize=8.5)
    ax.set_ylim(bottom=0)
    _title(ax, "Error as a share of the true change")
    ax.legend(loc="center right", frameon=False, fontsize=7.5, labelcolor=INK)

    ax = axes[2]
    _style(ax)
    kinds = forecast["train"]["by_window_kind"]
    for kind, colour in (("free", BLUE), ("constant_drive", ORANGE), ("switch", AQUA)):
        if kinds.get(kind, {}).get("linear"):
            ax.plot(steps, kinds[kind]["linear"]["D"]["median"], color=colour, linewidth=1.9,
                    label=f"{kind.replace('_', ' ')} ({kinds[kind]['n_windows']:,} windows)")
    ax.set_yscale("log")
    ax.set_xlabel("forecast step h", color=INK, fontsize=8.5)
    ax.set_ylabel("median D, linear extrapolation", color=INK, fontsize=8.5)
    _title(ax, "A drive switch inside the window")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK)
    _save(fig, path)


def diversity_figure(path: Path, analysis: dict, arrays: dict) -> None:
    """Draw how many modes the training responses span, and how new validation families are."""
    diversity = analysis["diversity"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout="constrained", facecolor=SURFACE)
    ax = axes[0]
    _style(ax)
    weights = np.sort(np.asarray(arrays["diversity"]["train_weights"]))[::-1]
    missing = 1 - np.cumsum(weights) / weights.sum()
    ax.semilogy(np.arange(1, weights.size + 1), np.maximum(missing, 1e-16), color=BLUE, linewidth=1.9)
    for level in (1e-2, 1e-4):
        ax.axhline(level, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xlim(0, 64)
    ax.set_ylim(1e-10, 1)
    ax.set_xlabel("modes kept", color=INK, fontsize=8.5)
    ax.set_ylabel("share of the squared response left out", color=INK, fontsize=8.5)
    _title(ax, "Training responses, pooled")

    ax = axes[1]
    _style(ax)
    count = np.arange(1, len(arrays["diversity"]["train_growth_modes_99"]) + 1)
    ax.plot(count, arrays["diversity"]["train_growth_modes_99"], color=BLUE, linewidth=1.9,
            label="modes for 99 %")
    ax.plot(count, arrays["diversity"]["train_growth_modes_9999"], color=ORANGE, linewidth=1.9,
            label="modes for 99.99 %")
    ax.set_xlabel("training families pooled, in table order", color=INK, fontsize=8.5)
    ax.set_ylabel("modes", color=INK, fontsize=8.5)
    _title(ax, "Growth of the span with families")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK)

    ax = axes[2]
    _style(ax)
    rank = str(diversity["sets"]["train"]["modes_99"])
    bins = np.logspace(-6, 0, 37)
    for split, colour in (("train", BLUE), ("validation", ORANGE)):
        values = [family["novelty"]["outside"].get(rank) for family in diversity["families"].values()
                  if family["split"] == split and family.get("novelty")]
        values = [max(value, 1e-6) for value in values if value is not None]
        ax.hist(values, bins=bins, histtype="step", color=colour, linewidth=1.8,
                label=f"{split} families ({len(values)})")
    ax.set_xscale("log")
    ax.set_xlabel(f"share of a family's response outside the {rank} leading\ntraining modes "
                  "(its own family left out)", color=INK, fontsize=8.5)
    ax.set_ylabel("families", color=INK, fontsize=8.5)
    _title(ax, "How new each family is")
    ax.legend(loc="upper left", frameon=False, fontsize=7.5, labelcolor=INK)
    _save(fig, path)


def make_figures(metrics: dict, arrays: dict, run_dir: Path | None, figure_dir: Path) -> dict[str, str]:
    """Draw every figure. Returns figure name -> caption. Empty when there is no run."""
    analysis, windows = metrics["analysis"], metrics["windows"]
    if metrics["run"].get("status") != "RUN" or analysis.get("status") == "NOT RUN":
        return {}
    archives = v1_figures.load_archives([run_dir])
    shown = representative(analysis)
    one_per_class = shown[::2]
    escape = windows["outside_share"]["largest"]
    heading = "Dataset v1, one electron"
    headline_figure(figure_dir / "headline.png", analysis, arrays)
    v1_figures.families_figure(figure_dir / "families.png", shown)
    v1_figures.systems_figure(figure_dir / "systems.png", archives, shown, (SECTOR,),
                              f"{heading} · six training systems at rest (central ±8 bohr)")
    v1_figures.responses_figure(figure_dir / "responses.png", archives, one_per_class, SECTOR, heading)
    distributions_figure(figure_dir / "distributions.png", analysis, arrays)
    escape_figure(figure_dir / "escape.png", windows)
    v1_figures.reach_figure(figure_dir / "reach.png", archives,
                            escape["trajectory_id"].split(".")[0], SECTOR, heading)
    baselines_figure(figure_dir / "baselines.png", analysis)
    diversity_figure(figure_dir / "diversity.png", analysis, arrays)
    return {
        "headline.png": "Left: the largest distance of each driven density from its initial density, "
                        "on the central 128 points, by drive and class. Right: the error of the two "
                        "baselines at each of the eight forecast steps. Training and validation "
                        "families on the left, training windows on the right.",
        "families.png": "The 240 sampled families: every potential, every well and every pulse, "
                        "coloured by split. This is table data. The black curves are the six "
                        "training systems shown in the next figure.",
        "systems.png": "Six training systems at rest, two of each class: static potential and "
                       "stored initial density.",
        "responses.png": "Induced density n(x, t) − n(x, 0) for each drive, one training family of "
                         "each class, on the 128 points the model reads. Each panel has its own "
                         "full scale.",
        "distributions.png": "Left: response sizes by class. Middle: the slowest period of each "
                             "system, from its excitation gap, against the 32 a.u. of a run. Right: "
                             "the dominant period of the first moment after T+ against the gap's, "
                             "where at least one period fits. Points on the line move at the gap's "
                             "period. Points below it are asymmetric wells whose first moment is led "
                             "by a faster motion inside one well. Training and validation families.",
        "escape.png": "The largest share of the electron outside the central 128 points during each "
                      "driven trajectory, by drive and class. Training and validation families.",
        "reach.png": f"The density over the whole stored box, on a logarithmic scale, for the family "
                     f"with the largest share outside the window ({escape['trajectory_id'].split('.')[0]}).",
        "baselines.png": "Copy and linear extrapolation at each forecast step. Left: median error by "
                         "split. Middle: mean error over mean true change. Right: linear "
                         "extrapolation by the kind of window.",
        "diversity.png": "Left: share of the pooled training response left out by the leading modes. "
                         "Middle: modes needed as training families are pooled. Right: share of each "
                         "family's response outside the training span.",
    }


# --------------------------------------------------------------------------------------------
# Words
# --------------------------------------------------------------------------------------------

def worst(item: dict | None) -> str:
    if not item or not item.get("worst"):
        return "not measured"
    entry = item["worst"]
    where = entry["case"] + ("" if entry.get("step") is None else f" at {entry['time_au']:.2f} a.u.")
    return f"{sci(entry['value'])} ({where})"


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "not measured"
    return f"{seconds / 60:.1f} minutes" if seconds >= 90 else f"{seconds:.0f} s"


def gibibytes(n_bytes: float | None) -> str:
    return "not measured" if n_bytes is None else f"{n_bytes / 2**30:.2f} GiB"


def findings(metrics: dict) -> dict[str, str]:
    """Return the sentences of the readout, each computed from the metrics."""
    stage, analysis, windows = metrics["run"], metrics["analysis"], metrics["windows"]
    if stage.get("status") != "RUN" or analysis.get("status") == "NOT RUN":
        return {}
    checked = stage["check"]
    response = analysis["response"]["tables"]["train"]["driven"]["max_d_central"]
    driven = analysis["baselines"]["forecast"]["train"]["driven"]
    times = analysis["timescales"]["families"]
    slow = [family for family in times.values() if family["gap_period_au"]
            and family["gap_period_au"] > 32.0]
    by_class = {cls: sum(1 for family in slow if family["class"] == cls) for cls in recipes.V1_CLASSES}
    escape = windows["outside_share"]["largest"]
    counts = windows["counts"]["from_table"]
    train = counts["by_split"]["train"]["stationary_start"]
    total = counts["total"]["stationary_start"]
    diversity = analysis["diversity"]["sets"]["train"]
    independent = check_row(stage, "v1.independent")
    return {
        "generation": (f"{checked['coverage']['present']} of {len(check.v1_ids(None, (SECTOR,)))} "
                       f"trajectories stored in {duration(stage['resources']['wall_s'])} in one process, "
                       f"{gibibytes(stage['resources'].get('trajectory_bytes'))}, "
                       f"{stage['resources'].get('wavefunction_files_written')} state files. "
                       f"All {len(stage['admissions'])} ground states admitted."),
        "accuracy": (f"Check {checked['verdict']}. Largest D against the reviewer's independent route "
                     f"{worst(independent)}, over {checked.get('independent_compared')} trajectories. "
                     f"Particle number within {sci(((check_row(stage, 'output.number') or {}).get('worst') or {}).get('value'))}."),
        "response": (f"The largest D from the initial density has median {sci(response['median'])} "
                     f"and maximum {sci(response['max'])} over the driven training trajectories."),
        "timescales": (f"{len(slow)} of {len(times)} training and validation families have a slowest "
                       f"period longer than the 32 a.u. run ({by_class['symmetric']} symmetric, "
                       f"{by_class['asymmetric']} asymmetric, {by_class['single']} single)."),
        "escape": (f"At most {sci(escape['largest'])} of the electron is outside the central 128 "
                   f"points ({escape['trajectory_id']})."),
        "windows": (f"{train['windows']:,} training windows of eight in and eight out, of which "
                    f"{train['unique']:,} are neither repeats nor mirror images. "
                    f"{total['windows']:,} in all three splits."),
        "baselines": (f"At the eighth step the median error is {sci(driven['copy']['D']['median'][7])} "
                      f"for copy and {sci(driven['linear']['D']['median'][7])} for linear "
                      f"extrapolation, on {driven['n_windows']:,} driven training windows."),
        "diversity": (f"The pooled training responses need {diversity['modes_99']} modes for 99 % "
                      f"of their squared size and {diversity['modes_9999']} for 99.99 %, on 128 points."),
    }


def readout_page(document: Document, metrics: dict, captions: dict[str, str], generated_utc: str) -> None:
    stage, said = metrics["run"], findings(metrics)
    document.h(1, "E001c · Dataset v1, the one-electron sector · Lab report")
    document.p(f"**Verdict on the evidence: {metrics['verdict']}** ({'; '.join(metrics['verdict_reasons'])}). "
               f"Generated {generated_utc} UTC by {metrics['author']} at report code "
               f"`{str(metrics['report_code_sha'])[:7]}`"
               + (", with uncommitted changes" if metrics["report_code_dirty"] else "")
               + f". Protocol Revision {metrics['protocol_revision']}.")
    document.p(f"**Question.** {QUESTION}")
    if not said:
        document.p("The run has not been made, so there is nothing to report yet.")
        return
    rows = [
        ["Sample", f"240 families (80 of each class) × 7 drives, one electron, run `{stage['run_id']}` "
                   f"at `{str(stage['code_sha'])[:7]}`. Walls ±40.9 bohr, 408 points, 641 samples to 32 a.u."],
        ["Generation", said["generation"]],
        ["Numerical accuracy", said["accuracy"]],
        ["Response size", said["response"]],
        ["Timescales", said["timescales"]],
        ["Leaving the window", said["escape"]],
        ["Training windows", said["windows"]],
        ["Baselines to beat", said["baselines"]],
        ["Diversity", said["diversity"]],
        ["Readiness", recommendation(metrics)[0]],
    ]
    document.table(["", "Readout"], rows, [0.19, 0.81])
    if "headline.png" in captions:
        document.figure("headline.png", captions["headline.png"])


def recommendation(metrics: dict) -> tuple[str, list[str]]:
    """Return the lead's recommendation on readiness for training, and what it is conditional on."""
    windows = metrics["windows"]
    caveats = [
        "The window builder does not hand out the drive rows of forecast steps 2 to 8: a caller "
        "has to slice rows k+1 to k+7 itself, and a slice past the end returns fewer rows without "
        "an error. A small function that checks the range should come with the model code.",
        "Scaling statistics exist for the density, the drive and the potential only. The scheme "
        "predicts changes of the density, which have none yet.",
        "The copy forecast from a stationary start never leaves the initial density, and the "
        "undriven trajectories and shared prefixes are repeats. Sampling has to weight or drop them.",
        "Under L and W the stored density departs from a larger box after about 20 a.u. No end "
        "mask is stored. One can be applied at training.",
    ]
    outside = (windows.get("split_summary") or {}).get("outside_training_range") or []
    if outside:
        caveats.append("Held-out families lie outside the training range in "
                       + ", ".join(f"{item['parameter']} of the {item['class']} class ({item['split']})"
                                   for item in outside)
                       + ", each by one or two lattice steps and inside the sampled range.")
    if metrics["verdict"] != "READY FOR REVIEW":
        return ("Not yet: the evidence is not complete (" + "; ".join(metrics["verdict_reasons"]) + ").",
                caveats)
    return ("The lead recommends starting the first transformer on this sector. The data needs no "
            "change. The points listed under Readiness are for the model code and the training plan.",
            caveats)


def evidence_pages(document: Document, metrics: dict, captions: dict[str, str]) -> None:
    stage, analysis, windows = metrics["run"], metrics["analysis"], metrics["windows"]
    if stage.get("status") != "RUN" or analysis.get("status") == "NOT RUN":
        return
    checked = stage["check"]
    document.page_break()
    document.h(2, "1. Conditions on the evidence")
    document.table(["Condition", "Status", "Note"],
                   [[row["id"], row["status"], row["note"]] for row in metrics["conditions"]],
                   [0.44, 0.12, 0.44])

    document.h(2, "2. Generation")
    timing = stage["timings"]
    document.table(["Quantity", "Value"], [
        ["Run, source revision, sectors", f"`{stage['run_id']}`, `{str(stage['code_sha'])[:7]}`, {stage.get('sectors')}"],
        ["Trajectories stored / planned", f"{stage['stored_trajectories']} / {stage['planned_trajectories']}"],
        ["Ground states admitted", f"{sum(1 for a in stage['admissions'].values() if a.get('admitted'))} of {len(stage['admissions'])}"],
        ["Wall time, CPU time, sessions", f"{duration(stage['resources']['wall_s'])}, {duration(stage['resources']['cpu_s'])}, {stage['sessions']}"],
        ["One trajectory", "not measured" if timing.get("status") != "MEASURED" else
         f"{timing['wall_s_mean']:.2f} s on average, {timing['wall_s_max']:.2f} s at most, {mebibytes(timing['bytes_mean'])}"],
        ["Stored", f"{gibibytes(stage['resources'].get('trajectory_bytes'))} in {stage['resources'].get('files')} files"],
        ["Peak memory", f"{fixed(stage['resources'].get('peak_rss_mib'), 0)} MiB"],
        ["Files that hold or could hold a state", str(stage["resources"].get("wavefunction_files_written"))],
        ["Threads", str(stage["environment"].get("thread_env"))],
        ["Family table, SHA-256", f"`{metrics['families_sha256']}`"],
        ["Manifest, SHA-256", f"`{stage['manifest_sha256']}`"],
    ], [0.34, 0.66])
    document.p("The two-electron sector is not generated. The index over the phases lists every "
               "family with its one-electron sector stored and its two-electron sector not generated, "
               "and each family keeps its split for both.")

    document.h(2, "3. Numerical accuracy and conservation")
    document.p(f"Check `{checked['check_id']}`, verdict {checked['verdict']}, by the checker at "
               f"`{str(checked['checker_code_sha'])[:7]}`. Every limit is the brief's. The worst value "
               "of each comparison over all 1,680 trajectories, the test families included: these are "
               "numerical checks, not exploratory analysis.")
    document.table(["Comparison", "Worst value", "Limit", "Status"], [
        [item["label"], worst(item), "none" if item.get("threshold") is None else sci(item["threshold"]),
         item.get("status", "not run")] for item in metrics["reliability"]], [0.42, 0.36, 0.10, 0.12])
    hashes = checked.get("frozen_hashes") or {}
    document.p(f"The reviewer froze its independent route and the hashes of its 1,680 densities "
               f"before any trajectory existed. Recomputed in the check, {hashes.get('match', 0)} of "
               f"its densities have the frozen hash, {hashes.get('differs', 0)} differ and "
               f"{hashes.get('not frozen', 0)} were not frozen. Kernels shared by both routes: "
               f"{', '.join(sorted((checked.get('kernels') or {}))) or 'none named'}.")

    document.h(2, "4. Dataset, splits and diversity")
    if "families.png" in captions:
        document.figure("families.png", captions["families.png"])
    summary = windows["split_summary"]
    document.table(["Class", "Train", "Validation", "Test"], [
        [CLASS_NAME[cls], *[str(summary["families"]["by_class"][cls][split])
                            for split in ("train", "validation", "test")]]
        for cls in recipes.V1_CLASSES], [0.4, 0.2, 0.2, 0.2])
    outside = summary.get("outside_training_range") or []
    document.p("Column by column, every parameter of the validation and test families lies inside "
               "the range of the training families of its class"
               + (", with these exceptions: " + "; ".join(
                   f"{item['parameter']} of the {item['class']} class in {item['split']} "
                   f"({item['min']:g} to {item['max']:g} against {item['train_min']:g} to "
                   f"{item['train_max']:g} in train)" for item in outside) + "." if outside else "."))
    if "systems.png" in captions:
        document.figure("systems.png", captions["systems.png"])
    if "diversity.png" in captions:
        document.figure("diversity.png", captions["diversity.png"])
    sets = analysis["diversity"]["sets"]
    document.table(["Set", "Families", "Modes for 99 %", "Modes for 99.99 %", "Participation ratio"], [
        [name, str(sets[name]["n_families"]), str(sets[name]["modes_99"]), str(sets[name]["modes_9999"]),
         fixed(sets[name]["participation_ratio"], 1)] for name in SPLITS if sets.get(name)],
        [0.2, 0.2, 0.2, 0.2, 0.2])
    document.p("A mode count is the fewest directions on the 128 points that hold that share of the "
               "squared induced density, with every trajectory given equal weight. It is a linear "
               "measure and says nothing about how hard the map in time is.")

    document.h(2, "5. Responses, timescales and the window")
    for name in ("responses.png", "distributions.png"):
        if name in captions:
            document.figure(name, captions[name])
    tables = analysis["response"]["tables"]["train"]["by_drive"]
    document.table(["Drive", "Trajectories", "Median of the largest D", "Largest"], [
        [DRIVE_NAME[drive], str(tables[drive]["n_trajectories"]),
         sci(tables[drive]["max_d_central"]["median"]), sci(tables[drive]["max_d_central"]["max"])]
        for drive in DRIVES if drive in tables], [0.25, 0.25, 0.25, 0.25])
    status = analysis["timescales"]["tables"]["train"]["driven"]["X"]["status"]
    document.p("Period of the first moment after the last switch, training trajectories: "
               + ", ".join(f"{count} {name.replace('_', ' ')}" for name, count in sorted(status.items()))
               + ". A record shorter than one period has no period, only a lower bound.")
    for name in ("escape.png", "reach.png"):
        if name in captions:
            document.figure(name, captions[name])
    by_drive = windows["outside_share"]["by_drive"]
    document.table(["Drive", "Largest share outside the central 128 points"], [
        [DRIVE_NAME.get(drive, drive), sci(by_drive[drive]["largest"])] for drive in ("Z", *DRIVES)
        if drive in by_drive], [0.4, 0.6])

    document.h(2, "6. Training windows and the eight-in, eight-out pipeline")
    counts = windows["counts"]["from_table"]["by_split"]
    document.table(["", "Train", "Validation", "Test"], [
        [label, *[f"{((counts.get(split) or {}).get('stationary_start') or {}).get(key, 0):,}"
                  for split in ("train", "validation", "test")]]
        for label, key in (("Windows", "windows"), ("Padded starts", "padded"),
                           ("Undriven, identical to the initial density", "identical_to_initial"),
                           ("Prefix of B shared with its T", "shared_past"),
                           ("Mirror images", "mirror"), ("Neither repeat nor mirror", "unique"))],
        [0.4, 0.2, 0.2, 0.2])
    document.p("Counts are from the table and the pulse parameters alone, for history 8, horizon 8 and "
               "stride 1 with the stationary start, so they include the test split without reading it.")
    document.table(["Check of the existing window pipeline", "Status", "Trajectories"], [
        [name.replace("_", " "), item["status"], str(item.get("n_checked", ""))]
        for name, item in windows["checks"].items()], [0.5, 0.2, 0.3])
    sealed = windows["sealed"]
    document.p(f"Of the {sealed['n_trajectories']} test trajectories the window module read "
               f"{sealed['read']}. It did not read {sealed['not_read']}.")

    document.h(2, "7. Baselines")
    if "baselines.png" in captions:
        document.figure("baselines.png", captions["baselines.png"])
    rows = []
    for split in SPLITS:
        driven = (analysis["baselines"]["forecast"].get(split) or {}).get("driven")
        if not driven:
            continue
        for name in ("copy", "linear"):
            stats = driven[name]["D"]
            rows.append([split, name, f"{driven['n_windows']:,}", sci(stats["median"][0]),
                         sci(stats["median"][7]), sci(stats["p99"][7]), sci(stats["max"][7]),
                         fixed(driven[name]["ratio_of_means"][7], 2)])
    document.table(["Split", "Baseline", "Windows", "Median, step 1", "Median, step 8",
                    "99th pct, step 8", "Largest, step 8", "Error / change, step 8"], rows,
                   [0.11, 0.11, 0.12, 0.13, 0.13, 0.14, 0.13, 0.13])
    rollout = analysis["baselines"]["rollout"]
    document.p("Windows have eight exact input frames and eight targets on the central 128 points, "
               "stride one, switches included. "
               + ("A free rollout of either baseline from the stationary start never leaves the "
                  "initial density, so its error is the response itself. "
                  if rollout.get("every_prediction_stays_at_n0") else "")
               + "A model is worth having where it beats linear extrapolation.")

    document.h(2, "8. Reproduction and review")
    reproductions = metrics["reproductions"]
    if isinstance(reproductions, dict):
        document.p(f"Reproduction: not run ({reproductions.get('reason')}).")
    else:
        document.table(["Repeat", "Compared", "Largest D", "Bitwise identical", "Counts"], [
            [f"`{item.get('reproduction_run')}`", f"{item.get('trajectories_compared')} of {item.get('trajectories_planned')}",
             sci((item.get("worst") or {}).get("max_d")), str(item.get("bitwise_identical", "not recorded")),
             "yes" if item["counts"] else f"no: {item['count_note']}"] for item in reproductions],
            [0.2, 0.2, 0.2, 0.2, 0.2])
    review = metrics["review"]
    if review.get("status") != "RUN":
        document.p(f"Independent review: not recorded ({review.get('reason')}).")
    else:
        scored = review.get("predictions") or {}
        document.p(f"Independent review by {review.get('reviewer')}: recommendation "
                   f"**{review.get('recommendation')}**. Predictions frozen before the run: "
                   f"{scored.get('held')} held, {scored.get('missed')} missed, "
                   f"{scored.get('not_testable')} not testable. {review.get('summary', '')}")
        defects = review.get("defects") or []
        if defects:
            document.table(["#", "Severity", "Finding of the reviewer"], [
                [str(number), str(item.get("severity", "")),
                 str(item.get("defect", "")).split(". ")[0] + "."]
                for number, item in enumerate(defects, start=1)], [0.05, 0.25, 0.70])
            document.p(AFTER_REVIEW)
    moments = metrics.get("moments")
    held = next((row for row in metrics["conditions"] if row["id"].startswith("stored moments")), None)
    if moments and held and held["status"] != "MET":
        document.p(f"The record of the moments verification does not count: {held['note']}.")
    elif moments:
        document.p(f"Stored X, X2 and N_left against the same sums over the stored density, on all "
                   f"{moments['archives']} archives, read only, after the review: largest difference "
                   f"{sci(moments['worst']) if moments['worst'] else 'exactly zero'} "
                   f"(limit {sci(moments['limit'])}).")
    document.p(f"Tests: {metrics['tests'].get('summary', 'not run')}.")

    document.h(2, "9. Readiness for the first transformer")
    said, caveats = recommendation(metrics)
    document.p(said)
    document.table(["#", "For the model code and the training plan"],
                   [[str(number), text] for number, text in enumerate(caveats, start=1)], [0.06, 0.94])

    document.h(2, "10. Commands")
    document.p(f"`{metrics['command']}`")
    document.p("`python experiments/E001/run.py --stage v1 --run-dir runs/E001/v1-1e-001 --sectors 1e` · "
               "`python experiments/E001/check.py --stage v1 --run-dir runs/E001/v1-1e-001 --sectors 1e` · "
               "`python experiments/E001/v1_index.py --out <index>.json runs/E001/v1-1e-001`")


def compact(value, dropped: tuple[str, ...] = ("trajectories", "by_trajectory", "order")):
    """Return the metrics without their per-trajectory tables, small enough to commit."""
    if isinstance(value, dict):
        return {key: compact(item, dropped) for key, item in value.items()
                if not (key in dropped and isinstance(item, (dict, list)) and len(item) > 50)}
    if isinstance(value, list):
        return [compact(item, dropped) for item in value]
    return value


# Measures of the first check that describe the physics. It took them for test families too.
DESCRIPTIVE = ("v1.outside_window", "v1.edge_population", "branch.separation_after_q")


def portable(metrics: dict) -> dict:
    """Return the metrics as they may leave the machine: compact, and with nothing that
    describes the physics of a test family.

    The check of this run recorded its descriptive measures for every family. The copy that is
    committed leaves those rows and the per-family separations out. The full outcome stays
    with the run.
    """
    slim = compact(blocks.strict_json(metrics))
    slim["run"] = {key: item for key, item in slim["run"].items() if key != "admissions"}
    checked = slim["run"].get("check")
    if isinstance(checked, dict):
        checked.pop("separation", None)
        checked["checks"] = [row for row in checked.get("checks") or [] if row["id"] not in DESCRIPTIVE]
        checked["left_out_of_this_copy"] = list(DESCRIPTIVE) + ["separation"]
    return slim


def generate(run_dir: Path | None, out: Path, *, reproduction_dirs: list[Path] = (),
             review_path: Path | None = REVIEW, skip_tests: bool = False, command: str = "",
             moments_path: Path | None = None) -> dict:
    """Build the metrics, the figures and both reports into a new directory."""
    out.mkdir(parents=True, exist_ok=False)
    figure_dir = out / "figures"
    figure_dir.mkdir()
    tests = not_run("skipped by --skip-tests") if skip_tests else report.run_tests(out)
    moments = None if moments_path is None else json.loads(moments_path.read_text(encoding="utf-8"))
    metrics, arrays = build(run_dir, list(reproduction_dirs), review_path, tests, moments)
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    metrics.update({"generated_utc": generated_utc, "command": command})
    if moments is not None:
        metrics["moments"] = moments
    captions = make_figures(metrics, arrays, run_dir, figure_dir)
    metrics["figures"] = captions
    metrics["findings"] = findings(metrics)

    document = Document()
    readout_page(document, metrics, captions, generated_utc)
    evidence_pages(document, metrics, captions)
    (out / "report.md").write_text(report.to_markdown(document), encoding="utf-8")
    footer = (f"E001c Dataset v1, one electron · {generated_utc} UTC · report code "
              f"{str(metrics['report_code_sha'])[:7]} · verdict {metrics['verdict']}")
    metrics["pdf_pages"] = report.to_pdf(box_report.plain(document), out / "report.pdf", figure_dir, footer)
    if "index_text" in arrays:
        (out / "index.json").write_text(arrays["index_text"], encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(blocks.strict_json(metrics), indent=1, sort_keys=True,
                                                 allow_nan=False) + "\n", encoding="utf-8")
    slim = portable(metrics)
    (out / "metrics_compact.json").write_text(json.dumps(slim, indent=1, sort_keys=True,
                                                         allow_nan=False) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="The run directory of the one-electron phase")
    parser.add_argument("--reproduction", type=Path, action="append", default=[],
                        help="A directory holding comparison.json of a clean-clone repeat")
    parser.add_argument("--out", required=True, type=Path, help="A fresh directory for the report")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--moments", type=Path, help="The record of the moments verification")
    args = parser.parse_args(argv)
    metrics = generate(args.run, args.out, reproduction_dirs=args.reproduction,
                       skip_tests=args.skip_tests, moments_path=args.moments,
                       command=shlex.join(["python", "experiments/E001/v1_report.py", *sys.argv[1:]]))
    print(f"Verdict: {metrics['verdict']} ({'; '.join(metrics['verdict_reasons'])}). "
          f"{metrics.get('pdf_pages')} pages in {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
