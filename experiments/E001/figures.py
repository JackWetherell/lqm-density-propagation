"""Figures for the E001 lab report.

Each function draws one figure from arrays it is given and saves a PNG. Nothing here loads a
run or computes a score, so a figure can only show what the report generator measured.

Colour does one job per figure. Identity uses the first three slots of the project's chart
palette, which stay apart for colour-blind readers in any pairing. A signed quantity uses a
blue to red scale with a neutral grey at zero. Grid and axes are thin and grey, and series are
named at their ends or in a legend. Hartree atomic units throughout.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SURFACE, INK, INK_SECONDARY, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Two opposite hues with a neutral midpoint, the same number of steps on each side.
SIGNED = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#0f4a96", "#519ced", "#efefef", "#f08c8c", "#b3262a"])
DPI = 200
SECTOR_LABEL = {"1e": "One electron", "2e": "Two electrons"}


def _style(ax: plt.Axes, *, grid: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=8)


def _title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=9.5, fontweight="bold")


def _mark_times(ax: plt.Axes, marks: list[tuple[float, str]], *, label: bool,
                left: bool = False) -> None:
    """Draw a thin vertical rule at each switch time, with its name when `label` is set.

    The name sits to the right of its rule, or to the left when `left` is set and the curves
    start at the rule.
    """
    for time_au, name in marks:
        ax.axvline(time_au, color=INK_SECONDARY, linewidth=0.8)
        if label:
            ax.annotate(name, (time_au, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(-3 if left else 3, -3), textcoords="offset points",
                        ha="right" if left else "left", va="top", fontsize=7,
                        color=INK_SECONDARY, rotation=90)


def _save(fig: plt.Figure, path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


def _power(value: float) -> str:
    """Write a power of ten as 10⁻⁶."""
    exponent = int(round(np.log10(value)))
    return "10" + str(exponent).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def _signed_limit(*arrays: np.ndarray) -> float:
    limit = max(float(np.abs(a).max()) for a in arrays)
    return limit if limit > 0 else 1.0


def headline(path: Path, *, title: str, x_bohr: np.ndarray, t_au: np.ndarray,
             dn_driven: np.ndarray, moment_driven: np.ndarray, moment_zero: np.ndarray,
             switches: list[tuple[float, str]], shown_bohr: float | None = None) -> None:
    """The page-1 figure: one driven case, its undriven counterpart and the switch times.

    Top: density change n(x, t) - n(x, 0) of the driven run. Bottom: first moment of the driven
    and the undriven run on one axis.
    """
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True, layout="constrained",
                                      height_ratios=(1.25, 1), facecolor=SURFACE)
    limit = _signed_limit(dn_driven)
    mesh = top.pcolormesh(t_au, x_bohr, dn_driven.T, cmap=SIGNED, shading="nearest",
                          norm=TwoSlopeNorm(0.0, -limit, limit), rasterized=True)
    _style(top, grid=False)
    if shown_bohr is not None:
        top.set_ylim(-shown_bohr, shown_bohr)
    top.set_ylabel("Position (bohr)", color=INK_SECONDARY, fontsize=8)
    _title(top, title)
    bar = fig.colorbar(mesh, ax=top, pad=0.01, aspect=14)
    bar.set_label("Density change (bohr⁻¹)", color=INK_SECONDARY, fontsize=8)
    bar.ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=7.5)
    bar.outline.set_visible(False)
    _mark_times(top, switches, label=True)

    _style(bottom)
    bottom.plot(t_au, moment_zero, color=INK_SECONDARY, linewidth=1.6, label="Undriven")
    bottom.plot(t_au, moment_driven, color=BLUE, linewidth=2, label="Driven")
    _mark_times(bottom, switches, label=False)
    bottom.set_xlim(t_au[0], t_au[-1])
    bottom.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    bottom.set_ylabel("First moment (bohr)", color=INK_SECONDARY, fontsize=8)
    bottom.legend(loc="best", frameon=False, labelcolor=INK_SECONDARY, fontsize=8)
    # The colour bar narrows the top panel. Give the bottom panel a matching blank strip so
    # the two time axes line up.
    blank = fig.colorbar(mesh, ax=bottom, pad=0.01, aspect=14)
    blank.ax.set_visible(False)
    _save(fig, path)


def calibration(path: Path, *, t_au: np.ndarray, moments: dict[str, dict[str, np.ndarray]],
                distances: dict[str, dict[str, np.ndarray]], pulse_au: tuple[float, float],
                limit: float, shown_until_au: float) -> None:
    """First moment and distance to the independent route against time, one column per sector.

    `moments[sector][drive]` and `distances[sector][drive]` are series over `t_au`. The shaded
    band is the pulse. The lower panels use a logarithmic axis and omit exact zeros.
    """
    colours = {"Z": BLUE, "T+": ORANGE, "T-": AQUA}
    names = {"Z": "No drive", "T+": "Tilt +", "T-": "Tilt −"}
    sectors = list(moments)
    fig, axes = plt.subplots(2, len(sectors), figsize=(7.2, 5.0), sharex=True, squeeze=False,
                             layout="constrained", facecolor=SURFACE)
    positive = [d[d > 0] for by_drive in distances.values() for d in by_drive.values()]
    smallest = min((float(p.min()) for p in positive if p.size), default=1e-16)
    floor = 10.0 ** np.floor(np.log10(min(smallest, 1e-15)))
    for column, sector in enumerate(sectors):
        top, bottom = axes[0, column], axes[1, column]
        for ax in (top, bottom):
            _style(ax)
            ax.axvspan(*pulse_au, color=INK, alpha=0.05, linewidth=0)
            ax.set_xlim(t_au[0], shown_until_au)
        for drive, series in moments[sector].items():
            top.plot(t_au, series, color=colours[drive], linewidth=2, label=names[drive])
        _title(top, f"{SECTOR_LABEL[sector]}: first moment (bohr)")
        for drive, series in distances[sector].items():
            bottom.plot(t_au, np.where(series > 0, series, np.nan), color=colours[drive],
                        linewidth=1.6, label=names[drive])
        bottom.set_yscale("log")
        bottom.set_ylim(floor, 10 * limit)
        bottom.minorticks_off()
        bottom.axhline(limit, color=INK_SECONDARY, linewidth=1.0, dashes=(6, 4))
        bottom.annotate(f"Limit {_power(limit)}", (1.0, limit), xycoords=("axes fraction", "data"),
                        xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom",
                        fontsize=7.5, color=INK_SECONDARY)
        _title(bottom, f"{SECTOR_LABEL[sector]}: D to the independent route")
        bottom.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    # The moment panels are full of curves. The band between the residuals and the limit in
    # the lower panels is empty, so the legend goes there.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[1, 0].legend(handles, labels, loc="center left", frameon=False,
                      labelcolor=INK_SECONDARY, fontsize=8)
    _save(fig, path)


def matched_responses(path: Path, *, examples: list[dict], shown_bohr: float | None = None) -> None:
    """Density change per electron for matched one- and two-electron runs, one row per example.

    Each example has `label`, `x_bohr`, `t_au`, and `dn` as a dict sector -> array (K+1, G) of
    the density change divided by the electron count. The two panels of a row share one
    signed colour scale, centred on zero.
    """
    rows = len(examples)
    fig, axes = plt.subplots(rows, 2, figsize=(7.2, 2.05 * rows + 0.3), sharex=True, sharey=True,
                             squeeze=False, layout="constrained", facecolor=SURFACE)
    for row, example in enumerate(examples):
        limit = _signed_limit(*example["dn"].values())
        for column, sector in enumerate(("1e", "2e")):
            ax = axes[row, column]
            _style(ax, grid=False)
            mesh = ax.pcolormesh(example["t_au"], example["x_bohr"], example["dn"][sector].T,
                                 cmap=SIGNED, shading="nearest", rasterized=True,
                                 norm=TwoSlopeNorm(0.0, -limit, limit))
            _title(ax, f"{example['label']} · {SECTOR_LABEL[sector].lower()}")
            if shown_bohr is not None:
                ax.set_ylim(-shown_bohr, shown_bohr)
            if column == 0:
                ax.set_ylabel("Position (bohr)", color=INK_SECONDARY, fontsize=8)
            if row == rows - 1:
                ax.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
        bar = fig.colorbar(mesh, ax=axes[row, :], pad=0.01, aspect=12)
        bar.set_label("Change per electron (bohr⁻¹)", color=INK_SECONDARY, fontsize=7.5)
        bar.ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=7)
        bar.outline.set_visible(False)
    _save(fig, path)


def branch_and_breathing(path: Path, *, t_au: np.ndarray, branch_title: str,
                         separation: dict[str, np.ndarray], branch_time_au: float,
                         breathing_title: str, second_moment: dict[str, np.ndarray],
                         pulse_end_au: float) -> None:
    """A branching pair and a breathing response, each for both sectors.

    Left: distance D between the reversal drive and its tilt, which share a past up to the
    marked time. Right: change of the second moment per electron under the deepening drive.
    """
    colours = {"1e": BLUE, "2e": ORANGE}
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained",
                                      facecolor=SURFACE)
    _style(left)
    for sector, series in separation.items():
        left.plot(t_au, np.where(series > 0, series, np.nan), color=colours[sector], linewidth=1.8,
                  label=SECTOR_LABEL[sector])
    left.set_yscale("log")
    left.minorticks_off()
    _mark_times(left, [(branch_time_au, "drives differ from here")], label=True, left=True)
    _title(left, branch_title)
    left.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    left.set_ylabel("Distance D", color=INK_SECONDARY, fontsize=8)
    left.legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY, fontsize=8)

    _style(right)
    for sector, series in second_moment.items():
        right.plot(t_au, series, color=colours[sector], linewidth=1.8, label=SECTOR_LABEL[sector])
    _mark_times(right, [(pulse_end_au, "drive off")], label=True)
    _title(right, breathing_title)
    right.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    right.set_ylabel("Change of ⟨x²⟩ per electron (bohr²)", color=INK_SECONDARY, fontsize=8)
    for ax in (left, right):
        ax.set_xlim(t_au[0], t_au[-1])
    _save(fig, path)


def resolution(path: Path, *, t_au: np.ndarray, title: str, distances: dict[str, np.ndarray],
               limit: float) -> None:
    """Distance D between the nominal run and each resolution variant, for one case.

    `distances` maps "Wider box", "Finer grid" and "Half time step" to a series over `t_au`.
    The limit applies to the half time step only.
    """
    colours = {"Wider box": BLUE, "Finer grid": ORANGE, "Half time step": AQUA}
    fig, ax = plt.subplots(figsize=(7.2, 2.9), layout="constrained", facecolor=SURFACE)
    _style(ax)
    for name, series in distances.items():
        ax.plot(t_au, np.where(series > 0, series, np.nan), color=colours[name], linewidth=1.8,
                label=name)
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.axhline(limit, color=INK_SECONDARY, linewidth=1.0, dashes=(6, 4))
    ax.annotate(f"Limit {_power(limit)}, half time step only", (1.0, limit),
                xycoords=("axes fraction", "data"), xytext=(-4, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=7.5, color=INK_SECONDARY)
    _title(ax, title)
    ax.set_xlim(t_au[0], t_au[-1])
    ax.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    ax.set_ylabel("Distance D to the nominal run", color=INK_SECONDARY, fontsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False,
              labelcolor=INK_SECONDARY, fontsize=8)
    _save(fig, path)


def forecast(path: Path, *, horizons_au: list[float], errors: dict[str, dict[str, np.ndarray]]) -> None:
    """Forecast error against horizon, one panel per sector.

    `errors[sector][method]` is an array (trajectories, horizons) of the mean distance E. The
    line is the median over driven trajectories and the band spans the smallest to the largest.
    Methods: "Copy, exact history", "Linear, exact history" and "Free rollout from rest".
    """
    colours = {"Copy, exact history": BLUE, "Linear, exact history": ORANGE,
               "Free rollout from rest": AQUA}
    sectors = list(errors)
    fig, axes = plt.subplots(1, len(sectors), figsize=(7.2, 3.0), sharey=True, squeeze=False,
                             layout="constrained", facecolor=SURFACE)
    for ax, sector in zip(axes[0], sectors):
        _style(ax)
        for method, values in errors[sector].items():
            values = np.where(values > 0, values, np.nan)
            ax.fill_between(horizons_au, np.nanmin(values, axis=0), np.nanmax(values, axis=0),
                            color=colours[method], alpha=0.15, linewidth=0)
            ax.plot(horizons_au, np.nanmedian(values, axis=0), color=colours[method], linewidth=2,
                    marker="o", markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2,
                    label=method)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.minorticks_off()
        ax.set_xticks(horizons_au, [f"{h:g}" for h in horizons_au])
        _title(ax, SECTOR_LABEL[sector])
        ax.set_xlabel("Horizon (a.u.)", color=INK_SECONDARY, fontsize=8)
    axes[0, 0].set_ylabel("Mean distance E to the truth", color=INK_SECONDARY, fontsize=8)
    axes[0, -1].legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY, fontsize=7.5)
    _save(fig, path)


def signal(path: Path, *, families: list[str], response: dict[str, np.ndarray],
           threshold: dict[str, float], horizon_au: float) -> None:
    """Response size S of every driven trajectory, by family, one panel per sector.

    `response[sector]` is an array (families, driven drives) of S. A filled dot is resolved,
    meaning above `threshold[sector]`, and a hollow one is not.
    """
    sectors = list(response)
    fig, axes = plt.subplots(1, len(sectors), figsize=(7.2, 3.4), sharey=True, squeeze=False,
                             layout="constrained", facecolor=SURFACE)
    positions = np.arange(len(families))[::-1]
    for ax, sector in zip(axes[0], sectors):
        _style(ax)
        values = response[sector]
        for row, y in zip(values, positions):
            resolved = row > threshold[sector]
            ax.scatter(row[resolved], np.full(resolved.sum(), y), s=26, color=BLUE,
                       edgecolor=SURFACE, linewidth=0.8, zorder=3)
            ax.scatter(row[~resolved], np.full((~resolved).sum(), y), s=26, facecolor=SURFACE,
                       edgecolor=INK_SECONDARY, linewidth=1.0, zorder=3)
        ax.set_xscale("log")
        ax.minorticks_off()
        finite = values[np.isfinite(values) & (values > 0)]
        low, high = finite.min() / 3, finite.max() * 3
        if threshold[sector] >= low:
            low = threshold[sector] / 3
            ax.axvline(threshold[sector], color=INK_SECONDARY, linewidth=1.0, dashes=(6, 4))
            ax.annotate("Resolved above", (threshold[sector], 1.0),
                        xycoords=("data", "axes fraction"), xytext=(4, -3),
                        textcoords="offset points", ha="left", va="top", fontsize=7.5,
                        color=INK_SECONDARY)
        else:
            # The threshold is many decades below every point. Drawing it would squeeze the
            # data into a corner, so it is named instead.
            ax.annotate(f"Resolved above {_power(threshold[sector])}, far off this scale",
                        (0.0, 1.0), xycoords="axes fraction", xytext=(4, -3),
                        textcoords="offset points", ha="left", va="top", fontsize=7.5,
                        color=INK_SECONDARY)
        ax.set_xlim(low, high)
        ax.set_yticks(positions, families)
        _title(ax, SECTOR_LABEL[sector])
        ax.set_xlabel(f"Response size S over {horizon_au:g} a.u.", color=INK_SECONDARY, fontsize=8)
    _save(fig, path)
