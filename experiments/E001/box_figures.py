"""Figures for the report of the E001 box study.

Each function draws one figure from arrays it is given and saves a PNG. Nothing here loads a
run or computes a comparison, so a figure can only show what the report generator measured.

The conventions are those of figures.py. Identity uses the three slots of the project's chart
palette, always in the same order: the smallest box or pair first. A signed quantity uses the
blue to red scale with a neutral grey at zero. Distances and masses span many decades, so they
are drawn on a logarithmic axis with a stated floor. Hartree atomic units throughout.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from figures import (AQUA, BLUE, INK, INK_SECONDARY, ORANGE, SECTOR_LABEL, SIGNED, SURFACE,  # noqa: E402
                     _mark_times, _power, _save, _style, _title)

SERIES = (BLUE, ORANGE, AQUA)
# Smallest distance and mass drawn. Anything below is round-off and sits on the lower edge.
FLOOR_D, FLOOR_MASS = 1e-13, 1e-16


def _floored(values: np.ndarray, floor: float) -> np.ndarray:
    return np.maximum(np.asarray(values, dtype=np.float64), floor)


def _levels(ax: plt.Axes, levels: tuple[float, ...], prefix: str, *, at: float = 0.0) -> None:
    """Draw each level as a thin dashed rule, named at the axes fraction `at` along it."""
    for level in levels:
        ax.axhline(level, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)))
        ax.annotate(f"{prefix}{_power(level)}", (at, level), xycoords=("axes fraction", "data"),
                    xytext=(4, 2), textcoords="offset points", fontsize=7, color=INK_SECONDARY)


def _log_axis(ax: plt.Axes, floor: float, top: float) -> None:
    ax.set_yscale("log")
    ax.set_ylim(floor, top)
    ax.minorticks_off()


def distance_to_reference(path: Path, *, title: str, t_au: np.ndarray,
                          distances: dict[str, np.ndarray], levels: tuple[float, ...],
                          switches: list[tuple[float, str]],
                          certified_until_au: dict[float, float | None]) -> None:
    """The page-1 figure: D of each candidate box against the reference, for one system.

    `distances` maps a box label to D(t), smallest box first. A dotted rule marks where the
    reference stops being certified at a level, when that happens inside the run.
    """
    fig, ax = plt.subplots(figsize=(7.2, 3.5), layout="constrained", facecolor=SURFACE)
    _style(ax)
    for colour, (label, d) in zip(SERIES, distances.items()):
        ax.plot(t_au, _floored(d, FLOOR_D), color=colour, linewidth=2, label=label)
    _log_axis(ax, FLOOR_D, 1e-1)
    _levels(ax, levels, "D = ", at=0.045)
    _mark_times(ax, switches, label=True)
    for level, time_au in certified_until_au.items():
        if time_au is not None:
            ax.axvline(time_au, color=INK_SECONDARY, linewidth=0.9, linestyle=(0, (1, 2)))
            ax.annotate(f"reference certified at {_power(level)} up to here", (time_au, 0.0),
                        xycoords=("data", "axes fraction"), xytext=(3, 4),
                        textcoords="offset points", fontsize=7, color=INK_SECONDARY, rotation=90,
                        va="bottom")
    ax.set_xlim(t_au[0], t_au[-1])
    ax.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    ax.set_ylabel("Distance D to the reference box", color=INK_SECONDARY, fontsize=8)
    ax.legend(loc="lower center", frameon=False, labelcolor=INK_SECONDARY, fontsize=8,
              title="Walls of the candidate box", title_fontsize=8)
    _title(ax, title)
    _save(fig, path)


def distance_grid(path: Path, *, t_au: np.ndarray, panels: list[list[dict]],
                  levels: tuple[float, ...], switches: list[tuple[float, str]],
                  legend_title: str) -> None:
    """Small multiples of D(t): one row per sentinel, one column per sector, shared axes.

    Each panel is a dict with `title` and `series`, a mapping from label to D(t) in a fixed
    order. A panel with no series is left empty and says so.
    """
    rows, columns = len(panels), len(panels[0])
    fig, axes = plt.subplots(rows, columns, figsize=(7.2, 2.25 * rows), sharex=True, sharey=True,
                             layout="constrained", facecolor=SURFACE, squeeze=False)
    for row in range(rows):
        for column in range(columns):
            ax, panel = axes[row][column], panels[row][column]
            _style(ax)
            for colour, (label, d) in zip(SERIES, panel["series"].items()):
                ax.plot(t_au, _floored(d, FLOOR_D), color=colour, linewidth=1.6, label=label)
            if not panel["series"]:
                ax.annotate("NOT RUN", (0.5, 0.5), xycoords="axes fraction", ha="center",
                            color=INK_SECONDARY, fontsize=9)
            _log_axis(ax, FLOOR_D, 1e-1)
            _levels(ax, levels, "")
            _mark_times(ax, switches, label=False)
            _title(ax, panel["title"])
            ax.set_xlim(t_au[0], t_au[-1])
            if row == rows - 1:
                ax.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
            if column == 0:
                ax.set_ylabel("Distance D", color=INK_SECONDARY, fontsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False,
                   labelcolor=INK_SECONDARY, fontsize=8, title=legend_title, title_fontsize=8)
    _save(fig, path)


def difference_maps(path: Path, *, t_au: np.ndarray, x_bohr: np.ndarray, maps: list[dict],
                    switches: list[tuple[float, str]], shown_bohr: float) -> None:
    """Signed density difference between a candidate box and the reference, in space and time.

    Each entry of `maps` has `title`, `difference` of shape (frames, G) in bohr^-1 on the
    grid `x_bohr`, and `wall_bohr`, the wall of the candidate, drawn as two thin rules. Each
    panel has its own colour scale, because the differences span decades between boxes.
    """
    fig, axes = plt.subplots(len(maps), 1, figsize=(7.2, 2.3 * len(maps)), sharex=True,
                             layout="constrained", facecolor=SURFACE, squeeze=False)
    for ax, entry in zip(axes[:, 0], maps):
        limit = float(np.abs(entry["difference"]).max()) or 1.0
        mesh = ax.pcolormesh(t_au, x_bohr, entry["difference"].T, cmap=SIGNED, shading="nearest",
                             norm=TwoSlopeNorm(0.0, -limit, limit), rasterized=True)
        _style(ax, grid=False)
        for wall in (-entry["wall_bohr"], entry["wall_bohr"]):
            ax.axhline(wall, color=INK, linewidth=0.7)
        ax.set_ylim(-shown_bohr, shown_bohr)
        ax.set_ylabel("Position (bohr)", color=INK_SECONDARY, fontsize=8)
        _title(ax, entry["title"])
        _mark_times(ax, switches, label=ax is axes[0, 0])
        bar = fig.colorbar(mesh, ax=ax, pad=0.01, aspect=12)
        bar.set_label("Difference (bohr⁻¹)", color=INK_SECONDARY, fontsize=7.5)
        bar.ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=7)
        bar.formatter.set_powerlimits((-2, 2))
        bar.ax.yaxis.get_offset_text().set(size=7, color=INK_SECONDARY)
        bar.outline.set_visible(False)
    axes[-1, 0].set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    _save(fig, path)


def escape(path: Path, *, t_au: np.ndarray, beyond: dict[str, np.ndarray],
           reference_beyond: tuple[str, np.ndarray] | None, bounds: dict[str, np.ndarray],
           lapse_levels: dict[float, float], title: str,
           switches: list[tuple[float, str]]) -> None:
    """What leaves each box, and how far the reference can be trusted, for one system.

    Left: mass beyond each candidate wall position in the certifier run, by box label, with
    the mass beyond the reference wall in neutral ink. Right: the certificate bound of each
    candidate, with the values at which the reference stops being certified for each level
    of D.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.1), sharex=True, layout="constrained",
                                      facecolor=SURFACE)
    _style(left)
    for colour, (label, mass) in zip(SERIES, beyond.items()):
        left.plot(t_au, _floored(mass, FLOOR_MASS), color=colour, linewidth=1.8, label=label)
    if reference_beyond is not None:
        left.plot(t_au, _floored(reference_beyond[1], FLOOR_MASS), color=INK_SECONDARY,
                  linewidth=1.4, label=reference_beyond[0])
    _log_axis(left, FLOOR_MASS, 1e-2)
    _mark_times(left, switches, label=True)
    left.set_ylabel("Mass beyond the wall position (electrons)", color=INK_SECONDARY, fontsize=8)
    left.legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY, fontsize=8)
    _title(left, title)

    _style(right)
    for colour, (label, bound) in zip(SERIES, bounds.items()):
        right.plot(t_au, _floored(bound, FLOOR_D), color=colour, linewidth=1.8, label=label)
    _log_axis(right, FLOOR_D, 1e-2)
    for level, value in lapse_levels.items():
        right.axhline(value, color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (4, 3)))
        right.annotate(f"certified at D = {_power(level)} below this", (0.0, value),
                       xycoords=("axes fraction", "data"), xytext=(4, 2),
                       textcoords="offset points", fontsize=7, color=INK_SECONDARY)
    _mark_times(right, switches, label=False)
    right.set_ylabel("Certificate bound on D", color=INK_SECONDARY, fontsize=8)
    right.legend(loc="lower right", frameon=False, labelcolor=INK_SECONDARY, fontsize=8,
                 title="Candidate box", title_fontsize=8)
    _title(right, "Certificate bound, by candidate")
    for ax in (left, right):
        ax.set_xlim(t_au[0], t_au[-1])
        ax.set_xlabel("Time (a.u.)", color=INK_SECONDARY, fontsize=8)
    _save(fig, path)


def scaling(path: Path, *, escaped_mass: dict[str, np.ndarray], max_d: dict[str, np.ndarray],
            n_electrons: dict[str, np.ndarray]) -> None:
    """Largest D of each candidate against the reference, against the mass that escaped it.

    One point per sentinel system and box, coloured by box. Two guides: D = sqrt(M), the size
    interference with a returning tail would give, and D = M / N, the least that a missing
    tail alone must give.
    """
    fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained", facecolor=SURFACE)
    _style(ax)
    masses = np.concatenate(list(escaped_mass.values()))
    span = np.array([masses.min() / 3, masses.max() * 3])
    ax.plot(span, np.sqrt(span), color=INK_SECONDARY, linewidth=1, linestyle=(0, (4, 3)))
    ax.plot(span, span, color=INK_SECONDARY, linewidth=1, linestyle=(0, (1, 2)))
    ax.annotate("D = √M", (span[1], np.sqrt(span[1])), xytext=(-4, -10), textcoords="offset points",
                ha="right", fontsize=7.5, color=INK_SECONDARY)
    ax.annotate("D = M for one electron", (span[1], span[1]), xytext=(-4, 5),
                textcoords="offset points", ha="right", fontsize=7.5, color=INK_SECONDARY)
    for colour, label in zip(SERIES, escaped_mass):
        one = n_electrons[label] == 1
        ax.scatter(escaped_mass[label][one], max_d[label][one], s=42, color=colour, marker="o",
                   edgecolor=SURFACE, linewidth=1.2, label=label)
        ax.scatter(escaped_mass[label][~one], max_d[label][~one], s=46, color=colour, marker="s",
                   edgecolor=SURFACE, linewidth=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xlabel("Largest mass beyond the candidate wall (electrons)", color=INK_SECONDARY,
                  fontsize=8)
    ax.set_ylabel("Largest D against the reference", color=INK_SECONDARY, fontsize=8)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK_SECONDARY, fontsize=8,
              title="Circles 1e, squares 2e", title_fontsize=7.5)
    _save(fig, path)


def bars(path: Path, *, groups: list[str], series: dict[str, list[float]], ylabel: str,
         title: str, value_format: str = "{:.2g}") -> None:
    """Grouped bars with the value written on each: a few numbers that are easier seen than read.

    `series` maps a label to one value per group, at most three labels, in a fixed order.
    """
    fig, ax = plt.subplots(figsize=(7.2, 2.9), layout="constrained", facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="x", visible=False)
    width = 0.8 / len(series)
    positions = np.arange(len(groups))
    for index, (colour, (label, values)) in enumerate(zip(SERIES, series.items())):
        offsets = positions + (index - (len(series) - 1) / 2) * width
        drawn = ax.bar(offsets, values, width=width * 0.92, color=colour, label=label)
        for rectangle, value in zip(drawn, values):
            ax.annotate(value_format.format(value),
                        (rectangle.get_x() + rectangle.get_width() / 2, rectangle.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7,
                        color=INK_SECONDARY)
    ax.set_xticks(positions, groups)
    ax.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=8)
    ax.legend(loc="best", frameon=False, labelcolor=INK_SECONDARY, fontsize=8)
    _title(ax, title)
    _save(fig, path)


__all__ = ["SECTOR_LABEL", "bars", "difference_maps", "distance_grid", "distance_to_reference",
           "escape", "scaling"]
