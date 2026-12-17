"""Figures for looking at Dataset v1: the sampled families, and the trajectories of a run.

    python experiments/E001/v1_figures.py --out runs/E001/v1-s01-figures \\
        --runs runs/E001/v1-s01-a runs/E001/v1-s01-b

`families.png` is drawn from the frozen table alone. The other figures are drawn from the
trajectory archives of the run directories given, which may be shards of one dataset. Nothing
here computes a score or decides anything, and nothing but the figures is written.

Colour does one job per figure: the split in `families.png`, the sector in
`sample_systems.png`, the sign of the induced density in `sample_responses.png`, the size of
the density in `sample_reach.png` and the drive in `sample_change.png`. Hartree atomic units:
x in bohr, t in a.u., potentials in hartree, densities in bohr^-1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import recipes  # noqa: E402
import schema  # noqa: E402
import v1_sampling  # noqa: E402
from distance import density_distance  # noqa: E402
from figures import (AQUA, BLUE, INK, INK_SECONDARY, ORANGE, SECTOR_LABEL, SIGNED, SURFACE,  # noqa: E402
                     _save, _style, _title)

CLASS_LABEL = {"single": "Single well", "symmetric": "Symmetric double well",
               "asymmetric": "Asymmetric double well"}
SPLIT_COLOUR = {"train": BLUE, "validation": ORANGE, "test": AQUA}
SECTOR_COLOUR = {"1e": BLUE, "2e": ORANGE}
FAINT = "#b9b9b9"
# One hue from the surface to dark, for a magnitude.
SEQUENTIAL = LinearSegmentedColormap.from_list("surface_to_blue",
                                               [SURFACE, "#cfe2fa", BLUE, "#0b2f66"])
DRIVEN = ("T+", "T-", "B+", "B-", "L", "W")
DRIVE_LABEL = {"Z": "Z · no drive", "T+": "T+ · tilt", "T-": "T− · opposite tilt",
               "B+": "B+ · tilt, then reversal", "B-": "B− · opposite, then reversal",
               "L": "L · local bump", "W": "W · wells deepened"}
# The points the first model reads: the central 128, with end samples at +-12.7 bohr.
WINDOW_BOHR = 12.7
SHOWN_BOHR = 8.0
DENSITY_FLOOR = 1e-12


def load_archives(run_dirs: list[Path]) -> dict[str, Path]:
    """Return trajectory ID -> archive path for every archive of the run directories."""
    archives = {}
    for run_dir in run_dirs:
        for path in sorted((run_dir / "trajectories").glob("*.npz")):
            archives[schema.trajectory_id_from_archive_name(path.name)] = path
    return archives


def sealed_families() -> set[str]:
    """Return the families of the test split, read from the frozen table at call time."""
    _, split_of = v1_sampling.read_table(recipes.V1_TABLE)
    return {family for family, split in split_of.items() if split == "test"}


def read(archives: dict[str, Path], family: str, sector: str, drive: str,
         *fields: str) -> list[np.ndarray]:
    """Read fields of one stored trajectory on the production box.

    A family of the test split is refused before its archive is opened: the test split is
    sealed, and nothing here may draw it (v1_protocol.md, section 9).
    """
    if family in sealed_families():
        raise ValueError(f"{family} is in the sealed test split and is not drawn")
    trajectory_id = schema.make_trajectory_id(
        schema.make_system_id(family, sector, recipes.V1_VARIANT), drive)
    with np.load(archives[trajectory_id], allow_pickle=False) as archive:
        return [archive[name] for name in fields]


def stored_families(archives: dict[str, Path]) -> list[str]:
    """Return the training and validation families with an archive, in the order of the table.

    Families of the sealed test split are left out, so no figure is offered one.
    """
    present = {schema.parse_trajectory_id(trajectory_id)[0] for trajectory_id in archives}
    sealed = sealed_families()
    return [family for family in recipes.V1_FAMILIES if family in present and family not in sealed]


def describe(family: recipes.Family) -> str:
    """Return the wells of a family as short text."""
    return " | ".join(f"A {depth:.2f}, c {centre:+.2f}, w {width:.2f}"
                      for depth, centre, width in family.wells)


def families_figure(path: Path, highlighted: list[str]) -> None:
    """Draw the 240 sampled families: every potential, every well and every pulse."""
    rows, split_of = v1_sampling.read_table(recipes.V1_TABLE)
    x = recipes.grid(recipes.V1_VARIANT)
    shown = np.abs(x) <= SHOWN_BOHR
    fig, axes = plt.subplots(3, 3, figsize=(11.5, 10.2), layout="constrained", facecolor=SURFACE)
    for column, cls in enumerate(recipes.V1_CLASSES):
        members = [row for row in rows if row.cls == cls]
        ax = axes[0, column]
        _style(ax)
        for row in members:
            ax.plot(x[shown], recipes.static_potential(row.family_id, x)[shown], color=FAINT,
                    linewidth=0.6, alpha=0.7)
        for family_id, dashes in zip([f for f in highlighted if recipes.V1_FAMILIES[f].cls == cls],
                                     ("-", (0, (4, 2)))):
            ax.plot(x[shown], recipes.static_potential(family_id, x)[shown], color=INK,
                    linewidth=1.6, linestyle=dashes, label=f"{family_id}, in the sample")
        _title(ax, f"{CLASS_LABEL[cls]} · 80 static potentials")
        ax.set_xlabel("x (bohr)", color=INK, fontsize=8.5)
        ax.set_ylim(-3.2, 0.15)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower right", frameon=False, fontsize=7.5, labelcolor=INK)

        ax = axes[1, column]
        _style(ax)
        for row in members:
            for depth, _, width in row.wells:
                ax.plot(width, depth, "o", markersize=4.2, color=SPLIT_COLOUR[split_of[row.family_id]],
                        markeredgecolor=SURFACE, markeredgewidth=0.5)
        for family_id in recipes.PILOT_FAMILIES:
            pilot = recipes.FAMILIES[family_id]
            if pilot.cls == cls:
                for depth, _, width in pilot.wells:
                    ax.plot(width, depth, "x", markersize=7, color=INK, markeredgewidth=1.4)
        ranges = v1_sampling.RANGES[cls]
        low_w, high_w = (ranges["w"].low / 100, ranges["w"].high / 100)
        low_a, high_a = (ranges["A"].low / 100, ranges["A"].high / 100)
        ax.plot([low_w, high_w, high_w, low_w, low_w], [low_a, low_a, high_a, high_a, low_a],
                color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_xlim(0.88, 1.57)
        ax.set_ylim(1.7, 3.1)
        _title(ax, "Every well: depth against width")
        ax.set_xlabel("width w (bohr)", color=INK, fontsize=8.5)

        ax = axes[2, column]
        _style(ax)
        for row in members:
            ax.plot(row.second_pulse_start * recipes.DT_NOMINAL_AU, row.tilt_ha_per_bohr, "o",
                    markersize=2.5 + row.pulse_intervals / 6,
                    color=SPLIT_COLOUR[split_of[row.family_id]], markeredgecolor=SURFACE,
                    markeredgewidth=0.5)
        _title(ax, "Every pulse: tilt against reversal time")
        ax.set_xlabel("start of the second pulse, q × 0.05 (a.u.)", color=INK, fontsize=8.5)
        ax.set_xlim(5.4, 12.6)
        ax.set_ylim(0.017, 0.053)
    axes[0, 0].set_ylabel("v₀(x) (Ha)", color=INK, fontsize=8.5)
    axes[1, 0].set_ylabel("depth A (Ha)", color=INK, fontsize=8.5)
    axes[2, 0].set_ylabel("tilt F (Ha/bohr)", color=INK, fontsize=8.5)
    handles = [Line2D([], [], marker="o", linestyle="", color=colour, markersize=6,
                      label=f"{split} ({count} per class)")
               for (split, colour), count in zip(SPLIT_COLOUR.items(), v1_sampling.SPLIT_COUNTS)]
    handles += [Line2D([], [], marker="x", linestyle="", color=INK, markersize=7,
                       markeredgewidth=1.4, label="pilot family (not in Dataset v1)"),
                Line2D([], [], color=INK_SECONDARY, linewidth=0.8, linestyle=(0, (3, 3)),
                       label="sampled range"),
                Line2D([], [], marker="o", linestyle="", color=INK_SECONDARY, markersize=3.8,
                       label="short pulse (0.4 a.u.)"),
                Line2D([], [], marker="o", linestyle="", color=INK_SECONDARY, markersize=9.2,
                       label="long pulse (2.0 a.u.)")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=8,
               labelcolor=INK)
    fig.suptitle("Dataset v1 · the 240 sampled families (proposed law, table v1_families.csv)",
                 x=0.01, ha="left", color=INK, fontsize=11.5, fontweight="bold")
    _save(fig, path)


def systems_figure(path: Path, archives: dict[str, Path], family_ids: list[str],
                   sectors: tuple[str, ...] = recipes.SECTORS, title: str | None = None) -> None:
    """Draw each stored family at rest: its potential and its initial density in each sector."""
    fig, axes = plt.subplots(2, len(family_ids), figsize=(2.25 * len(family_ids) + 0.4, 5.6),
                             sharex=True, sharey="row", layout="constrained", facecolor=SURFACE)
    for column, family_id in enumerate(family_ids):
        family = recipes.V1_FAMILIES[family_id]
        x, v0 = read(archives, family_id, sectors[0], "Z", "x", "v0")
        shown = np.abs(x) <= SHOWN_BOHR
        ax = axes[0, column]
        _style(ax)
        ax.axhline(0.0, color=INK_SECONDARY, linewidth=0.6)
        ax.plot(x[shown], v0[shown], color=INK, linewidth=1.8)
        _title(ax, f"{family_id} · {CLASS_LABEL[family.cls].split()[0].lower()}")
        ax.text(0.03, 0.04, describe(family).replace(" | ", "\n"), transform=ax.transAxes,
                fontsize=6.6, color=INK_SECONDARY, va="bottom")
        ax = axes[1, column]
        _style(ax)
        for sector in sectors:
            (n,) = read(archives, family_id, sector, "Z", "n")
            ax.plot(x[shown], n[0][shown], color=SECTOR_COLOUR[sector], linewidth=1.8,
                    label=f"{SECTOR_LABEL[sector]}: initial density n(x, 0)")
        ax.set_xlabel("x (bohr)", color=INK, fontsize=8.5)
    axes[0, 0].set_ylim(-3.7, 0.2)  # room under the deepest well for the parameters
    axes[0, 0].set_ylabel("static potential v₀(x) (Ha)", color=INK, fontsize=8.5)
    axes[1, 0].set_ylabel("density (bohr⁻¹)", color=INK, fontsize=8.5)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="outside lower center", ncols=2,
               frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(title or "Sample of Dataset v1 · the six systems at rest (as stored, central "
                          "±8 bohr)",
                 x=0.01, ha="left", color=INK, fontsize=11.5, fontweight="bold")
    _save(fig, path)


def pulse_marks(ax: plt.Axes, family: recipes.Family, drive: str, dt_au: float) -> None:
    """Rule off the times at which the drive switches."""
    m, q = family.pulse_intervals, family.second_pulse_start
    switches = [m] + ([q, q + m] if drive.startswith("B") else [])
    for k in switches:
        ax.axvline(k * dt_au, color=INK_SECONDARY, linewidth=0.6, linestyle=(0, (2, 2)))


def responses_figure(path: Path, archives: dict[str, Path], family_ids: list[str],
                     sector: str = "2e", heading: str = "Sample of Dataset v1") -> None:
    """Draw the induced density n(x, t) - n(x, 0) of every driven case of some families."""
    fig, axes = plt.subplots(len(family_ids), len(DRIVEN),
                             figsize=(2.05 * len(DRIVEN) + 0.9, 2.25 * len(family_ids) + 1.0),
                             sharex=True, sharey=True, layout="constrained", facecolor=SURFACE)
    image = None
    for row, family_id in enumerate(family_ids):
        family = recipes.V1_FAMILIES[family_id]
        for column, drive in enumerate(DRIVEN):
            x, t, n = read(archives, family_id, sector, drive, "x", "t", "n")
            inside = np.abs(x) <= WINDOW_BOHR + 1e-9
            dn = n[:, inside] - n[0, inside]
            scale = float(np.abs(dn).max())
            dx, dt = x[1] - x[0], t[1] - t[0]
            ax = axes[row, column]
            _style(ax, grid=False)
            image = ax.imshow(dn.T / scale, origin="lower", aspect="auto", cmap=SIGNED, vmin=-1,
                              vmax=1, interpolation="nearest",
                              extent=(t[0] - dt / 2, t[-1] + dt / 2, x[inside][0] - dx / 2,
                                      x[inside][-1] + dx / 2))
            pulse_marks(ax, family, drive, dt)
            _title(ax, f"{drive.replace('-', '−')} · full scale ±{scale:.3f}")
            if column == 0:
                ax.set_ylabel(f"{family_id}\nx (bohr)", color=INK, fontsize=8.5)
            if row == len(family_ids) - 1:
                ax.set_xlabel("t (a.u.)", color=INK, fontsize=8.5)
    bar = fig.colorbar(image, ax=axes, location="right", shrink=0.6, pad=0.01)
    bar.set_label("induced density, as a share of the panel's full scale", color=INK, fontsize=8.5)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    bar.outline.set_visible(False)
    fig.suptitle(f"{heading} · induced density n(x, t) − n(x, 0), "
                 f"{SECTOR_LABEL[sector].lower()}, on the 128 points the first model reads\n"
                 "Each panel has its own full scale, in bohr⁻¹, in its title. "
                 "Dashed rules: the drive switches off or on.",
                 x=0.01, ha="left", color=INK, fontsize=10.5, fontweight="bold")
    _save(fig, path)


def reach_figure(path: Path, archives: dict[str, Path], family_id: str,
                 sector: str = "2e", heading: str = "Sample of Dataset v1") -> None:
    """Draw the size of the density over the whole stored box, on a logarithmic scale."""
    drives = ("B+", "L", "W")
    fig, axes = plt.subplots(1, len(drives), figsize=(11.5, 4.4), sharex=True, sharey=True,
                             layout="constrained", facecolor=SURFACE)
    image = None
    for ax, drive in zip(axes, drives):
        x, t, n = read(archives, family_id, sector, drive, "x", "t", "n")
        dx, dt = x[1] - x[0], t[1] - t[0]
        _style(ax, grid=False)
        image = ax.imshow(np.log10(np.maximum(n, DENSITY_FLOOR)).T, origin="lower", aspect="auto",
                          cmap=SEQUENTIAL, vmin=np.log10(DENSITY_FLOOR), vmax=0,
                          interpolation="nearest",
                          extent=(t[0] - dt / 2, t[-1] + dt / 2, x[0] - dx / 2, x[-1] + dx / 2))
        for edge in (-WINDOW_BOHR, WINDOW_BOHR):
            ax.axhline(edge, color=INK, linewidth=0.8, linestyle=(0, (4, 3)))
        _title(ax, DRIVE_LABEL[drive])
        ax.set_xlabel("t (a.u.)", color=INK, fontsize=8.5)
    axes[0].set_ylabel("x (bohr), the whole stored box", color=INK, fontsize=8.5)
    axes[0].annotate("the 128 points the first model reads", (0.6, WINDOW_BOHR), xytext=(0, 4),
                     textcoords="offset points", fontsize=7.5, color=INK)
    bar = fig.colorbar(image, ax=axes, location="right", shrink=0.85, pad=0.01)
    bar.set_label("log₁₀ of the density (bohr⁻¹)", color=INK, fontsize=8.5)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=8, length=0)
    bar.outline.set_visible(False)
    fig.suptitle(f"{heading} · where the density goes: {family_id}, "
                 f"{SECTOR_LABEL[sector].lower()}, all 408 stored points",
                 x=0.01, ha="left", color=INK, fontsize=11.5, fontweight="bold")
    _save(fig, path)


def change_figure(path: Path, archives: dict[str, Path], family_ids: list[str],
                  sector: str = "2e") -> None:
    """Draw how far each density moves from its initial density, D(n(t), n(0)), drive by drive."""
    styles = {"Z": (INK_SECONDARY, "-", 1.0), "T+": (BLUE, "-", 1.8), "T-": (BLUE, (0, (4, 2)), 1.8),
              "B+": (ORANGE, "-", 1.8), "B-": (ORANGE, (0, (4, 2)), 1.8), "L": (AQUA, "-", 1.8),
              "W": (INK, "-", 1.8)}
    columns = 3
    rows = -(-len(family_ids) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(11.5, 3.3 * rows + 1.0), sharex=True,
                             sharey=True, layout="constrained", facecolor=SURFACE, squeeze=False)
    for ax, family_id in zip(axes.ravel(), family_ids):
        family = recipes.V1_FAMILIES[family_id]
        _style(ax)
        for drive, (colour, dashes, width) in styles.items():
            x, t, n = read(archives, family_id, sector, drive, "x", "t", "n")
            d = density_distance(n, n[0], x[1] - x[0], schema.N_ELECTRONS[sector])
            ax.semilogy(t, np.maximum(d, 1e-16), color=colour, linestyle=dashes, linewidth=width,
                        label=DRIVE_LABEL[drive])
        pulse_marks(ax, family, "B+", recipes.DT_NOMINAL_AU)
        _title(ax, f"{family_id} · {CLASS_LABEL[family.cls].split()[0].lower()}")
        ax.text(0.98, 0.45, f"tilt F {family.tilt_ha_per_bohr:.3f} Ha/bohr\npulse "
                            f"{family.pulse_intervals * recipes.DT_NOMINAL_AU:g} a.u., reversal at "
                            f"{family.second_pulse_start * recipes.DT_NOMINAL_AU:g} a.u.",
                transform=ax.transAxes, ha="right", va="center", fontsize=7.5, color=INK_SECONDARY)
        ax.set_ylim(1e-15, 1.0)
    for ax in axes[-1]:
        ax.set_xlabel("t (a.u.)", color=INK, fontsize=8.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("D(n(t), n(0))", color=INK, fontsize=8.5)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4,
               frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(f"Sample of Dataset v1 · how far the density moves from where it started, "
                 f"{SECTOR_LABEL[sector].lower()}\nD is the share of the electrons that would "
                 "have to move to turn one density into the other.\nB follows its T until the "
                 "reversal. Dashed rules: the switch times of B.",
                 x=0.01, ha="left", color=INK, fontsize=10.5, fontweight="bold")
    _save(fig, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="Directory for the figures")
    parser.add_argument("--runs", nargs="*", type=Path, default=[],
                        help="Run directories of stage v1. Without them only families.png is drawn")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    archives = load_archives(args.runs)
    family_ids = stored_families(archives)
    families_figure(args.out / "families.png", family_ids)
    written = ["families.png"]
    if family_ids:
        held = {schema.parse_trajectory_id(trajectory_id)[1] for trajectory_id in archives}
        sectors = tuple(sector for sector in recipes.SECTORS if sector in held)
        shown = sectors[-1]  # the interacting sector when the run holds it
        one_per_class = [next(f for f in family_ids if recipes.V1_FAMILIES[f].cls == cls)
                         for cls in recipes.V1_CLASSES
                         if any(recipes.V1_FAMILIES[f].cls == cls for f in family_ids)]
        systems_figure(args.out / "sample_systems.png", archives, family_ids, sectors)
        responses_figure(args.out / "sample_responses.png", archives, one_per_class, shown)
        written += ["sample_systems.png", "sample_responses.png"]
        if shown != "1e" and "1e" in sectors:
            responses_figure(args.out / "sample_responses_1e.png", archives, one_per_class, "1e")
            written.append("sample_responses_1e.png")
        reach_figure(args.out / "sample_reach.png", archives, family_ids[0], shown)
        change_figure(args.out / "sample_change.png", archives, family_ids, shown)
        written += ["sample_reach.png", "sample_change.png"]
    for name in written:
        print(args.out / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
