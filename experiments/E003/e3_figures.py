"""Figures for the E003 report, drawn from an evaluation directory written by e3_eval.py.

    .venv/bin/python experiments/E003/e3_figures.py --eval runs/E003/eval/e003-001 \
        --figures experiments/E003/report-e003-001/figures

Each function draws one figure from numbers it is given and saves a PNG. Nothing here loads a
checkpoint, a dataset or computes a score: a figure shows only what e3_eval.py measured.

The style follows experiments/E001/figures.py. Colour does one job per figure, from the first
slots of the project's chart palette (BLUE, ORANGE, AQUA), with grey for a baseline. A signed
quantity uses a blue to red scale with a neutral grey at zero. Grid and axes are thin and grey.
Hartree atomic units throughout: x in bohr, t in a.u., n in bohr^-1, j in a.u.^-1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SURFACE, INK, INK_SECONDARY, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SIGNED = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#0f4a96", "#519ced", "#efefef", "#f08c8c", "#b3262a"])
DPI = 200
FIELD = {"n": "Density", "j": "Current"}
CLASS_COLOUR = {"single": BLUE, "symmetric": ORANGE, "asymmetric": AQUA}
DRIVES = ("C", "P", "L", "D")
PHASES = ("quiet", "onset", "switch", "free")
plt.rcParams["font.family"] = "DejaVu Sans"


# ---- style, as in E001

def _style(ax: plt.Axes, *, grid: bool = True) -> None:
    ax.set_facecolor(SURFACE)
    if grid:
        ax.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(which="both", colors=INK_SECONDARY, length=0, labelsize=7.5)


def _title(ax: plt.Axes, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=9, fontweight="bold")


def _labels(ax: plt.Axes, x: str | None, y: str | None) -> None:
    if x:
        ax.set_xlabel(x, color=INK_SECONDARY, fontsize=8)
    if y:
        ax.set_ylabel(y, color=INK_SECONDARY, fontsize=8)


def _legend(ax: plt.Axes, **kwargs) -> None:
    ax.legend(frameon=False, labelcolor=INK_SECONDARY, fontsize=7.5, **kwargs)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


def _unity(ax: plt.Axes, label: str | None = "frozen prediction", left: bool = False) -> None:
    ax.axhline(1.0, color=INK_SECONDARY, linewidth=0.9, linestyle="--")
    if label:
        ax.annotate(label, (0.0 if left else 1.0, 1.0), xycoords=("axes fraction", "data"),
                    xytext=(2 if left else -2, 3), textcoords="offset points", ha="left" if left else "right",
                    va="bottom", fontsize=7, color=INK_SECONDARY)


def num(value) -> float:
    """A number from metrics JSON, where non-finite values are the strings inf, -inf and nan."""
    return float(value)


def _array(values) -> np.ndarray:
    return np.array([np.nan if v is None else num(v) for v in values], dtype=np.float64)


# ---- figures

def seeds(path: Path, metrics: dict) -> None:
    """Per seed: validation and training medians of R_n and R_j with 95 % intervals, and the pool."""
    runs = [r["run_id"] for r in metrics["record"]["runs"]]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), layout="constrained", sharey=True)
    for ax, q in zip(axes, ("n", "j")):
        _style(ax)
        for i, run in enumerate(runs):
            best = metrics["seeds"][run]["best"]
            for offset, split, colour in ((-0.12, "train", BLUE), (0.12, "validation", ORANGE)):
                part = best[split]
                if part is None:
                    continue
                ci = part[f"interval_R_{q}"]
                m, lo, hi = num(ci["median"]), num(ci["low"]), num(ci["high"])
                ax.errorbar(i + offset, m, yerr=[[m - lo], [hi - m]], fmt="o", color=colour, markersize=4,
                            elinewidth=1.2, capsize=2, label=("Training families" if split == "train" else
                                                             "Validation families") if i == 0 else None)
        pooled = metrics["pooled"]
        if pooled:
            ci = pooled[f"interval_R_{q}"]
            m, lo, hi = num(ci["median"]), num(ci["low"]), num(ci["high"])
            ax.errorbar(len(runs) + 0.12, m, yerr=[[m - lo], [hi - m]], fmt="D", color=INK, markersize=4.5,
                        elinewidth=1.4, capsize=2, label="Validation, five seeds pooled")
        ax.set_xticks(list(range(len(runs))) + ([len(runs)] if pooled else []),
                      [f"seed {metrics['record']['runs'][i]['seed']}" for i in range(len(runs))] +
                      (["pooled"] if pooled else []), fontsize=7.5)
        ax.set_yscale("log")
        _unity(ax)
        _title(ax, f"{FIELD[q]}: median over families of R")
        _labels(ax, None, "Median of family-mean R" if q == "n" else None)
    _legend(axes[0], loc="center left")
    _save(fig, path)


def learning_curves(path: Path, curves: dict, runs: list[str]) -> None:
    """Exact-history loss, autonomous median R and switch share per field, train and validation."""
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.6), layout="constrained", sharex=True)
    for row, q in enumerate(("n", "j")):
        for run in runs:
            c = curves[run]
            epoch = np.array(c["epoch"])
            for split, colour in (("train", BLUE), ("validation", ORANGE)):
                label = ("Training" if split == "train" else "Validation") if run == runs[0] else None
                axes[row, 0].plot(epoch, _array(c[f"exact_{split}_{q}"]), color=colour, linewidth=1, alpha=0.8,
                                  label=label)
                axes[row, 1].plot(c[f"rollout_epoch_{split}"], _array(c[f"rollout_{split}_median_R_{q}"]),
                                  color=colour, linewidth=1, alpha=0.8, label=label,
                                  marker="." if split == "train" else None, markersize=3)
                axes[row, 2].plot(epoch, _array(c[f"switch_share_{split}_{q}"]), color=colour, linewidth=1,
                                  alpha=0.8, label=label)
            base = c.get("baselines") or {}
            if run == runs[0] and base:
                levels = {m: base["validation"][m][q] for m in ("linear", "quadratic")}
                higher = max(levels, key=levels.get)
                for method, style in (("linear", ":"), ("quadratic", "-.")):
                    above = method == higher      # the higher line is labelled above it, the lower below
                    axes[row, 0].axhline(levels[method], color=INK_SECONDARY, linewidth=0.8, linestyle=style)
                    axes[row, 0].annotate(f"{method}, validation", (1.0, levels[method]),
                                          xycoords=("axes fraction", "data"), xytext=(-2, 2 if above else -2),
                                          textcoords="offset points", ha="right", va="bottom" if above else "top",
                                          fontsize=6.5, color=INK_SECONDARY)
        for col in range(3):
            _style(axes[row, col])
        axes[row, 0].set_yscale("log")
        axes[row, 1].set_yscale("log")
        _unity(axes[row, 1])
        _title(axes[row, 0], f"{FIELD[q]}: exact-history loss")
        _title(axes[row, 1], f"{FIELD[q]}: autonomous median R")
        _title(axes[row, 2], f"{FIELD[q]}: share of loss at switches")
        _labels(axes[row, 0], "Epoch" if row else None, "Normalised MSE (copying = 1 on training)")
        _labels(axes[row, 1], "Epoch" if row else None, "Median over families")
        _labels(axes[row, 2], "Epoch" if row else None, "Onset and switch rows")
    _legend(axes[0, 0], loc="upper right")
    fig.suptitle(f"Learning curves of {len(runs)} seeds (thin lines); training rollouts every 5 epochs",
                 color=INK_SECONDARY, fontsize=8, x=0.01, ha="left")
    _save(fig, path)


def learning_extras(path: Path, curves: dict, runs: list[str]) -> None:
    """Checkpoint score, branch errors and physical summaries of validation rollouts per epoch."""
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.6), layout="constrained", sharex=True)
    for run in runs:
        c = curves[run]
        epoch = np.array(c["rollout_epoch_validation"])
        first = run == runs[0]
        axes[0, 0].plot(epoch, _array(c["rollout_validation_score"]), color=ORANGE, linewidth=1, alpha=0.8,
                        label="Validation" if first else None)
        axes[0, 0].plot(c["rollout_epoch_train"], _array(c["rollout_train_score"]), color=BLUE, linewidth=1,
                        alpha=0.8, marker=".", markersize=3, label="Training" if first else None)
        for col, q in ((1, "n"), (2, "j")):
            for s, colour in (("1", BLUE), ("4", ORANGE), ("8", AQUA)):
                axes[0, col].plot(c["epoch"], _array(c[f"branch_{q}_{s}"]), color=colour, linewidth=1, alpha=0.8,
                                  label=f"{s} step{'s' if s != '1' else ''}" if first else None)
        axes[1, 0].plot(epoch, _array(c["physical_validation_number_error"]), color=INK, linewidth=1, alpha=0.8)
        for part, colour in (("bulk", BLUE), ("tail", ORANGE)):
            axes[1, 1].plot(epoch, _array(c[f"physical_validation_feasibility_violations_{part}"]), color=colour,
                            linewidth=1, alpha=0.8, label=f"{part.capitalize()}" if first else None)
            axes[1, 2].plot(epoch, _array(c[f"physical_validation_continuity_rms_{part}"]), color=colour,
                            linewidth=1, alpha=0.8, label=f"Model, {part}" if first else None)
            axes[1, 2].plot(epoch, _array(c[f"reference_continuity_validation_{part}"]), color=colour, linewidth=1,
                            linestyle=":", label=f"Solver, {part}" if first else None)
    for ax in axes.flat:
        _style(ax)
    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 2]):
        ax.set_yscale("log")
    axes[1, 1].set_yscale("symlog", linthresh=1)
    axes[1, 1].set_ylim(bottom=0)
    _unity(axes[0, 0], None)
    for ax in (axes[0, 1], axes[0, 2]):
        _unity(ax, "ignores the field")
    axes[1, 0].axhline(1e-2, color=INK_SECONDARY, linewidth=0.9, linestyle="--")
    _title(axes[0, 0], "Checkpoint score")
    _title(axes[0, 1], "Density: field-change error, median")
    _title(axes[0, 2], "Current: field-change error, median")
    _title(axes[1, 0], "Number error |dx Σn − 1|, median")
    _title(axes[1, 1], "Infeasible links, median count")
    _title(axes[1, 2], "Continuity residual RMS, median")
    _labels(axes[0, 0], None, "Median of worse-field R")
    _labels(axes[0, 1], None, "||Δmodel − Δref||₁ / ||Δref||₁")
    for ax in axes[1]:
        _labels(ax, "Epoch", None)
    _labels(axes[1, 2], "Epoch", "bohr⁻¹ a.u.⁻¹")
    _legend(axes[0, 0], loc="upper right")
    _legend(axes[0, 1], loc="lower left")
    _legend(axes[1, 1], loc="center right")
    _legend(axes[1, 2], loc="lower right", ncols=2)
    fig.suptitle(f"Validation measurements per epoch, {len(runs)} seeds; dashed: frozen flag level or "
                 f"a model that ignores the field", color=INK_SECONDARY, fontsize=8, x=0.01, ha="left")
    _save(fig, path)


def sweep(path: Path, record: list[dict]) -> None:
    """Validation checkpoint score per epoch of the seed-42 learning-rate sweep, best marked."""
    fig, ax = plt.subplots(figsize=(6.0, 3.2), layout="constrained")
    _style(ax)
    for run, colour in zip(sorted(record, key=lambda r: r["learning_rate"]), (BLUE, ORANGE, AQUA)):
        ax.plot(run["epoch"], _array(run["score"]), color=colour, linewidth=1.2,
                label=f"peak rate {run['learning_rate']:g}: best {num(run['best']['score']):.3f} at epoch "
                      f"{run['best']['epoch']}")
        ax.plot(run["best"]["epoch"], num(run["best"]["score"]), "o", color=colour, markersize=5)
    ax.set_yscale("log")
    _unity(ax)
    _title(ax, "Learning-rate sweep, seed 42: validation checkpoint score")
    _labels(ax, "Epoch", "Median of worse-field R")
    _legend(ax, loc="upper right")
    _save(fig, path)


def distributions(path: Path, pooled: dict, values: dict) -> None:
    """Seed-pooled R by drive (each family's trajectory) and by class (family means), both fields."""
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 5.8), layout="constrained", width_ratios=(4, 3), sharey="row")
    rng = np.random.default_rng(0)       # horizontal jitter of the dots only
    drive, family_cls = values["drive"], dict(zip(values["family_ids"], values["family_class"]))
    for row, q in enumerate(("n", "j")):
        ax = axes[row, 0]
        _style(ax)
        for i, d in enumerate(DRIVES):
            rows = np.flatnonzero(drive == d)
            classes = [family_cls[f] for f in values["family"][rows]]
            for c in CLASS_COLOUR:
                pick = rows[[k for k, cc in enumerate(classes) if cc == c]]
                ax.scatter(i + rng.uniform(-0.18, 0.18, pick.size), values[f"R_{q}"][pick], s=9,
                           color=CLASS_COLOUR[c], alpha=0.8, linewidths=0, label=c if (i == 0 and row == 0) else None)
            ci = pooled["by_drive"][d][q]["interval"]
            m, lo, hi = num(ci["median"]), num(ci["low"]), num(ci["high"])
            ax.errorbar(i + 0.32, m, yerr=[[m - lo], [hi - m]], fmt="_", color=INK, markersize=10, elinewidth=1.4,
                        capsize=0)
        ax.set_xticks(range(len(DRIVES)), DRIVES)
        ax.set_yscale("log")
        _unity(ax)
        _title(ax, f"{FIELD[q]}: R by drive (dot per family)")
        _labels(ax, "Drive" if row else None, f"R, mean over {pooled['seeds']} seeds")
        ax = axes[row, 1]
        _style(ax)
        present = [c for c in CLASS_COLOUR if c in pooled["by_class"]]
        for i, c in enumerate(present):
            members = values["family_class"] == c
            ax.scatter(i + rng.uniform(-0.18, 0.18, members.sum()), values[f"family_R_{q}"][members], s=11,
                       color=CLASS_COLOUR[c], alpha=0.85, linewidths=0)
            ci = pooled["by_class"][c][q]["interval"]
            m, lo, hi = num(ci["median"]), num(ci["low"]), num(ci["high"])
            ax.errorbar(i + 0.32, m, yerr=[[m - lo], [hi - m]], fmt="_", color=INK, markersize=10, elinewidth=1.4)
        ax.set_xticks(range(len(present)), present)
        _unity(ax, None)
        _title(ax, f"{FIELD[q]}: family mean over C, P, L, D by class")
        _labels(ax, "Well class" if row else None, None)
    handles, names = axes[0, 0].get_legend_handles_labels()
    axes[0, 1].legend(handles, names, loc="upper left", bbox_to_anchor=(0.0, 0.92), markerscale=1.5,
                      frameon=False, labelcolor=INK_SECONDARY, fontsize=7.5)
    fig.suptitle("Validation families. Black bars: median and 95 % interval from 10,000 resamples of whole "
                 "families within classes", color=INK_SECONDARY, fontsize=8, x=0.01, ha="left")
    _save(fig, path)


def local(path: Path, metrics: dict, runs: list[str]) -> None:
    """Exact-history one-step errors of the model against copying, linear and quadratic extrapolation."""
    methods = (("copy", "Copying", "#9a9a9a"), ("linear", "Linear", AQUA), ("quadratic", "Quadratic", ORANGE),
               ("model", "Model", BLUE))
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), layout="constrained")
    for row, q in enumerate(("n", "j")):
        for col, (kind, title, unit) in enumerate((("loss", "normalised loss", "MSE of z (log)"),
                                                   ("one_norm", "one-norm error per step",
                                                    "bohr⁻¹" if q == "n" else "a.u.⁻¹"))):
            ax = axes[row, col]
            _style(ax)
            width = 0.2
            shown = []
            for k, (method, label, colour) in enumerate(methods):
                per_seed = np.array([[num(metrics["seeds"][r]["best"]["local"][kind][method][q][p]) for p in PHASES]
                                     for r in runs])
                centre = np.median(per_seed, axis=0)
                x = np.arange(len(PHASES)) + (k - 1.5) * width
                ax.bar(x, centre, width=width, color=colour, label=label if (row, col) == (0, 0) else None)
                if method == "model" and len(runs) > 1:
                    ax.errorbar(x, centre, yerr=[centre - per_seed.min(0), per_seed.max(0) - centre], fmt="none",
                                ecolor=INK, elinewidth=1, capsize=2)
                shown.append(per_seed.min(0) if method == "model" else centre[1:])
            # Before any drive the solver's state is at rest, so the baselines are exact to rounding
            # (about 1e-24 in the loss). The axis stops above them; their bars are labelled instead.
            ax.set_yscale("log")
            bottom = 0.2 * min(float(np.min(v[v > 0])) for v in shown)
            ax.set_ylim(bottom=bottom, top=ax.get_ylim()[1] * 5)
            ax.annotate("baselines\nexact at rest", (-0.15, bottom), xycoords="data", xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=6.5, color=INK_SECONDARY)
            ax.set_xticks(range(len(PHASES)), PHASES)
            _title(ax, f"{FIELD[q]}: {title}")
            _labels(ax, "Phase of the interval" if row else None, unit)
    _legend(axes[0, 0], loc="upper left", ncols=4)
    fig.suptitle("Validation exact histories. Model: median of the seeds' best checkpoints, bars from the lowest "
                 "to the highest seed", color=INK_SECONDARY, fontsize=8, x=0.01, ha="left")
    _save(fig, path)


def branch_test(path: Path, metrics: dict, runs: list[str]) -> None:
    """Field-change errors after 1, 4 and 8 steps per field, P and D, per seed, both prefixes."""
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), layout="constrained", sharey="row", sharex=True)
    steps = ("1", "4", "8")
    for row, q in enumerate(("n", "j")):
        for col, key, title in ((0, "field_change", "solver's exact prefix"),
                                (1, "field_change_autonomous", "model's own prefix")):
            ax = axes[row, col]
            _style(ax)
            spread = 0.04 * (np.arange(len(runs)) - (len(runs) - 1) / 2)
            for d, colour, shift in (("P", BLUE, -0.15), ("D", ORANGE, 0.15)):
                for i, run in enumerate(runs):
                    for s_index, s in enumerate(steps):
                        entry = metrics["seeds"][run]["best"][key][q][s][d]
                        ci = entry["interval"]
                        m, lo, hi = num(ci["median"]), num(ci["low"]), num(ci["high"])
                        ax.errorbar(s_index + shift + spread[i], m, yerr=[[m - lo], [hi - m]], fmt="o",
                                    color=colour, markersize=3, elinewidth=0.9,
                                    label=(f"{d}: remove the tilt" if d == "P" else f"{d}: add the second bump")
                                    if (i == 0 and s_index == 0 and row == 0 and col == 0) else None)
            ax.set_xticks(range(3), [f"{s} step{'s' if s != '1' else ''}" for s in steps])
            ax.set_yscale("log")
            _unity(ax, "ignores the field")
            _title(ax, f"{FIELD[q]}, {title}")
            _labels(ax, None, "||Δmodel − Δref||₁ / ||Δref||₁" if col == 0 else None)
    _legend(axes[0, 0], loc="lower left")
    fig.suptitle("Branch at b = J of every validation P and D: median over families and 95 % interval, one point "
                 "per seed", color=INK_SECONDARY, fontsize=8, x=0.01, ha="left")
    _save(fig, path)


def stability(path: Path, arrays: dict, run: str, growth: dict[str, list[np.ndarray]], drives: np.ndarray,
              seeds: list[int]) -> None:
    """Separation of two continuations after a 1e-3 perturbation at J + 10, and its growth per step."""
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8), layout="constrained")
    for col, q in enumerate(("n", "j")):
        ax = axes[0, col]
        _style(ax)
        sep = arrays[f"stability.separation_{q}"]
        ratio = sep / sep[:, :1]
        for d, colour in (("P", BLUE), ("D", ORANGE)):
            rows = arrays["stability.drive"] == d
            for k, r in enumerate(ratio[rows]):
                ax.plot(np.arange(r.size), r, color=colour, linewidth=0.6, alpha=0.5,
                        label=d if k == 0 and col == 0 else None)
            ax.plot(np.arange(ratio.shape[1]), np.nanmedian(ratio[rows], axis=0), color=colour, linewidth=2.2)
        ax.set_yscale("log")
        _unity(ax, None)
        _title(ax, f"{FIELD[q]}: separation over its initial size")
        _labels(ax, "Steps after J + 10", "||q′ − q||₁ / ||δq||₁")
        ax = axes[1, col]
        _style(ax)
        rng = np.random.default_rng(1)
        for i, values in enumerate(growth[q]):
            for d, colour, shift in (("P", BLUE, -0.15), ("D", ORANGE, 0.15)):
                v = values[drives == d]
                ax.scatter(i + shift + rng.uniform(-0.08, 0.08, v.size), v, s=7, color=colour, alpha=0.7,
                           linewidths=0)
                ax.plot([i + shift - 0.12, i + shift + 0.12], [np.median(v)] * 2, color=INK, linewidth=1.4)
        ax.set_xticks(range(len(seeds)), [f"seed {s}" for s in seeds], fontsize=7.5)
        _unity(ax, None)
        _title(ax, f"{FIELD[q]}: growth factor per step")
        _labels(ax, None, "(s_final / s_0)^(1 / steps)")
    _legend(axes[0, 0], loc="upper left")
    fig.suptitle(f"Validation P and D, solver prefix through J + 10, last state perturbed by 10⁻³ in each field.\n"
                 f"Top: {run}; thick: median of the trajectories still followed. Bottom: black bars are medians",
                 color=INK_SECONDARY, fontsize=7.5, x=0.01, ha="left")
    _save(fig, path)


def physical(path: Path, per_seed: list[dict], metrics: dict, seeds: list[int]) -> None:
    """Physical diagnostics of the autonomous rollouts, bulk against tails, with the frozen flag levels."""
    thresholds = metrics["record"]["thresholds"]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.4), layout="constrained")
    rng = np.random.default_rng(2)
    panels = (
        ("Negative mass, largest frame", "negative_mass", "dx Σ max(−n, 0)", thresholds["negative_mass"], "log"),
        ("Infeasible links, count", "feasibility_violations", "frames × links", None, "symlog"),
        ("Continuity residual RMS", "continuity_rms", "bohr⁻¹ a.u.⁻¹", None, "log"),
    )
    for ax, (title, key, unit, level, scale) in zip(axes[:3], panels):
        _style(ax)
        for k, (part, colour) in enumerate((("bulk", BLUE), ("tail", ORANGE))):
            v = np.concatenate([a[f"physical.model_{key}_{part}"] for a in per_seed])
            shown = np.where(v > 0, v, np.nan) if scale == "log" else v
            ax.scatter(k + rng.uniform(-0.2, 0.2, v.size), shown, s=4, color=colour, alpha=0.4, linewidths=0)
            ax.plot([k - 0.25, k + 0.25], [np.median(v)] * 2, color=INK, linewidth=1.4)
            if key == "continuity_rms":
                ref = np.concatenate([a[f"physical.reference_{key}_{part}"] for a in per_seed[:1]])
                ax.scatter(k + 0.42 + rng.uniform(-0.05, 0.05, ref.size), ref, s=4, color="#9a9a9a", alpha=0.6,
                           linewidths=0, label="solver at h = 0.1" if k == 0 else None)
            zero = int((v == 0).sum())
            if scale == "log" and zero:
                ax.annotate(f"{zero} at 0", (k, 0.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=6.5, color=INK_SECONDARY)
        if level is not None:
            ax.axhline(level, color=INK_SECONDARY, linewidth=0.9, linestyle="--")
        ax.set_yscale(scale, **({"linthresh": 1} if scale == "symlog" else {}))
        ax.set_xticks([0, 1], ["bulk", "tails"])
        _title(ax, title)
        _labels(ax, None, unit)
        if key == "continuity_rms":
            _legend(ax, loc="lower left")
    ax = axes[3]
    _style(ax)
    v = np.concatenate([a["physical.model_number_error"] for a in per_seed])
    ax.scatter(rng.uniform(-0.2, 0.2, v.size), v, s=4, color=INK, alpha=0.4, linewidths=0)
    ax.axhline(thresholds["number_error"], color=INK_SECONDARY, linewidth=0.9, linestyle="--")
    ax.set_yscale("log")
    ax.set_xticks([0], ["whole grid"])
    _title(ax, "Number error, largest frame")
    _labels(ax, None, "|dx Σn − 1|")
    share = metrics["seeds"][metrics["record"]["runs"][0]["run_id"]]["best"]["physical"]["tail_share"]["sites"]
    fig.suptitle(f"Autonomous validation rollouts of {len(seeds)} seeds' best checkpoints, a dot per trajectory; "
                 f"tails: sites below {thresholds['tail_level']:g} of the frame's peak of the solver's density; "
                 f"dashed: frozen flag level" + (f"; tails hold {share:.0%} of sites" if share else ""),
                 color=INK_SECONDARY, fontsize=7.5, x=0.01, ha="left")
    _save(fig, path)


def spacetime(path: Path, maps: dict, k: int) -> None:
    """Solver, model and error maps of n − n_0 and j for one trajectory, exact history beside autonomous."""
    x, t = maps["x"], maps["t"]
    n_ref, j_ref = maps["n_ref"][k], maps["j_ref"][k]
    n0 = n_ref[0]
    fields = {
        "n": (n_ref - n0, np.vstack([n_ref[:1], maps["n_exact"][k]]) - n0, maps["n_auto"][k] - n0,
              "Density change n − n₀ (bohr⁻¹)"),
        "j": (j_ref, np.vstack([j_ref[:1], maps["j_exact"][k]]), maps["j_auto"][k], "Current j (a.u.⁻¹)"),
    }
    fig, axes = plt.subplots(2, 5, figsize=(15.0, 5.6), layout="constrained", sharex=True, sharey=True)
    for row, (q, (ref, exact, auto, label)) in enumerate(fields.items()):
        limit = float(np.nanmax(np.abs(ref))) or 1.0
        panels = ((ref, "solver", limit), (exact, "model, exact history", limit),
                  (exact - ref, "error, exact history", None), (auto, "model, autonomous", limit),
                  (auto - ref, "error, autonomous", None))
        for col, (value, title, lim) in enumerate(panels):
            ax = axes[row, col]
            finite = value[np.isfinite(value)]
            lim = lim if lim is not None else (float(np.abs(finite).max()) if finite.size and np.abs(finite).max() > 0
                                               else 1.0)
            position = x if q == "n" else 0.5 * (x[1:] + x[:-1])      # current lives on the links
            mesh = ax.pcolormesh(position, t, value, cmap=SIGNED, shading="nearest", rasterized=True,
                                 norm=TwoSlopeNorm(0.0, -lim, lim))
            _style(ax, grid=False)
            for switch, name in ((maps["A"][k], "a"), (maps["J"][k], "b")):
                if maps["drive"][k] in ("P", "D"):
                    ax.axhline(switch * (t[1] - t[0]), color=INK_SECONDARY, linewidth=0.6, linestyle=":")
            _title(ax, f"{FIELD[q]}: {title}")
            bar = fig.colorbar(mesh, ax=ax, pad=0.01, aspect=22, format="%.1e")
            bar.ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=6.5)
            bar.outline.set_visible(False)
            if col == 4:
                bar.set_label(label, color=INK_SECONDARY, fontsize=7.5)
        _labels(axes[row, 0], None, "Time (a.u.)")
    for ax in axes[1]:
        _labels(ax, "Position (bohr)", None)
    fig.suptitle(f"{maps['trajectory'][k]} ({maps['role'][k]}), {maps['run_id']}: R_n = {maps['R_n'][k]:.3f}, "
                 f"R_j = {maps['R_j'][k]:.3f}. Solver and model share a colour scale per field; each error panel "
                 f"has its own. Dotted: switch times.", color=INK_SECONDARY, fontsize=8, x=0.01, ha="left")
    _save(fig, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", type=Path, required=True, help="An evaluation directory of e3_eval.py")
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args(argv)
    args.figures.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((args.eval / "metrics.json").read_text(encoding="utf-8"))
    curves = json.loads((args.eval / "curves.json").read_text(encoding="utf-8"))
    sweep_record = json.loads((args.eval / "sweep.json").read_text(encoding="utf-8"))
    runs = [r["run_id"] for r in metrics["record"]["runs"]]
    seed_ids = [r["seed"] for r in metrics["record"]["runs"]]
    per_seed = [dict(np.load(args.eval / f"{run}.best.npz")) for run in runs]
    seeds(args.figures / "seeds.png", metrics)
    learning_curves(args.figures / "learning_curves.png", curves, runs)
    learning_extras(args.figures / "learning_extras.png", curves, runs)
    if sweep_record:
        sweep(args.figures / "sweep.png", sweep_record)
    pooled = np.load(args.eval / "pooled.npz")
    distributions(args.figures / "r_distributions.png", metrics["pooled"], dict(pooled))
    local(args.figures / "local_predictions.png", metrics, runs)
    branch_test(args.figures / "branch_test.png", metrics, runs)
    maps = dict(np.load(args.eval / "maps.npz"))
    chosen = str(maps["run_id"])
    growth = {q: [a[f"stability.growth_{q}"] for a in per_seed] for q in ("n", "j")}
    stability(args.figures / "stability.png", per_seed[runs.index(chosen)], chosen, growth,
              per_seed[0]["stability.drive"], seed_ids)
    physical(args.figures / "physical.png", per_seed, metrics, seed_ids)
    for k in range(len(maps["trajectory"])):
        role = "worst" if maps["role"][k] == "worst" else "representative"
        spacetime(args.figures / f"spacetime_{k + 1}_{role}_{str(maps['trajectory'][k]).replace('.', '-')}.png",
                  maps, k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
