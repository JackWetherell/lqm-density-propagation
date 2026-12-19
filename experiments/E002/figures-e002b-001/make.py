"""Figures of what the E002b model does: ten forecast windows, and 5 x 5 videos against the solver.

Run from the project root:
    .venv/bin/python experiments/E002/figures-e002b-001/make.py --what windows
    .venv/bin/python experiments/E002/figures-e002b-001/make.py --what rollout
    .venv/bin/python experiments/E002/figures-e002b-001/make.py --what forecast

Validation families only (held out from training; the test split is sealed and never opened).
The model is one checkpoint of a run, by default the final one of e002b-001 (lambda = 0.1).
Everything is the induced density y = n - n0 on the central points, in bohr^-1. Nothing but the
figures is written. These are inspection figures, not report evidence.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, "experiments/E002")
sys.path.insert(0, "experiments/E001")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import autonomous  # noqa: E402
import loss as losses  # noqa: E402
import run_e002  # noqa: E402
from figures import BLUE, INK, INK_SECONDARY, ORANGE, SURFACE  # noqa: E402
from model import Config, Model  # noqa: E402

OUT = Path(__file__).resolve().parent
SHOWN_BOHR = 8.0
DRIVES = ("T+", "B+", "L", "W", "T-", "B-")
CLASSES = ("single", "symmetric", "asymmetric")
OLD_TO_NEW = LinearSegmentedColormap.from_list("old_to_new", ["#c9ccd1", INK])
OLD_TO_NEW_MODEL = LinearSegmentedColormap.from_list("old_to_new_model", ["#f9d2bd", "#c2480c"])
DEVICE, DTYPE = "cuda", torch.float32


def load(run: str, checkpoint: str):
    loaded = run_e002.load(DEVICE, DTYPE)
    saved = torch.load(f"runs/E002/{run}/checkpoints/{checkpoint}.pt", map_location=DEVICE, weights_only=False)
    model = Model(Config(**saved["describe"]["config"]), saved["describe"]["scales"],
                  torch.as_tensor(loaded["x"])).to(DEVICE, DTYPE)
    model.load_state_dict(saved["model"])
    return loaded, model.eval(), saved["state"]["epoch"]


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=INK_SECONDARY, length=0, labelsize=6.5)
    ax.axhline(0, color="#e2e2e2", linewidth=0.7)


def windows(args):
    """Ten random validation windows: the eight inputs, the drive, and the eight outputs, solver against model."""
    loaded, model, epoch = load(args.run, args.checkpoint)
    val, stack = loaded["validation"], loaded["validation_stack"]
    x = np.asarray(loaded["x"]); shown = np.abs(x) <= SHOWN_BOHR
    generator = np.random.Generator(np.random.PCG64(args.seed))
    driven = [i for i, drive in enumerate(val.drives) if drive != "Z"]
    # Five windows at random, and five at random among those with the drive on somewhere in
    # rows k-7 ... k+8: 96 % of all drive rows are zero, so plain random windows never show one.
    picks = generator.choice(driven, size=10, replace=False)
    starts = generator.integers(7, 632, size=10)
    on = val.u.abs().amax(dim=2).cpu().numpy() > 0                      # (T, 640)
    for row in range(5, 10):
        rows_on = np.flatnonzero(on[picks[row]])
        near = np.unique(np.clip(np.concatenate([rows_on - offset for offset in range(-7, 9)]), 7, 631))
        starts[row] = generator.choice(near)
    window = losses.gather(val.y, val.u, val.v0, torch.as_tensor(picks, device=DEVICE), torch.as_tensor(starts, device=DEVICE))
    with torch.no_grad():
        predicted = model.response(window.y_hist, window.u_hist, window.v0, window.u_future[:, :7]).cpu().numpy()
    hist, target = window.y_hist.cpu().numpy(), window.y_target[:, :8].cpu().numpy()
    u_hist, u_future = window.u_hist.cpu().numpy(), window.u_future.cpu().numpy()
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(10, 6, figsize=(17.5, 23.0), facecolor=SURFACE, layout="constrained")
    heads = ["8 inputs: y at k−7 … k", "Drive u: to k grey, after k blue",
             "8 outputs, solver: k+1 … k+8", "8 outputs, model", "Eighth output: solver, model",
             "Change, y[k+8] − y[k]"]
    for row in range(10):
        i, k = int(picks[row]), int(starts[row])
        scale = 1.15 * max(np.abs(hist[row]).max(), np.abs(target[row]).max(), np.abs(predicted[row]).max())
        d8 = 0.5 * 0.2 * np.abs(predicted[row, 7] - target[row, 7]).sum()
        for column in range(6):
            ax = axes[row, column]; style(ax); ax.set_xlim(-SHOWN_BOHR, SHOWN_BOHR)
            if row == 0:
                ax.set_title(heads[column], fontsize=9, color=INK, fontweight="bold", loc="left", pad=14)
        for frame in range(8):
            shade = frame / 7
            axes[row, 0].plot(x[shown], hist[row, frame][shown], color=OLD_TO_NEW(shade), linewidth=1.1)
            axes[row, 2].plot(x[shown], target[row, frame][shown], color=OLD_TO_NEW(shade), linewidth=1.1)
            axes[row, 3].plot(x[shown], predicted[row, frame][shown], color=OLD_TO_NEW_MODEL(shade), linewidth=1.1)
            axes[row, 1].plot(x[shown], u_hist[row, frame][shown], color=OLD_TO_NEW(shade), linewidth=1.0)
            axes[row, 1].plot(x[shown], u_future[row, frame][shown], color=BLUE, linewidth=1.0, alpha=0.35 + 0.65 * shade)
        for column in (0, 2, 3, 4):
            axes[row, column].set_ylim(-scale, scale)
        limit = max(np.abs(u_hist[row]).max(), np.abs(u_future[row]).max())
        axes[row, 1].set_ylim(-1.15 * limit - 1e-3, 1.15 * limit + 1e-3)
        if limit == 0:
            axes[row, 1].set_yticks([0.0])
            axes[row, 1].text(0.5, 0.75, "no drive in these 16 intervals", transform=axes[row, 1].transAxes,
                              ha="center", fontsize=7.5, color=INK_SECONDARY)
        axes[row, 4].plot(x[shown], target[row, 7][shown], color=INK, linewidth=1.6, label="solver")
        axes[row, 4].plot(x[shown], predicted[row, 7][shown], color=ORANGE, linewidth=1.4, label="model")
        change, model_change = target[row, 7] - hist[row, 7], predicted[row, 7] - hist[row, 7]
        axes[row, 5].plot(x[shown], change[shown], color=INK, linewidth=1.6, label="solver")
        axes[row, 5].plot(x[shown], model_change[shown], color=ORANGE, linewidth=1.4, label="model")
        axes[row, 5].plot(x[shown], (predicted[row, 7] - target[row, 7])[shown], color=BLUE, linewidth=1.0,
                          linestyle=(0, (3, 2)), label="model − solver")
        family = val.families[i]
        axes[row, 0].set_ylabel(f"{family} {val.drives[i].replace('-', '−')}\n{stack['classes'][i]}\nk = {k}, t = {k * 0.05:.2f}",
                                fontsize=8, color=INK, rotation=0, ha="right", va="center", labelpad=8)
        axes[row, 4].text(0.02, 0.9, f"D = {d8:.1e}", transform=axes[row, 4].transAxes, fontsize=7.5, color=INK_SECONDARY)
        if row == 0:
            axes[row, 4].legend(loc="lower right", frameon=False, fontsize=7)
            axes[row, 5].legend(loc="lower right", frameon=False, fontsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("x (bohr)", fontsize=8, color=INK)
    fig.suptitle(f"E002b · ten random validation windows, exact histories · run {args.run}, {args.checkpoint} checkpoint "
                 f"(epoch {epoch})\nInduced density y = n − n₀ in bohr⁻¹ (drive in Ha). Frames go from light (oldest) to "
                 "dark (newest). Black and grey: solver. Orange: model.\n"
                 "Rows 1 to 5: windows drawn at random. Rows 6 to 10: drawn at random among windows with the drive on.",
                 x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    path = OUT / f"windows_{args.run}_{args.checkpoint}.png"
    fig.savefig(path, dpi=110, facecolor=SURFACE)
    print(path)


def chosen(val, stack):
    """25 driven validation trajectories: classes dealt across the grid, drives cycling."""
    by_class = {cls: sorted({f for f, c in zip(val.families, stack["classes"]) if c == cls}) for cls in CLASSES}
    counts = {"single": 8, "symmetric": 9, "asymmetric": 8}
    families = []
    for cls in CLASSES:
        step = len(by_class[cls]) / counts[cls]
        families += [by_class[cls][int(i * step)] for i in range(counts[cls])]
    mixed = [families[(i * 9) % 25] for i in range(25)]
    return [(family, DRIVES[i % 6], stack["trajectory_ids"].index(f"{family}.1e.g408.{DRIVES[i % 6]}"))
            for i, family in enumerate(mixed)]


def video(args):
    """A 5 x 5 film of the induced density: solver against model, with the potential under each panel."""
    loaded, model, epoch = load(args.run, args.checkpoint)
    val, stack = loaded["validation"], loaded["validation_stack"]
    x = np.asarray(loaded["x"]); shown = np.abs(x) <= SHOWN_BOHR
    cases = chosen(val, stack)
    index = torch.as_tensor([i for _, _, i in cases], device=DEVICE)
    solver = val.y[index].cpu().numpy()
    if args.what == "rollout":
        with torch.no_grad():
            y, _ = autonomous.rollout(model, val.u[index], val.v0[index])
        model_y, first = y.cpu().numpy(), 0
        mode = "the model runs on its own predictions from rest (autonomous rollout)"
    else:  # the eighth forecast of a call that was given the exact history up to eight frames earlier
        model_y, first = np.full_like(solver, np.nan), 8
        with torch.no_grad():
            for k in range(0, 633):
                w = losses.gather(val.y, val.u, val.v0, index, torch.full_like(index, k))
                model_y[:, k + 8] = model.response(w.y_hist, w.u_hist, w.v0, w.u_future[:, :7])[:, 7].cpu().numpy()
        mode = "each frame is the model's eighth forecast from the exact history 0.4 a.u. earlier"
    u = val.u[index].cpu().numpy(); v0 = val.v0[index].cpu().numpy()
    u = np.concatenate([u, u[:, -1:]], axis=1)
    error = 0.5 * 0.2 * np.abs(np.nan_to_num(model_y) - solver).sum(axis=-1)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16.0, 13.0), dpi=100, facecolor=SURFACE)
    outer = fig.add_gridspec(5, 5, left=0.035, right=0.99, bottom=0.035, top=0.905, wspace=0.16, hspace=0.36)
    artists = []
    for position, (family, drive, _) in enumerate(cases):
        inner = outer[position // 5, position % 5].subgridspec(2, 1, height_ratios=(3, 1.3), hspace=0.06)
        top, bottom = fig.add_subplot(inner[0]), fig.add_subplot(inner[1])
        for ax in (top, bottom):
            style(ax); ax.set_xlim(-SHOWN_BOHR, SHOWN_BOHR)
        top.tick_params(labelbottom=False)
        scale = 1.6 * np.abs(solver[position]).max()
        top.set_ylim(-scale, scale)
        fill = top.fill_between(x[shown], 0, 0 * x[shown], color="#c9ccd1", alpha=0.7, linewidth=0)
        (line_solver,) = top.plot(x[shown], solver[position, 0][shown], color=INK, linewidth=1.3)
        (line_model,) = top.plot(x[shown], solver[position, 0][shown], color=ORANGE, linewidth=1.5)
        label = top.text(0.98, 0.9, "", transform=top.transAxes, ha="right", fontsize=7, color=INK_SECONDARY)
        cls = stack["classes"][cases[position][2]]
        top.set_title(f"{family} · {cls} · {drive.replace('-', '−')} · ±{scale / 1.6:.3f}", loc="left", fontsize=7.6,
                      color=INK, fontweight="bold", pad=3)
        total = v0[position][None, :] + u[position]
        bottom.plot(x[shown], v0[position][shown], color="#c2c2c2", linewidth=0.9)
        (potential,) = bottom.plot(x[shown], total[0][shown], color=INK, linewidth=1.3)
        bottom.set_ylim(total[:, shown].min() - 0.15, max(total[:, shown].max(), 0.0) + 0.25)
        artists.append((fill, line_solver, line_model, label, potential, total))
    fig.text(0.035, 0.972, f"E002b · solver against model on 25 validation trajectories · {args.run}, {args.checkpoint} "
             f"checkpoint (epoch {epoch})", fontsize=13.5, color=INK, fontweight="bold")
    fig.text(0.035, 0.955, f"Induced density n(x, t) − n(x, 0): solver in black with grey fill, model in orange. Here {mode}.\n"
             "The ± in each title is the solver's largest value in bohr⁻¹, and the panel spans 1.6 times that, so a model "
             "that leaves the panel has left the solver. D is the distance between the two at that instant.\n"
             "Bottom: potential v₀ + u, orange while the drive is on (Ha). x in bohr.",
             fontsize=9.2, color=INK_SECONDARY, va="top")
    clock = fig.text(0.99, 0.972, "", fontsize=14, color=INK, fontweight="bold", ha="right")
    path = OUT / f"{args.what}_5x5_{args.run}_{args.checkpoint}{args.suffix}.mp4"
    writer = FFMpegWriter(fps=40, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"])
    with writer.saving(fig, str(path), dpi=100):
        for frame in range(first, min(args.frames, 641)):
            for position, (fill, line_solver, line_model, label, potential, total) in enumerate(artists):
                fill.set_data(x[shown], 0, solver[position, frame][shown])
                line_solver.set_ydata(solver[position, frame][shown])
                line_model.set_ydata(model_y[position, frame][shown])
                label.set_text(f"D = {error[position, frame]:.1e}")
                potential.set_ydata(total[frame][shown])
                potential.set_color(ORANGE if np.abs(u[position, frame]).max() > 0 else INK)
            clock.set_text(f"t = {frame * 0.05:5.2f} a.u.")
            writer.grab_frame()
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--what", choices=("windows", "rollout", "forecast"), required=True)
    parser.add_argument("--run", default="e002b-001")
    parser.add_argument("--checkpoint", default="final")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--frames", type=int, default=641)
    parser.add_argument("--suffix", default="", help="Added to the video's file name")
    arguments = parser.parse_args()
    (windows if arguments.what == "windows" else video)(arguments)
