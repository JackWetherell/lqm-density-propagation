"""Residuals of an iDEA run against the E000 reference, by sign and time.

Run from the project root after the adapter:

    python experiments/E000/residuals.py runs/E000/run-001

Recomputes the reference and compares it with the run's densities without renormalising. Writes
residuals.csv and first_moment_and_tv.png next to this file, or under --out. This script reports
discrepancies. The verdict comes from `reference.py --check`.

Atomic units: positions in bohr, times in a.u., densities in bohr^-1.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import reference  # noqa: E402

# Chart colours: three categorical slots checked for colour-vision separation, plus neutral inks.
SERIES = {0: "#257de0", 1: "#f47230", -1: "#00b894"}
SIGN_LABELS = {0: "s = 0", 1: "s = +1", -1: "s = −1"}
SURFACE, INK, INK_SECONDARY, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def tv(a: np.ndarray, b: np.ndarray, dx_bohr: float) -> np.ndarray:
    """Return D(a, b) = dx * sum |a - b| / 4 along the last axis, for two-electron densities."""
    return 0.25 * dx_bohr * np.abs(a - b).sum(axis=-1)


def load_density(path: Path, x: np.ndarray, t: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Load a candidate density and confirm it is on the reference grids and case order."""
    with np.load(path, allow_pickle=False) as f:
        for name, want in (("x", x), ("t", t), ("signs", signs)):
            if f[name].shape != want.shape or not np.allclose(f[name], want, rtol=0, atol=1e-11):
                raise ValueError(f"{path} has a different {name} from the reference")
        return f["n"].astype(float)


def residual_table(x: np.ndarray, signs: np.ndarray, n_idea: np.ndarray, n_observable: np.ndarray,
                   n_reference: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-sign, per-time residuals as arrays of shape (signs, times)."""
    dx = x[1] - x[0]
    # The opposite-sign trajectory, reversed in space, should coincide with each trajectory.
    opposite = [int(np.flatnonzero(signs == -s)[0]) for s in signs]
    return {
        "tv_vs_reference": tv(n_idea, n_reference, dx),
        "tv_observable_vs_reference": tv(n_observable, n_reference, dx),
        "number_error": dx * n_idea.sum(axis=-1) - 2,
        "min_density_per_bohr": n_idea.min(axis=-1),
        "first_moment_bohr": dx * (n_idea @ x),
        "first_moment_reference_bohr": dx * (n_reference @ x),
        "tv_from_initial": tv(n_idea, n_idea[:, :1], dx),
        "tv_mirror": tv(n_idea, n_idea[opposite][:, :, ::-1], dx),
    }


def write_csv(path: Path, t: np.ndarray, signs: np.ndarray, table: dict[str, np.ndarray]) -> None:
    """Write one row per sign and time."""
    moments = ("first_moment_bohr", "first_moment_reference_bohr")
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["sign", "time_au", *table])
        for i, sign in enumerate(signs):
            for j, time_au in enumerate(t):
                values = [f"{table[k][i, j]:.12f}" if k in moments else f"{table[k][i, j]:.6e}"
                          for k in table]
                out.writerow([int(sign), f"{time_au:.2f}", *values])


def summarise(t: np.ndarray, signs: np.ndarray, table: dict[str, np.ndarray]) -> None:
    """Print the first and the largest discrepancies."""
    d = table["tv_vs_reference"]
    case, step = np.unravel_index(np.argmax(d), d.shape)
    print(f"Largest D(iDEA, reference) {d.max():.3e} at sign {signs[case]:+d}, t = {t[step]:.2f} a.u.")
    print(f"First sample, t = 0: D = {d[:, 0].max():.3e} (shared ground state)")
    above = np.argwhere(d.T > reference.TV_TOL)  # ordered by time, then sign
    if above.size:
        step, case = above[0]
        print(f"First sample above {reference.TV_TOL:.0e}: sign {signs[case]:+d}, t = {t[step]:.2f} a.u.")
    else:
        print(f"First sample above {reference.TV_TOL:.0e}: none")
    for i, sign in enumerate(signs):
        print(f"  sign {sign:+d}: max D {d[i].max():.3e} at t = {t[np.argmax(d[i])]:.2f}, "
              f"mean D {d[i].mean():.3e}")
    print(f"Largest D(iDEA observable, reference) {table['tv_observable_vs_reference'].max():.3e}")
    print(f"Largest |number error| {np.abs(table['number_error']).max():.3e}, "
          f"minimum density {table['min_density_per_bohr'].min():.3e} bohr^-1")
    zero = int(np.flatnonzero(signs == 0)[0])
    print(f"Zero-drive drift {table['tv_from_initial'][zero].max():.3e}, "
          f"mirror residual {table['tv_mirror'].max():.3e}")


def scientific(value: float) -> str:
    """Format a number as mathtext, for example 6.0 x 10^-14."""
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def plot(path: Path, t: np.ndarray, signs: np.ndarray, table: dict[str, np.ndarray]) -> None:
    """Plot the first moment and D(iDEA, reference) against time, one panel each."""
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 6.4), sharex=True, layout="constrained",
                                      facecolor=SURFACE)
    for ax in (top, bottom):
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(AXIS)
        ax.tick_params(colors=INK_SECONDARY, length=0)
        ax.axvspan(0, 1, color=INK, alpha=0.04, linewidth=0)  # the pulse
        ax.set_xlim(0, 4)

    # Lines are iDEA. Dots are the reference at every eighth sample.
    for i, sign in enumerate(signs):
        colour = SERIES[int(sign)]
        top.plot(t, table["first_moment_bohr"][i], color=colour, linewidth=2, solid_capstyle="round")
        top.plot(t[::8], table["first_moment_reference_bohr"][i, ::8], linestyle="none", marker="o",
                 markersize=6.5, color=colour, markeredgecolor=SURFACE, markeredgewidth=1.5,
                 clip_on=False, zorder=3)
        top.annotate(SIGN_LABELS[int(sign)], (t[-1], table["first_moment_bohr"][i, -1]),
                     xytext=(9, 0), textcoords="offset points", va="center", color=INK)
    top.set_title("First moment ∫ x n(x, t) dx (bohr)", loc="left", color=INK, fontsize=10.5,
                  fontweight="bold")
    top.text(0.5, 0.96, "Pulse on", transform=top.get_xaxis_transform(), ha="center", va="top",
             color=INK_SECONDARY)
    top.text(2.5, 0.96, "Pulse off", transform=top.get_xaxis_transform(), ha="center", va="top",
             color=INK_SECONDARY)
    keys = [plt.Line2D([], [], color=INK_SECONDARY, linewidth=2, label="iDEA"),
            plt.Line2D([], [], color=INK_SECONDARY, linestyle="none", marker="o", markersize=6.5,
                       markeredgecolor=SURFACE, markeredgewidth=1.5, label="Reference")]
    top.legend(handles=keys, loc="lower left", frameon=False, labelcolor=INK_SECONDARY)

    d = table["tv_vs_reference"]
    for i, sign in enumerate(signs):
        positive = np.where(d[i] > 0, d[i], np.nan)  # exact zeros cannot sit on a log axis
        bottom.plot(t, positive, color=SERIES[int(sign)], linewidth=2, solid_capstyle="round",
                    label=SIGN_LABELS[int(sign)])
    bottom.set_yscale("log")
    floor = min(1e-16, 10.0 ** np.floor(np.log10(d[d > 0].min())))
    bottom.set_ylim(floor, 1e-4)
    bottom.set_yticks(10.0 ** np.arange(np.log10(floor), -3, 2))
    bottom.minorticks_off()
    bottom.axhline(reference.TV_TOL, color=INK_SECONDARY, linewidth=1.2, dashes=(6, 4))
    bottom.text(3.97, reference.TV_TOL * 2.2, r"Tolerance $10^{-6}$", ha="right", va="bottom",
                color=INK_SECONDARY)
    case, step = np.unravel_index(np.argmax(d), d.shape)
    bottom.plot(t[step], d[case, step], marker="o", markersize=6.5, color=SERIES[int(signs[case])],
                markeredgecolor=SURFACE, markeredgewidth=1.5, clip_on=False, zorder=3)
    bottom.annotate(f"Largest {scientific(d.max())}", (t[step], d[case, step]), xytext=(-8, 14),
                    textcoords="offset points", ha="right", va="bottom", color=INK)
    bottom.set_title("Distance between iDEA and the reference, D", loc="left", color=INK,
                     fontsize=10.5, fontweight="bold")
    bottom.set_xlabel("Time (a.u.)", color=INK_SECONDARY)
    bottom.legend(loc="center right", frameon=False, labelcolor=INK_SECONDARY)

    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, help="Run directory containing idea.npz")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory for residuals.csv and the figure")
    args = parser.parse_args()

    x, t, n_reference = reference.calculate()
    signs = reference.SIGNS
    n_idea = load_density(args.run_dir / "idea.npz", x, t, signs)
    n_observable = load_density(args.run_dir / "idea_observable.npz", x, t, signs)
    table = residual_table(x, signs, n_idea, n_observable, n_reference)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "residuals.csv", t, signs, table)
    plot(args.out / "first_moment_and_tv.png", t, signs, table)
    summarise(t, signs, table)
    print(f"Wrote {args.out / 'residuals.csv'} and {args.out / 'first_moment_and_tv.png'}")


if __name__ == "__main__":
    main()
