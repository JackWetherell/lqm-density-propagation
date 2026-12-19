"""A short demonstration run for checking the E003 monitor page. Not an experiment.

    .venv/bin/python experiments/E003/monitor/demo.py --run-dir runs/E003/train/demo-001

It trains a small network for a few epochs on made-up wells (not Dataset v2 families),
propagated exactly by the reviewer's spectral route from E001, with the drives of the brief
on 100 intervals of 0.1 a.u. Everything goes under the run directory and nothing else is read.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "E001")]
import independent  # noqa: E402

import e3_train as T  # noqa: E402
from e3_model import Config  # noqa: E402
from monitor.writer import Monitor  # noqa: E402

H, K, A, J = 0.1, 100, 20, 56
X = independent.grid(128, 0.2)
WELLS = {  # made up for the demonstration
    "S1": ("train", "single", ((2.4, -0.2, 1.2),), 0.06), "S2": ("train", "single", ((2.8, 0.4, 1.1),), -0.08),
    "D1": ("train", "symmetric", ((2.0, -1.5, 0.9), (2.0, 1.5, 0.9)), 0.05),
    "A1": ("train", "asymmetric", ((2.2, -1.4, 0.9), (1.8, 1.6, 1.0)), -0.07),
    "D2": ("validation", "symmetric", ((2.3, -1.6, 0.8), (2.3, 1.6, 0.8)), 0.09),
    "A2": ("validation", "asymmetric", ((2.6, -1.2, 1.0), (2.0, 1.8, 0.9)), -0.05),
}


def drives(wells, slope):
    centres = [c for _, c, _ in wells]
    bump = lambda c: 0.16 * np.exp(-((X - c) ** 2) / (2 * 0.55**2))
    right, left = bump(max(centres) + 0.5), bump(min(centres) - 0.5)
    k = np.arange(K)[:, None]
    tilt = slope * X
    return {"Z": np.zeros((K, 128)), "C": np.tile(tilt, (K, 1)), "P": np.where((k >= A) & (k < J), tilt, 0.0),
            "L": np.tile(right, (K, 1)), "D": np.where(k < A, 0.0, np.where(k < J, right, right + left))}


def build(device):
    items = {"train": [], "validation": []}
    for family, (split, cls, wells, slope) in WELLS.items():
        v0 = independent.gaussian_wells(X, wells)
        for drive, u in drives(wells, slope).items():
            ref = independent.one_electron_spectral(X, v0, u, H)
            items[split].append((family, cls, drive, ref["n"], ref["j_link"], v0, u))
    stack = lambda part, i: np.stack([item[i] for item in part])
    train = items["train"]
    n, j = stack(train, 3), stack(train, 4)
    rate = lambda q: math.sqrt(np.mean((np.diff(q, axis=1) / H) ** 2))
    scales = {"sigma_n": math.sqrt(np.mean(n**2)), "sigma_j": math.sqrt(np.mean(j**2)),
              "sigma_v": math.sqrt(np.mean((stack(train, 5)[:, None] + stack(train, 6)) ** 2)),
              "s_n": rate(n), "s_j": rate(j)}
    splits = [T.make_split(stack(p, 3), stack(p, 4), stack(p, 5), stack(p, 6), [i[0] for i in p], [i[1] for i in p],
                           [i[2] for i in p], scales, H, device) for p in (items["train"], items["validation"])]
    return scales, splits


def branches(validation: T.Split) -> T.Branches:
    index, u_alt, n_alt, j_alt = [], [], [], []
    families, drive_ids = np.asarray(validation.families), np.asarray(validation.drives)
    for t, (family, drive) in enumerate(zip(families, drive_ids)):
        if drive not in ("P", "D"):
            continue
        s = int(np.flatnonzero((families == family) & (drive_ids == ("C" if drive == "P" else "L")))[0])
        alt = validation.u[s].clone()
        alt[:A] = 0.0
        delayed = lambda q: torch.cat([q[s, :1].expand(A, -1), q[s, : K + 1 - A]])
        index.append(t); u_alt.append(alt); n_alt.append(delayed(validation.n)); j_alt.append(delayed(validation.j))
    return T.Branches(torch.tensor(index, device=validation.n.device), torch.stack(u_alt), torch.stack(n_alt),
                      torch.stack(j_alt), torch.full((len(index),), J, device=validation.n.device))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    scales, (training, validation) = build(args.device)
    pick = lambda split, name, drive, i=0: {"split": name, "index": [k for k, d in enumerate(split.drives) if d == drive][i],
                                            "label": f"demo {drive}", "family": "demo", "cls": "made up", "drive": drive}
    live = [pick(training, "train", "P"), pick(validation, "validation", "D")]
    showcase = [pick(training, "train", "P"), pick(validation, "validation", "P"), pick(validation, "validation", "D")]
    monitor = Monitor(args.run_dir / "monitor", live, showcase, baselines=lambda n, j: {"copy": (n[:-1], j[:-1])},
                      identity={"run_id": args.run_dir.name, "note": "demonstration on made-up wells"})
    settings = T.Settings(model=Config(), batch_trajectories=4, max_epochs=args.epochs, warmup_updates=10,
                          train_rollout_every=2)
    T.train(settings, scales, H, training, validation, args.run_dir, branches=branches(validation),
            monitor=monitor, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
