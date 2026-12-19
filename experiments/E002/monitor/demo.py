"""Run a short training on made-up data, to see the monitor page without the real dataset.

    python experiments/E002/monitor/demo.py --run-dir runs/E002/demo-001

The data is synthetic: a density that sloshes at a made-up frequency after a made-up tilt
pulse. Nothing here reads Dataset v1, and no number it produces means anything. It exists to
exercise the trainer, the monitor's files and the page end to end.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train as T  # noqa: E402
from monitor.writer import Monitor  # noqa: E402

X = (np.arange(128) - 63.5) * 0.2
CLASSES = ("single", "symmetric", "asymmetric")


def made_up(n_families: int, seed: int, device, dtype) -> tuple[T.Split, list[dict]]:
    """Return a split of sloshing toy trajectories and a description of each."""
    generator = np.random.Generator(np.random.PCG64(seed))
    t = np.arange(641)[None, :, None] * 0.05
    x = X[None, None, :]
    y, u, v0, n0, families, drives, described = [], [], [], [], [], [], []
    for family in range(n_families):
        width, centre = generator.uniform(1.0, 1.6), generator.uniform(-0.5, 0.5)
        omega, tilt, pulse = generator.uniform(0.6, 1.4), generator.uniform(0.02, 0.05), int(generator.integers(2, 11)) * 4
        ground = np.exp(-(X - centre) ** 2 / (2 * width**2)) / (width * np.sqrt(2 * np.pi))
        for drive, sign in (("Z", 0.0), ("T+", 1.0), ("T-", -1.0)):
            since = np.clip(t - pulse * 0.05, 0, None)
            ramp = np.clip(t / (pulse * 0.05), 0, 1)
            slosh = sign * tilt * 4 * (ramp * np.sin(omega * since) + (1 - np.cos(omega * np.minimum(t, pulse * 0.05))) * 0.2)
            response = slosh * (-(x - centre) / width**2) * ground[None, None, :] * 0.4
            drive_rows = np.zeros((640, 128))
            drive_rows[:pulse] = sign * tilt * X
            y.append(response[0] - response[0, :1]); u.append(drive_rows)
            v0.append(-2.5 * np.exp(-(X - centre) ** 2 / (2 * width**2))); n0.append(ground)
            families.append(f"T{seed}F{family:02d}"); drives.append(drive)
            described.append({"label": f"{families[-1]} {drive}", "family": families[-1],
                              "cls": CLASSES[family % 3], "drive": drive})
    tensor = lambda a: torch.as_tensor(np.stack(a), device=device, dtype=dtype)  # noqa: E731
    return T.Split(tensor(y), tensor(u), tensor(v0), tensor(n0), families, drives), described


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batches", type=int, default=150)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    settings = T.Settings(max_epochs=args.epochs)
    dtype = getattr(torch, settings.precision)
    training, train_info = made_up(12, 1, args.device, dtype)
    validation, validation_info = made_up(6, 2, args.device, dtype)
    scales = {"y_rms": float(training.y.pow(2).mean().sqrt()), "u_rms": float(training.u.pow(2).mean().sqrt()),
              "v0_rms": float(training.v0.pow(2).mean().sqrt())}

    def pairs(epoch: int):
        generator = np.random.Generator(np.random.PCG64([settings.seed, epoch]))
        count = args.batches * settings.batch_pairs
        return generator.integers(0, len(training.families), count), generator.integers(0, 632, count), np.ones(count)

    examples = [{"split": training, "index": 1, "split_name": "train", **train_info[1]},
                {"split": validation, "index": 4, "split_name": "validation", **validation_info[4]}]
    rollouts = [{"index": index, **validation_info[index]} for index in (1, 2, 4, 5, 7, 8)]
    monitor = Monitor(args.run_dir / "monitor", examples, rollouts, X,
                      identity={"run_id": args.run_dir.name, "data": "synthetic demonstration, not Dataset v1"})
    state = T.train(settings, scales, X, training, validation, pairs, 1e-12, args.run_dir,
                    record={"source": "demo"}, monitor=monitor, device=args.device)
    print(f"{state['stopped']}: {state['epoch']} epochs, best {state['best']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
