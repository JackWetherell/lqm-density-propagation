"""Run or profile one E002b training on the one-electron sector of Dataset v1.

    python experiments/E002/run_e002.py --profile
    python experiments/E002/run_e002.py --run-dir runs/E002/e002b-001 --consistency 0.1
    python experiments/E002/run_e002.py --run-dir runs/E002/e002b-001 --consistency 0.1 --resume

A run starts from a clean tree, verifies the source against the pinned hashes, loads the
training and validation families through the sealed loader, fits the scales on the training
crop, and trains with the settings of `defaults.json`. The 36 test families are never
opened. Checkpoints, the run record and the monitor's files stay local under the run
directory. `--profile` times a few updates and one validation rollout and writes nothing.

Watch a run with `python experiments/E002/monitor/serve.py`, then http://127.0.0.1:8765.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import data
import loss as losses
import sampler as sampling
import train as T
from model import Config, Model
from monitor.writer import Monitor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE_RUN = ROOT / "runs" / "E001" / "v1-1e-001"
INDEX = ROOT / "experiments" / "E001" / "report-v1-1e" / "index.json"
TABLE = ROOT / "experiments" / "E001" / "v1_families.csv"
DEFAULTS = HERE / "defaults.json"
FLOOR = HERE / "floor.json"
CLASSES = ("single", "symmetric", "asymmetric")
log = logging.getLogger("e002.run")


def git(*args: str) -> str:
    return subprocess.run(("git", *args), cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def settings_from(defaults: dict, **changes) -> T.Settings:
    """Build the settings of a run from the recorded defaults, with the changes of this run."""
    values = {**defaults["settings"], **{key: value for key, value in changes.items() if value is not None}}
    values["betas"] = tuple(values["betas"])
    values["model"] = Config(**values["model"])
    return T.Settings(**values)


def to_split(stack: dict, device, dtype) -> T.Split:
    """Move a stack of the sealed loader to the training device and precision."""
    tensor = lambda name: torch.as_tensor(stack[name], dtype=dtype, device=device)  # noqa: E731
    families = [stack["family_ids"][index] for index in stack["family_index"]]
    return T.Split(tensor("y"), tensor("u"), tensor("v0"), tensor("n0"), families, list(stack["drives"]))


def fixed_examples(stack: dict, per_class: int, drives: tuple[str, ...]) -> list[dict]:
    """Return fixed trajectories of a stack: the first families of each class in sorted order."""
    chosen = []
    for cls in CLASSES:
        families = sorted({stack["family_ids"][index] for index, c in zip(stack["family_index"], stack["classes"])
                           if c == cls})[:per_class]
        for position, family in enumerate(families):
            drive = drives[position % len(drives)]
            index = stack["trajectory_ids"].index(f"{family}.1e.g408.{drive}")
            chosen.append({"index": index, "label": f"{family} {drive.replace('-', '−')}", "family": family,
                           "cls": cls, "drive": drive})
    return chosen


def load(device, dtype) -> dict:
    """Verify the source, load both allowed splits and fit the scales on the training crop."""
    started = time.perf_counter()
    verified = data.verify_source(SOURCE_RUN, INDEX, TABLE)
    source = data.Source(SOURCE_RUN, INDEX, TABLE)
    train_stack, validation_stack = source.stack("train"), source.stack("validation")
    scales = data.fit_scales(train_stack)
    drawer = sampling.Sampler(train_stack)
    loaded = {"verified": verified, "scales": scales, "sampler": drawer, "x": train_stack["x"],
              "train_stack": train_stack, "validation_stack": validation_stack,
              "training": to_split(train_stack, device, dtype),
              "validation": to_split(validation_stack, device, dtype),
              "load_s": time.perf_counter() - started}
    return loaded


def profile(settings: T.Settings, loaded: dict, device, updates: int = 200) -> dict:
    """Time training updates and one validation rollout. Nothing is written or kept."""
    dtype = getattr(torch, settings.precision)
    torch.manual_seed(settings.seed)
    model = Model(settings.model, loaded["scales"], torch.as_tensor(loaded["x"])).to(device=device, dtype=dtype)
    optim = T.optimiser(model, settings)
    epoch = loaded["sampler"].epoch(0, settings.seed)
    trajectory = torch.as_tensor(epoch.trajectory_index, device=device)
    k = torch.as_tensor(epoch.k, device=device)
    weight = torch.as_tensor(epoch.weight, device=device, dtype=dtype)
    training = loaded["training"]
    torch.cuda.reset_peak_memory_stats() if device == "cuda" else None

    def step(batch: int) -> None:
        part = slice(batch * settings.batch_pairs, (batch + 1) * settings.batch_pairs)
        window = losses.gather(training.y, training.u, training.v0, trajectory[part], k[part])
        total, _ = losses.loss(model, window, settings.consistency, weight[part])
        optim.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip_norm)
        optim.step()

    for batch in range(20):   # warm up
        step(batch)
    torch.cuda.synchronize() if device == "cuda" else None
    started = time.perf_counter()
    for batch in range(20, 20 + updates):
        step(batch)
    torch.cuda.synchronize() if device == "cuda" else None
    update_s = (time.perf_counter() - started) / updates
    train_memory = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    started = time.perf_counter()
    scored, _, _ = T.validate(model, loaded["validation"], 1e-12)
    torch.cuda.synchronize() if device == "cuda" else None
    validation_s = time.perf_counter() - started
    batches = loaded["sampler"].pairs_per_epoch // settings.batch_pairs
    epoch_s = batches * update_s + validation_s
    return {"device": str(device), "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
            "precision": settings.precision, "batch_pairs": settings.batch_pairs,
            "update_ms": 1e3 * update_s, "pairs_per_s": settings.batch_pairs / update_s,
            "batches_per_epoch": batches, "validation_rollout_s": validation_s,
            "validation_trajectories": len(loaded["validation"].families),
            "epoch_s": epoch_s, "planned_epochs": settings.max_epochs,
            "projected_run_min": settings.max_epochs * epoch_s / 60,
            "peak_memory_training_mib": train_memory / 2**20,
            "peak_memory_mib": (torch.cuda.max_memory_allocated() if device == "cuda" else 0) / 2**20,
            "data_load_s": loaded["load_s"], "untrained_score": scored["score"],
            "parameters": model.describe()["parameters"]["total"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, help="A fresh run directory under runs/E002")
    parser.add_argument("--consistency", type=float, help="lambda; the default is the recorded one")
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Time a few updates and one rollout, write nothing")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    defaults = json.loads(DEFAULTS.read_text(encoding="utf-8"))
    settings = settings_from(defaults, consistency=args.consistency, max_epochs=args.max_epochs)
    dtype = getattr(torch, settings.precision)
    loaded = load(args.device, dtype)

    if args.profile:
        print(json.dumps(profile(settings, loaded, args.device), indent=1))
        return 0
    if args.run_dir is None:
        parser.error("--run-dir is required unless --profile is given")
    if git("status", "--porcelain"):
        raise RuntimeError("The working tree has uncommitted changes. Commit before measuring.")
    floor = json.loads(FLOOR.read_text(encoding="utf-8"))["floor"]
    digests: dict[int, str] = {}

    def epoch_pairs(number: int):
        epoch = loaded["sampler"].epoch(number, settings.seed)
        digests[number] = hashlib.sha256(epoch.trajectory_index.tobytes() + epoch.k.tobytes()).hexdigest()
        return epoch.trajectory_index, epoch.k, epoch.weight

    record = {"experiment": "E002b", "run_id": args.run_dir.name, "source_revision": git("rev-parse", "HEAD"),
              "defaults_sha256": hashlib.sha256(DEFAULTS.read_bytes()).hexdigest(),
              "brief_sha256": hashlib.sha256((HERE / "brief.md").read_bytes()).hexdigest(),
              "floor_sha256": hashlib.sha256(FLOOR.read_bytes()).hexdigest(),
              "source_run": loaded["verified"]["run_id"], "pins": dict(data.OFFICIAL._asdict()),
              "training_trajectories": len(loaded["training"].families),
              "validation_trajectories": len(loaded["validation"].families),
              "test_archives_opened": loaded["verified"]["test_archives_opened"],
              "trajectory_order_sha256": hashlib.sha256(
                  "\n".join(loaded["train_stack"]["trajectory_ids"]).encode()).hexdigest()}
    training, validation = loaded["training"], loaded["validation"]
    examples = [{"split": training, "split_name": "train", **item}
                for item in fixed_examples(loaded["train_stack"], 1, ("B+",))]
    examples += [{"split": validation, "split_name": "validation", **item}
                 for item in fixed_examples(loaded["validation_stack"], 1, ("B+",))]
    rollouts = fixed_examples(loaded["validation_stack"], 2, ("B+", "L"))
    monitor = Monitor(args.run_dir / "monitor", examples, rollouts, loaded["x"],
                      identity={"run_id": args.run_dir.name, "data": "Dataset v1, one electron, run v1-1e-001",
                                "source_revision": record["source_revision"]})
    started = time.perf_counter()
    state = T.train(settings, loaded["scales"], loaded["x"], training, validation, epoch_pairs, floor,
                    args.run_dir, record=record, monitor=monitor, resume=args.resume, device=args.device)
    (args.run_dir / "run.json").write_text(json.dumps({
        **record, "settings": json.loads(json.dumps(asdict(settings))), "scales": loaded["scales"],
        "floor": floor, "stopped": state["stopped"], "epochs": state["epoch"], "updates": state["update"],
        "best": state["best"], "history": state["history"], "wall_s": time.perf_counter() - started,
        "epoch_digests": {str(number): digest for number, digest in sorted(digests.items())},
        "command": " ".join(["python", *sys.argv]), "device": str(args.device),
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "packages": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "wavefunction_files_written": 0}, indent=1) + "\n", encoding="utf-8")
    print(f"Run {args.run_dir.name}: {state['stopped']}, {state['epoch']} epochs, best {state['best']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
