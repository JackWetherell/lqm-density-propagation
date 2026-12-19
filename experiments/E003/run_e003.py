"""Run, check or profile one E003 training on Dataset v2.

    python experiments/E003/run_e003.py --fit-scales
    python experiments/E003/run_e003.py --overfit-batch
    python experiments/E003/run_e003.py --profile
    python experiments/E003/run_e003.py --run-dir runs/E003/train/e003-lr1e-3-s42 --learning-rate 1e-3 --seed 42

A run starts from a clean tree, verifies Dataset v2 against its committed index, loads the
training and validation families through the sealed reader (the 36 test families are never
opened), reads the frozen scales and the reviewer's frozen thresholds, and trains for the
approved 100 epochs. There is no option to train longer: an extension needs Jack's review.
Checkpoints, the run record and the monitor's files stay local under the run directory.

`--fit-scales` fits the five scales on the training families and writes them once to
`experiments/E003/dataset-v2/scales.json`. `--overfit-batch` and `--profile` are the checks
before a measured run; they print a report and write nothing.

Watch a run with `python experiments/E003/monitor/serve.py`, then http://127.0.0.1:8766.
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
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

import e3_data
import e3_train as T
from e3_model import Model, loss_terms

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA_RUN = ROOT / "runs" / "E003" / "data" / "v2-h100-001"
INDEX = HERE / "dataset-v2" / "index.json"
SCALES = HERE / "dataset-v2" / "scales.json"
THRESHOLDS = HERE / "review" / "e3_thresholds.json"
CLASSES = ("single", "symmetric", "asymmetric")
log = logging.getLogger("e003.run")


def git(*args: str) -> str:
    return subprocess.run(("git", *args), cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_from(stack: dict, scales: dict, h: float, device) -> T.Split:
    return T.make_split(stack["n"], stack["j"], stack["v0"], stack["u"], stack["family"], stack["class"],
                        stack["drive"], scales, h, device)


def branch_inputs(stack: dict, split: T.Split) -> T.Branches:
    """Field-change test inputs for every P and D trajectory of a split, at the second switch b = J.

    P: keep the tilt on after J. Its reference is C delayed by A frames, since before A the ground
    state only gains a phase. D: withhold the second bump. Its reference is L delayed by A.
    """
    families, drives = np.asarray(stack["family"]), np.asarray(stack["drive"])
    index, u_alt, n_alt, j_alt, frame = [], [], [], [], []
    for t, (family, drive) in enumerate(zip(families, drives)):
        if drive not in ("P", "D"):
            continue
        s = int(np.flatnonzero((families == family) & (drives == ("C" if drive == "P" else "L")))[0])
        A, J = int(stack["A"][t]), int(stack["J"][t])
        alternative = split.u[s].clone()
        alternative[:A] = 0.0
        delayed = lambda q: torch.cat([q[s, :1].expand(A, -1), q[s, : q.shape[1] - A]])
        index.append(t); u_alt.append(alternative); n_alt.append(delayed(split.n)); j_alt.append(delayed(split.j))
        frame.append(J)
    device = split.n.device
    return T.Branches(torch.tensor(index, device=device), torch.stack(u_alt), torch.stack(n_alt),
                      torch.stack(j_alt), torch.tensor(frame, device=device))


def baseline_summary(stacks: dict, scales: dict, h: float) -> dict:
    """Exact-history loss of copying, linear and quadratic extrapolation, per split and field."""
    import e3_baselines

    out = {}
    for name, stack in stacks.items():
        losses = e3_baselines.losses(stack["n"], stack["j"], stack["u"], h, scales["s_n"], scales["s_j"])
        out[name] = {method: {q: losses[method][q]["all"] for q in ("n", "j")} for method in losses}
    return out


def fixed_examples(stack: dict, split: str, wanted: tuple[tuple[str, str], ...]) -> list[dict]:
    """The first family of each wanted class, with the wanted drive, in the stack's order."""
    out = []
    for cls, drive in wanted:
        for t, (family, c, d) in enumerate(zip(stack["family"], stack["class"], stack["drive"])):
            if c == cls and d == drive:
                out.append({"split": split, "index": t, "label": f"{family} {drive}", "family": family,
                            "cls": c, "drive": drive})
                break
    return out


def load(device, data_run: Path = DATA_RUN, index: Path = INDEX, tables: dict | None = None) -> dict:
    tables = tables or {}
    verified = e3_data.verify_source(index, data_run, **tables)
    source = e3_data.Source(data_run, index, **tables)
    stacks = {"train": source.stack("train"), "validation": source.stack("validation")}
    return {"verified": verified, "source": source, "stacks": stacks, "h": source.h}


def read_scales(path: Path, source) -> dict:
    scales = e3_data.Scales.load(path)
    if scales.index_digest != source.index_digest or scales.run_id != source.run_id:
        raise RuntimeError(f"{path} was fitted on another dataset or index")
    return {name: float(getattr(scales, name)) for name in ("sigma_n", "sigma_j", "sigma_v", "s_n", "s_j")}


def overfit_batch(settings: T.Settings, scales: dict, h: float, training: T.Split, device, updates: int = 300) -> dict:
    """Fit one batch of 24 training trajectories at a fixed rate and report how far the loss falls."""
    torch.manual_seed(settings.seed)
    model = Model(settings.model, scales, h).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    index = torch.as_tensor(T.epoch_order(settings.seed, 0, training.rows.shape[0])[: settings.batch_trajectories],
                            device=device)
    rows, targets = training.rows[index].float(), training.targets[index]
    history = []
    for _ in range(updates):
        terms = loss_terms(model(rows), targets)
        optim.zero_grad(set_to_none=True)
        terms["loss"].backward()
        optim.step()
        history.append({k: float(v.detach()) for k, v in terms.items()})
    return {"updates": updates, "first": history[0], "last": history[-1],
            "ratio": history[-1]["loss"] / history[0]["loss"]}


def profile(settings: T.Settings, scales: dict, h: float, training: T.Split, validation: T.Split,
            branches: T.Branches, device) -> dict:
    """Time updates and one full evaluation, then discard everything."""
    torch.manual_seed(settings.seed)
    model = Model(settings.model, scales, h).to(device)
    optim = T.optimiser(model, settings)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    order = torch.as_tensor(T.epoch_order(settings.seed, 0, training.rows.shape[0]), device=device)
    times = []
    for b in range(20):
        index = order[(b % 35) * settings.batch_trajectories:(b % 35 + 1) * settings.batch_trajectories]
        sync(); started = time.perf_counter()
        terms = loss_terms(model(training.rows[index].float()), training.targets[index])
        optim.zero_grad(set_to_none=True); terms["loss"].backward(); optim.step()
        sync(); times.append(time.perf_counter() - started)
    sync(); started = time.perf_counter()
    T.evaluate(model, 1, settings, training, validation, branches, h, None)
    sync()
    evaluation_s = time.perf_counter() - started
    update_s = float(np.median(times[5:]))
    per_epoch = training.rows.shape[0] // settings.batch_trajectories
    return {"update_s": update_s, "evaluation_with_train_rollout_s": evaluation_s,
            "updates_per_epoch": per_epoch, "planned_updates": per_epoch * settings.max_epochs,
            "projected_run_s": settings.max_epochs * per_epoch * update_s + settings.max_epochs * evaluation_s,
            "peak_gpu_bytes": torch.cuda.max_memory_allocated() if str(device).startswith("cuda") else None}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, help="A fresh run directory under runs/E003/train")
    parser.add_argument("--seed", type=int, default=T.Settings().seed)
    parser.add_argument("--learning-rate", type=float, default=T.Settings().learning_rate)
    parser.add_argument("--max-epochs", type=int, default=T.Settings().max_epochs,
                        help="At most the approved 100, for smoke runs only")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-monitor", action="store_true")
    parser.add_argument("--fit-scales", action="store_true", help="Fit and write the scales once, then stop")
    parser.add_argument("--overfit-batch", action="store_true", help="Fit one batch, report, write nothing")
    parser.add_argument("--profile", action="store_true", help="Time updates and one evaluation, write nothing")
    parser.add_argument("--smoke", action="store_true", help="Allow a dirty tree and unfrozen thresholds; not a measurement")
    parser.add_argument("--data-run", type=Path, default=DATA_RUN)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--scales", type=Path, default=SCALES)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.max_epochs > T.Settings().max_epochs:
        parser.error("Training beyond the approved 100 epochs needs Jack's review")

    loaded = load(args.device, args.data_run, args.index)
    h, stacks = loaded["h"], loaded["stacks"]
    if args.fit_scales:
        fitted = e3_data.fit_scales(stacks["train"], h)
        fitted.save(args.scales)
        print(json.dumps(asdict(fitted), indent=1))
        return 0
    scales = read_scales(args.scales, loaded["source"])
    thresholds = json.loads(THRESHOLDS.read_text(encoding="utf-8")) if THRESHOLDS.exists() else None
    if thresholds is None and not (args.smoke or args.profile or args.overfit_batch):
        raise RuntimeError(f"The reviewer's thresholds are not frozen in {THRESHOLDS}")
    settings = replace(T.Settings(), seed=args.seed, learning_rate=args.learning_rate, max_epochs=args.max_epochs,
                       **({"resolved_min": thresholds["resolved_min"], "tail_level": thresholds["tail_level"]}
                          if thresholds else {}))
    training = split_from(stacks["train"], scales, h, args.device)
    validation = split_from(stacks["validation"], scales, h, args.device)
    branches = branch_inputs(stacks["validation"], validation)

    if args.overfit_batch:
        print(json.dumps(overfit_batch(settings, scales, h, training, args.device), indent=1))
        return 0
    if args.profile:
        print(json.dumps(profile(settings, scales, h, training, validation, branches, args.device), indent=1))
        return 0
    if args.run_dir is None:
        parser.error("--run-dir is required for a run")
    dirty = bool(git("status", "--porcelain"))
    if dirty and not args.smoke:
        raise RuntimeError("The working tree has uncommitted changes. Commit before measuring.")

    record = {"experiment": "E003", "run_id": args.run_dir.name, "source_revision": git("rev-parse", "HEAD"),
              "dirty": dirty, "smoke": args.smoke, "data_run": loaded["verified"].get("run_id", args.data_run.name),
              "index_sha256": sha256(args.index), "scales_sha256": sha256(args.scales),
              "thresholds_sha256": sha256(THRESHOLDS) if thresholds else None,
              "brief_sha256": sha256(HERE / "brief.md"), "plan_sha256": sha256(HERE / "plan.md"),
              "training_trajectories": len(training.families), "validation_trajectories": len(validation.families)}
    baselines = baseline_summary(stacks, scales, h)
    monitor = None
    if not args.no_monitor:
        import e3_baselines
        from monitor.writer import Monitor

        live = fixed_examples(stacks["train"], "train", (("symmetric", "P"),)) + \
            fixed_examples(stacks["validation"], "validation", (("asymmetric", "D"),))
        showcase = fixed_examples(stacks["train"], "train", (("symmetric", "P"), ("asymmetric", "D"))) + \
            fixed_examples(stacks["validation"], "validation", (("symmetric", "P"), ("asymmetric", "D")))
        monitor = Monitor(args.run_dir / "monitor", live, showcase, baselines=e3_baselines.one_step,
                          identity={"run_id": args.run_dir.name, "data": record["data_run"],
                                    "source_revision": record["source_revision"]})
    started = time.perf_counter()
    state = T.train(settings, scales, h, training, validation, args.run_dir, branches=branches, baselines=baselines,
                    record=record, monitor=monitor, resume=args.resume, device=args.device)
    (args.run_dir / "run.json").write_text(json.dumps(score_free({
        **record, "settings": json.loads(json.dumps(asdict(settings))), "scales": scales, "h_au": h,
        "thresholds": thresholds, "stopped": state["stopped"], "epochs": state["epoch"], "updates": state["update"],
        "best": state["best"], "wall_s": time.perf_counter() - started, "train_s": state["train_s"],
        "command": " ".join(["python", *sys.argv]), "device": str(args.device),
        "gpu": torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") else None,
        "packages": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "test_archives_opened": 0}), indent=1) + "\n", encoding="utf-8")
    print(f"Run {args.run_dir.name}: {state['stopped']}, {state['epoch']} epochs, best {state['best']}")
    return 0


def score_free(value):
    """JSON-safe copy of a record: NaN and infinity become null, NumPy numbers plain ones."""
    if isinstance(value, dict):
        return {str(k): score_free(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [score_free(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
