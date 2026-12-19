"""Train the E002b transformer (brief.md, sections 3 to 5).

The loop is the brief's: AdamW with weight decay on weight matrices only, a linear warm-up
over the first 5 % of the planned updates and a cosine decay to zero, the gradient norm
clipped at 1, an epoch of balanced pairs from the sampler, and after each epoch an autonomous
rollout of every validation trajectory from rest. The checkpoint with the lowest selection
score is kept, the earlier one on a tie, and training stops after eight checks in a row
without improvement.

Everything needed to resume or replay is saved with the weights: configuration, optimiser,
schedule position, scales, floor, the sampler's seed and digest, split identifiers and the
source revision. A run directory is written once. Checkpoints and the run record stay local.

This module is given its data as arrays and a sampler as a function, so the tests can run it
on toy data. `run_e002.py` wires it to the real loader.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

import autonomous
import loss as losses
from model import Config, Model

log = logging.getLogger("e002.train")


@dataclass(frozen=True)
class Settings:
    """The numerical settings of a run. The defaults are the brief's proposed first run."""

    consistency: float = 0.1          # lambda
    learning_rate: float = 3e-4
    warmup_share: float = 0.05
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.999)
    batch_pairs: int = 128
    clip_norm: float = 1.0
    max_epochs: int = 50
    patience: int = 8
    seed: int = 42
    periodic_epochs: int = 5
    precision: str = "float32"
    model: Config = field(default_factory=Config)


class Split(NamedTuple):
    """The trajectories of one split, on the training device, in the model's precision.

    y (T, 641, 128), u (T, 640, 128), v0 and n0 (T, 128); `families` and `drives` name each
    trajectory. Only training and validation splits are ever built: the loader refuses test.
    """

    y: torch.Tensor
    u: torch.Tensor
    v0: torch.Tensor
    n0: torch.Tensor
    families: list[str]
    drives: list[str]


def optimiser(model: Model, settings: Settings) -> torch.optim.AdamW:
    """AdamW with weight decay on weight matrices only: no decay on biases or LayerNorm."""
    matrices = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    others = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW([{"params": matrices, "weight_decay": settings.weight_decay},
                              {"params": others, "weight_decay": 0.0}],
                             lr=settings.learning_rate, betas=settings.betas)


def learning_rate(update: int, planned: int, settings: Settings) -> float:
    """Return the learning rate of update number `update`, counted from 0, of `planned`.

    Linear from 0 over the first `warmup_share` of the planned updates to the peak, then a
    cosine to zero at the last planned update.
    """
    warmup = max(1, round(settings.warmup_share * planned))
    if update < warmup:
        return settings.learning_rate * (update + 1) / warmup
    progress = (update - warmup) / max(1, planned - warmup)
    return settings.learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def gradient_norms(model: Model) -> dict[str, float]:
    """Return the gradient norm of each part of the model, before clipping."""
    groups: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        part = ".".join(name.split(".")[:2]) if name.startswith("blocks.") else name.split(".")[0]
        groups[part] = groups.get(part, 0.0) + float(parameter.grad.detach().pow(2).sum())
    return {part: math.sqrt(value) for part, value in groups.items()}


def validate(model: Model, split: Split, floor: float) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Roll every validation trajectory out from rest and score it. Returns the score record,
    the predicted responses and the self-disagreement."""
    predicted, disagreement = autonomous.rollout(model, split.u, split.v0)
    driven = (split.u.abs().amax(dim=(1, 2)) > 0).cpu().numpy()
    record = autonomous.score(predicted.cpu().numpy(), split.y.cpu().numpy(), split.families, driven,
                              floor, dx_bohr=model.config.dx_bohr, dt_au=model.config.dt_au)
    return record, predicted, disagreement


def save(path: Path, model: Model, optim: torch.optim.Optimizer, state: dict) -> None:
    """Write a checkpoint atomically: weights, optimiser and the state needed to resume."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimiser": optim.state_dict(), "state": state,
                "describe": model.describe()}, temporary)
    temporary.replace(path)


def train(settings: Settings, scales: dict[str, float], x_bohr: np.ndarray, training: Split,
          validation: Split, epoch_pairs: Callable[[int], tuple[np.ndarray, np.ndarray, np.ndarray]],
          floor: float, run_dir: Path, *, record: dict | None = None, monitor=None,
          resume: bool = False, device: str | torch.device = "cpu",
          stop_after_epoch: int | None = None) -> dict:
    """Train one model and return the run's state.

    Parameters
    ----------
    epoch_pairs
        `epoch_pairs(epoch)` returns the trajectory index, start k and weight of every pair of
        that epoch, in the order they are to be used. It must depend on nothing but the epoch.
    floor
        The frozen numerical floor of the selection score.
    record
        Identity of the run for the checkpoints: source revision, table and index hashes,
        sampler seed. Saved as given.
    monitor
        An object with `start`, `update`, `validated` and `finish` methods, or None. It reads
        the model and never changes it or draws a random number.
    stop_after_epoch
        Stop after this many epochs in this session, for tests of resuming.
    """
    dtype = getattr(torch, settings.precision)
    checkpoints = run_dir / "checkpoints"
    latest = checkpoints / "latest.pt"
    if resume and not latest.exists():
        raise FileNotFoundError(f"{run_dir} has no latest checkpoint to resume from")
    if not resume and run_dir.exists():
        raise FileExistsError(f"{run_dir} exists. Use a fresh run ID, or resume it.")
    checkpoints.mkdir(parents=True, exist_ok=resume)

    torch.manual_seed(settings.seed)
    model = Model(settings.model, scales, torch.as_tensor(x_bohr)).to(device=device, dtype=dtype)
    optim = optimiser(model, settings)
    first_epoch = epoch_pairs(0)
    batches_per_epoch = math.ceil(len(first_epoch[0]) / settings.batch_pairs)
    planned = settings.max_epochs * batches_per_epoch
    state = {"settings": json.loads(json.dumps(asdict(settings))), "record": record or {},
             "floor": floor, "epoch": 0, "update": 0, "planned_updates": planned,
             "batches_per_epoch": batches_per_epoch, "best": None, "since_best": 0,
             "history": [], "stopped": None, "wall_s": 0.0}
    if resume:
        saved = torch.load(latest, map_location=device, weights_only=False)
        if saved["state"]["settings"] != state["settings"] or saved["state"]["record"] != state["record"]:
            raise RuntimeError("The run to resume was started with other settings or another source")
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimiser"])
        state = saved["state"]
    else:
        save(checkpoints / "initial.pt", model, optim, state)
    if monitor is not None:
        monitor.start(model, state)

    while state["epoch"] < settings.max_epochs and state["stopped"] is None:
        epoch = state["epoch"]
        trajectory, k, weight = epoch_pairs(epoch)
        trajectory = torch.as_tensor(trajectory, device=device, dtype=torch.long)
        k = torch.as_tensor(k, device=device, dtype=torch.long)
        weight = torch.as_tensor(weight, device=device, dtype=dtype)
        started = time.perf_counter()
        totals = {"loss": 0.0, "fit": 0.0, "overlap": 0.0}
        model.train()
        for batch in range(batches_per_epoch):
            part = slice(batch * settings.batch_pairs, (batch + 1) * settings.batch_pairs)
            window = losses.gather(training.y, training.u, training.v0, trajectory[part], k[part])
            rate = learning_rate(state["update"], planned, settings)
            for group in optim.param_groups:
                group["lr"] = rate
            total, parts = losses.loss(model, window, settings.consistency, weight[part])
            optim.zero_grad(set_to_none=True)
            total.backward()
            by_part = gradient_norms(model) if monitor is not None else {}
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip_norm))
            optim.step()
            state["update"] += 1
            parts = {name: float(value.detach()) for name, value in parts.items()}
            values = {"loss": float(total.detach()), "fit": parts["fit"], "overlap": parts["overlap"]}
            if not math.isfinite(values["loss"]):
                state["stopped"] = f"the loss is not finite at update {state['update']}"
                break
            for name in totals:
                totals[name] += values[name]
            if monitor is not None:
                monitor.update(model, {"update": state["update"], "epoch": epoch, **values,
                                       "fit_a": parts["fit_a"], "fit_b": parts["fit_b"],
                                       "learning_rate": rate, "gradient_norm": norm,
                                       "gradient_norms": by_part})
        seconds = time.perf_counter() - started
        scored, predicted, disagreement = validate(model, validation, floor)
        entry = {"epoch": epoch + 1, "update": state["update"],
                 **{f"train_{name}": value / batches_per_epoch for name, value in totals.items()},
                 "score": scored["score"], "valid": scored["valid"], "medians": scored["medians"],
                 "train_s": seconds, "pairs_per_s": batches_per_epoch * settings.batch_pairs / seconds,
                 "mean_disagreement": float(torch.nan_to_num(disagreement[:, 1:]).mean())}
        state["history"].append(entry)
        state["epoch"] = epoch + 1
        state["wall_s"] += time.perf_counter() - started
        # Strictly lower wins, so the earlier checkpoint is kept on a tie.
        improved = scored["valid"] and (state["best"] is None or scored["score"] < state["best"]["score"])
        if improved:
            state["best"], state["since_best"] = {"epoch": epoch + 1, "score": scored["score"]}, 0
            save(checkpoints / "best.pt", model, optim, state)
        else:
            state["since_best"] += 1
        if state["stopped"] is None and state["since_best"] >= settings.patience:
            state["stopped"] = f"no improvement in {settings.patience} checks"
        if (epoch + 1) % settings.periodic_epochs == 0:
            save(checkpoints / f"epoch-{epoch + 1:03d}.pt", model, optim, state)
        save(latest, model, optim, state)
        log.info("Epoch %d: loss %.4e, score %s, %.0f pairs/s", epoch + 1, entry["train_loss"],
                 scored["score"], entry["pairs_per_s"])
        if monitor is not None:
            monitor.validated(model, state, scored, predicted, validation)
        if stop_after_epoch is not None and state["epoch"] >= stop_after_epoch:
            return state

    if state["stopped"] is None:
        state["stopped"] = "the planned epochs are complete"
    save(checkpoints / "final.pt", model, optim, state)
    save(latest, model, optim, state)
    (run_dir / "history.json").write_text(json.dumps(state["history"], indent=1) + "\n", encoding="utf-8")
    if monitor is not None:
        monitor.finish(model, state)
    return state
