"""Training loop of E003: exact-history rate objective, autonomous evaluation every epoch.

Brief: experiments/E003/brief.md, section 4. Plan: experiments/E003/plan.md, section 2, with
Jack's approval of 18 December 2026.

Every update uses 24 whole training trajectories and their exact histories in one parallel
pass, with the brief's objective 0.5 MSE(z_n, r_n / s_n) + 0.5 MSE(z_j, r_j / s_j). Predicted
states never enter training. There is no injected noise, rollout loss, conservation penalty
or projection. After every epoch the model is evaluated, in eval mode and without a random
draw:

- exact-history losses for each field on training and validation trajectories, by phase, with
  the share of each field's error that comes from field-switch intervals;
- autonomous propagation from rest of every validation trajectory (and of every training
  trajectory every `train_rollout_every` epochs), scored by R for each field, with the
  checkpoint score of e3_score.selection_score and physical diagnostics, bulk and tails apart;
- the field-change branch test on validation P and D trajectories.

All 100 epochs are run and the checkpoint with the lowest validation score is kept as
`best.pt` (strictly lower wins, so the earlier one is kept on a tie). The untrained model is
evaluated as epoch 0 for the curves and is never selectable. Training stops early only if
the loss is not finite. The epoch budget is never extended here.
"""
from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

import e3_rollout as rollout
import e3_score as score
from e3_model import Config, Model, loss_terms, normalised_rates

log = logging.getLogger(__name__)
BRANCH_STEPS = (1, 4, 8)


@dataclass(frozen=True)
class Settings:
    """Everything that decides a run. Defaults are the approved plan's."""

    model: Config = field(default_factory=Config)
    seed: int = 42
    batch_trajectories: int = 24
    max_epochs: int = 100
    learning_rate: float = 1e-3
    warmup_updates: int = 175
    final_lr_fraction: float = 0.1
    betas: tuple[float, float] = (0.9, 0.999)
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    precision: str = "float32"
    train_rollout_every: int = 5
    checkpoint_every: int = 10
    resolved_min: float = 1e-4   # frozen in review/e3_thresholds.json
    tail_level: float = 1e-3
    dx_bohr: float = 0.2


class Split(NamedTuple):
    """One partition on the device: float64 states and drive, rows, targets and labels."""

    n: torch.Tensor          # (T, K+1, 128)
    j: torch.Tensor          # (T, K+1, 127)
    v0: torch.Tensor         # (T, 128)
    u: torch.Tensor          # (T, K, 128)
    rows: torch.Tensor       # (T, K+1, 383) physical, float64
    targets: torch.Tensor    # (T, K, 255) normalised rates, float64
    labels: np.ndarray       # (T, K) phase indices
    families: list[str]
    classes: list[str]
    drives: list[str]


class Branches(NamedTuple):
    """Inputs of the field-change test for some validation trajectories (indices into the split)."""

    index: torch.Tensor          # (B,)
    u_alternative: torch.Tensor  # (B, K, 128)
    n_alternative: torch.Tensor  # (B, K+1, 128) reference under the alternative drive
    j_alternative: torch.Tensor  # (B, K+1, 127)
    branch_frame: torch.Tensor   # (B,) the frame b at which the drives part


def make_split(n, j, v0, u, families: Sequence[str], classes: Sequence[str], drives: Sequence[str],
               scales: dict[str, float], h_au: float, device: str | torch.device) -> Split:
    as64 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64, device=device)
    n, j, v0, u = as64(n), as64(j), as64(v0), as64(u)
    rows = rollout.rows_from_states(n[:, :-1], j[:, :-1], v0, u)
    return Split(n, j, v0, u, rows, normalised_rates(n, j, scales, h_au),
                 score.phase_labels(u.cpu().numpy()), list(families), list(classes), list(drives))


def optimiser(model: Model, settings: Settings) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only: none on biases, LayerNorm or the marker."""
    matrices = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    others = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW([{"params": matrices, "weight_decay": settings.weight_decay},
                              {"params": others, "weight_decay": 0.0}],
                             lr=settings.learning_rate, betas=settings.betas)


def learning_rate(update: int, planned: int, settings: Settings) -> float:
    """Linear warm-up over `warmup_updates`, then a cosine from the peak to `final_lr_fraction` of it."""
    peak = settings.learning_rate
    if update < settings.warmup_updates:
        return peak * (update + 1) / settings.warmup_updates
    progress = min(1.0, (update - settings.warmup_updates) / max(1, planned - 1 - settings.warmup_updates))
    floor = settings.final_lr_fraction * peak
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def epoch_order(seed: int, epoch: int, count: int) -> np.ndarray:
    """Permutation of the training trajectories for one epoch, from the seed and epoch only."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, epoch]))).permutation(count)


def gradient_norms(model: Model) -> dict[str, float]:
    groups: dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        part = ".".join(name.split(".")[:2]) if name.startswith("blocks.") else name.split(".")[0]
        groups[part] = groups.get(part, 0.0) + float(parameter.grad.detach().pow(2).sum())
    return {part: math.sqrt(value) for part, value in groups.items()}


@torch.no_grad()
def exact_outputs(model: Model, split: Split, batch: int = 256) -> np.ndarray:
    """Normalised rates z (T, K, 255) of the interval rows on exact histories."""
    was = model.training
    model.eval()
    dtype = model.embed.weight.dtype
    parts = [model(split.rows[s:s + batch].to(dtype))[:, 1:].to(torch.float64).cpu()
             for s in range(0, split.rows.shape[0], batch)]
    model.train(was)
    return torch.cat(parts).numpy()


def exact_record(model: Model, split: Split) -> dict:
    """Exact-history losses by field and phase, with the switch-interval shares."""
    z = exact_outputs(model, split)
    targets = split.targets.cpu().numpy()
    by_phase = score.phase_losses(z, targets, split.labels)
    return {"loss": 0.5 * (by_phase["n"]["all"] + by_phase["j"]["all"]), "n": by_phase["n"], "j": by_phase["j"]}


def summarise(values: np.ndarray) -> dict[str, float]:
    """Median over present values, largest finite value, and counts of infinite and absent ones.

    NaN marks an absent value (an unresolved ratio, or a trajectory without tail sites) and is left
    out of the median. Infinity marks a non-finite prediction and stays in the median.
    """
    values = np.asarray(values, np.float64)
    present = values[~np.isnan(values)]
    finite = values[np.isfinite(values)]
    return {"median": float(np.median(present)) if present.size else float("nan"),
            "max": float(finite.max()) if finite.size else float("nan"),
            "nonfinite": int(np.isinf(values).sum()), "absent": int(np.isnan(values).sum())}


def rollout_record(model: Model, split: Split, settings: Settings, h_au: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """Autonomous propagation from rest of every trajectory of a split, scored for both fields."""
    n_hat, j_hat = rollout.rollout(model, split.n[:, 0], split.v0, split.u)
    n_hat, j_hat = n_hat.cpu().numpy(), j_hat.cpu().numpy()
    n_ref, j_ref = split.n.cpu().numpy(), split.j.cpu().numpy()
    scores = score.trajectory_scores(n_hat, j_hat, n_ref, j_ref, settings.resolved_min)
    selected = score.selection_score(scores, split.families, split.drives)
    physical = score.physical(n_hat, j_hat, n_ref, h_au, settings.dx_bohr, settings.tail_level)
    reference = score.physical(n_ref, j_ref, n_ref, h_au, settings.dx_bohr, settings.tail_level)
    drives = np.asarray(split.drives)
    by_drive = {d: {q: summarise(scores[q]["R"][drives == d]) for q in ("n", "j")} for d in score.DRIVEN}
    zero = drives == "Z"
    record = {
        "score": selected["score"], "median_R_n": selected["median_R_n"], "median_R_j": selected["median_R_j"],
        "nonfinite_trajectories": selected["nonfinite_trajectories"], "by_drive": by_drive,
        "Z_absolute": {q: summarise(scores[q]["absolute"][zero]) for q in ("n", "j")},
        "Z_drift": {q: summarise(scores[q]["drift"][zero]) for q in ("n", "j")},
        "physical": {name: summarise(values) for name, values in physical.items()
                     if name not in ("left_population", "central_current")},
        "reference_continuity_rms": {part: summarise(reference[f"continuity_rms_{part}"]) for part in ("bulk", "tail")},
        "family_worse": selected["family_worse"], "families": selected["families"],
    }
    return record, n_hat, j_hat


def branch_record(model: Model, split: Split, branches: Branches | None) -> dict | None:
    if branches is None:
        return None
    i = branches.index
    out = rollout.branches(model, split.n[i], split.j[i], split.v0[i], split.u[i], branches.u_alternative,
                           branches.branch_frame, max(BRANCH_STEPS))
    b = branches.branch_frame.cpu().numpy()
    take = lambda states: np.stack([states[t, b[t] + 1: b[t] + 1 + max(BRANCH_STEPS)] for t in range(len(b))])
    record = {}
    for q, ref, alt in (("n", split.n[i].cpu().numpy(), branches.n_alternative.cpu().numpy()),
                        ("j", split.j[i].cpu().numpy(), branches.j_alternative.cpu().numpy())):
        errors = score.branch_errors(out[f"{q}_actual"].cpu().numpy(), out[f"{q}_alternative"].cpu().numpy(),
                                     take(ref), take(alt), BRANCH_STEPS)
        record[q] = {str(s): summarise(e) for s, e in errors.items()}
    return record


def save(path: Path, model: Model, optim: torch.optim.Optimizer, state: dict) -> None:
    """Write a checkpoint atomically: weights (with the scales as buffers), optimiser and state."""
    temporary = path.with_name(path.name + ".tmp")
    torch.save({"model": model.state_dict(), "optimiser": optim.state_dict(), "state": state,
                "describe": model.describe()}, temporary)
    temporary.replace(path)


def evaluate(model: Model, epoch: int, settings: Settings, training: Split, validation: Split,
             branches: Branches | None, h_au: float, baselines: dict | None) -> tuple[dict, dict]:
    """Every evaluation of one epoch. Returns the history entry and the arrays the monitor shows."""
    started = time.perf_counter()
    entry: dict = {"epoch": epoch, "exact": {"train": exact_record(model, training),
                                             "validation": exact_record(model, validation)}}
    rollouts = {}
    entry["rollout"] = {}
    record, n_hat, j_hat = rollout_record(model, validation, settings, h_au)
    entry["rollout"]["validation"] = record
    rollouts["validation"] = (n_hat, j_hat)
    if epoch % settings.train_rollout_every == 0:
        record, n_hat, j_hat = rollout_record(model, training, settings, h_au)
        entry["rollout"]["train"] = record
        rollouts["train"] = (n_hat, j_hat)
    entry["branches"] = branch_record(model, validation, branches)
    if baselines is not None:
        entry["baselines"] = baselines
    entry["evaluation_s"] = time.perf_counter() - started
    return entry, rollouts


def train(settings: Settings, scales: dict[str, float], h_au: float, training: Split, validation: Split,
          run_dir: Path, *, branches: Branches | None = None, baselines: dict | None = None,
          record: dict | None = None, monitor=None, resume: bool = False,
          device: str | torch.device = "cpu", stop_after_epoch: int | None = None) -> dict:
    """Train one model and return the run's state. See the module docstring."""
    dtype = getattr(torch, settings.precision)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoints = run_dir / "checkpoints"
    latest = checkpoints / "latest.pt"
    if resume and not latest.exists():
        raise FileNotFoundError(f"{run_dir} has no latest checkpoint to resume from")
    if not resume and run_dir.exists():
        raise FileExistsError(f"{run_dir} exists. Use a fresh run ID, or resume it.")
    checkpoints.mkdir(parents=True, exist_ok=resume)

    torch.manual_seed(settings.seed)
    model = Model(settings.model, scales, h_au).to(device=device, dtype=dtype)
    # `.to(dtype=...)` casts float64 buffers too, and casting back cannot restore the lost bits,
    # so the scales and the step are set again from their source values (claude-model, F1).
    for name in ("sigma_n", "sigma_j", "sigma_v", "s_n", "s_j"):
        setattr(model, name, torch.tensor(float(scales[name]), dtype=torch.float64, device=device))
    model.h_au = torch.tensor(float(h_au), dtype=torch.float64, device=device)
    optim = optimiser(model, settings)
    count = training.rows.shape[0]
    per_epoch = count // settings.batch_trajectories
    if per_epoch * settings.batch_trajectories != count:
        raise ValueError(f"{count} training trajectories do not divide into batches of "
                         f"{settings.batch_trajectories}")
    planned = settings.max_epochs * per_epoch
    state = {"settings": json.loads(json.dumps(asdict(settings))), "record": record or {},
             "scales": scales, "h_au": h_au, "epoch": 0, "update": 0, "planned_updates": planned,
             "updates_per_epoch": per_epoch, "best": None, "history": [], "stopped": None,
             "train_s": 0.0}
    if resume:
        saved = torch.load(latest, map_location=device, weights_only=False)
        if saved["state"]["settings"] != state["settings"] or saved["state"]["record"] != state["record"]:
            raise RuntimeError("The run to resume was started with other settings or another source")
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimiser"])
        state = saved["state"]
    else:
        entry, rollouts = evaluate(model, 0, settings, training, validation, branches, h_au, baselines)
        state["history"].append(entry | {"update": 0, "learning_rate": 0.0})
        save(checkpoints / "initial.pt", model, optim, state)
    if monitor is not None:
        monitor.start(model, state, training, validation)
        if not resume:
            monitor.evaluated(model, state, rollouts)

    while state["epoch"] < settings.max_epochs and state["stopped"] is None:
        epoch = state["epoch"]
        order = torch.as_tensor(epoch_order(settings.seed, epoch, count), device=device)
        started = time.perf_counter()
        totals = {"loss": 0.0, "loss_n": 0.0, "loss_j": 0.0}
        model.train()
        for batch in range(per_epoch):
            index = order[batch * settings.batch_trajectories:(batch + 1) * settings.batch_trajectories]
            rate = learning_rate(state["update"], planned, settings)
            for group in optim.param_groups:
                group["lr"] = rate
            z = model(training.rows[index].to(dtype))
            terms = loss_terms(z, training.targets[index])
            optim.zero_grad(set_to_none=True)
            terms["loss"].backward()
            by_part = gradient_norms(model) if monitor is not None else {}
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip_norm))
            optim.step()
            state["update"] += 1
            values = {name: float(value.detach()) for name, value in terms.items()}
            if not math.isfinite(values["loss"]):
                state["stopped"] = f"the loss is not finite at update {state['update']}"
                break
            for name in totals:
                totals[name] += values[name]
            if monitor is not None:
                labels = training.labels[index.cpu().numpy()]
                shares = score.phase_losses(z[:, 1:].detach().double().cpu().numpy(),
                                            training.targets[index].cpu().numpy(), labels)
                monitor.update(model, {"update": state["update"], "epoch": epoch, **values,
                                       "switch_share_n": shares["n"]["share_switch_intervals"],
                                       "switch_share_j": shares["j"]["share_switch_intervals"],
                                       "learning_rate": rate, "gradient_norm": norm,
                                       "gradient_norms": by_part})
        seconds = time.perf_counter() - started
        state["train_s"] += seconds
        state["epoch"] = epoch + 1
        if state["stopped"] is not None:
            break
        entry, rollouts = evaluate(model, epoch + 1, settings, training, validation, branches, h_au, baselines)
        entry |= {"update": state["update"], "learning_rate": rate, "train_s": seconds,
                  **{f"batch_{name}": value / per_epoch for name, value in totals.items()}}
        state["history"].append(entry)
        selection = entry["rollout"]["validation"]["score"]
        if state["best"] is None or selection < state["best"]["score"]:
            state["best"] = {"epoch": epoch + 1, "update": state["update"], "score": selection}
            save(checkpoints / "best.pt", model, optim, state)
        if (epoch + 1) % settings.checkpoint_every == 0:
            save(checkpoints / f"epoch-{epoch + 1:03d}.pt", model, optim, state)
        save(latest, model, optim, state)
        log.info("Epoch %d: batch loss %.4e, validation score %.4g (R_n %.4g, R_j %.4g), %.1f s",
                 epoch + 1, entry["batch_loss"], selection, entry["rollout"]["validation"]["median_R_n"],
                 entry["rollout"]["validation"]["median_R_j"], seconds + entry["evaluation_s"])
        if monitor is not None:
            monitor.evaluated(model, state, rollouts)
        if stop_after_epoch is not None and state["epoch"] >= stop_after_epoch:
            return state

    if state["stopped"] is None:
        state["stopped"] = "the planned epochs are complete"
    save(checkpoints / "final.pt", model, optim, state)
    save(latest, model, optim, state)
    (run_dir / "history.json").write_text(json.dumps(state["history"], indent=1, default=float) + "\n",
                                          encoding="utf-8")
    if monitor is not None:
        monitor.finish(model, state)
    return state
