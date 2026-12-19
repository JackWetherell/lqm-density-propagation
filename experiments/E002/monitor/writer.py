"""The training monitor's writer: small files that a web page polls (E002b).

The trainer calls `start`, `update` after every optimiser step, `validated` after every epoch
and `finish`. Each call only reads the model and writes files under `<run>/monitor/`. It draws
no random number, takes no gradient and puts the model back in the mode it found it in, so a
run is bit for bit the same with the monitor on or off. A separate server process serves the
files, and nothing here waits for it.

Files, each replaced atomically except the append-only log:

    meta.json        once: the model as stages with shapes and parameter counts, the settings
    status.json      about once a second: where the run is
    scalars.jsonl    one line per update: losses, learning rate, gradient norms
    live.json        about once a second: one exact-history window through the model
    weights.json     every few seconds: thumbnails of the weights and of their change
    validation/epoch-NNN.json and validation/index.json   after each epoch

Arrays are float32 or int8, base64 encoded with their shape. The examples come from the
training and validation splits the trainer holds. A test family cannot appear, because the
trainer never loads one.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import loss as losses

LIVE_PERIOD_S = 1.0
WEIGHTS_PERIOD_S = 5.0
THUMBNAIL = 64
STEP_K = 2             # the live window advances this many frames each tick
ROLLOUT_STRIDE = 4     # frames kept in a rollout heatmap
GOALS = {"1": 0.05, "4": 0.10, "8": 0.15, "16": 0.20, "32": 0.25}


def encode(array, dtype: str = "float32") -> dict:
    """Return an array as its shape and base64 bytes, little-endian `dtype`."""
    values = np.ascontiguousarray(torch.as_tensor(array).detach().cpu().numpy(), dtype="<" + np.dtype(dtype).str[1:])
    return {"shape": list(values.shape), "dtype": dtype, "b64": base64.b64encode(values.tobytes()).decode("ascii")}


def signed_thumbnail(matrix: torch.Tensor, rows: int = THUMBNAIL, columns: int = THUMBNAIL) -> dict:
    """Return a block-averaged int8 picture of a matrix with the scale that maps 127 back."""
    values = matrix.detach().to(torch.float32)[None, None]
    small = F.adaptive_avg_pool2d(values, (min(rows, values.shape[2]), min(columns, values.shape[3])))[0, 0]
    scale = float(small.abs().max())
    picture = torch.zeros_like(small) if scale == 0 else small / scale * 127
    return {**encode(picture.round().to(torch.int8), "int8"), "scale": scale}


def write_json(path: Path, content: dict) -> None:
    """Replace a JSON file atomically, so a reader never sees half of one."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def finite(value) -> float | None:
    """Return a float for JSON, or None for NaN and infinity."""
    return float(value) if value is not None and np.isfinite(value) else None


def stages(model) -> list[dict]:
    """Return the model as the stages of the diagram, read from the model itself."""
    c, described = model.config, model.describe()["parameters"]
    block = described["blocks"] // c.blocks
    listed = [
        {"id": "window", "label": "History window", "shape": f"{c.history} frames × {c.n_points} points",
         "detail": "induced density y, drive u, static potential v₀", "parameters": 0},
        {"id": "tokens", "label": "Tokens", "shape": f"{c.n_tokens} × {c.token_values}",
         "detail": f"{c.history} frames × {c.patches} patches of {c.patch} points; y, v₀, u, x, τ, Δx, Δt",
         "parameters": 0},
        {"id": "embed", "label": "Embedding", "shape": f"{c.n_tokens} × {c.width}",
         "detail": f"linear {c.token_values} → {c.width}", "parameters": described["embed"]}]
    for index in range(c.blocks):
        listed.append({"id": f"block{index}", "label": f"Block {index + 1}", "shape": f"{c.n_tokens} × {c.width}",
                       "detail": f"attention {c.heads} heads × {c.width // c.heads}, MLP {c.mlp_width}",
                       "parameters": block})
    listed += [
        {"id": "condition", "label": "Drive conditioning", "shape": f"{c.history} rows × 2 × {c.width}",
         "detail": f"future drive {c.history - 1} × {c.n_points} → {(c.history - 1) * c.n_points} → "
                   f"{c.condition_width} → {2 * c.width}, masked per forecast",
         "parameters": described["condition"]},
        {"id": "final_norm", "label": "LayerNorm", "shape": f"{c.history} × {c.patches} × {c.width}",
         "detail": "after (1 + g) z + b on each forecast row", "parameters": described["final_norm"]},
        {"id": "readout", "label": "Readout", "shape": f"{c.n_tokens} × {c.patch}",
         "detail": f"linear {c.width} → {c.patch}", "parameters": described["readout"]},
        {"id": "output", "label": "Forecasts", "shape": f"{c.history} horizons × {c.n_points} points",
         "detail": "induced density ŷ at k+1 … k+8; the density is n₀ + ŷ", "parameters": 0}]
    return listed


def stage_of(parameter_name: str) -> str:
    """Return the diagram stage a parameter belongs to."""
    if parameter_name.startswith("blocks."):
        return "block" + parameter_name.split(".")[1]
    return "condition" if parameter_name.startswith("condition") else parameter_name.split(".")[0]


class Monitor:
    """Writes the monitor's files for one run.

    Parameters
    ----------
    directory
        `<run>/monitor`, created here.
    examples
        The fixed development examples of the live window: dicts with `split` (a
        `train.Split`), `index` (the trajectory in it) and `label`, `family`, `cls`, `drive`,
        `split_name` for the page.
    rollouts
        Indices into the validation split whose full rollouts are drawn after each epoch,
        with `label`, `family`, `cls` and `drive` each.
    x_bohr
        The 128 positions.
    clock
        A function returning seconds, for tests.
    """

    def __init__(self, directory: Path, examples: list[dict], rollouts: list[dict], x_bohr,
                 *, identity: dict | None = None, clock=time.monotonic) -> None:
        self.directory = Path(directory)   # created in `start`, after the trainer has made the run
        self.examples, self.rollouts = examples, rollouts
        self.x = np.asarray(x_bohr, dtype=np.float64)
        self.identity = identity or {}
        self.clock = clock
        self.tick = 0
        self.last_live = self.last_weights = float("-inf")
        self.initial: dict[str, torch.Tensor] = {}
        self.previous: dict[str, torch.Tensor] = {}
        self.pending: list[str] = []
        self.started = self.clock()
        self.recent: list[tuple[float, int]] = []
        self.moved: dict[str, list] = {"updates": []}   # the change of each stage, over the run

    # ---- the trainer's four calls

    def start(self, model, state: dict) -> None:
        (self.directory / "validation").mkdir(parents=True, exist_ok=True)
        self.initial = {name: p.detach().clone() for name, p in model.named_parameters() if p.ndim == 2}
        self.previous = {name: value.clone() for name, value in self.initial.items()}
        described = model.describe()
        write_json(self.directory / "meta.json", {
            **self.identity, "config": described["config"], "scales": described["scales"],
            "parameters": described["parameters"], "stages": stages(model), "settings": state["settings"],
            "planned_updates": state["planned_updates"], "batches_per_epoch": state["batches_per_epoch"],
            "goals": GOALS, "x_bohr": encode(self.x),
            "examples": [{key: example[key] for key in ("label", "family", "cls", "drive", "split_name")}
                         for example in self.examples],
            "rollouts": [{key: item[key] for key in ("label", "family", "cls", "drive")} for item in self.rollouts]})
        (self.directory / "scalars.jsonl").touch()
        self.live(model, state["update"], state["epoch"])
        self.weights(model, state["update"])
        self.status(state, "running", state["update"], state["epoch"])

    def update(self, model, scalars: dict) -> None:
        now = self.clock()
        self.recent = [(t, u) for t, u in self.recent if now - t < 10.0] + [(now, scalars["update"])]
        line = {"u": scalars["update"], "e": scalars["epoch"], "loss": scalars["loss"], "fit": scalars["fit"],
                "overlap": scalars["overlap"], "fa": scalars["fit_a"], "fb": scalars["fit_b"],
                "lr": scalars["learning_rate"], "gn": scalars["gradient_norm"], "g": scalars["gradient_norms"]}
        self.pending.append(json.dumps(line, separators=(",", ":")))
        if now - self.last_live >= LIVE_PERIOD_S:
            self.flush()
            self.live(model, scalars["update"], scalars["epoch"])
            self.last_live = now
            write_json(self.directory / "status.json", {
                "state": "running", "update": scalars["update"], "epoch": scalars["epoch"],
                "updates_per_s": self.rate(), "elapsed_s": now - self.started, "loss": scalars["loss"]})
        if now - self.last_weights >= WEIGHTS_PERIOD_S:
            self.weights(model, scalars["update"])
            self.last_weights = now

    def validated(self, model, state: dict, scored: dict, predicted: torch.Tensor, validation) -> None:
        self.flush()
        epoch = state["epoch"]
        horizons = [f"{h:g}" for h in scored.get("horizons_au", [])]
        content = {"epoch": epoch, "update": state["update"], "score": scored["score"], "valid": scored["valid"],
                   "horizons": horizons, "medians": [finite(v) for v in scored["medians"]], "rollouts": []}
        if "family_means" in scored:
            content["family_means"] = encode(np.nan_to_num(scored["family_means"], nan=-1.0))
            content["families"] = scored["families"]
            content["counts"] = scored["counts"]
        for item in self.rollouts:
            index = item["index"]
            solver, model_y = validation.y[index, ::ROLLOUT_STRIDE], predicted[index, ::ROLLOUT_STRIDE]
            content["rollouts"].append({
                "label": item["label"], "solver": encode(solver), "model": encode(model_y),
                "scale": float(solver.abs().max()),
                "R": [finite(v) for v in scored["R"][index]] if "R" in scored else None})
        write_json(self.directory / "validation" / f"epoch-{epoch:03d}.json", content)
        write_json(self.directory / "validation" / "index.json", {
            "history": [{"epoch": e["epoch"], "update": e["update"], "score": finite(e["score"]),
                         "medians": [finite(v) for v in e["medians"]], "train_loss": finite(e["train_loss"]),
                         "pairs_per_s": finite(e["pairs_per_s"]),
                         "disagreement": finite(e.get("mean_disagreement"))} for e in state["history"]],
            "best": state["best"], "horizons": horizons})
        self.weights(model, state["update"])
        self.status(state, "running", state["update"], epoch)

    def finish(self, model, state: dict) -> None:
        self.flush()
        self.live(model, state["update"], state["epoch"])
        self.weights(model, state["update"])
        self.status(state, "finished", state["update"], state["epoch"])

    # ---- what is written

    def flush(self) -> None:
        if self.pending:
            with (self.directory / "scalars.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("\n".join(self.pending) + "\n")
            self.pending = []

    def rate(self) -> float | None:
        if len(self.recent) < 2 or self.recent[-1][0] == self.recent[0][0]:
            return None
        return (self.recent[-1][1] - self.recent[0][1]) / (self.recent[-1][0] - self.recent[0][0])

    def status(self, state: dict, name: str, update: int, epoch: int) -> None:
        write_json(self.directory / "status.json", {
            "state": name, "update": update, "epoch": epoch, "updates_per_s": self.rate(),
            "elapsed_s": self.clock() - self.started, "best": state.get("best"),
            "stopped": state.get("stopped"), "planned_updates": state.get("planned_updates")})

    @torch.no_grad()
    def live(self, model, update: int, epoch: int) -> None:
        """Put one exact-history window through both calls and write what went in and came out."""
        example = self.examples[(self.tick * STEP_K // (losses.LAST_PAIR_START + 1)) % len(self.examples)]
        k = (self.tick * STEP_K) % (losses.LAST_PAIR_START + 1)
        self.tick += 1
        split, index = example["split"], example["index"]
        device = split.y.device
        window = losses.gather(split.y, split.u, split.v0, torch.tensor([index], device=device),
                               torch.tensor([k], device=device))
        was_training = model.training
        model.eval()
        kept: dict = {}
        a = model(window.y_hist, window.u_hist, window.v0, window.u_future[:, :7], capture=kept)
        first = a[:, :1] * model.y_rms
        b = model(torch.cat([window.y_hist[:, 1:], first], dim=1),
                  torch.cat([window.u_hist[:, 1:], window.u_future[:, :1]], dim=1), window.v0,
                  window.u_future[:, 1:])
        model.train(was_training)
        scale = float(model.y_rms)
        a, b = a[0] * scale, b[0] * scale
        target = window.y_target[0]
        dx = model.config.dx_bohr
        history = model.config.history
        attention = {}
        for block in range(model.config.blocks):
            weights = kept[f"block{block}.attention"][0]                    # (heads, 128, 128)
            mean = weights.mean(dim=0)
            frames = weights.view(weights.shape[0], history, model.config.patches, history,
                                  model.config.patches).sum(dim=4).mean(dim=2)   # (heads, 8, 8)
            attention[f"block{block}"] = {"mean": encode((mean / mean.max() * 255).round().to(torch.uint8), "uint8"),
                                          "frames": encode(frames)}
        activations = {"tokens": kept["tokens"], "embed": kept["embed"], "condition": kept["condition.g"],
                       "final_norm": kept["final_norm"], "readout": kept["output"], "output": kept["output"],
                       **{f"block{block}": kept[f"block{block}.after_mlp"] for block in range(model.config.blocks)}}
        write_json(self.directory / "live.json", {
            "update": update, "epoch": epoch, "tick": self.tick,
            "example": {key: example[key] for key in ("label", "family", "cls", "drive", "split_name")},
            "k": k, "t_au": k * model.config.dt_au,
            "n0": encode(split.n0[index]), "v0": encode(window.v0[0]),
            "y_hist": encode(window.y_hist[0]), "u_hist": encode(window.u_hist[0]),
            "u_future": encode(window.u_future[0]),
            "pred_a": encode(a), "pred_b": encode(b), "target": encode(target),
            "error_a": [float(v) for v in 0.5 * dx * (a - target[:8]).abs().sum(dim=1)],
            "change": [float(v) for v in 0.5 * dx * (target[:8] - window.y_hist[0, -1]).abs().sum(dim=1)],
            "overlap": [float(v) for v in 0.5 * dx * (a[1:] - b[:7]).abs().sum(dim=1)],
            "activation_rms": {name: float(value.to(torch.float32).pow(2).mean().sqrt())
                               for name, value in activations.items()},
            "attention": attention})

    @torch.no_grad()
    def weights(self, model, update: int) -> None:
        """Write a thumbnail of every weight matrix and of its change since the start."""
        layers = []
        for name, parameter in model.named_parameters():
            if parameter.ndim != 2:
                continue
            value = parameter.detach()
            tall = value.shape[0] > value.shape[1]          # drawn wide: inputs down, outputs across
            matrix = value.T if tall else value
            initial = self.initial[name].T if tall else self.initial[name]
            norm = float(value.norm())
            step = float((value - self.previous[name]).norm())
            histogram = torch.histc(value.to(torch.float32).flatten().cpu(), bins=32,
                                    min=-float(value.abs().max()), max=float(value.abs().max()))
            layers.append({
                "name": name, "shape": list(value.shape), "norm": norm,
                "moved": float((value - self.initial[name]).norm()) / (float(self.initial[name].norm()) or 1.0),
                "step": step / (norm or 1.0), "limit": float(value.abs().max()),
                "w": signed_thumbnail(matrix), "dw": signed_thumbnail(matrix - initial),
                "histogram": [int(v) for v in histogram]})
            self.previous[name] = value.clone()
        if not self.moved["updates"] or self.moved["updates"][-1] != update:
            by_stage: dict[str, list[float]] = {}
            for layer in layers:
                by_stage.setdefault(stage_of(layer["name"]), []).append(layer["moved"])
            self.moved["updates"].append(update)
            for stage, values in by_stage.items():
                self.moved.setdefault(stage, []).append(sum(values) / len(values))
        write_json(self.directory / "weights.json", {"update": update, "layers": layers, "moved": self.moved})
