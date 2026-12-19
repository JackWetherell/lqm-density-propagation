"""The E003 training monitor's writer: small files that a web page polls.

The trainer calls `start`, `update` after every optimiser step, `evaluated` after every
evaluation (epoch 0 included) and `finish`. Each call only reads the model and the data the
trainer already holds, and writes files under `<run>/monitor/`. It draws no random number,
takes no gradient and returns the model in the mode it found it in, so a run is bit for bit
the same with the monitor on or off. A separate server process serves the files.

Files, each replaced atomically except the append-only log:

    meta.json        once: stages with shapes and parameter counts, settings, the grids,
                     the live examples and the showcase trajectories with their solver arrays
                     and exact-history baselines
    status.json      about once a second
    scalars.jsonl    one line per update: losses by field, switch shares, learning rate, gradients
    live.json        about once a second: one row of one trajectory through the model
    weights.json     every few seconds: weight thumbnails and their change since the start
    evaluation/epoch-NNN.json, evaluation/index.json
                     after each evaluation: exact-history and autonomous states of the
                     showcase trajectories, and the curves of both splits

Arrays are float32, int8 or uint8, base64 encoded with their shape. Examples come from the
training and validation splits the trainer holds; a test family cannot appear.
"""
from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import e3_rollout as rollout
import e3_score
from e3_model import N_FEATURES, N_LINKS, N_RATES, N_SITES

LIVE_PERIOD_S = 1.0
WEIGHTS_PERIOD_S = 5.0
THUMBNAIL = 64


def encode(array, dtype: str = "float32") -> dict:
    values = np.ascontiguousarray(torch.as_tensor(np.asarray(array) if not torch.is_tensor(array) else array)
                                  .detach().cpu().numpy(), dtype="<" + np.dtype(dtype).str[1:])
    return {"shape": list(values.shape), "dtype": dtype, "b64": base64.b64encode(values.tobytes()).decode("ascii")}


def signed_thumbnail(matrix: torch.Tensor, rows: int = THUMBNAIL, columns: int = THUMBNAIL) -> dict:
    values = matrix.detach().to(torch.float32)[None, None]
    small = F.adaptive_avg_pool2d(values, (min(rows, values.shape[2]), min(columns, values.shape[3])))[0, 0]
    scale = float(small.abs().max())
    picture = torch.zeros_like(small) if scale == 0 else small / scale * 127
    return {**encode(picture.round().to(torch.int8), "int8"), "scale": scale}


def clean(value):
    """JSON-safe copy: NaN and infinity become None, NumPy scalars become Python numbers."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path: Path, content: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(clean(content), allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def stages(model) -> list[dict]:
    """The model as diagram stages, read from the model itself."""
    c = model.config
    parameters = lambda module: sum(p.numel() for p in module.parameters())
    listed = [
        {"id": "rows", "label": "Input rows", "shape": f"L × {N_FEATURES}",
         "detail": f"[n {N_SITES}, j {N_LINKS}, v {N_SITES}] per row; L grows 2 → 101", "parameters": 0},
        {"id": "embed", "label": "Embedding", "shape": f"L × {c.width}",
         "detail": f"÷ field RMS, affine {N_FEATURES} → {c.width}, marker on row 0",
         "parameters": parameters(model.embed) + model.marker.numel()}]
    for index, block in enumerate(model.blocks):
        listed.append({"id": f"block{index}", "label": f"Block {index + 1}", "shape": f"L × {c.width}",
                       "detail": f"causal attention {c.heads} × {c.head_width}, RoPE; MLP {c.mlp_factor * c.width}",
                       "parameters": parameters(block)})
    listed += [
        {"id": "final_norm", "label": "LayerNorm", "shape": f"L × {c.width}", "detail": "final normalisation",
         "parameters": parameters(model.final_norm)},
        {"id": "readout", "label": "Readout", "shape": f"L × {N_RATES}",
         "detail": f"affine {c.width} → {N_SITES} density + {N_LINKS} current rates, zero at start",
         "parameters": parameters(model.readout)},
        {"id": "update", "label": "Physical update", "shape": f"{N_SITES} + {N_LINKS}",
         "detail": "n + h sₙ zₙ, j + h sⱼ zⱼ on the last row", "parameters": 0}]
    return listed


def stage_of(name: str) -> str:
    if name.startswith("blocks."):
        return "block" + name.split(".")[1]
    return "embed" if name == "marker" else name.split(".")[0]


class Monitor:
    """Writes the monitor's files for one run.

    Parameters
    ----------
    directory
        `<run>/monitor`, created in `start`.
    live
        Live examples: dicts with `split` ("train" or "validation"), `index` and `label`,
        `family`, `cls`, `drive`. The live view walks each one row by row.
    showcase
        Trajectories drawn after every evaluation, exact history beside autonomous: dicts
        like `live`.
    baselines
        `baselines(n, j) -> {name: (n_next, j_next)}` giving copying, linear and quadratic
        one-step forecasts on exact histories, arrays (K, ...), or None.
    """

    def __init__(self, directory: Path, live: list[dict], showcase: list[dict], *, baselines=None,
                 identity: dict | None = None, clock=time.monotonic) -> None:
        self.directory = Path(directory)
        self.live_examples, self.showcase = live, showcase
        self.baselines = baselines
        self.identity = identity or {}
        self.clock = clock
        self.tick = 0
        self.example_index, self.walk_k = 0, None    # the live walk: which example, which interval next
        self.last_live = self.last_weights = float("-inf")
        self.initial: dict[str, torch.Tensor] = {}
        self.previous: dict[str, torch.Tensor] = {}
        self.pending: list[str] = []
        self.started = self.clock()
        self.recent: list[tuple[float, int]] = []
        self.moved: dict[str, list] = {"updates": []}
        self.splits: dict = {}

    # ---- the trainer's calls

    def start(self, model, state: dict, training, validation) -> None:
        (self.directory / "evaluation").mkdir(parents=True, exist_ok=True)
        self.splits = {"train": training, "validation": validation}
        self.initial = {name: p.detach().clone() for name, p in model.named_parameters() if p.ndim == 2}
        self.previous = {name: value.clone() for name, value in self.initial.items()}
        described = model.describe()
        showcase = []
        for item in self.showcase:
            split = self.splits[item["split"]]
            i = item["index"]
            n, j = split.n[i].cpu().numpy(), split.j[i].cpu().numpy()
            entry = {key: item[key] for key in ("label", "family", "cls", "drive", "split")}
            entry |= {"n0": encode(n[0]), "dn": encode(n - n[0]), "j": encode(j),
                      "u": encode(split.u[i]), "v0": encode(split.v0[i]),
                      "phase": split.labels[i].tolist()}
            if self.baselines is not None:
                entry["baselines"] = {name: {"n": encode(self.step_errors(n_hat, n[1:])),
                                             "j": encode(self.step_errors(j_hat, j[1:]))}
                                      for name, (n_hat, j_hat) in self.baselines(n, j).items()}
            showcase.append(entry)
        write_json(self.directory / "meta.json", {
            **self.identity, "config": described["config"], "scales": described["scales"],
            "parameters": described["parameters"], "stages": stages(model), "settings": state["settings"],
            "planned_updates": state["planned_updates"], "updates_per_epoch": state["updates_per_epoch"],
            "x_sites": encode((np.arange(N_SITES) - 63.5) * 0.2), "x_links": encode((np.arange(N_LINKS) - 63.0) * 0.2),
            "live": [{key: e[key] for key in ("label", "family", "cls", "drive", "split")} for e in self.live_examples],
            "showcase": showcase})
        (self.directory / "scalars.jsonl").touch()
        self.live(model, state["update"], state["epoch"])
        self.weights(model, state["update"])
        self.status(state, "running", state["update"], state["epoch"])

    def update(self, model, scalars: dict) -> None:
        now = self.clock()
        self.recent = [(t, u) for t, u in self.recent if now - t < 10.0] + [(now, scalars["update"])]
        line = {"u": scalars["update"], "e": scalars["epoch"], "loss": scalars["loss"],
                "ln": scalars["loss_n"], "lj": scalars["loss_j"], "sn": scalars["switch_share_n"],
                "sj": scalars["switch_share_j"], "lr": scalars["learning_rate"],
                "gn": scalars["gradient_norm"], "g": scalars["gradient_norms"]}
        self.pending.append(json.dumps(clean(line), separators=(",", ":")))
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

    def evaluated(self, model, state: dict, rollouts: dict) -> None:
        """After an evaluation: the showcase trajectories and the curves of both splits."""
        self.flush()
        entry = state["history"][-1]
        epoch = entry["epoch"]
        items = []
        for item in self.showcase:
            split = self.splits[item["split"]]
            i = item["index"]
            n, j = split.n[i:i + 1], split.j[i:i + 1]
            exact = rollout.exact_history(model, n, j, split.v0[i:i + 1], split.u[i:i + 1])
            if item["split"] in rollouts:      # the trainer's rollout of this split, already on the host
                n_auto, j_auto = (np.asarray(a[i]) for a in rollouts[item["split"]])
            else:
                n_auto, j_auto = (a[0].cpu().numpy() for a in
                                  rollout.rollout(model, n[:, 0], split.v0[i:i + 1], split.u[i:i + 1]))
            n_ref, j_ref = n[0].cpu().numpy(), j[0].cpu().numpy()
            n_exact, j_exact = exact["n"][0].cpu().numpy(), exact["j"][0].cpu().numpy()
            items.append({
                "label": item["label"],
                "exact_dn": encode(n_exact - n_ref[0]), "exact_j": encode(j_exact),
                "auto_dn": encode(n_auto - n_ref[0]), "auto_j": encode(j_auto),
                "exact_err_n": encode(self.step_errors(n_exact, n_ref[1:])),
                "exact_err_j": encode(self.step_errors(j_exact, j_ref[1:])),
                "auto_err_n": encode(self.step_errors(n_auto[1:], n_ref[1:])),
                "auto_err_j": encode(self.step_errors(j_auto[1:], j_ref[1:])),
                "number": encode(0.2 * n_auto.sum(axis=-1) - 1.0)})
        write_json(self.directory / "evaluation" / f"epoch-{epoch:03d}.json",
                   {"epoch": epoch, "update": state["update"], "showcase": items})
        write_json(self.directory / "evaluation" / "index.json",
                   {"history": [self.curve(e) for e in state["history"]], "best": state["best"]})
        self.weights(model, state["update"])
        self.live(model, state["update"], epoch)      # a second live frame per epoch, after the evaluation
        self.status(state, "running", state["update"], epoch)

    def finish(self, model, state: dict) -> None:
        self.flush()
        self.live(model, state["update"], state["epoch"])
        self.weights(model, state["update"])
        self.status(state, "finished", state["update"], state["epoch"])

    # ---- what is written

    @staticmethod
    def step_errors(predicted, reference) -> np.ndarray:
        """One-norm error of each frame, (K,)."""
        return np.abs(np.asarray(predicted, np.float64) - np.asarray(reference, np.float64)).sum(axis=-1)

    @staticmethod
    def curve(e: dict) -> dict:
        """The numbers the charts need from one history entry."""
        out = {"epoch": e["epoch"], "update": e.get("update"), "lr": e.get("learning_rate"),
               "batch_loss": e.get("batch_loss"), "exact": {}, "rollout": {}, "branches": e.get("branches")}
        for split, record in e["exact"].items():
            out["exact"][split] = {q: {key: record[q][key] for key in
                                       ("all", "quiet", "onset", "switch", "free", "share_switch_intervals")}
                                   for q in ("n", "j")}
        for split, record in e["rollout"].items():
            out["rollout"][split] = {key: record[key] for key in
                                     ("score", "median_R_n", "median_R_j", "nonfinite_trajectories", "by_drive",
                                      "physical", "reference_continuity_rms")}
        if "baselines" in e:
            out["baselines"] = e["baselines"]
        return out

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
        """One interval row of one trajectory through the model: what it reads and what it writes."""
        if not self.live_examples:
            return
        example = self.live_examples[self.example_index % len(self.live_examples)]
        split = self.splits[example["split"]]
        i = example["index"]
        if self.walk_k is None:   # start three intervals before the drive first changes, not in quiet frames
            driven = np.flatnonzero(split.labels[i] != e3_score.PHASES.index("quiet"))
            self.walk_k = max(0, int(driven[0]) - 3) if driven.size else 0
        k = self.walk_k
        self.walk_k += 1
        if self.walk_k >= split.u.shape[1]:
            self.walk_k, self.example_index = None, self.example_index + 1
        self.tick += 1
        rows = split.rows[i:i + 1, : k + 2]                                  # preparation + T_0 ... T_k
        was_training = model.training
        model.eval()
        kept: dict = {}
        z = model(rows.to(model.embed.weight.dtype), capture=kept)[0, -1]
        model.train(was_training)
        n, j = split.n[i].cpu().numpy(), split.j[i].cpu().numpy()
        n_next, j_next = model.next_state(split.n[i, k], split.j[i, k], z)
        target = split.targets[i, k].cpu().numpy()
        attention = {}
        for block in range(model.config.blocks):
            weights = kept[f"block{block}.attention"][0, :, -1]               # (heads, k + 2)
            attention[f"block{block}"] = encode(weights)
        activations = {"rows": rows, "embed": kept["embed"], "final_norm": kept[f"block{model.config.blocks - 1}.after_mlp"],
                       "readout": kept["output"], "update": kept["output"][..., -1:, :],
                       **{f"block{b}": kept[f"block{b}.after_mlp"] for b in range(model.config.blocks)}}
        write_json(self.directory / "live.json", {
            "update": update, "epoch": epoch, "tick": self.tick, "k": k, "t_au": k * float(model.h_au),
            "example": {key: example[key] for key in ("label", "family", "cls", "drive", "split")},
            "phase": int(split.labels[i, k]),
            "history_dn": encode(n[: k + 1] - n[0]), "history_j": encode(j[: k + 1]),
            "history_u": encode(split.u[i, : k + 1]), "v0": encode(split.v0[i]),
            "row": encode(rows[0, -1]), "z": encode(z), "target": encode(target),
            "n_k": encode(n[k]), "n_next": encode(n_next), "n_true": encode(n[k + 1]),
            "j_k": encode(j[k]), "j_next": encode(j_next), "j_true": encode(j[k + 1]),
            "activation_rms": {name: float(value.to(torch.float32).pow(2).mean().sqrt())
                               for name, value in activations.items()},
            "attention": attention})

    @torch.no_grad()
    def weights(self, model, update: int) -> None:
        layers = []
        for name, parameter in model.named_parameters():
            if parameter.ndim != 2:
                continue
            value = parameter.detach()
            tall = value.shape[0] > value.shape[1]
            matrix = value.T if tall else value
            initial = self.initial[name].T if tall else self.initial[name]
            norm = float(value.norm())
            limit = float(value.abs().max())
            histogram = torch.histc(value.to(torch.float32).flatten().cpu(), bins=32, min=-limit, max=limit) \
                if limit > 0 else torch.zeros(32)
            initial_norm = float(self.initial[name].norm())
            layers.append({
                "name": name, "shape": list(value.shape), "norm": norm,
                "moved": float((value - self.initial[name]).norm()) / (initial_norm or 1.0),
                "absolute_moved": float((value - self.initial[name]).norm()),
                "step": float((value - self.previous[name]).norm()) / (norm or 1.0), "limit": limit,
                "w": signed_thumbnail(matrix), "dw": signed_thumbnail(matrix - initial),
                "histogram": [int(v) for v in histogram]})
            self.previous[name] = value.clone()
        if not self.moved["updates"] or self.moved["updates"][-1] != update:
            by_stage: dict[str, list[float]] = {}
            for layer in layers:
                by_stage.setdefault(stage_of(layer["name"]), []).append(layer["absolute_moved"])
            self.moved["updates"].append(update)
            for stage, values in by_stage.items():
                self.moved.setdefault(stage, []).append(sum(values) / len(values))
        write_json(self.directory / "weights.json", {"update": update, "layers": layers, "moved": self.moved})
