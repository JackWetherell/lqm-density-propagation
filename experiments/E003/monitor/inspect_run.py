"""Fill a finished run's pool: films and view B at its saved checkpoints, and view C.

While training, the writer picks the pool (the trajectories the page samples from) and writes
each one's film and view B after every epoch. View C is exact and slow, about 3 s a trajectory,
so training leaves it out: this tool adds it for every pool trajectory at each saved checkpoint
(initial.pt as epoch 0, then epoch-NNN.pt). For a run trained before the pool existed it first
picks the pool the writer would have picked, from the run's seed and its training and validation
data (the test split is never opened), and writes the films at the checkpoints as well.

It writes under monitor/pool/, keeps files already there unless --force, and refuses a run
whose monitor is still running. For a run whose weights.json shows each block's fused attention
matrix, it also rewrites that file with the matrix split into W_Q, W_K and W_V.

    .venv/bin/python experiments/E003/monitor/inspect_run.py --run runs/E003/train/e003-lr1e-3-s46
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE)]
from e3_model import Config, Model  # noqa: E402
from monitor.writer import (POOL_PER_DRIVE, choose_pool, pool_directory, trajectory_meta,  # noqa: E402
                            weight_layers, write_json, write_pool_film, write_pool_sensitivity)

log = logging.getLogger("inspect_run")


def decode(o: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(o["b64"]), dtype="<" + np.dtype(o["dtype"]).str[1:]).reshape(o["shape"])


def checkpoints(run: Path) -> list[tuple[int, Path]]:
    """Saved checkpoints by epoch: initial.pt is epoch 0, epoch-NNN.pt is epoch NNN."""
    found = [(0, run / "checkpoints" / "initial.pt")] if (run / "checkpoints" / "initial.pt").exists() else []
    found += [(int(p.stem.split("-")[1]), p) for p in (run / "checkpoints").glob("epoch-*.pt")]
    return sorted(found)


def load_model(path: Path, device: str) -> tuple[Model, dict]:
    saved = torch.load(path, map_location=device, weights_only=False)
    describe = saved["describe"]
    model = Model(Config(**describe["config"]), describe["scales"], describe["scales"]["h_au"]).to(device)
    model.load_state_dict(saved["model"])
    return model, saved["state"]


def pool_members(run: Path, folder: Path, device: str, scales: dict) -> list[dict]:
    """The pool's members from pool/index.json, picking and writing it first if the run has none.

    An index written before members carried their place in the split is rewritten from the same
    draw, after checking that the draw gives the same members in the same order.
    """
    index = pool_directory(folder) / "index.json"
    written = json.loads(index.read_text())["members"] if index.exists() else None
    if written is None or any("index" not in m for m in written):
        import run_e003

        data = run_e003.load(device)
        fields = run_e003.read_scales(run_e003.SCALES, data["source"])
        if fields != {k: v for k, v in scales.items() if k != "h_au"} or data["h"] != scales["h_au"]:
            raise SystemExit(f"{run}: the checkpoint's scales are not the dataset's")
        splits = {name: run_e003.split_from(data["stacks"][name], fields, data["h"], device)
                  for name in ("train", "validation")}
        seed = json.loads((run / "run.json").read_text())["settings"]["seed"]
        pool = choose_pool(splits, seed)
        if written is not None and [m["label"] for m in written] != [m["label"] for m in pool]:
            raise SystemExit(f"{run}: the seed's draw no longer gives the pool in {index}")
        pool_directory(folder).mkdir(exist_ok=True)
        write_json(index, {"seed": seed, "per_drive": POOL_PER_DRIVE,
                           "members": [trajectory_meta(splits[m["split"]], m["index"], m) for m in pool]})
        log.info("%s: picked a pool of %d from seed %d", run.name, len(pool), seed)
    return json.loads(index.read_text())["members"]


def split_weights(run: Path, folder: Path, device: str) -> None:
    """Rewrite weights.json with each block's fused attention matrix shown as W_Q, W_K and W_V.

    For a run written before the split. The thumbnails are rebuilt from final.pt and initial.pt;
    every matrix that is not split must come out as stored (int8 thumbnails within one step,
    figures to 1e-6) before anything is written. The stored change curve and each unchanged
    matrix's last step are kept; a checkpoint cannot give the last step of the split parts.
    """
    stored = json.loads((folder / "weights.json").read_text())
    if not any(layer["name"].endswith("attention.qkv.weight") for layer in stored["layers"]):
        return
    final, state = load_model(run / "checkpoints" / "final.pt", device)
    start, _ = load_model(run / "checkpoints" / "initial.pt", device)
    if state["update"] != stored["update"]:
        raise SystemExit(f"{run}: final.pt holds update {state['update']}, weights.json update {stored['update']}")
    matrices = lambda model: {name: p.detach() for name, p in model.named_parameters() if p.ndim == 2}
    layers = weight_layers(matrices(final), matrices(start), None)
    old = {layer["name"]: layer for layer in stored["layers"]}
    for layer in layers:
        if layer["name"] not in old:
            continue
        before = old[layer["name"]]
        for key in ("w", "dw"):
            a, b = decode(layer[key]).astype(int), decode(before[key]).astype(int)
            if a.shape != b.shape or np.abs(a - b).max() > 1 or abs(layer[key]["scale"] - before[key]["scale"]) > 1e-6 * before[key]["scale"]:
                raise SystemExit(f"{run}: {layer['name']} {key} does not match the stored thumbnail")
        for key in ("norm", "absolute_moved"):
            if abs(layer[key] - before[key]) > 1e-6 * max(abs(before[key]), 1e-12):
                raise SystemExit(f"{run}: {layer['name']} {key} {layer[key]} is not the stored {before[key]}")
        layer["step"] = before["step"]
    write_json(folder / "weights.json", {"update": stored["update"], "layers": layers, "moved": stored["moved"]})
    log.info("%s: weights.json now shows W_Q, W_K and W_V; the other %d matrices match", run.name,
             sum(layer["name"] in old for layer in layers))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="A run directory holding monitor/ and checkpoints/")
    parser.add_argument("--no-sensitivity", action="store_true", help="Write the films only, not view C")
    parser.add_argument("--force", action="store_true", help="Recompute files that already exist")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    folder = args.run / "monitor"
    if json.loads((folder / "status.json").read_text())["state"] == "running":
        raise SystemExit(f"{args.run}: the monitor is still running; its writer owns these files")
    saved = checkpoints(args.run)
    if not saved:
        raise SystemExit(f"{args.run}: no checkpoints")
    split_weights(args.run, folder, args.device)
    scales = torch.load(saved[0][1], map_location="cpu", weights_only=False)["describe"]["scales"]
    members = pool_members(args.run, folder, args.device, scales)
    pool = pool_directory(folder)
    for epoch, path in saved:
        film_wanted = args.force or not (pool / f"epoch-{epoch:03d}.json").exists()
        sensitivity_wanted = not args.no_sensitivity and (args.force or not (pool / f"sensitivity-{epoch:03d}.json").exists())
        if not (film_wanted or sensitivity_wanted):
            continue
        model, state = load_model(path, args.device)
        if state["epoch"] != epoch:
            raise SystemExit(f"{path} holds epoch {state['epoch']}, not {epoch}")
        sequences = [torch.as_tensor(decode(m["rows"]).copy(), device=args.device)[None].to(model.embed.weight.dtype)
                     for m in members]
        started = time.perf_counter()
        if film_wanted:
            write_pool_film(folder, model, sequences, state["update"], epoch)
        if sensitivity_wanted:
            write_pool_sensitivity(folder, model, sequences, state["update"], epoch)
        log.info("%s epoch %3d: %s%s in %.1f s", args.run.name, epoch, "film " if film_wanted else "",
                 "C" if sensitivity_wanted else "", time.perf_counter() - started)
    return 0


if __name__ == "__main__":
    sys.exit(main())
