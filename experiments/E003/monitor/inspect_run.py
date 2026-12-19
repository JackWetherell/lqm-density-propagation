"""Write the history views B and C for a finished run, from its saved weights.

Runs trained before these views existed have a film (live.json) but no contributions.json or
sensitivity.json. This recomputes both from the checkpoint whose update matches the film, so the
three files show the same weights, and writes them beside the film. It changes no other file and
refuses a run whose monitor is still running.

    .venv/bin/python experiments/E003/monitor/inspect_run.py --run runs/E003/train/e003-lr1e-3-s46
"""
from __future__ import annotations

import argparse
import base64
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HERE)]
from e3_model import Config, Model  # noqa: E402
from monitor.writer import write_contributions, write_sensitivity  # noqa: E402

log = logging.getLogger("inspect_run")


def decode(o: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(o["b64"]), dtype="<" + np.dtype(o["dtype"]).str[1:]).reshape(o["shape"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="A run directory holding monitor/ and checkpoints/")
    parser.add_argument("--checkpoint", default="final.pt", help="Checkpoint file name; its update must be the film's")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    folder = args.run / "monitor"
    status = json.loads((folder / "status.json").read_text())
    if status["state"] == "running":
        raise SystemExit(f"{args.run}: the monitor is still running; its writer owns these files")
    live = json.loads((folder / "live.json").read_text())
    meta = json.loads((folder / "meta.json").read_text())
    saved = torch.load(args.run / "checkpoints" / args.checkpoint, map_location=args.device, weights_only=False)
    if saved["state"]["update"] != live["update"]:
        raise SystemExit(f"{args.checkpoint} holds update {saved['state']['update']}, the film update {live['update']}")
    describe = saved["describe"]
    model = Model(Config(**describe["config"]), describe["scales"], describe["scales"]["h_au"]).to(args.device)
    model.load_state_dict(saved["model"])
    sequences = [torch.as_tensor(decode(m["rows"]).copy(), device=args.device)[None].to(model.embed.weight.dtype)
                 for m in meta["live"]]
    write_contributions(folder, model, sequences, live["update"], live["epoch"])
    write_sensitivity(folder, model, sequences, live["update"], live["epoch"])
    log.info("%s: wrote contributions.json and sensitivity.json at update %d", args.run.name, live["update"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
