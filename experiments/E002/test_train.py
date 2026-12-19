"""Tests of the E002b training loop on toy data: schedule, checkpoints, resuming, selection."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

import train as T

SCALES = {"y_rms": 0.02, "u_rms": 0.05, "v0_rms": 0.9}
X = (np.arange(128) - 63.5) * 0.2


def split(n_traj: int, seed: int) -> T.Split:
    generator = torch.Generator().manual_seed(seed)
    t = torch.arange(641, dtype=torch.float64)[None, :, None] * 0.05
    phase = torch.rand(n_traj, 1, 1, generator=generator, dtype=torch.float64)
    shape = torch.exp(-torch.linspace(-3, 3, 128, dtype=torch.float64) ** 2)[None, None, :]
    y = 0.02 * torch.sin(2.0 * t + phase) * shape * torch.linspace(-1, 1, 128, dtype=torch.float64)
    y = y - y[:, :1]                                   # zero response at the start
    u = torch.zeros(n_traj, 640, 128, dtype=torch.float64)
    u[:, :20] = 0.03 * torch.linspace(-1, 1, 128, dtype=torch.float64)
    u[0] = 0.0                                         # one undriven trajectory
    y[0] = 0.0
    v0 = -torch.rand(n_traj, 128, generator=generator, dtype=torch.float64)
    return T.Split(y, u, v0, torch.rand(n_traj, 128, generator=generator, dtype=torch.float64),
                   [f"F{index // 2}" for index in range(n_traj)], ["Z"] + ["T+"] * (n_traj - 1))


def pairs(n_traj: int, count: int = 16):
    def epoch(number: int):
        generator = np.random.Generator(np.random.PCG64([7, number]))
        return (generator.integers(0, n_traj, count), generator.integers(0, 632, count),
                np.where(generator.random(count) < 0.2, 0.5, 1.0))
    return epoch


# A small network keeps these tests to seconds. The loop does not depend on the size.
SMALL = T.Config(width=32, heads=2, mlp_width=64, blocks=1, condition_width=8)
SETTINGS = T.Settings(max_epochs=3, batch_pairs=8, patience=8, periodic_epochs=2, precision="float64",
                      model=SMALL)


def run(tmp_path, name="run", settings=SETTINGS, **kwargs):
    return T.train(settings, SCALES, X, split(4, 1), split(4, 2), pairs(4), 1e-12, tmp_path / name,
                   record={"source": "test"}, **kwargs)


def weights(path):
    return torch.load(path, weights_only=False)["model"]


def test_the_learning_rate_warms_up_linearly_then_falls_to_zero_on_a_cosine():
    settings = T.Settings()
    planned = 1000
    rates = [T.learning_rate(update, planned, settings) for update in range(planned)]
    assert rates[0] == pytest.approx(3e-4 / 50) and rates[49] == pytest.approx(3e-4)
    assert max(rates) == pytest.approx(3e-4) and np.argmax(rates) == 49
    assert all(b > a for a, b in zip(rates[:49], rates[1:50]))
    assert all(b < a for a, b in zip(rates[50:-1], rates[51:]))
    assert rates[50 + 475] == pytest.approx(1.5e-4, rel=1e-2)      # half way down the cosine
    assert T.learning_rate(planned, planned, settings) == pytest.approx(0.0, abs=1e-12)


def test_weight_decay_is_on_weight_matrices_only():
    model = T.Model(T.Config(), SCALES, torch.as_tensor(X))
    optim = T.optimiser(model, T.Settings())
    decayed, plain = optim.param_groups
    assert decayed["weight_decay"] == 0.01 and plain["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decayed["params"]) and all(p.ndim == 1 for p in plain["params"])
    assert sum(p.numel() for group in optim.param_groups for p in group["params"]) == 3_214_088
    assert optim.defaults["betas"] == (0.9, 0.999)


def test_a_run_trains_validates_and_keeps_its_checkpoints(tmp_path):
    state = run(tmp_path)
    assert state["epoch"] == 3 and state["update"] == 6 and state["planned_updates"] == 6
    assert state["stopped"] == "the planned epochs are complete"
    assert [entry["epoch"] for entry in state["history"]] == [1, 2, 3]
    assert all(math.isfinite(entry["train_loss"]) and entry["valid"] for entry in state["history"])
    names = sorted(path.name for path in (tmp_path / "run" / "checkpoints").iterdir())
    assert names == ["best.pt", "epoch-002.pt", "final.pt", "initial.pt", "latest.pt"]
    best = min(state["history"], key=lambda entry: (entry["score"], entry["epoch"]))
    assert state["best"] == {"epoch": best["epoch"], "score": best["score"]}
    saved = torch.load(tmp_path / "run" / "checkpoints" / "best.pt", weights_only=False)
    assert saved["state"]["epoch"] == best["epoch"]
    assert saved["describe"]["scales"]["y_rms"] == pytest.approx(0.02)
    assert saved["describe"]["config"]["width"] == 32 and saved["describe"]["parameters"]["total"] > 0
    assert json.loads((tmp_path / "run" / "history.json").read_text())[-1]["epoch"] == 3
    # The initial weights are kept, and training moved away from them.
    assert not torch.equal(weights(tmp_path / "run" / "checkpoints" / "initial.pt")["readout.weight"],
                           weights(tmp_path / "run" / "checkpoints" / "final.pt")["readout.weight"])


def test_two_runs_from_one_seed_are_identical_and_another_seed_differs(tmp_path):
    run(tmp_path, "a")
    run(tmp_path, "b")
    first, second = (weights(tmp_path / name / "checkpoints" / "final.pt") for name in "ab")
    assert all(torch.equal(first[key], second[key]) for key in first)
    run(tmp_path, "c", settings=T.Settings(**{**SETTINGS.__dict__, "seed": 43}))
    assert not torch.equal(first["embed.weight"], weights(tmp_path / "c" / "checkpoints" / "final.pt")["embed.weight"])
    # The initial weights depend on the seed alone, so lambda = 0 starts where lambda = 0.1 does.
    run(tmp_path, "d", settings=T.Settings(**{**SETTINGS.__dict__, "consistency": 0.0}))
    start, other = (weights(tmp_path / name / "checkpoints" / "initial.pt") for name in "ad")
    assert all(torch.equal(start[key], other[key]) for key in start)
    assert not torch.equal(first["embed.weight"], weights(tmp_path / "d" / "checkpoints" / "final.pt")["embed.weight"])


def test_a_resumed_run_gives_the_weights_of_an_uninterrupted_one(tmp_path):
    run(tmp_path, "whole")
    partial = run(tmp_path, "resumed", stop_after_epoch=1)
    assert partial["epoch"] == 1 and partial["stopped"] is None
    finished = run(tmp_path, "resumed", resume=True)
    assert finished["epoch"] == 3 and len(finished["history"]) == 3
    whole, resumed = (weights(tmp_path / name / "checkpoints" / "final.pt") for name in ("whole", "resumed"))
    assert all(torch.equal(whole[key], resumed[key]) for key in whole)


def test_a_run_is_never_overwritten_and_a_resume_must_match(tmp_path):
    run(tmp_path, "one", stop_after_epoch=1)
    with pytest.raises(FileExistsError):
        run(tmp_path, "one")
    with pytest.raises(RuntimeError, match="other settings"):
        run(tmp_path, "one", settings=T.Settings(**{**SETTINGS.__dict__, "consistency": 0.0}), resume=True)
    with pytest.raises(FileNotFoundError):
        run(tmp_path, "none", resume=True)


def test_training_stops_after_the_patience_and_keeps_the_earlier_checkpoint_on_a_tie(tmp_path, monkeypatch):
    scores = iter([0.5, 0.5, 0.6, 0.7])

    def fake(model, split, floor):
        value = next(scores)
        return ({"score": value, "valid": True, "medians": [value] * 5},
                torch.zeros(1, 641, 128), torch.zeros(1, 640))

    monkeypatch.setattr(T, "validate", fake)
    settings = T.Settings(**{**SETTINGS.__dict__, "max_epochs": 10, "patience": 3})
    state = run(tmp_path, settings=settings)
    assert state["best"] == {"epoch": 1, "score": 0.5}          # the tie at epoch 2 does not replace it
    assert state["epoch"] == 4 and state["stopped"] == "no improvement in 3 checks"


def test_an_invalid_rollout_never_becomes_the_best_checkpoint(tmp_path, monkeypatch):
    def fake(model, split, floor):
        return ({"score": None, "valid": False, "medians": [None] * 5},
                torch.zeros(1, 641, 128), torch.zeros(1, 640))

    monkeypatch.setattr(T, "validate", fake)
    state = run(tmp_path)
    assert state["best"] is None and not (tmp_path / "run" / "checkpoints" / "best.pt").exists()


class Watcher:
    """A monitor that looks at everything and must change nothing."""

    def __init__(self) -> None:
        self.updates, self.validations, self.started, self.finished = [], 0, False, False

    def start(self, model, state):
        self.started = True

    def update(self, model, scalars):
        self.updates.append(scalars)
        with torch.no_grad():       # a forward pass of its own, as the real monitor makes
            model.eval()
            model(torch.zeros(1, 8, 128, dtype=torch.float64), torch.zeros(1, 8, 128, dtype=torch.float64),
                  torch.zeros(1, 128, dtype=torch.float64), torch.zeros(1, 7, 128, dtype=torch.float64))
            model.train()

    def validated(self, model, state, scored, predicted, validation):
        self.validations += 1

    def finish(self, model, state):
        self.finished = True


def test_a_monitor_sees_every_update_and_leaves_training_bit_for_bit_unchanged(tmp_path):
    run(tmp_path, "plain")
    watcher = Watcher()
    run(tmp_path, "watched", monitor=watcher)
    plain, watched = (weights(tmp_path / name / "checkpoints" / "final.pt") for name in ("plain", "watched"))
    assert all(torch.equal(plain[key], watched[key]) for key in plain)
    assert watcher.started and watcher.finished and watcher.validations == 3 and len(watcher.updates) == 6
    first = watcher.updates[0]
    assert first["update"] == 1 and first["loss"] == pytest.approx(first["fit"] + 0.1 * first["overlap"])
    assert first["gradient_norm"] > 0 and {"embed", "blocks.0", "readout", "condition_in"} <= set(first["gradient_norms"])
    assert first["gradient_norm"] == pytest.approx(math.sqrt(sum(v**2 for v in first["gradient_norms"].values())))
