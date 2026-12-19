"""Tests that tie the parts of E002b together: defaults, the torch gather, and the two scores."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

import autonomous
import data
import loss as losses
import run_e002
import score_independent
import train as T

HERE = Path(__file__).resolve().parent


def test_the_recorded_defaults_are_the_settings_the_code_runs_with():
    defaults = json.loads((HERE / "defaults.json").read_text(encoding="utf-8"))
    settings = run_e002.settings_from(defaults)
    assert settings == T.Settings()
    assert json.loads(json.dumps(asdict(settings))) == defaults["settings"]
    assert (settings.consistency, settings.learning_rate, settings.batch_pairs, settings.seed) == (0.1, 3e-4, 128, 42)
    assert (settings.max_epochs, settings.patience, settings.clip_norm, settings.weight_decay) == (50, 8, 1.0, 0.01)
    assert defaults["planned_updates"] == 51450 and defaults["warmup_updates"] == 2572
    rates = [T.learning_rate(update, 51450, settings) for update in (2570, 2571, 2572)]
    assert rates[1] == pytest.approx(3e-4) and rates[0] < rates[1] and rates[2] <= rates[1]
    control = run_e002.settings_from(defaults, consistency=0.0)
    assert control.consistency == 0.0 and control.seed == settings.seed and control.model == settings.model
    assert defaults["departures_from_the_brief"] == []


def toy_stack(n_traj: int = 3, seed: int = 4) -> dict:
    generator = np.random.default_rng(seed)
    y = generator.standard_normal((n_traj, 641, 128))
    y[:, 0] = 0.0
    return {"y": y, "u": generator.standard_normal((n_traj, 640, 128)), "v0": generator.standard_normal((n_traj, 128)),
            "n0": generator.random((n_traj, 128)), "dt_au": 0.05}


def test_the_torch_gather_is_the_data_layers_reference_pair():
    stack = toy_stack()
    tensors = {name: torch.as_tensor(stack[name]) for name in ("y", "u", "v0")}
    starts = [0, 1, 6, 7, 8, 300, 630, 631]
    trajectories = [0, 1, 2, 0, 1, 2, 0, 1]
    window = losses.gather(tensors["y"], tensors["u"], tensors["v0"], torch.tensor(trajectories), torch.tensor(starts))
    for row, (i, k) in enumerate(zip(trajectories, starts)):
        reference = data.pair(stack, i, k)
        assert np.array_equal(window.y_hist[row].numpy(), reference["y_hist"]), k
        assert np.array_equal(window.u_hist[row].numpy(), reference["u_hist"]), k
        assert np.array_equal(window.u_future[row].numpy(), reference["u_future"]), k
        assert np.array_equal(window.y_target[row].numpy(), reference["y_target"]), k
        assert np.array_equal(window.v0[row].numpy(), stack["v0"][i])
    assert losses.LAST_PAIR_START == data.pair_starts()[-1] and losses.LAST_SINGLE_START == data.call_starts()[-1]
    assert len(data.pair_starts()) == 632 and len(data.call_starts()) == 633
    # The model's mask of later drive rows is the data layer's.
    model = T.Model(T.Config(), {"y_rms": 1.0, "u_rms": 1.0, "v0_rms": 1.0}, torch.zeros(128))
    assert np.array_equal(model.allowed.numpy().astype(bool), data.horizon_drive_mask().astype(bool))


def test_the_selection_score_is_the_reviewers_independent_one():
    generator = np.random.default_rng(6)
    families, drives = [], []
    for index in range(7):
        for drive in ("Z", "T+", "B-", "L", "W"):
            families.append(f"F{index}"); drives.append(drive)
    count = len(families)
    initial = generator.random((count, 128))
    solver = 0.01 * generator.standard_normal((count, 641, 128)).cumsum(axis=1) / 25
    solver[:, 0] = 0.0
    for row, drive in enumerate(drives):
        if drive == "Z":
            solver[row] = 0.0
        if drive == "L" and row < 10:
            solver[row] *= 1e-13                      # responses below ten floors
    predicted = solver + 0.002 * generator.standard_normal(solver.shape) * np.linspace(0, 1, 641)[None, :, None]
    predicted[:, 0] = 0.0
    driven = [drive != "Z" for drive in drives]
    mine = autonomous.score(predicted, solver, families, driven, floor=1e-12)
    theirs = score_independent.selection(initial[:, None, :] + predicted, initial[:, None, :] + solver, initial,
                                         families, drives, 1e-12)
    assert mine["valid"] and mine["score"] == pytest.approx(theirs["score"], rel=1e-9)
    found = [theirs[key] for key in ("medians", "horizon_medians") if key in theirs]
    if found:
        assert mine["medians"] == pytest.approx(list(found[0]), rel=1e-9)
    assert mine["counts"]["unresolved_driven_by_horizon"] == [2] * 5
