"""Tests of the E003 training loop on tiny trajectories from the independent spectral route, CPU.

The trajectories are real lattice physics (E001's reviewer route) on the v2 grid with 20
intervals, so the field-change references can be built the way the plan builds them.
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "E001"))
import independent  # noqa: E402

import e3_model as M  # noqa: E402
import e3_rollout as R  # noqa: E402
import e3_score as S  # noqa: E402
import e3_train as T  # noqa: E402

H, K, A, J = 0.1, 20, 4, 10
X = independent.grid(128, 0.2)
SMALL = M.Config(width=32, blocks=1, head_width=16)


def drives(wells, slope):
    centres = [c for _, c, _ in wells]
    bump = lambda c: 0.16 * np.exp(-((X - c) ** 2) / (2 * 0.55**2))
    right, left = bump(max(centres) + 0.5), bump(min(centres) - 0.5)
    k = np.arange(K)[:, None]
    tilt = slope * X
    return {"Z": np.zeros((K, 128)), "C": np.tile(tilt, (K, 1)), "P": np.where((k >= A) & (k < J), tilt, 0.0),
            "L": np.tile(right, (K, 1)), "D": np.where(k < A, 0.0, np.where(k < J, right, right + left))}


FAMILIES = {
    "S1": ("train", "single", ((2.4, -0.2, 1.2),), 0.06),
    "S2": ("train", "single", ((2.8, 0.4, 1.1),), -0.08),
    "D1": ("validation", "symmetric", ((2.0, -1.5, 0.9), (2.0, 1.5, 0.9)), 0.05),
    "A1": ("validation", "asymmetric", ((2.2, -1.4, 0.9), (1.8, 1.6, 1.0)), -0.07),
}


def dataset():
    out = {"train": {}, "validation": {}}
    for family, (split, cls, wells, slope) in FAMILIES.items():
        v0 = independent.gaussian_wells(X, wells)
        for drive, u in drives(wells, slope).items():
            ref = independent.one_electron_spectral(X, v0, u, H)
            out[split].setdefault("items", []).append((family, cls, drive, ref["n"], ref["j_link"], v0, u))
    return out


DATA = dataset()


def stack(items):
    n = np.stack([i[3] for i in items]); j = np.stack([i[4] for i in items])
    v0 = np.stack([i[5] for i in items]); u = np.stack([i[6] for i in items])
    return n, j, v0, u, [i[0] for i in items], [i[1] for i in items], [i[2] for i in items]


def scales():
    n, j, v0, u, *_ = stack(DATA["train"]["items"])
    rate = lambda q: math.sqrt(np.mean((np.diff(q, axis=1) / H) ** 2))
    return {"sigma_n": math.sqrt(np.mean(n**2)), "sigma_j": math.sqrt(np.mean(j**2)),
            "sigma_v": math.sqrt(np.mean((v0[:, None] + u) ** 2)), "s_n": rate(n), "s_j": rate(j)}


SCALES = scales()


def splits():
    out = []
    for name in ("train", "validation"):
        n, j, v0, u, families, classes, drive_ids = stack(DATA[name]["items"])
        out.append(T.make_split(n, j, v0, u, families, classes, drive_ids, SCALES, H, "cpu"))
    return out


def branch_inputs(validation: T.Split) -> T.Branches:
    """P: keep the tilt on after J (reference: C delayed by A). D: withhold the second bump (L delayed)."""
    index, u_alt, n_alt, j_alt = [], [], [], []
    drives_ = np.asarray(validation.drives)
    for t, (family, drive) in enumerate(zip(validation.families, validation.drives)):
        if drive not in ("P", "D"):
            continue
        source = "C" if drive == "P" else "L"
        s = int(np.flatnonzero((np.asarray(validation.families) == family) & (drives_ == source))[0])
        alt = validation.u[s].clone()
        alt[:A] = 0.0
        delayed = lambda q: torch.cat([q[s, :1].expand(A, -1), q[s, : K + 1 - A]])
        index.append(t); u_alt.append(alt); n_alt.append(delayed(validation.n)); j_alt.append(delayed(validation.j))
    return T.Branches(torch.tensor(index), torch.stack(u_alt), torch.stack(n_alt), torch.stack(j_alt),
                      torch.full((len(index),), J))


def settings(**changes):
    return T.Settings(model=SMALL, batch_trajectories=5, max_epochs=3, warmup_updates=2,
                      train_rollout_every=2, checkpoint_every=2, **changes)


def test_counterfactual_references_equal_the_delayed_sustained_drives():
    _, validation = splits()
    b = branch_inputs(validation)
    for row, t in enumerate(b.index.tolist()):
        drive = validation.drives[t]
        source_u = b.u_alternative[row]
        v0 = validation.v0[t].numpy()
        ref = independent.one_electron_spectral(X, v0, source_u.numpy(), H)
        np.testing.assert_allclose(b.n_alternative[row].numpy(), ref["n"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(b.j_alternative[row].numpy(), ref["j_link"], rtol=0, atol=1e-12)
        # identical through the branch frame, different afterwards
        assert torch.allclose(b.n_alternative[row, : J + 1], validation.n[t, : J + 1], atol=1e-12), drive
        assert not torch.allclose(b.j_alternative[row, J + 1], validation.j[t, J + 1], atol=1e-9), drive


def test_schedule_warms_up_then_decays_to_the_floor():
    s = T.Settings()
    planned = 3500
    assert T.learning_rate(0, planned, s) == pytest.approx(1e-3 / 175)
    assert T.learning_rate(174, planned, s) == pytest.approx(1e-3)
    assert T.learning_rate(planned - 1, planned, s) == pytest.approx(1e-4)
    rates = [T.learning_rate(u, planned, s) for u in range(planned)]
    assert max(rates) == pytest.approx(1e-3) and min(rates[175:]) == pytest.approx(1e-4)


def test_epoch_order_is_a_permutation_fixed_by_seed_and_epoch():
    a, b = T.epoch_order(42, 3, 840), T.epoch_order(42, 3, 840)
    assert np.array_equal(a, b) and sorted(a.tolist()) == list(range(840))
    assert not np.array_equal(a, T.epoch_order(42, 4, 840))


def test_untrained_model_scores_one_in_both_fields_and_copying_in_the_loss(tmp_path):
    training, validation = splits()
    state = T.train(settings(), SCALES, H, training, validation, tmp_path / "run",
                    branches=branch_inputs(validation), stop_after_epoch=0)
    first = state["history"][0]
    assert first["epoch"] == 0
    assert first["rollout"]["validation"]["score"] == pytest.approx(1.0)
    assert first["rollout"]["train"]["median_R_n"] == pytest.approx(1.0)
    targets = training.targets.numpy()
    copy_loss = 0.5 * (np.mean(targets[..., :128] ** 2) + np.mean(targets[..., 128:] ** 2))
    assert first["exact"]["train"]["loss"] == pytest.approx(copy_loss)
    # an untrained model ignores the field change entirely, so every branch error is one
    assert first["branches"]["j"]["1"]["median"] == pytest.approx(1.0)


def test_history_holds_both_splits_switch_shares_and_branch_tests(tmp_path):
    training, validation = splits()
    state = T.train(settings(), SCALES, H, training, validation, tmp_path / "run", branches=branch_inputs(validation))
    history = state["history"]
    assert [e["epoch"] for e in history] == [0, 1, 2, 3]
    assert state["update"] == 3 * 2 and state["stopped"] == "the planned epochs are complete"
    for entry in history:
        for split in ("train", "validation"):
            for q in ("n", "j"):
                share = entry["exact"][split][q]["share_switch_intervals"]
                assert 0.0 <= share <= 1.0
        assert "validation" in entry["rollout"] and set(entry["branches"]) == {"n", "j"}
        assert ("train" in entry["rollout"]) == (entry["epoch"] % 2 == 0)
        physical = entry["rollout"]["validation"]["physical"]
        assert {"negative_mass_bulk", "negative_mass_tail", "feasibility_violations_bulk",
                "feasibility_violations_tail", "continuity_rms_bulk", "continuity_rms_tail"} <= set(physical)
    best = state["best"]
    assert best["epoch"] >= 1 and best["score"] == min(e["rollout"]["validation"]["score"] for e in history[1:])
    files = {p.name for p in (tmp_path / "run" / "checkpoints").iterdir()}
    assert {"initial.pt", "best.pt", "latest.pt", "final.pt", "epoch-002.pt"} <= files
    assert (tmp_path / "run" / "history.json").exists()


def test_resume_reproduces_an_uninterrupted_run(tmp_path):
    training, validation = splits()
    whole = T.train(settings(), SCALES, H, training, validation, tmp_path / "whole")
    T.train(settings(), SCALES, H, training, validation, tmp_path / "parts", stop_after_epoch=1)
    T.train(settings(), SCALES, H, training, validation, tmp_path / "parts", resume=True)
    a = torch.load(tmp_path / "whole" / "checkpoints" / "final.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "parts" / "checkpoints" / "final.pt", weights_only=False)["model"]
    assert all(torch.equal(a[key], b[key]) for key in a)
    assert whole["update"] == 6


class Watcher:
    """A monitor that reads everything it is given and changes nothing."""

    def __init__(self):
        self.calls = []

    def start(self, model, state, training, validation):
        self.calls.append("start")
        _ = [p.detach().sum() for p in model.parameters()]

    def update(self, model, values):
        self.calls.append("update")
        _ = sum(float(p.detach().abs().sum()) for p in model.parameters())

    def evaluated(self, model, state, rollouts):
        self.calls.append("evaluated")

    def finish(self, model, state):
        self.calls.append("finish")


def test_monitor_changes_nothing(tmp_path):
    training, validation = splits()
    T.train(settings(), SCALES, H, training, validation, tmp_path / "plain")
    watcher = Watcher()
    T.train(settings(), SCALES, H, training, validation, tmp_path / "watched", monitor=watcher)
    a = torch.load(tmp_path / "plain" / "checkpoints" / "final.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "watched" / "checkpoints" / "final.pt", weights_only=False)["model"]
    assert all(torch.equal(a[key], b[key]) for key in a)
    assert watcher.calls[0] == "start" and watcher.calls[-1] == "finish" and "update" in watcher.calls


def test_a_batch_can_be_overfitted():
    training, _ = splits()
    torch.manual_seed(0)
    model = M.Model(M.Config(width=64, blocks=2, head_width=16), SCALES, H)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = M.loss_terms(model(training.rows.float()), training.targets)["loss"]
        first = first if first is not None else float(loss.detach())
        optim.zero_grad(); loss.backward(); optim.step()
    assert float(loss.detach()) < 0.05 * first


def test_refuses_an_existing_run_and_an_uneven_batch(tmp_path):
    training, validation = splits()
    (tmp_path / "run").mkdir()
    with pytest.raises(FileExistsError):
        T.train(settings(), SCALES, H, training, validation, tmp_path / "run")
    with pytest.raises(ValueError):
        T.train(T.Settings(model=SMALL, batch_trajectories=3), SCALES, H, training, validation,
                tmp_path / "other")


def test_rollout_from_exact_prefix_is_used_for_branches_not_solver_states_after_the_branch():
    training, validation = splits()
    torch.manual_seed(1)
    model = M.Model(SMALL, SCALES, H)
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.05)
    b = branch_inputs(validation)
    i = b.index
    out = R.branches(model, validation.n[i], validation.j[i], validation.v0[i], validation.u[i],
                     b.u_alternative, b.branch_frame, 8)
    spoiled = validation.n.clone()
    spoiled[:, J + 1:] = 9.0
    again = R.branches(model, spoiled[i], validation.j[i], validation.v0[i], validation.u[i],
                       b.u_alternative, b.branch_frame, 8)
    assert torch.equal(out["n_actual"], again["n_actual"])
    same = R.branches(model, validation.n[i], validation.j[i], validation.v0[i], validation.u[i],
                      validation.u[i], b.branch_frame, 8)
    assert torch.equal(same["n_actual"], same["n_alternative"])


def test_weight_decay_applies_to_matrices_only():
    model = M.Model(SMALL, SCALES, H)
    groups = T.optimiser(model, T.Settings()).param_groups
    decayed = {id(p) for p in groups[0]["params"]}
    assert groups[0]["weight_decay"] == 0.01 and groups[1]["weight_decay"] == 0.0
    for name, p in model.named_parameters():
        assert (id(p) in decayed) == (p.ndim >= 2), name
    assert id(model.marker) not in decayed and id(model.readout.bias) not in decayed


def test_summaries_keep_absent_and_nonfinite_values_apart():
    out = T.summarise(np.array([0.5, np.nan, np.inf, 1.5]))
    assert out == {"median": 1.5, "max": 1.5, "nonfinite": 1, "absent": 1}
