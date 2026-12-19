"""Wiring of the E003 launcher on claude-data's synthetic Dataset v2 runs, CPU."""
from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

import e3_data
import e3_rollout as R
import e3_train as T
import run_e003
from e3_model import Config


@pytest.fixture
def loaded(base_run):
    return run_e003.load("cpu", base_run.run_dir, base_run.index_path, base_run.tables)


def scales_of(loaded):
    fitted = e3_data.fit_scales(loaded["stacks"]["train"], loaded["h"])
    return {name: float(getattr(fitted, name)) for name in ("sigma_n", "sigma_j", "sigma_v", "s_n", "s_j")}


def test_loading_opens_no_test_family_and_keeps_the_splits(loaded):
    stacks = loaded["stacks"]
    assert set(stacks) == {"train", "validation"}
    assert all(f.startswith("T") for f in stacks["train"]["family"])
    assert all(f.startswith("V") for f in stacks["validation"]["family"])


def test_rows_from_the_rollout_equal_the_data_layer_tokens(loaded):
    stack = loaded["stacks"]["validation"]
    tokens = e3_data.tokens(stack["n"], stack["j"], stack["v0"], stack["u"])
    rows = R.rows_from_states(torch.as_tensor(stack["n"][:, :-1]), torch.as_tensor(stack["j"][:, :-1]),
                              torch.as_tensor(stack["v0"]), torch.as_tensor(stack["u"]))
    assert np.array_equal(rows.numpy(), tokens)


def test_branch_inputs_part_at_the_second_switch_and_match_the_delayed_sustained_drive(loaded):
    scales = scales_of(loaded)
    stack = loaded["stacks"]["validation"]
    split = run_e003.split_from(stack, scales, loaded["h"], "cpu")
    branches = run_e003.branch_inputs(stack, split)
    drives = [stack["drive"][t] for t in branches.index.tolist()]
    assert sorted(set(drives)) == ["D", "P"] and len(drives) == 2 * len(set(stack["family"]))
    for row, t in enumerate(branches.index.tolist()):
        J = int(stack["J"][t])
        assert int(branches.branch_frame[row]) == J
        assert torch.equal(branches.u_alternative[row, :J], split.u[t, :J])
        assert not torch.equal(branches.u_alternative[row, J:], split.u[t, J:])
        # identical history through the branch frame, so both branches start from one state
        assert torch.allclose(branches.n_alternative[row, : J + 1], split.n[t, : J + 1], rtol=0, atol=1e-14)
        assert torch.allclose(branches.j_alternative[row, : J + 1], split.j[t, : J + 1], rtol=0, atol=1e-14)


def test_fixed_examples_take_the_first_family_of_each_class(loaded):
    stack = loaded["stacks"]["train"]
    picked = run_e003.fixed_examples(stack, "train", (("symmetric", "P"), ("asymmetric", "D"), ("nothing", "Z")))
    assert [p["cls"] for p in picked] == ["symmetric", "asymmetric"]
    assert all(stack["drive"][p["index"]] == p["drive"] for p in picked)


def test_scales_fitted_on_another_index_are_refused(loaded, tmp_path):
    fitted = e3_data.fit_scales(loaded["stacks"]["train"], loaded["h"])
    wrong = replace(fitted, index_digest="0" * 64)
    wrong.save(tmp_path / "scales.json")
    with pytest.raises(RuntimeError):
        run_e003.read_scales(tmp_path / "scales.json", loaded["source"])
    fitted.save(tmp_path / "right.json")
    assert run_e003.read_scales(tmp_path / "right.json", loaded["source"])["s_n"] == fitted.s_n


def test_training_beyond_the_approved_budget_is_refused():
    with pytest.raises(SystemExit):
        run_e003.main(["--max-epochs", "101", "--run-dir", "x"])


def test_a_short_training_runs_end_to_end_on_the_synthetic_dataset(loaded, tmp_path):
    scales = scales_of(loaded)
    stacks, h = loaded["stacks"], loaded["h"]
    training = run_e003.split_from(stacks["train"], scales, h, "cpu")
    validation = run_e003.split_from(stacks["validation"], scales, h, "cpu")
    settings = T.Settings(model=Config(width=32, blocks=1, head_width=16), batch_trajectories=5, max_epochs=2,
                          warmup_updates=2, train_rollout_every=1)
    state = T.train(settings, scales, h, training, validation, tmp_path / "run",
                    branches=run_e003.branch_inputs(stacks["validation"], validation))
    assert state["stopped"] == "the planned epochs are complete" and state["update"] == 2 * 3
    assert asdict(settings)["max_epochs"] == 2


def test_baseline_summary_gives_each_split_method_and_field(loaded):
    scales = scales_of(loaded)
    summary = run_e003.baseline_summary(loaded["stacks"], scales, loaded["h"])
    assert set(summary) == {"train", "validation"}
    for split in summary.values():
        assert set(split) == {"copy", "linear", "quadratic"}
        assert all(np.isfinite(split[m][q]) and split[m][q] >= 0 for m in split for q in ("n", "j"))
