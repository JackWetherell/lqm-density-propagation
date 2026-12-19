"""Tests of the E003 evaluation, on claude-data's synthetic Dataset v2 run and the CPU.

Each test carries a deliberately broken input that it must catch: a prediction one frame late,
a drive that differs before the branch, a reference whose prefix is shifted, values given per
trajectory instead of per family, a planted NaN, masks with a gap or an overlap, a density
scaled off its particle number, a perturbation that is not zero-sum, and a field that fails
while the other is strong.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

import e3_data
import e3_eval as E
import e3_score as S
import e3_train as T
import run_e003
from e3_model import Config, Model

THRESHOLDS = {"resolved_min": 1e-4, "tail_level": 1e-3, "number_error": 0.01, "negative_mass": 1e-3,
              "continuity_ratio": 10.0, "feasibility": 0}
TINY = Config(width=32, blocks=1, head_width=16)


@pytest.fixture(scope="module")
def world(base_run):
    """The synthetic stacks and splits, with scales fitted on their training families."""
    loaded = run_e003.load("cpu", base_run.run_dir, base_run.index_path, base_run.tables)
    fitted = e3_data.fit_scales(loaded["stacks"]["train"], loaded["h"])
    scales = {name: float(getattr(fitted, name)) for name in ("sigma_n", "sigma_j", "sigma_v", "s_n", "s_j")}
    h = loaded["h"]
    splits = {name: run_e003.split_from(loaded["stacks"][name], scales, h, "cpu") for name in ("train", "validation")}
    return {"stacks": loaded["stacks"], "splits": splits, "scales": scales, "h": h}


def tiny_model(world, seed: int = 0, readout_std: float = 0.02) -> Model:
    """A small network whose readout is not zero, so it responds to its inputs."""
    torch.manual_seed(seed)
    model = Model(TINY, world["scales"], world["h"])
    torch.nn.init.normal_(model.readout.weight, std=readout_std)
    return model.eval()


def frozen(stack):
    return (np.repeat(stack["n"][:, :1], stack["n"].shape[1], axis=1),
            np.repeat(stack["j"][:, :1], stack["j"].shape[1], axis=1))


# ---- perfect and frozen predictions

def test_perfect_prediction_scores_zero_and_frozen_scores_one(world):
    stack = world["stacks"]["validation"]
    exact, _ = E.primary(stack["n"], stack["j"], stack, 1e-4, resamples=200)
    assert exact["median_R_n"] == 0 and exact["median_R_j"] == 0 and exact["checkpoint_score"] == 0
    assert exact["interval_R_n"]["high"] == 0 and exact["verdict"]["beats_frozen"]
    still, arrays = E.primary(*frozen(stack), stack, 1e-4, resamples=200)
    driven = np.isin(arrays["drive"], S.DRIVEN)
    np.testing.assert_allclose(arrays["R_n"][driven], 1.0, rtol=1e-14)
    np.testing.assert_allclose(arrays["R_j"][driven], 1.0, rtol=1e-14)
    assert still["checkpoint_score"] == pytest.approx(1.0) and not still["verdict"]["beats_frozen"]
    # Planted: the solver's own frames one step late. It must not score zero.
    late_n = np.concatenate([stack["n"][:, :1], stack["n"][:, :-1]], axis=1)
    late_j = np.concatenate([stack["j"][:, :1], stack["j"][:, :-1]], axis=1)
    late, arrays = E.primary(late_n, late_j, stack, 1e-4, resamples=200)
    assert (arrays["R_n"][driven] > 0).all() and (arrays["R_j"][driven] > 0).all() and late["median_R_n"] > 0


def test_z_is_reported_by_absolute_error_and_drift_and_never_as_a_ratio(world):
    stack = world["stacks"]["validation"]
    summary, arrays = E.primary(*frozen(stack), stack, 1e-4, resamples=200)
    zero = arrays["drive"] == "Z"
    assert np.isnan(arrays["R_n"][zero]).all() and summary["resolved_Z"] == {"n": 0, "j": 0}
    assert summary["Z"]["n"]["drift"]["max"] == 0.0
    # Planted: a Z prediction that drifts by 1e-3 per site shows as drift and absolute error.
    n_hat = stack["n"].copy()
    n_hat[zero, 1:] += 1e-3
    summary, _ = E.primary(n_hat, stack["j"], stack, 1e-4, resamples=200)
    assert summary["Z"]["n"]["drift"]["min"] == pytest.approx(0.128) and summary["Z"]["n"]["absolute"]["min"] > 0.1


# ---- the verdict

def test_verdict_needs_both_fields_and_the_upper_ends_below_one():
    good = {"median": 0.2, "high": 0.3}
    assert E.verdict(good, good)["beats_frozen"]
    # Planted: the current fails while the density is strong. One field cannot hide the other.
    assert not E.verdict({"median": 0.01, "high": 0.02}, {"median": 1.4, "high": 1.9})["beats_frozen"]
    assert not E.verdict(good, {"median": 0.9, "high": 1.05})["beats_frozen"]
    assert E.verdict({"median": 0.05, "high": 0.08}, good)["level_of_median"] == {"n": "strong", "j": "useful"}


# ---- bootstrap intervals

def test_bootstrap_interval_contains_the_estimate_and_resamples_whole_families_within_classes():
    rng = np.random.default_rng(1)
    classes = np.repeat(["single", "symmetric", "asymmetric"], 12)
    values = rng.lognormal(-1.5, 0.5, 36)
    result = E.interval(values, classes, resamples=2000)
    assert result["low"] <= result["median"] <= result["high"] and result["low"] < result["high"]
    assert result["families"] == 36 and result["per_class"] == {"single": 12, "symmetric": 12, "asymmetric": 12}
    # Two classes of 18 families, constant within each: resampling within classes keeps 18 and 18,
    # so every resampled median is 5. Resampling across classes would widen the interval.
    split = np.r_[np.zeros(18), np.full(18, 10.0)]
    two = np.repeat(["a", "b"], 18)
    within = E.interval(split, two, resamples=2000)
    assert within["low"] == within["high"] == 5.0
    across = E.interval(split, np.full(36, "all"), resamples=2000)
    assert across["low"] < 5.0 < across["high"]
    # Planted: values given per trajectory (five per family) against one class per family.
    with pytest.raises(ValueError):
        E.interval(np.repeat(values, 5), classes)


def test_intervals_of_the_primary_cover_the_families_of_each_class(world):
    stack = world["stacks"]["validation"]
    n_hat, j_hat = frozen(stack)
    summary, arrays = E.primary(0.5 * stack["n"] + 0.5 * n_hat, 0.5 * stack["j"] + 0.5 * j_hat, stack, 1e-4,
                                resamples=500)
    families = sorted(set(stack["family"]))
    assert sorted(arrays["family_ids"].tolist()) == families
    assert summary["interval_R_n"]["families"] == len(families)
    expected = {c: sum(1 for f in families if E.family_classes(stack["family"], stack["class"])[f] == c)
                for c in set(stack["class"])}
    assert summary["interval_R_n"]["per_class"] == expected
    for q in ("n", "j"):
        i = summary[f"interval_R_{q}"]
        assert i["low"] <= summary[f"median_R_{q}"] <= i["high"]
    # Planted: a family labelled with two classes is refused.
    wrong = list(stack["class"])
    wrong[0] = "symmetric" if wrong[0] != "symmetric" else "single"
    with pytest.raises(ValueError):
        E.family_classes(stack["family"], wrong)


# ---- non-finite predictions

def test_a_planted_nonfinite_value_is_counted_and_kept_in_every_count(world):
    stack = world["stacks"]["validation"]
    n_hat, j_hat = stack["n"].copy(), stack["j"].copy()
    driven = stack["trajectory_ids"].index(next(t for t, d in zip(stack["trajectory_ids"], stack["drive"]) if d == "P"))
    zero = stack["trajectory_ids"].index(next(t for t, d in zip(stack["trajectory_ids"], stack["drive"]) if d == "Z"))
    n_hat[driven, 50, 7] = np.nan
    j_hat[zero, 99, 3] = np.inf
    summary, arrays = E.primary(n_hat, j_hat, stack, 1e-4, resamples=200)
    assert summary["trajectories"] == len(stack["trajectory_ids"]) and arrays["R_n"].size == summary["trajectories"]
    assert summary["nonfinite_count"] == 2
    assert set(summary["nonfinite"]) == {stack["trajectory_ids"][driven], stack["trajectory_ids"][zero]}
    # e3_score makes R infinite in the field that holds the non-finite value (the plan says both
    # fields; in a rollout the next step spreads it to both). The family's worse field is infinite.
    assert arrays["R_n"][driven] == np.inf and not arrays["finite_n"][driven]
    assert summary["worst"]["n"][0] == {"trajectory": stack["trajectory_ids"][driven], "value": np.inf}
    assert summary["by_drive"]["P"]["n"]["nonfinite"] == 1
    assert summary["Z"]["j"]["absolute"]["nonfinite"] == 1
    assert np.isinf(arrays["family_R_n"]).sum() == 1 and np.isinf(arrays["family_R_worse"]).sum() == 1
    assert summary["interval_R_n"]["nonfinite"] == 1 and not summary["verdict"]["beats_frozen"]
    physical, flags = E.physical_summary(n_hat, j_hat, stack, world["h"], 0.2, THRESHOLDS, world["splits"]["validation"].labels)
    for key, value in physical["flags"].items():
        assert stack["trajectory_ids"][driven] in value["trajectories"], key
    pooled, values = E.pooled([arrays, E.primary(stack["n"], stack["j"], stack, 1e-4, resamples=200)[1]], resamples=200)
    assert np.isinf(values["family_R_n"]).sum() == 1 and pooled["nonfinite_count_per_seed"] == [2, 0]
    # JSON keeps the infinity, as a string, and refuses nothing.
    text = json.dumps(E.plain(summary), allow_nan=False)
    assert '"inf"' in text


# ---- bulk and tails

def test_bulk_and_tail_masks_partition_the_grid(world):
    n = world["stacks"]["validation"]["n"]
    sites, links = S.tail_masks(n, THRESHOLDS["tail_level"])
    E.assert_partition(~sites, sites)
    E.assert_partition(~links, links)
    assert sites.any() and (~sites).any() and sites.shape == n.shape and links.shape[-1] == 127
    # Planted: a bulk with a strict inequality at a site exactly at the level leaves a gap ...
    level = THRESHOLDS["tail_level"] * n.max(axis=-1, keepdims=True)
    edge = n.copy()
    edge[0, 10, 0] = level[0, 10, 0]
    with pytest.raises(ValueError, match="miss 1"):
        E.assert_partition(edge > level, edge < level)
    # ... and a tail that also claims a bulk site overlaps.
    tail = sites.copy()
    tail[0, 10, 64] = True
    with pytest.raises(ValueError, match="overlap at 1"):
        E.assert_partition(~sites, tail)


def test_physical_flags_stay_quiet_for_the_solver_and_fire_for_a_lost_particle(world):
    stack = world["stacks"]["validation"]
    labels = world["splits"]["validation"].labels
    clean, _ = E.physical_summary(stack["n"], stack["j"], stack, world["h"], 0.2, THRESHOLDS, labels)
    assert clean["any_flag"] == 0 and clean["continuity_ratio"]["bulk"]["max"] == pytest.approx(1.0)
    # Planted: 2 % of the particle lost after frame 0.
    n_hat = stack["n"].copy()
    n_hat[:, 1:] *= 0.98
    lost, _ = E.physical_summary(n_hat, stack["j"], stack, world["h"], 0.2, THRESHOLDS, labels)
    assert lost["flags"]["number_error"]["count"] == len(stack["trajectory_ids"])
    # Planted: negative density in the tails of one trajectory.
    n_hat = stack["n"].copy()
    sites, _ = S.tail_masks(stack["n"], THRESHOLDS["tail_level"])
    n_hat[3, 1:][sites[3, 1:]] = -1e-2
    negative, _ = E.physical_summary(n_hat, stack["j"], stack, world["h"], 0.2, THRESHOLDS, labels)
    assert negative["flags"]["negative_mass_tail"]["trajectories"] == [stack["trajectory_ids"][3]]
    assert negative["flags"]["negative_mass_bulk"]["count"] == 0


# ---- field change

def test_branch_with_the_same_potential_gives_zero_difference_and_equality_at_the_branch_point(world):
    stack, split = world["stacks"]["validation"], world["splits"]["validation"]
    model = tiny_model(world)
    null, _ = E.field_change(model, stack, split, null=True)
    assert null["n"]["model_difference_max"] == 0.0 and null["j"]["model_difference_max"] == 0.0
    summary, arrays = E.field_change(model, stack, split)
    assert summary["n"]["reference_prefix_max_difference"] <= 1e-12
    assert summary["n"]["model_difference_max"] > 0      # the model sees the changed field
    assert summary["trajectories"] == 2 * len(set(stack["family"]))
    assert np.all(np.isfinite(arrays["error_n_1"]))
    # Planted: an alternative drive that differs before the branch frame is refused.
    branch = run_e003.branch_inputs(stack, split)
    early = branch.u_alternative.clone()
    early[:, int(branch.branch_frame.min()) - 1] += 0.01
    with pytest.raises(ValueError):
        E.field_change(model, stack, split, branch=branch._replace(u_alternative=early))
    # Planted: a reference alternative shifted by one frame differs at the branch point and is refused.
    shifted = torch.cat([branch.n_alternative[:, :1], branch.n_alternative[:, :-1]], dim=1)
    with pytest.raises(RuntimeError, match="branch point"):
        E.field_change(model, stack, split, branch=branch._replace(n_alternative=shifted))


def test_a_model_that_ignores_the_field_scores_one_in_the_branch_test(world):
    stack, split = world["stacks"]["validation"], world["splits"]["validation"]
    copying = Model(TINY, world["scales"], world["h"]).eval()      # zero readout: copies every state
    summary, arrays = E.field_change(copying, stack, split)
    for q in ("n", "j"):
        for s in E.BRANCH_STEPS:
            np.testing.assert_allclose(arrays[f"error_{q}_{s}"], 1.0)


# ---- stability

def test_perturbation_is_smooth_zero_sum_positive_and_of_the_stated_size(world):
    stack = world["stacks"]["validation"]
    rows = [i for i, d in enumerate(stack["drive"]) if d in ("P", "D")]
    n, j = stack["n"][rows, 70], stack["j"][rows, 70]
    dn, dj = E.perturbation(n, j, stack["x"], 1e-3)
    np.testing.assert_allclose(np.abs(dn).sum(-1), 1e-3 * np.abs(n).sum(-1), rtol=1e-12)
    np.testing.assert_allclose(np.abs(dj).sum(-1), 1e-3 * np.abs(j).sum(-1), rtol=1e-12)
    assert np.all(np.abs(dn.sum(-1)) <= 1e-14 * np.abs(n).sum(-1))
    assert np.all(n + dn > 0)
    assert np.abs(np.diff(dn, 2, axis=-1)).max() < 0.1 * np.abs(dn).max()      # smooth on the grid

    def zero_sum(d, n):
        return bool(np.all(np.abs(d.sum(-1)) <= 1e-14 * np.abs(n).sum(-1)))
    # Planted: a uniform shift of the same size changes the particle number and is caught.
    shift = np.full_like(n, 1e-3) * np.abs(n).sum(-1, keepdims=True) / n.shape[-1]
    assert zero_sum(dn, n) and not zero_sum(shift, n)


def test_stability_starts_from_the_stated_perturbation_and_separation_is_zero_without_one(world):
    stack, split = world["stacks"]["validation"], world["splits"]["validation"]
    model = tiny_model(world)
    summary, arrays = E.stability(model, stack, split)
    assert summary["trajectories"] == 2 * len(set(stack["family"]))
    assert summary["initial_relative_size"]["n"]["max"] == pytest.approx(1e-3, rel=1e-12)
    assert summary["initial_relative_size"]["j"]["min"] == pytest.approx(1e-3, rel=1e-12)
    assert summary["number_change_relative_max"] < 1e-14
    assert np.all(arrays["start"] == np.array([stack["J"][i] + 10 for i, d in enumerate(stack["drive"]) if d in "PD"]))
    assert np.all(np.isfinite(arrays["growth_n"]))
    # Planted control: no perturbation, so the two continuations must not part at all.
    none, arrays = E.stability(model, stack, split, size=0.0)
    for q in ("n", "j"):
        assert np.nanmax(arrays[f"separation_{q}"]) == 0.0


# ---- one checkpoint, end to end

def test_evaluation_of_a_trained_checkpoint_matches_the_training_record_and_repeats_bitwise(world, tmp_path):
    settings = T.Settings(model=TINY, batch_trajectories=5, max_epochs=2, warmup_updates=2, train_rollout_every=1)
    stacks, splits = world["stacks"], world["splits"]
    state = T.train(settings, world["scales"], world["h"], splits["train"], splits["validation"], tmp_path / "run",
                    branches=run_e003.branch_inputs(stacks["validation"], splits["validation"]))
    model, meta = E.load_model(tmp_path / "run" / "checkpoints" / "best.pt", world["scales"], world["h"], "cpu")
    assert meta["epoch"] == state["best"]["epoch"]
    data = {"stacks": stacks, "splits": splits}
    first, arrays = E.evaluate_checkpoint(model, data, settings, THRESHOLDS, world["scales"], world["h"], resamples=200)
    assert first["validation"]["checkpoint_score"] == state["best"]["score"]
    assert first["validation"]["checkpoint_score"] == state["history"][meta["epoch"]]["rollout"]["validation"]["score"]
    assert first["field_change_null"] == {"n": 0.0, "j": 0.0}
    for q in ("n", "j"):
        assert first["local"]["loss"]["model"][q]["all"] == pytest.approx(
            state["history"][meta["epoch"]]["exact"]["validation"][q]["all"], rel=1e-12)
        assert first["local"]["loss"]["copy"][q]["share_switch_intervals"] >= 0
    again, _ = E.evaluate_checkpoint(model, data, settings, THRESHOLDS, world["scales"], world["h"], resamples=200)
    first.pop("seconds"), again.pop("seconds")
    assert json.dumps(E.plain(first)) == json.dumps(E.plain(again))
    # Planted: a checkpoint whose scales are not the dataset's is refused.
    wrong = dict(world["scales"], s_n=world["scales"]["s_n"] * 1.01)
    with pytest.raises(RuntimeError, match="scale s_n"):
        E.load_model(tmp_path / "run" / "checkpoints" / "best.pt", wrong, world["h"], "cpu")


def test_the_command_evaluates_two_seeds_writes_compact_metrics_and_draws_every_figure(world, base_run, tmp_path):
    import e3_figures

    fitted = e3_data.fit_scales(world["stacks"]["train"], world["h"])
    fitted.save(tmp_path / "scales.json")
    settings = T.Settings(model=TINY, batch_trajectories=5, max_epochs=2, warmup_updates=2, train_rollout_every=1)
    runs = []
    for seed in (1, 2):
        run_dir = tmp_path / "train" / f"tiny-s{seed}"
        state = T.train(replace(settings, seed=seed), world["scales"], world["h"], world["splits"]["train"],
                        world["splits"]["validation"], run_dir,
                        branches=run_e003.branch_inputs(world["stacks"]["validation"], world["splits"]["validation"]))
        (run_dir / "history.json").write_text(json.dumps(state["history"], default=float), encoding="utf-8")
        record = {"run_id": run_dir.name, "source_revision": "0" * 40, "dirty": False, "data_run": "syn-v2-001",
                  "thresholds_sha256": E.sha256(run_e003.THRESHOLDS), "scales": world["scales"],
                  "settings": {"seed": seed, "learning_rate": settings.learning_rate}, "best": state["best"]}
        (run_dir / "run.json").write_text(json.dumps(record), encoding="utf-8")
        runs.append(str(run_dir))
    out = tmp_path / "eval"
    tables = base_run.tables
    common = ["--data-run", str(base_run.run_dir), "--index", str(base_run.index_path), "--scales",
              str(tmp_path / "scales.json"), "--family-table", str(tables["family_table"]), "--drive-table",
              str(tables["drive_table"]), "--family-table-sha256", tables["family_table_sha256"], "--device", "cpu",
              "--resamples", "200"]
    assert E.main(["--runs", *runs, "--sweep", *runs, "--out", str(out), *common]) == 0
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics["seeds"]) == {"tiny-s1", "tiny-s2"} and metrics["pooled"]["seeds"] == 2
    for run in metrics["seeds"].values():
        assert run["best"]["matches_training_history"] and run["final"]["matches_training_history"]
    # Compact: no list as long as the validation split, so no per-trajectory array.
    def longest(value):
        if isinstance(value, dict):
            return max([0] + [longest(v) for v in value.values()])
        if isinstance(value, list):
            return max([len(value)] + [longest(v) for v in value])
        return 0
    assert longest(metrics) < len(world["stacks"]["validation"]["trajectory_ids"])
    assert "/" not in metrics["record"]["command"].split("e3_eval.py", 1)[1]      # no absolute path recorded
    # Planted: an evaluation directory is written once.
    with pytest.raises(FileExistsError):
        E.main(["--runs", *runs, "--out", str(out), *common])
    assert e3_figures.main(["--eval", str(out), "--figures", str(tmp_path / "figures")]) == 0
    drawn = sorted(p.name for p in (tmp_path / "figures").iterdir())
    for name in ("seeds", "learning_curves", "learning_extras", "sweep", "r_distributions", "local_predictions",
                 "branch_test", "stability", "physical"):
        assert f"{name}.png" in drawn
    assert sum(name.startswith("spacetime_") for name in drawn) >= 4


def test_local_predictions_score_copying_at_one_and_the_model_against_the_same_targets(world):
    stack, split = world["stacks"]["validation"], world["splits"]["validation"]
    copying = Model(TINY, world["scales"], world["h"]).eval()
    local, (n_next, j_next) = E.local_predictions(copying, split, stack, world["scales"], world["h"])
    for q in ("n", "j"):
        assert local["loss"]["model"][q]["all"] == pytest.approx(local["loss"]["copy"][q]["all"], rel=1e-12)
        for phase in S.PHASES:
            assert local["one_norm"]["model"][q][phase] == pytest.approx(local["one_norm"]["copy"][q][phase], rel=1e-12)
    np.testing.assert_array_equal(n_next, stack["n"][:, :-1])
    # Planted: forecasts one frame late are not mistaken for the targets.
    assert local["one_norm"]["copy"]["n"]["free"] > 0


def test_pooled_values_are_means_of_seed_family_means_and_refuse_other_families(world):
    stack = world["stacks"]["validation"]
    n_hat, j_hat = frozen(stack)
    _, a = E.primary(stack["n"], stack["j"], stack, 1e-4, resamples=200)
    _, b = E.primary(n_hat, j_hat, stack, 1e-4, resamples=200)
    summary, values = E.pooled([a, b], resamples=200)
    np.testing.assert_allclose(values["family_R_n"], 0.5)
    assert summary["seed_spread"]["n"] == {"min": 0.0, "max": 1.0}
    # Planted: a seed evaluated on other families is refused.
    other = dict(b, family_ids=b["family_ids"][::-1])
    with pytest.raises(ValueError):
        E.pooled([a, other], resamples=200)


def test_json_output_writes_nonfinite_numbers_as_strings(tmp_path):
    value = {"a": np.inf, "b": [np.nan, -np.inf, 1.5], "c": np.float64(2.0), "d": np.int64(3), "e": np.bool_(True)}
    with pytest.raises(ValueError):
        json.dumps(value, allow_nan=False, default=float)
    E.write_json(tmp_path / "x.json", value)
    assert json.loads((tmp_path / "x.json").read_text()) == {"a": "inf", "b": ["nan", "-inf", 1.5], "c": 2.0,
                                                              "d": 3, "e": True}


def test_choose_maps_takes_one_representative_per_class_and_the_worst(world):
    stack = world["stacks"]["validation"]
    n_hat, j_hat = frozen(stack)
    n_hat = 0.5 * stack["n"] + 0.5 * n_hat
    n_hat[2, 40, 5] = np.nan
    _, arrays = E.primary(n_hat, j_hat, stack, 1e-4, resamples=200)
    picks = E.choose_maps(arrays)
    worst = [p for p in picks if p["role"] == "worst"]
    assert worst[0]["trajectory"] == stack["trajectory_ids"][2]       # the non-finite one comes first
    roles = [p["role"] for p in picks if p["role"] != "worst"]
    assert sorted(roles) == sorted(f"representative {c}" for c in set(stack["class"]))
    assert all(stack["drive"][p["index"]] != "Z" for p in picks)
