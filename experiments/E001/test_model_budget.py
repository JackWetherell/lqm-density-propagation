"""Tests of the model budget arithmetic.

The expected numbers are counted here a second way, from the shapes of the weight matrices
and of the matrix products that pages 1 to 3 and 7 of vizualisation/LQM-Architecture.pdf
describe, and from the tables of section 6 of brief.md. Each check is run on the count it
must accept and on a deliberately different design it must reject.
"""

from __future__ import annotations

import json

import pytest

import model_budget
import windows

D, M, P, B, H, DH = 256, 1024, 8, 4, 8, 32


# --- tokens --------------------------------------------------------------------------------------


def test_token_values_are_those_of_the_guide():
    # Page 2: "Example B gives 8 + 8 + 8 + 1 + 1 = 26 values", and A has 18.
    assert model_budget.token_values(2) == 18
    assert model_budget.token_values(3) == 8 + 8 + 8 + 1 + 1
    assert model_budget.token_values(3, patch=13) == 41


@pytest.mark.parametrize("n_points, tokens", [(128, 128), (168, 168), (208, 208)])
def test_eight_frames_of_patches_of_eight_give_one_token_per_grid_point(n_points, tokens):
    assert model_budget.token_count(n_points) == tokens
    assert model_budget.token_count(n_points, history=1) == n_points // 8


def test_token_count_for_other_patches_and_histories():
    assert model_budget.token_count(208, patch=13) == 128  # 16 patches of 13 points
    assert model_budget.token_count(168, patch=12) == 112
    assert model_budget.token_count(128, history=32) == 512


@pytest.mark.parametrize("n_points, patch", [(79, 8), (168, 16), (208, 12)])
def test_a_patch_that_does_not_divide_the_grid_is_refused(n_points, patch):
    with pytest.raises(ValueError, match="does not divide"):
        model_budget.token_count(n_points, patch=patch)


# --- parameters ----------------------------------------------------------------------------------


def linear(rows: int, columns: int, bias: bool = True) -> int:
    return rows * columns + (rows if bias else 0)


def parameters_from_shapes(values_per_token: int, *, bias: bool = True, norm: int = 2 * D) -> int:
    """Add up the design layer by layer: every weight matrix, bias and normalisation."""
    total = linear(D, values_per_token, bias)                      # embedding
    for _ in range(B):
        total += norm                                              # before the attention
        total += 3 * linear(D, D, bias)                            # query, key, value
        total += linear(D, D, bias)                                # projection of the heads
        total += norm                                              # before the MLP
        total += linear(M, D, bias) + linear(D, M, bias)           # 256 -> 1,024 -> 256
    total += norm                                                  # final normalisation
    total += linear(P, D, bias)                                    # readout 256 -> 8
    return total


def assert_guide_parameters(count_a: dict, count_c: dict) -> None:
    assert count_a["total"] == parameters_from_shapes(18) == 3_166_472, "input A"
    assert count_c["total"] == parameters_from_shapes(26) == 3_168_520, "input C"
    # "About 3.17 million parameters", and A and C differ by under 0.1 %.
    assert round(count_a["total"] / 1e6, 2) == round(count_c["total"] / 1e6, 2) == 3.17
    assert count_c["total"] - count_a["total"] == D * 8 == 2_048
    # Page 7: "Its 2,056 parameters include eight biases."
    assert count_a["readout"] == count_c["readout"] == 2_056, "readout"


def test_parameter_count_is_that_of_the_guide():
    count_a, count_c = model_budget.parameter_count(18), model_budget.parameter_count(26)
    assert_guide_parameters(count_a, count_c)
    assert count_c == {
        "embedding": 256 * 26 + 256,                 # 6,912
        "attention_per_block": 4 * (65_536 + 256),   # 263,168
        "mlp_per_block": 2 * 262_144 + 1_024 + 256,  # 525,568
        "norms_per_block": 1_024,
        "per_block": 789_760, "all_blocks": 3_159_040,
        "final_norm": 512, "readout": 2_056, "total": 3_168_520}
    parts = ("embedding", "all_blocks", "final_norm", "readout")
    assert sum(count_c[part] for part in parts) == count_c["total"]


def test_matrices_alone():
    for values, total in ((18, 3_152_384), (26, 3_154_432)):
        count = model_budget.parameter_count(values, biases=False, norm_parameters=False)
        assert count["total"] == parameters_from_shapes(values, bias=False, norm=0) == total
        assert count["norms_per_block"] == count["final_norm"] == 0


@pytest.mark.parametrize("changes", [
    {"biases": False}, {"norm_parameters": False}, {"blocks": 3}, {"mlp_width": 512},
    {"width": 128}, {"patch": 16},
])
def test_parameter_check_rejects_another_design(changes):
    with pytest.raises(AssertionError):
        assert_guide_parameters(model_budget.parameter_count(18, **changes),
                                model_budget.parameter_count(26, **changes))


def test_parameter_count_does_not_depend_on_the_grid():
    totals = {model_budget.grid_budget(n_points)["parameters"] for n_points in (128, 168, 208)}
    assert totals == {3_168_520}
    # A wider patch does change it, through the embedding and the readout.
    wide = model_budget.grid_budget(208, patch=13)
    assert wide["parameters"] == 3_168_520 + D * (41 - 26) + (13 - 8) * (D + 1)


# --- multiply-adds -------------------------------------------------------------------------------


def multiply_adds_from_products(tokens: int, values_per_token: int, readout_tokens: int) -> int:
    """Add up every matrix product as rows x inner x columns, head by head."""
    total = tokens * values_per_token * D                  # (T, F) (F, d)
    for _ in range(B):
        total += 3 * tokens * D * D                        # queries, keys, values
        total += H * (tokens * DH * tokens)                # scores Q K^T, per head
        total += H * (tokens * tokens * DH)                # weights times values, per head
        total += tokens * D * D                            # projection of the joined heads
        total += tokens * D * M + tokens * M * D           # the two MLP layers
    return total + readout_tokens * D * P                  # readout


def assert_multiply_adds_at_128_tokens(count: dict) -> None:
    assert count["embedding"] == 851_968
    assert count["per_block"] == 25_165_824 + 2 * 4_194_304 + 8_388_608 + 67_108_864 == 109_051_904
    assert count["readout"] == 262_144
    assert count["total"] == multiply_adds_from_products(128, 26, 128) == 437_321_728, "total"
    assert count["quadratic_in_tokens"] == 4 * 2 * 128 * 128 * 256 == 33_554_432
    assert count["linear_in_tokens"] + count["quadratic_in_tokens"] == count["total"]


def test_multiply_adds_by_hand():
    assert_multiply_adds_at_128_tokens(model_budget.forward_multiply_adds(128, 26))
    for tokens, total in ((168, 587_747_328), (208, 744_726_528)):
        count = model_budget.forward_multiply_adds(tokens, 26)
        assert count["total"] == multiply_adds_from_products(tokens, 26, tokens) == total


@pytest.mark.parametrize("call", [
    lambda: model_budget.forward_multiply_adds(127, 26),
    lambda: model_budget.forward_multiply_adds(128, 18),
    lambda: model_budget.forward_multiply_adds(128, 26, readout_tokens=16),
    lambda: model_budget.forward_multiply_adds(128, 26, blocks=3),
])
def test_multiply_add_check_rejects_another_count(call):
    with pytest.raises(AssertionError):
        assert_multiply_adds_at_128_tokens(call())


def test_the_attention_part_grows_with_the_square_of_the_tokens():
    one, two = (model_budget.forward_multiply_adds(t, 26) for t in (104, 208))
    assert two["linear_in_tokens"] == 2 * one["linear_in_tokens"]
    assert two["quadratic_in_tokens"] == 4 * one["quadratic_in_tokens"]
    # At 128 tokens the quadratic part is 7.7 % of the total, and at 208 tokens 11.9 %.
    share = {t: (c := model_budget.forward_multiply_adds(t, 26))["quadratic_in_tokens"] / c["total"]
             for t in (128, 208)}
    assert share[128] == pytest.approx(33_554_432 / 437_321_728)
    assert share[208] == pytest.approx(88_604_672 / 744_726_528)


def test_one_step_readout_reads_the_newest_frame_only():
    all_rows = model_budget.forward_multiply_adds(128, 26)["total"]
    newest = model_budget.forward_multiply_adds(128, 26, readout_tokens=16)["total"]
    assert all_rows - newest == (128 - 16) * D * P == 229_376
    for bad in (0, 129):
        with pytest.raises(ValueError, match="readout_tokens"):
            model_budget.forward_multiply_adds(128, 26, readout_tokens=bad)


# --- activation memory ---------------------------------------------------------------------------


def assert_activations_at_128_tokens(count: dict) -> None:
    # Per block: ten token states of 128 x 256, two maps of 8 x 128 x 128, two hidden layers
    # of 128 x 1,024. Then the embedding and final-normalisation outputs and 128 x 8 changes.
    per_block = 10 * 32_768 + 2 * 131_072 + 2 * 131_072
    assert count["every_intermediate"] == 4 * per_block + 2 * 32_768 + 1_024 == 3_474_432, "every"
    assert count["needed_for_backward"] == 4 * (8 * 32_768 + 131_072 + 262_144) + 66_560, "needed"
    assert count["attention_maps"] == 4 * 8 * 128 * 128 == 524_288, "maps"
    assert count["attention_maps_mib"] == 2.0
    assert count["every_intermediate_mib"] == 3_474_432 * 4 / 2**20
    assert count["needed_for_backward_mib"] == pytest.approx(10.254, abs=1e-3)


def test_activation_values_by_hand():
    assert_activations_at_128_tokens(model_budget.activation_values(128))
    wide = model_budget.activation_values(208)
    assert wide["attention_maps"] == 4 * 8 * 208 * 208 == 1_384_448
    per_block = 10 * 53_248 + 2 * 346_112 + 2 * 212_992
    assert wide["every_intermediate"] == 4 * per_block + 2 * 53_248 + 1_664 == 6_710_912
    assert wide["attention_maps"] / 524_288 == (208 / 128) ** 2


@pytest.mark.parametrize("call", [
    lambda: model_budget.activation_values(127),
    lambda: model_budget.activation_values(128, heads=4),
    lambda: model_budget.activation_values(128, readout_tokens=16),
    lambda: model_budget.activation_values(128, mlp_width=512),
])
def test_activation_check_rejects_another_count(call):
    with pytest.raises(AssertionError):
        assert_activations_at_128_tokens(call())


# --- Dataset v1 ----------------------------------------------------------------------------------

PARAMETERS = 3_168_520


def assert_dataset_v1_at_128_points(count: dict) -> None:
    # Section 6 of brief.md: 56 training families per class, 168 in all, 1,176 trajectories
    # per sector. Page 13 of the guide: 633 starts have eight targets and 632 have nine.
    assert count["train_families"] == 168
    assert count["training_trajectories_per_sector"] == 168 * 7 == 1_176
    assert count["training_trajectories"] == 2_352
    assert count["starts_per_trajectory"] == 633 and count["pairs_per_trajectory"] == 632
    assert count["training_starts_per_sector"] == 1_176 * 633 == 744_408, "starts"
    assert count["training_starts"] == 1_488_816 and count["training_pairs"] == 2_352 * 632
    assert count["target_values_per_start"] == 8 * 128
    assert count["supervised_values"] == 1_488_816 * 1_024 == 1_524_547_584
    assert count["distinct_target_values"] == 2_352 * 640 * 128 == 192_675_840
    assert count["starts_per_parameter"] == pytest.approx(0.46988, rel=1e-4)
    assert count["supervised_values_per_parameter"] == pytest.approx(481.15, rel=1e-4)
    assert count["distinct_target_values_per_parameter"] == pytest.approx(60.809, rel=1e-4)
    assert count["parameters_per_family"] == pytest.approx(18_860.2, rel=1e-5)
    assert count["families_per_parameter"] == pytest.approx(1 / 18_860.2, rel=1e-5)


def test_dataset_counts_by_hand():
    assert_dataset_v1_at_128_points(model_budget.dataset_counts(128, PARAMETERS))
    wide = model_budget.dataset_counts(208, PARAMETERS)
    assert wide["training_starts"] == 1_488_816  # the grid does not change the starts
    assert wide["target_values_per_start"] == 1_664
    assert wide["supervised_values"] == 1_488_816 * 1_664
    assert wide["distinct_target_values"] == 2_352 * 640 * 208


def test_start_counts_are_those_of_the_window_builder():
    count = model_budget.dataset_counts(128, PARAMETERS)
    assert count["starts_per_trajectory"] == len(windows.valid_intervals(640, 8, 8))
    assert count["pairs_per_trajectory"] == len(windows.valid_intervals(640, 8, 9))
    # The brief's own table: 752,640 one-step windows per sector in training.
    one_step = model_budget.dataset_counts(128, PARAMETERS, horizon=1)
    assert one_step["starts_per_trajectory"] == len(windows.valid_intervals(640, 8, 1)) == 640
    assert one_step["training_starts_per_sector"] == 752_640


@pytest.mark.parametrize("changes", [
    {"horizon": 9}, {"train_families": 240}, {"drives": 6}, {"sectors": 1}, {"n_intervals": 641},
])
def test_dataset_check_rejects_another_dataset(changes):
    with pytest.raises(AssertionError):
        assert_dataset_v1_at_128_points(model_budget.dataset_counts(128, PARAMETERS, **changes))
    with pytest.raises(AssertionError):
        assert_dataset_v1_at_128_points(model_budget.dataset_counts(168, PARAMETERS))


def test_a_trajectory_too_short_for_a_pair_is_refused():
    model_budget.dataset_counts(128, PARAMETERS, n_intervals=9)
    with pytest.raises(ValueError, match="no pair"):
        model_budget.dataset_counts(128, PARAMETERS, n_intervals=8)


# --- the summary ---------------------------------------------------------------------------------


def assert_plain_json(value, path: str = "result") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            assert type(key) is str, f"{path}: key {key!r}"
            assert_plain_json(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_plain_json(item, f"{path}[{index}]")
    else:
        assert value is None or type(value) in (str, int, float, bool), f"{path}: {type(value)}"


def test_summary_is_plain_json():
    summary = model_budget.summarise()
    assert_plain_json(summary)
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    for broken in ({"a": (1, 2)}, {"a": {1: 2}}, {"a": [object()]}):
        with pytest.raises(AssertionError):
            assert_plain_json(broken)


def test_summary_for_the_three_grids():
    summary = model_budget.summarise()
    assert sorted(summary["grids"]) == ["128", "168", "208"]
    assert len(summary["assumptions"]) == 9
    assert summary["parameters"]["A"]["total"] == 3_166_472
    assert summary["parameters"]["B"] == summary["parameters"]["C"]
    assert summary["parameters"]["matrices_only"] == {"A": 3_152_384, "C": 3_154_432}
    assert summary["architecture"]["values_per_token"] == {"A": 18, "B": 26, "C": 26}
    by_hand = {"128": (16, 437_321_728, 1.0, 1.0),
               "168": (21, 587_747_328, 168 / 128, (168 / 128) ** 2),
               "208": (26, 744_726_528, 208 / 128, (208 / 128) ** 2)}
    for grid, (patches, multiply_adds, tokens, maps) in by_hand.items():
        budget = summary["grids"][grid]
        assert budget["tokens"] == int(grid) and budget["patches_per_frame"] == patches
        assert budget["parameters"] == 3_168_520
        assert budget["multiply_adds"]["total"] == multiply_adds
        relative = budget["relative_to_128"]
        assert relative["tokens"] == tokens and relative["attention_maps"] == maps
        assert relative["multiply_adds"] == multiply_adds / 437_321_728
        assert summary["one_step_baseline"][grid] == multiply_adds - (int(grid) - patches) * 2_048
        assert summary["dataset_v1"][grid] == model_budget.dataset_counts(int(grid), 3_168_520)
        assert summary["dataset_v1"][grid]["target_values_per_start"] == 8 * int(grid)
        assert summary["dataset_v1"][grid]["training_starts"] == 1_488_816
    # The cost grows faster than the tokens, and the attention maps faster still.
    wide = summary["grids"]["208"]["relative_to_128"]
    assert 1.625 < wide["multiply_adds"] < wide["every_intermediate"] < wide["attention_maps"]
    assert wide["multiply_adds"] == pytest.approx(1.7029, abs=1e-4)
    assert wide["every_intermediate"] == pytest.approx(6_710_912 / 3_474_432)


def test_summary_of_paired_passes_is_page_13():
    paired = model_budget.summarise()["paired_passes"]
    assert paired["calls_per_start"] == {"one_step": 1.0, "eight_horizons": 1.0,
                                         "pair_one_start_in_four": 1.25, "pair_every_start": 2.0}
    assert paired["compute_factor_for_a_pair"] == paired["activation_factor_for_a_pair"] == 2.0


def test_patch_alternatives_are_the_divisors_of_each_grid():
    alternatives = model_budget.summarise()["patch_alternatives"]
    assert {grid: [row["patch"] for row in rows] for grid, rows in alternatives.items()} == {
        "128": [4, 8, 16], "168": [4, 6, 7, 8, 12, 14], "208": [4, 8, 13, 16]}
    for grid, rows in alternatives.items():
        for row in rows:
            assert row["patch"] * row["patches_per_frame"] == int(grid)
            assert row["tokens"] == 8 * row["patches_per_frame"]
            assert row["values_per_token"] == 3 * row["patch"] + 2
    # 208 points in sixteen patches of thirteen keep the 128 tokens of the nominal grid.
    thirteen = next(row for row in alternatives["208"] if row["patch"] == 13)
    assert thirteen["tokens"] == 128 and thirteen["values_per_token"] == 41
    # The helper reads out eight values per token. Thirteen cost 128 * 256 * 5 more.
    by_hand = multiply_adds_from_products(128, 41, 128) + 128 * D * (13 - 8)
    assert thirteen["multiply_adds"] == by_hand


@pytest.mark.parametrize("call", [
    lambda: model_budget.token_values(0),
    lambda: model_budget.token_count(128, patch=0),
    lambda: model_budget.token_count(128.0),
    lambda: model_budget.parameter_count(-26),
    lambda: model_budget.parameter_count(True),
    lambda: model_budget.forward_multiply_adds(0, 26),
    lambda: model_budget.activation_values(128, heads=0),
    lambda: model_budget.dataset_counts(128, 0),
    lambda: model_budget.dataset_counts(128, PARAMETERS, train_families=0),
])
def test_counts_that_are_not_positive_integers_are_refused(call):
    with pytest.raises(ValueError, match="positive integer"):
        call()
