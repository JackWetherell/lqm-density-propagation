"""Tests of the E002b transformer: its size, its tokens and what each forecast can see."""

from __future__ import annotations

import pytest
import torch

from model import Config, Model, count

SCALES = {"y_rms": 0.02, "u_rms": 0.05, "v0_rms": 0.9}


def make(seed: int = 0, **changes) -> Model:
    torch.manual_seed(seed)
    config = Config(**changes)
    x = (torch.arange(config.n_points) - (config.n_points - 1) / 2) * config.dx_bohr
    return Model(config, SCALES, x).double()


def inputs(batch: int = 3, seed: int = 1):
    generator = torch.Generator().manual_seed(seed)
    y = 0.02 * torch.randn(batch, 8, 128, generator=generator, dtype=torch.float64)
    u = 0.05 * torch.randn(batch, 8, 128, generator=generator, dtype=torch.float64)
    v0 = -torch.rand(batch, 128, generator=generator, dtype=torch.float64)
    future = 0.05 * torch.randn(batch, 7, 128, generator=generator, dtype=torch.float64)
    return y, u, v0, future


def test_the_parameter_count_is_the_briefs():
    model = make()
    described = model.describe()["parameters"]
    assert described["embed"] == 28 * 256 + 256
    assert described["blocks"] == 4 * 789_760
    assert described["encoder_with_readout"] == 3_169_032
    assert described["condition"] == 896 * 32 + 32 * 512 == 45_056
    assert described["total"] == count(model) == 3_214_088
    assert not any(name.startswith("condition") and "bias" in name for name, _ in model.named_parameters())


def test_tokens_are_ordered_by_time_then_position_and_hold_the_28_values():
    model = make()
    y, u, v0, _ = inputs()
    tokens = model.tokens(y, u, v0)
    assert tokens.shape == (3, 128, 28)
    for frame, patch in ((0, 0), (0, 15), (3, 7), (7, 0), (7, 15)):
        token = tokens[1, frame * 16 + patch]
        points = slice(patch * 8, patch * 8 + 8)
        assert torch.allclose(token[:8], y[1, frame, points] / 0.02)
        assert torch.allclose(token[8:16], v0[1, points] / 0.9)
        assert torch.allclose(token[16:24], u[1, frame, points] / 0.05)
        centre = ((patch * 8 + 3.5) - 63.5) * 0.2
        assert token[24].item() == pytest.approx(centre, abs=1e-6)
        assert token[25].item() == pytest.approx((frame - 7) * 0.05, abs=1e-7)
        assert token[26].item() == pytest.approx(0.2) and token[27].item() == pytest.approx(0.05)


def test_a_padded_row_is_zero_in_response_and_drive_and_keeps_the_rest():
    model = make()
    y, u, v0, _ = inputs()
    y[:, :7], u[:, :7] = 0.0, 0.0   # the start k = 0: seven padded rows
    tokens = model.tokens(y, u, v0).view(3, 8, 16, 28)
    assert torch.count_nonzero(tokens[:, :7, :, :8]) == 0
    assert torch.count_nonzero(tokens[:, :7, :, 16:24]) == 0
    assert torch.equal(tokens[:, 0, :, 8:16], tokens[:, 7, :, 8:16])       # v0 on every row
    assert torch.equal(tokens[:, 0, :, 24], tokens[:, 7, :, 24])           # position on every row
    assert tokens[0, 0, 0, 25].item() == pytest.approx(-0.35)              # relative time kept


def test_the_output_has_eight_forecasts_of_128_points_in_scaled_units():
    model = make()
    y, u, v0, future = inputs()
    out = model(y, u, v0, future)
    assert out.shape == (3, 8, 128) and out.dtype == torch.float64
    assert torch.allclose(model.response(y, u, v0, future), out * 0.02)


@pytest.mark.parametrize("row", range(7))
def test_a_later_drive_row_reaches_only_the_forecasts_after_it(row):
    # Row index `row` of u_future is u[k+1+row]. Forecast h may use rows up to k+h-1, so it
    # is changed only for h >= row + 2. The brief's case: u[k+4] leaves forecasts 1 to 4 alone.
    model = make()
    y, u, v0, future = inputs()
    base = model(y, u, v0, future)
    changed = future.clone()
    changed[:, row] += 0.3
    moved = (model(y, u, v0, changed) - base).abs().amax(dim=(0, 2))
    assert torch.count_nonzero(moved[: row + 1]) == 0        # forecasts 1 ... row+1: bit for bit
    assert bool((moved[row + 1:] > 1e-9).all())              # forecasts row+2 ... 8 can see it


def test_forecast_one_is_conditioned_on_nothing():
    model = make()
    _, _, _, future = inputs()
    g, b = model.condition(future)
    assert torch.count_nonzero(g[:, 0]) == 0 and torch.count_nonzero(b[:, 0]) == 0
    assert torch.count_nonzero(g[:, 1]) > 0


def test_every_forecast_sees_the_whole_history_and_the_drive_of_row_k():
    model = make()
    y, u, v0, future = inputs()
    base = model(y, u, v0, future)
    for change in ("oldest response", "newest drive", "potential"):
        y2, u2, v2 = y.clone(), u.clone(), v0.clone()
        if change == "oldest response":
            y2[:, 0, 5] += 0.01
        elif change == "newest drive":
            u2[:, 7, 100] += 0.05
        else:
            v2[:, 60] -= 0.2
        moved = (model(y2, u2, v2, future) - base).abs().amax(dim=(0, 2))
        assert bool((moved > 1e-9).all()), change


def test_capturing_intermediate_tensors_leaves_the_forecast_unchanged():
    model = make()
    y, u, v0, future = inputs()
    plain = model(y, u, v0, future)
    kept: dict = {}
    assert torch.allclose(model(y, u, v0, future, capture=kept), plain, atol=1e-12, rtol=0)
    assert kept["tokens"].shape == (3, 128, 28) and kept["embed"].shape == (3, 128, 256)
    for index in range(4):
        attention = kept[f"block{index}.attention"]
        assert attention.shape == (3, 8, 128, 128)
        assert torch.allclose(attention.sum(dim=-1), torch.ones(3, 8, 128, dtype=torch.float64))
        assert kept[f"block{index}.after_attention"].shape == (3, 128, 256)
        assert kept[f"block{index}.mlp_hidden"].shape == (3, 128, 1024)
        assert kept[f"block{index}.after_mlp"].shape == (3, 128, 256)
    assert kept["output"].shape == (3, 8, 128)


def test_bad_scales_and_shapes_are_refused():
    config = Config()
    x = torch.zeros(128)
    with pytest.raises(ValueError, match="positive and finite"):
        Model(config, {**SCALES, "u_rms": 0.0}, x)
    with pytest.raises(ValueError, match="x_bohr"):
        Model(config, SCALES, torch.zeros(127))
