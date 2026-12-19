"""Tests of the history views B (contributions inside each block) and C (end-to-end sensitivity)."""
from __future__ import annotations

import pytest
import torch

import e3_inspect as I
import e3_model as M

SCALES = {"sigma_n": 0.11, "sigma_j": 6e-3, "sigma_v": 0.88, "s_n": 4.8e-3, "s_j": 4.2e-3}
LENGTH = 6


def network(dtype=torch.float64) -> M.Model:
    """Two blocks of two heads, with a random readout so the forecast depends on its inputs."""
    torch.manual_seed(7)
    model = M.Model(M.Config(width=32, blocks=2, head_width=16), SCALES, 0.1)
    torch.nn.init.normal_(model.readout.weight, std=0.3)
    torch.nn.init.normal_(model.readout.bias, std=0.1)
    return model.to(dtype)


@pytest.fixture
def model() -> M.Model:
    return network()


@pytest.fixture
def rows() -> torch.Tensor:
    torch.manual_seed(11)
    scale = torch.cat([torch.full((128,), 0.11), torch.full((127,), 6e-3), torch.full((128,), 0.88)])
    return (torch.randn(1, LENGTH, 383, dtype=torch.float64) * scale).to(torch.float64)


def test_contributions_rebuild_each_blocks_attention_update(model, rows):
    vectors, _, updates = I.contribution_vectors(model, rows)
    for b, (c, delta) in enumerate(zip(vectors, updates)):
        rebuilt = c.sum(dim=1) + model.blocks[b].attention.out.bias
        torch.testing.assert_close(rebuilt, delta, rtol=0, atol=1e-12)


def test_contributions_are_zero_for_later_rows(model, rows):
    parts, whole = I.contributions(model, rows)
    assert parts.shape == (2, LENGTH, LENGTH) and whole.shape == (2, LENGTH)
    assert torch.all(torch.triu(parts, diagonal=1) == 0)
    assert torch.all(parts.diagonal(dim1=1, dim2=2) > 0)


@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("source", [0, 2, LENGTH - 1])
def test_removing_one_rows_values_takes_away_exactly_its_contribution(model, rows, block, source):
    """An independent route through the module itself: zero row r's value vectors in one block only.

    The attention weights come from queries and keys, so they do not move, and every later row's
    attention update must fall by exactly c_{i←r}.
    """
    vectors, _, updates = I.contribution_vectors(model, rows)
    width = model.config.width

    def drop_values(module, inputs, output):
        output = output.clone()
        output[:, source, 2 * width:] = 0
        return output

    handle = model.blocks[block].attention.qkv.register_forward_hook(drop_values)
    try:
        _, _, changed = I.contribution_vectors(model, rows)
    finally:
        handle.remove()
    torch.testing.assert_close(updates[block] - changed[block], vectors[block][:, source], rtol=0, atol=1e-12)


def full_jacobian_shares(model: M.Model, rows: torch.Tensor) -> torch.Tensor:
    """Reference for C: the whole Jacobian by torch.autograd.functional, then shares per forecast row."""
    sigma = model.input_scale()
    scaled = rows[0] / sigma
    jacobian = torch.autograd.functional.jacobian(lambda x: model((x * sigma)[None])[0], scaled)   # L, 255, L, 383
    squared = jacobian.pow(2).sum(dim=(1, 3))                                                       # target, source
    squared[0] = 0                                                                                  # no forecast on row 0
    totals = squared.sum(dim=1, keepdim=True)
    return torch.where(totals > 0, squared / totals, torch.zeros_like(squared))


def test_sensitivity_equals_the_full_jacobian_in_any_chunking(model, rows):
    expected = full_jacobian_shares(model, rows)
    for chunk in (7, 4096):
        torch.testing.assert_close(I.sensitivity(model, rows, chunk=chunk), expected, rtol=0, atol=1e-12)


def test_sensitivity_shares_add_to_one_and_ignore_later_rows(model, rows):
    shares = I.sensitivity(model, rows)
    assert torch.all(shares[0] == 0)
    torch.testing.assert_close(shares[1:].sum(dim=1), torch.ones(LENGTH - 1, dtype=torch.float64), rtol=0, atol=1e-12)
    assert torch.all(torch.triu(shares, diagonal=1) == 0)


def test_an_untrained_model_depends_on_nothing():
    """The readout starts at zero, so the forecast is constant and every share is zero."""
    model = M.Model(M.Config(width=32, blocks=1, head_width=16), SCALES, 0.1).double()
    rows = torch.rand(1, 4, 383, dtype=torch.float64)
    assert torch.all(I.sensitivity(model, rows) == 0)


def test_inspection_leaves_the_model_and_the_random_state_as_it_found_them(model, rows):
    model.train()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    state = torch.random.get_rng_state()
    with torch.no_grad():                       # the writer calls from inside no_grad
        I.contributions(model, rows)
        I.sensitivity(model, rows)
    assert model.training
    assert all(p.grad is None for p in model.parameters())
    assert all(torch.equal(before[name], p) for name, p in model.named_parameters())
    assert torch.equal(state, torch.random.get_rng_state())
