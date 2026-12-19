"""Tests of the E003 network and its rollout on synthetic inputs, CPU only.

They cover the brief's checks 1 to 3 that do not need a dataset: indexing of rows and
positions, the marker, the causal mask at every prefix, the zero-initialised readout,
the first gradient into the transformer body, the loss and the physical reconstruction.
"""
from __future__ import annotations

import copy

import pytest
import torch

import e3_model as M
import e3_rollout as R

SCALES = {"sigma_n": 0.11, "sigma_j": 6.2e-3, "sigma_v": 0.88, "s_n": 4.8e-3, "s_j": 4.2e-3}
H = 0.1
SMALL = M.Config(width=64, blocks=2, head_width=16)


def model(config: M.Config = SMALL, seed: int = 0, readout: bool = True) -> M.Model:
    """A model; with `readout` the zero readout is replaced by random weights so outputs vary."""
    torch.manual_seed(seed)
    net = M.Model(config, SCALES, H)
    if readout:
        with torch.no_grad():
            net.readout.weight.normal_(0.0, 0.05)
            net.readout.bias.normal_(0.0, 0.05)
    return net.eval()


def trajectory(batch: int = 2, intervals: int = 12, seed: int = 1):
    """Synthetic physical arrays of the right shapes and sizes, float64."""
    g = torch.Generator().manual_seed(seed)
    n = 0.1 * torch.rand(batch, intervals + 1, M.N_SITES, generator=g, dtype=torch.float64)
    j = 0.01 * torch.randn(batch, intervals + 1, M.N_LINKS, generator=g, dtype=torch.float64)
    j[:, 0] = 0.0
    v0 = -torch.rand(batch, M.N_SITES, generator=g, dtype=torch.float64)
    u = 0.05 * torch.randn(batch, intervals, M.N_SITES, generator=g, dtype=torch.float64)
    return n, j, v0, u


def test_parameter_counts_match_the_brief_and_the_wider_models():
    assert M.count(M.Model(M.Config(), SCALES, H)) == 3_323_647
    assert M.count(M.Model(M.Config(width=512), SCALES, H)) == 12_938_495
    assert M.count(M.Model(M.Config(width=768), SCALES, H)) == 28_844_799
    assert M.Config(width=768).heads == 12


def test_feature_slices_cover_383_values_in_the_brief_order():
    assert (M.DENSITY, M.CURRENT, M.POTENTIAL) == (slice(0, 128), slice(128, 255), slice(255, 383))
    assert M.N_FEATURES == 383 and M.N_RATES == 255


def test_rows_follow_the_brief_construction():
    n, j, v0, u = trajectory(batch=1, intervals=6)
    rows = R.rows_from_states(n[:, :-1], j[:, :-1], v0, u)
    assert rows.shape == (1, 7, 383)
    with pytest.raises(RuntimeError):
        R.rows_from_states(n, j, v0, u)  # no drive row K exists
    torch.testing.assert_close(rows[0, 0], torch.cat([n[0, 0], j[0, 0], v0[0]]), rtol=0, atol=0)
    for k in (0, 2, 5):
        torch.testing.assert_close(rows[0, k + 1], torch.cat([n[0, k], j[0, k], v0[0] + u[0, k]]), rtol=0, atol=0)
    assert M.default_positions(7).tolist() == [0, 0, 1, 2, 3, 4, 5]


def test_planted_one_row_drive_shift_changes_the_rows():
    n, j, v0, u = trajectory(batch=1, intervals=5)
    shifted = torch.roll(u, 1, dims=1)
    assert not torch.equal(R.rows_from_states(n[:, :-1], j[:, :-1], v0, u),
                           R.rows_from_states(n[:, :-1], j[:, :-1], v0, shifted))


def test_untrained_model_copies_both_fields_exactly():
    net = model(readout=False)
    n, j, v0, u = trajectory()
    out = R.exact_history(net, n, j, v0, u)
    assert torch.equal(out["z"], torch.zeros_like(out["z"]))
    assert torch.equal(out["n"], n[:, :-1]) and torch.equal(out["j"], j[:, :-1])
    n_roll, j_roll = R.rollout(net, n[:, 0], v0, u)
    assert torch.equal(n_roll, n[:, :1].expand_as(n_roll)) and torch.equal(j_roll, torch.zeros_like(j_roll))


def test_preparation_cannot_read_the_first_interval_and_no_row_reads_a_later_one():
    net = model()
    n, j, v0, u = trajectory(batch=1, intervals=10)
    rows = R.rows_from_states(n[:, :-1], j[:, :-1], v0, u).to(torch.float32)
    base = net(rows)
    for later in range(1, rows.shape[1]):
        for field in (M.DENSITY, M.CURRENT, M.POTENTIAL):
            changed = rows.clone()
            changed[:, later, field] += 1.0
            out = net(changed)
            assert torch.equal(out[:, :later], base[:, :later]), (later, field)
            assert not torch.equal(out[:, later], base[:, later])


def test_complete_and_truncated_histories_agree_at_every_prefix():
    net = model()
    n, j, v0, u = trajectory(batch=2, intervals=10)
    rows = R.rows_from_states(n[:, :-1], j[:, :-1], v0, u).to(torch.float32)
    full = net(rows)
    for length in range(1, rows.shape[1] + 1):
        torch.testing.assert_close(net(rows[:, :length]), full[:, :length], rtol=1e-6, atol=1e-6)


def test_marker_separates_identical_first_rows_and_only_row_zero():
    net = model()
    n, j, v0, u = trajectory(batch=1, intervals=3)
    u[:] = 0.0
    j[:, 0] = 0.0
    rows = R.rows_from_states(n[:, :-1], j[:, :-1], v0, u).to(torch.float32)
    assert torch.equal(rows[:, 0], rows[:, 1])
    capture = {}
    net(rows, capture=capture)
    embed = capture["embed"]
    assert not torch.equal(embed[:, 0], embed[:, 1])
    torch.testing.assert_close(embed[:, 0] - net.marker, embed[:, 1], rtol=0, atol=1e-6)
    plain = net.embed((rows.double() / net.input_scale()).float())
    torch.testing.assert_close(embed[:, 2:], plain[:, 2:], rtol=0, atol=0)


def test_rope_scores_depend_only_on_the_difference_of_positions():
    torch.manual_seed(3)
    q, k = torch.randn(1, 1, 6, 16), torch.randn(1, 1, 6, 16)
    positions = torch.tensor([0, 0, 1, 2, 3, 4])
    def scores(shift):
        cos, sin = M.rope_angles(positions + shift, 16, 10000.0)
        return M.apply_rope(q, cos, sin) @ M.apply_rope(k, cos, sin).transpose(-1, -2)
    torch.testing.assert_close(scores(0), scores(37), rtol=1e-5, atol=1e-5)
    cos, sin = M.rope_angles(torch.zeros(6, dtype=torch.long), 16, 10000.0)
    torch.testing.assert_close(M.apply_rope(q, cos, sin), q, rtol=0, atol=0)


def test_first_gradient_reaches_only_the_readout_and_the_second_reaches_the_body():
    net = model(readout=False).train()
    n, j, v0, u = trajectory()
    targets = M.normalised_rates(n, j, SCALES, H)
    rows = R.rows_from_states(n[:, :-1], j[:, :-1], v0, u).to(torch.float32)
    optimiser = torch.optim.SGD(net.parameters(), lr=0.1)
    body = [p for name, p in net.named_parameters() if not name.startswith("readout")]
    M.loss_terms(net(rows), targets)["loss"].backward()
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in body)
    assert torch.count_nonzero(net.readout.weight.grad) > 0
    optimiser.step()
    optimiser.zero_grad()
    M.loss_terms(net(rows), targets)["loss"].backward()
    assert all(torch.count_nonzero(p.grad) > 0 for p in body)


def test_loss_ignores_the_preparation_output_and_scales_each_field_apart():
    net = model()
    n, j, v0, u = trajectory()
    targets = M.normalised_rates(n, j, SCALES, H)
    rows = R.rows_from_states(n[:, :-1], j[:, :-1], v0, u).to(torch.float32)
    z = net(rows).detach()
    base = M.loss_terms(z, targets)
    moved = z.clone()
    moved[:, 0] += 100.0
    assert torch.equal(M.loss_terms(moved, targets)["loss"], base["loss"])
    perfect = torch.cat([z[:, :1], targets.to(torch.float32)], dim=1)
    terms = M.loss_terms(perfect, targets)
    assert float(terms["loss"]) < 1e-12
    bad_n = perfect.clone()
    bad_n[:, 1:, M.DENSITY] += 1.0
    terms = M.loss_terms(bad_n, targets)
    assert float(terms["loss_n"]) == pytest.approx(1.0) and float(terms["loss_j"]) < 1e-12
    assert float(terms["loss"]) == pytest.approx(0.5)
    bad_j = perfect.clone()
    bad_j[:, 1:, M.N_SITES:] += 2.0
    terms = M.loss_terms(bad_j, targets)
    assert float(terms["loss_j"]) == pytest.approx(4.0) and float(terms["loss_n"]) < 1e-12


def test_exact_rates_reconstruct_the_next_states():
    net = model(readout=False)
    n, j, v0, u = trajectory()
    targets = M.normalised_rates(n, j, SCALES, H)
    n_next, j_next = net.next_state(n[:, :-1], j[:, :-1], targets)
    torch.testing.assert_close(n_next, n[:, 1:], rtol=0, atol=1e-15)
    torch.testing.assert_close(j_next, j[:, 1:], rtol=0, atol=1e-15)


def test_rollout_equals_single_calls_and_reads_no_solver_state_after_frame_zero():
    net = model()
    n, j, v0, u = trajectory(batch=2, intervals=8)
    n_roll, j_roll = R.rollout(net, n[:, 0], v0, u)
    assert n_roll.shape == n.shape and j_roll.shape == j.shape
    # by hand: two rows, then append the prediction with the next potential
    rows = R.rows_from_states(n[:, :1], torch.zeros_like(j[:, :1]), v0, u)
    states_n, states_j = [n[:, 0]], [torch.zeros_like(j[:, 0])]
    for k in range(u.shape[1]):
        z = net(rows.float())[:, -1]
        nn_, jj = net.next_state(states_n[-1], states_j[-1], z)
        states_n.append(nn_)
        states_j.append(jj)
        if k + 1 < u.shape[1]:
            rows = torch.cat([rows, torch.cat([nn_, jj, v0 + u[:, k + 1]], -1)[:, None]], 1)
    torch.testing.assert_close(n_roll, torch.stack(states_n, 1), rtol=0, atol=0)
    torch.testing.assert_close(j_roll, torch.stack(states_j, 1), rtol=0, atol=0)
    garbage = n.clone()
    garbage[:, 1:] = 7.0
    again, _ = R.rollout(net, garbage[:, 0], v0, u)
    assert torch.equal(again, n_roll)


def test_drive_row_k_first_affects_frame_k_plus_one():
    net = model()
    n, j, v0, u = trajectory(batch=1, intervals=8)
    base, _ = R.rollout(net, n[:, 0], v0, u)
    for k in (0, 3, 7):
        changed = u.clone()
        changed[:, k] += 0.5
        out, _ = R.rollout(net, n[:, 0], v0, changed)
        assert torch.equal(out[:, : k + 1], base[:, : k + 1]) and not torch.equal(out[:, k + 1], base[:, k + 1])


def test_propagate_from_an_exact_prefix_matches_the_exact_history_pass():
    net = model()
    n, j, v0, u = trajectory(batch=2, intervals=10)
    exact = R.exact_history(net, n, j, v0, u)
    for m in (0, 4, 9):
        n_states, j_states = R.propagate(net, n[:, : m + 1], j[:, : m + 1], v0, u, steps=1)
        torch.testing.assert_close(n_states[:, -1], exact["n"][:, m], rtol=1e-6, atol=1e-9)
        torch.testing.assert_close(j_states[:, -1], exact["j"][:, m], rtol=1e-6, atol=1e-9)


def test_scales_and_step_travel_with_a_checkpoint():
    net = model()
    state = copy.deepcopy(net.state_dict())
    other = M.Model(SMALL, {name: 1.0 for name in M.SCALE_NAMES}, 0.5)
    other.load_state_dict(state)
    assert other.scales() == net.scales() == SCALES | {"h_au": H}


def test_bad_scales_are_refused():
    with pytest.raises(ValueError):
        M.Model(SMALL, SCALES | {"s_j": 0.0}, H)
    with pytest.raises(ValueError):
        M.Model(SMALL, {k: v for k, v in SCALES.items() if k != "sigma_v"}, H)
