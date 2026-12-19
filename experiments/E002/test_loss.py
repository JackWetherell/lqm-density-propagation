"""Tests of the windows, the two linked calls and the loss of E002b (brief checks 03 to 05)."""

from __future__ import annotations

import pytest
import torch

import loss as L
from model import Config, Model

SCALES = {"y_rms": 0.02, "u_rms": 0.05, "v0_rms": 0.9}


def make(seed: int = 0) -> Model:
    torch.manual_seed(seed)
    config = Config()
    x = (torch.arange(config.n_points) - (config.n_points - 1) / 2) * config.dx_bohr
    return Model(config, SCALES, x).double()


def stack(n_traj: int = 3, seed: int = 2):
    """A toy set of trajectories whose every frame and row is recognisable by its value."""
    generator = torch.Generator().manual_seed(seed)
    y = 0.02 * torch.randn(n_traj, 641, 128, generator=generator, dtype=torch.float64)
    y[:, 0] = 0.0                                   # the response at the start is zero
    u = 0.05 * torch.randn(n_traj, 640, 128, generator=generator, dtype=torch.float64)
    v0 = -torch.rand(n_traj, 128, generator=generator, dtype=torch.float64)
    return y, u, v0


def window(y, u, v0, trajectory, k):
    return L.gather(y, u, v0, torch.tensor(trajectory), torch.tensor(k))


def test_a_window_holds_the_frames_and_rows_the_brief_names():
    y, u, v0 = stack()
    w = window(y, u, v0, [1, 2], [100, 631])
    assert w.y_hist.shape == (2, 8, 128) and w.y_target.shape == (2, 9, 128)
    assert torch.equal(w.y_hist[0], y[1, 93:101]) and torch.equal(w.u_hist[0], u[1, 93:101])
    assert torch.equal(w.u_future[0], u[1, 101:109]) and torch.equal(w.y_target[0], y[1, 101:110])
    assert torch.equal(w.v0[1], v0[2])
    # The last pair: its ninth target is the last frame and its last drive row is row 639.
    assert torch.equal(w.y_target[1, 8], y[2, 640]) and torch.equal(w.u_future[1, 7], u[2, 639])
    assert bool(w.target_ok.all())


def test_the_start_from_rest_is_padded_with_a_zero_response_and_a_zero_drive():
    y, u, v0 = stack()
    w = window(y, u, v0, [0, 0], [0, 3])
    assert torch.count_nonzero(w.y_hist[0]) == 0                 # all eight response rows zero
    assert torch.count_nonzero(w.u_hist[0, :7]) == 0 and torch.equal(w.u_hist[0, 7], u[0, 0])
    assert torch.count_nonzero(w.u_hist[1, :4]) == 0 and torch.equal(w.u_hist[1, 4:], u[0, :4])
    assert torch.equal(w.y_hist[1, 4:], y[0, :4])


def test_starts_outside_the_trajectory_are_refused_and_the_last_single_call_is_flagged():
    y, u, v0 = stack()
    assert (L.LAST_SINGLE_START, L.LAST_PAIR_START) == (632, 631)   # 633 and 632 starts
    for bad in (-1, 633, 640):
        with pytest.raises(ValueError, match="start must lie"):
            window(y, u, v0, [0], [bad])
    w = window(y, u, v0, [0], [632])
    assert w.target_ok[0].tolist() == [True] * 8 + [False]
    assert torch.count_nonzero(w.y_target[0, 8]) == 0 and torch.count_nonzero(w.u_future[0, 7]) == 0
    with pytest.raises(ValueError, match="all nine target frames"):
        L.terms(make(), w)


def test_neither_call_reads_a_solver_density_after_k():
    model = make()
    y, u, v0 = stack()
    k = 200
    a, b = L.two_calls(model, window(y, u, v0, [1], [k]))
    poisoned = y.clone()
    poisoned[:, k + 1:] = 123.0
    a2, b2 = L.two_calls(model, window(poisoned, u, v0, [1], [k]))
    assert torch.equal(a, a2) and torch.equal(b, b2)
    changed = y.clone()
    changed[:, k] += 0.01                                        # frame k itself is an input
    a3, _ = L.two_calls(model, window(changed, u, v0, [1], [k]))
    assert not torch.equal(a, a3)


def test_the_drive_row_k_plus_4_leaves_forecasts_one_to_four_of_call_a_unchanged():
    model = make()
    y, u, v0 = stack()
    k = 300
    a, b = L.two_calls(model, window(y, u, v0, [0], [k]))
    changed = u.clone()
    changed[:, k + 4] += 0.2
    a2, b2 = L.two_calls(model, window(y, changed, v0, [0], [k]))
    assert torch.equal(a[:, :4], a2[:, :4]) and not torch.equal(a[:, 4], a2[:, 4])
    # Call B forecasts k+2 ... k+9: its forecasts of k+2, k+3, k+4 may not use row k+4.
    assert torch.equal(b[:, :3], b2[:, :3]) and not torch.equal(b[:, 3], b2[:, 3])


def test_a_tilt_and_its_reversal_agree_on_the_first_forecast_at_k_equal_q_minus_one():
    model = make()
    y, u, v0 = stack(n_traj=1)
    q = 120
    y2, u2 = y.clone(), u.clone()
    u2[:, q:] = -u[:, q:]                       # the partner reverses from interval q
    y2[:, q + 1:] = y[:, q + 1:] + 0.01         # and so its density differs from frame q+1
    both_y, both_u, both_v = torch.cat([y, y2]), torch.cat([u, u2]), torch.cat([v0, v0])
    a, b = L.two_calls(model, window(both_y, both_u, both_v, [0, 1], [q - 1, q - 1]))
    assert torch.equal(a[0, 0], a[1, 0])                 # frame q: same history, same forecast
    assert not torch.equal(a[0, 1], a[1, 1])             # frame q+1 can see the reversal
    assert not torch.equal(b[0, 0], b[1, 0])


def test_the_seven_overlaps_are_a2_to_a8_against_b1_to_b7():
    model = make()
    y, u, v0 = stack()
    w = window(y, u, v0, [0, 1, 2], [50, 300, 631])
    a, b = L.two_calls(model, w)
    parts = L.terms(model, w)
    assert parts["overlap"].item() == pytest.approx(((a[:, 1:] - b[:, :7]) ** 2).mean().item())
    target = w.y_target / 0.02
    assert parts["fit_a"].item() == pytest.approx(((a - target[:, :8]) ** 2).mean().item())
    assert parts["fit_b"].item() == pytest.approx(((b - target[:, 1:]) ** 2).mean().item())
    assert parts["fit"].item() == pytest.approx(0.5 * (parts["fit_a"] + parts["fit_b"]).item())
    total, _ = L.loss(model, w, 0.1)
    assert total.item() == pytest.approx((parts["fit"] + 0.1 * parts["overlap"]).item())


def test_pair_weights_give_a_weighted_mean():
    model = make()
    y, u, v0 = stack()
    w = window(y, u, v0, [0, 1], [50, 300])
    alone = [L.terms(model, window(y, u, v0, [t], [k])) for t, k in ((0, 50), (1, 300))]
    weighted = L.terms(model, w, torch.tensor([0.5, 1.0], dtype=torch.float64))
    for name in ("fit_a", "fit_b", "overlap"):
        expected = (0.5 * alone[0][name] + alone[1][name]) / 1.5
        assert weighted[name].item() == pytest.approx(expected.item())


def test_the_gradient_of_the_second_fit_term_reaches_the_first_forecast_without_consistency():
    model = make()
    y, u, v0 = stack()
    w = window(y, u, v0, [0], [200])
    a = model(w.y_hist, w.u_hist, w.v0, w.u_future[:, :7])
    a.retain_grad()
    first = a[:, :1] * model.y_rms
    b = model(torch.cat([w.y_hist[:, 1:], first], dim=1),
              torch.cat([w.u_hist[:, 1:], w.u_future[:, :1]], dim=1), w.v0, w.u_future[:, 1:])
    fit_b = ((b - w.y_target[:, 1:] / model.y_rms) ** 2).mean()
    fit_b.backward()
    assert a.grad[:, 0].abs().max() > 0          # reaches A1 through call B's input
    assert torch.count_nonzero(a.grad[:, 1:]) == 0   # and only A1: the other forecasts are not inputs
    # The same path is in the loss with lambda = 0: it differs from a loss with A1 detached.
    model.zero_grad()
    total, _ = L.loss(model, w, 0.0)
    total.backward()
    with_path = model.readout.weight.grad.clone()
    model.zero_grad()
    a = model(w.y_hist, w.u_hist, w.v0, w.u_future[:, :7])
    b = model(torch.cat([w.y_hist[:, 1:], (a[:, :1] * model.y_rms).detach()], dim=1),
              torch.cat([w.u_hist[:, 1:], w.u_future[:, :1]], dim=1), w.v0, w.u_future[:, 1:])
    target = w.y_target / model.y_rms
    (0.5 * (((a - target[:, :8]) ** 2).mean() + ((b - target[:, 1:]) ** 2).mean())).backward()
    assert not torch.allclose(with_path, model.readout.weight.grad)


def test_a_frozen_predictor_has_zero_overlap_and_a_zero_response_reconstructs_n0():
    class Frozen(torch.nn.Module):
        """Predicts no change from rest: every forecast is the zero response."""

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("y_rms", torch.tensor(0.02, dtype=torch.float64))

        def forward(self, y_hist, u_hist, v0, u_future, capture=None):
            return torch.zeros(y_hist.shape[0], 8, 128, dtype=torch.float64)

    y, u, v0 = stack()
    w = window(y, u, v0, [0, 1], [400, 631])               # late windows
    parts = L.terms(Frozen(), w)
    assert parts["overlap"].item() == 0.0
    assert parts["fit_a"].item() == pytest.approx(((w.y_target[:, :8] / 0.02) ** 2).mean().item())
    n0 = torch.rand(128, dtype=torch.float64)
    assert torch.equal(n0 + Frozen()(w.y_hist, w.u_hist, w.v0, w.u_future[:, :7])[0, 3] * 0.02, n0)
