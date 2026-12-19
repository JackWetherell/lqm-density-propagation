"""Independent tests of the E003 model and rollout against the brief's checks 1 to 3.

Written by claude-model from section 3 and 4 of the brief and the architecture guide, to test
code it did not write (e3_model, e3_rollout, and the parts of e3_train that build rows, update
the weights and write checkpoints). Rows are compared with claude-data's `e3_data.tokens`, never
with a third builder.

Conventions. Most tests use the default `Config` (the 3,323,647-parameter model) with a
non-zero readout set here, so every output depends on the network. Every check is a function
that is run on the real code and again on a deliberately broken variant, which it has to
reject: an unmasked attention, a mask built from rotary positions, a forecast that reads its
target, a drive read one row early or late, a rollout fed solver states, a rollout one step
short, a non-zero initial readout, swapped rate scales, and losses that pool or shift fields.

Precision. Perturbations keep the shape of the input, so the float32 network must leave
earlier outputs equal bit for bit. Sequences of different length are not computed bit for
bit alike (measured on CPU: up to 2.4e-6 in float32, 4.0e-15 in float64, on rates of order
one), so the comparison of truncated and complete passes runs a float64 copy of the network
with a tolerance of 1e-12, far below any leak.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

import e3_data
import e3_model as M
import e3_rollout as R
import e3_train as T

SCALES = {"sigma_n": 0.11, "sigma_j": 6.2e-3, "sigma_v": 0.88, "s_n": 4.8e-3, "s_j": 4.2e-3}
H = 0.1
TINY = M.Config(width=32, blocks=1, head_width=16)
STEP = {"density": 0.05, "current": 0.005, "potential": 0.3}
SLICES = {"density": M.DENSITY, "current": M.CURRENT, "potential": M.POTENTIAL}


# ---- synthetic inputs and models

def trajectory(batch: int = 2, intervals: int = 12, seed: int = 0):
    """Float64 tensors n (B, K+1, 128), j (B, K+1, 127) with j_0 = 0, v0 (B, 128), u (B, K, 128).

    Values have the sizes of Dataset v2 and no structure, so any element that reaches an
    output changes it.
    """
    rng = np.random.default_rng(seed)
    n = 0.1 + 0.05 * rng.random((batch, intervals + 1, 128))
    j = 0.01 * rng.standard_normal((batch, intervals + 1, 127))
    j[:, 0] = 0.0
    v0 = -1.0 + 0.5 * np.cos(e3_data.X_BOHR)[None, :] + 0.1 * rng.random((batch, 128))
    u = 0.1 * rng.standard_normal((batch, intervals, 128))
    return tuple(torch.from_numpy(a) for a in (n, j, v0, u))


def network(config: M.Config = M.Config(), readout: bool = True, seed: int = 0) -> M.Model:
    """A model in eval mode; with `readout` its zero readout is replaced by N(0, 0.05^2) values."""
    torch.manual_seed(seed)
    net = M.Model(config, SCALES, H)
    if readout:
        g = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            net.readout.weight.copy_(0.05 * torch.randn(net.readout.weight.shape, generator=g))
            net.readout.bias.copy_(0.05 * torch.randn(net.readout.bias.shape, generator=g))
    return net.eval()


@pytest.fixture(scope="module")
def net() -> M.Model:
    return network()


@pytest.fixture(scope="module")
def net64(net) -> M.Model:
    return copy.deepcopy(net).double()


def unmasked(length, device=None):
    return torch.ones(length, length, dtype=torch.bool, device=device)


def by_position(length, device=None):
    """A mask built from rotary positions: the preparation (position 0) sees the first interval."""
    p = M.default_positions(length).to(device)
    return p[None, :] <= p[:, None]


def rows_of(n, j, v0, u):
    """Training rows through the lead's builder, as e3_train.make_split builds them."""
    return R.rows_from_states(n[:, :-1], j[:, :-1], v0, u)


def tokens(n, j, v0, u) -> torch.Tensor:
    """claude-data's rows for tensors, trajectory by trajectory, float64."""
    return torch.stack([torch.from_numpy(e3_data.tokens(n[b].numpy(), j[b].numpy(), v0[b].numpy(),
                                                        u[b].numpy())) for b in range(n.shape[0])])


# ---- check 1: preparation, marker, positions, rows

def assert_preparation_blind(model: M.Model, rows: torch.Tensor) -> None:
    """The preparation output (row 0) is unchanged by any field of the first interval row."""
    base = model(rows)
    for field, part in SLICES.items():
        changed = rows.clone()
        changed[:, 1, part] += STEP[field]
        assert torch.equal(model(changed)[:, 0], base[:, 0]), \
            f"the preparation output read the {field} of the first interval row"
        assert not torch.equal(model(changed)[:, 1], base[:, 1]), f"the {field} of row 1 is unused"


def test_preparation_row_cannot_attend_to_the_first_interval_row(net, monkeypatch):
    n, j, v0, u = trajectory()
    rows = rows_of(n, j, v0, u).float()
    with torch.no_grad():
        assert_preparation_blind(net, rows)
        # the attention weights, read through the capture path after showing it is the same model
        capture = {}
        torch.testing.assert_close(net(rows, capture=capture), net(rows), rtol=0, atol=1e-5)
        for block in range(net.config.blocks):
            weights = capture[f"block{block}.attention"]          # (B, heads, L, L)
            assert torch.all(weights[..., 0, 1:] == 0) and torch.all(weights[..., 0, 0] == 1)
            assert torch.all(weights.triu(diagonal=1) == 0)
            assert torch.all(weights[..., 1, :2] > 0)              # T0 reads P and itself
        monkeypatch.setattr(M, "causal_mask", by_position)
        with pytest.raises(AssertionError, match="preparation output read the density"):
            assert_preparation_blind(net, rows)


def assert_marker_separates(model: M.Model, rows: torch.Tensor) -> None:
    assert torch.equal(rows[:, 0], rows[:, 1]), "the test needs identical first two rows"
    z = model(rows)
    assert not torch.equal(z[:, 0], z[:, 1]), "the preparation and the first interval are not told apart"


def test_the_marker_alone_separates_identical_preparation_and_first_interval_rows(net):
    n, j, v0, u = trajectory()
    u[:, 0] = 0.0                                   # the drive starts later, j_0 = 0
    rows = rows_of(n, j, v0, u).float()
    with torch.no_grad():
        assert_marker_separates(net, rows)
        blank = copy.deepcopy(net)
        blank.marker.zero_()
        with pytest.raises(AssertionError, match="not told apart"):
            assert_marker_separates(blank, rows)
        # without the marker both rows see identical keys at position 0 and give one output
        z = blank(rows)
        assert torch.equal(z[:, 0], z[:, 1])
        # the marker enters row 0 only, immediately after the input projection
        marked, plain = {}, {}
        net(rows, capture=marked)
        blank(rows, capture=plain)
        assert torch.equal(marked["embed"][:, 1:], plain["embed"][:, 1:])
        torch.testing.assert_close(marked["embed"][:, 0] - plain["embed"][:, 0],
                                   net.marker.expand(2, -1), rtol=0, atol=1e-6)


def test_rotary_positions_are_zero_zero_one_and_shared_by_model_rollout_and_data(net):
    for intervals in (1, 12, 100):
        assert M.default_positions(intervals + 1).tolist() == e3_data.positions(intervals).tolist() \
            == [0] + list(range(intervals))
    n, j, v0, u = trajectory()
    rows = rows_of(n, j, v0, u).float()
    with torch.no_grad():
        given = net(rows, torch.from_numpy(e3_data.positions(12)))
        assert torch.equal(net(rows), given)
        # broken: positions 0, 1, ..., K give the preparation its own time and change the output
        assert not torch.equal(net(rows, torch.arange(13)), given)


def assert_relative_positions(model: M.Model, rows: torch.Tensor) -> None:
    """Rotating queries and keys alike makes every score, so every output, depend on position
    differences only: a common shift of all positions changes nothing beyond rounding."""
    positions = M.default_positions(rows.shape[1])
    base = model(rows, positions)
    for shift in (1, 37, 1000):
        worst = float((model(rows, positions + shift) - base).abs().max())
        assert worst <= 1e-9, f"a common shift of {shift} changes the output by {worst:.3g}"


def test_outputs_depend_on_position_differences_only(net64, monkeypatch):
    n, j, v0, u = trajectory(seed=15)
    rows = rows_of(n, j, v0, u)
    with torch.no_grad():
        assert_relative_positions(net64, rows)
        real = M.apply_rope
        calls = [0]

        def queries_only(x, cos, sin):     # broken: Attention rotates q, then k; leave k alone
            calls[0] += 1
            return real(x, cos, sin) if calls[0] % 2 else x

        monkeypatch.setattr(M, "apply_rope", queries_only)
        with pytest.raises(AssertionError, match="common shift of 1 changes"):
            assert_relative_positions(net64, rows)


def assert_input_scaling(model: M.Model, rows: torch.Tensor, scales: dict) -> None:
    """Interval rows reach the network as [n / sigma_n, j / sigma_j, v / sigma_v], then the projection.

    The rows are handed over in float64 so the division inside the model is compared alone; the
    lead's callers cast rows to float32 first, which rounds each physical value once more.
    """
    assert rows.dtype == torch.float64
    scaled = rows.clone()
    for field, name in (("density", "sigma_n"), ("current", "sigma_j"), ("potential", "sigma_v")):
        scaled[..., SLICES[field]] = rows[..., SLICES[field]] / scales[name]
    capture = {}
    model(rows, capture=capture)
    expected = model.embed(scaled.to(model.embed.weight.dtype))
    assert torch.equal(capture["embed"][:, 1:], expected[:, 1:]), "the input rows are not scaled field by field"


def test_each_field_is_divided_by_its_own_training_rms_before_the_projection(net):
    n, j, v0, u = trajectory(seed=16)
    rows = rows_of(n, j, v0, u)
    with torch.no_grad():
        assert_input_scaling(net, rows, SCALES)
        swapped = copy.deepcopy(net)
        swapped.sigma_n.fill_(SCALES["sigma_j"])
        swapped.sigma_j.fill_(SCALES["sigma_n"])
        with pytest.raises(AssertionError, match="not scaled field by field"):
            assert_input_scaling(swapped, rows, SCALES)


def assert_rows_are_tokens(rows: torch.Tensor, n, j, v0, u, what: str) -> None:
    assert torch.equal(rows, tokens(n, j, v0, u)), f"{what} differ from e3_data.tokens"


def test_rows_from_states_equal_the_data_layers_tokens_for_every_prefix():
    n, j, v0, u = trajectory(batch=3, intervals=20, seed=1)
    for m in range(20):
        # a prefix of m + 1 states and the drive through row m, as the rollout holds it; the
        # longest is m = K - 1, since there is no drive row K
        assert_rows_are_tokens(R.rows_from_states(n[:, :m + 1], j[:, :m + 1], v0, u),
                               n[:, :m + 1], j[:, :m + 1], v0, u[:, :m + 1], f"rows of prefix {m}")
    # a whole trajectory, as training holds it: frame K is a target only
    assert_rows_are_tokens(rows_of(n, j, v0, u), n, j, v0, u, "training rows")
    split = T.make_split(n.numpy(), j.numpy(), v0.numpy(), u.numpy(), ["F"] * 3, ["single"] * 3,
                         ["C", "P", "D"], SCALES, H, "cpu")
    assert_rows_are_tokens(split.rows, n, j, v0, u, "make_split rows")
    rates = e3_data.targets(n.numpy(), j.numpy(), H).rates
    assert np.array_equal(split.targets[..., M.DENSITY].numpy(), rates[..., :128] / SCALES["s_n"])
    assert np.array_equal(split.targets[..., M.N_SITES:].numpy(), rates[..., 128:] / SCALES["s_j"])
    # broken: the drive one row late in the rows
    with pytest.raises(AssertionError, match="training rows differ"):
        assert_rows_are_tokens(rows_of(n, j, v0, torch.roll(u, 1, dims=1)), n, j, v0, u, "training rows")


def test_exact_history_aligns_each_forecast_with_its_interval_row(net):
    n, j, v0, u = trajectory()
    out = R.exact_history(net, n, j, v0, u)
    with torch.no_grad():
        z = net(rows_of(n, j, v0, u).float())
    assert out["z"].shape == (2, 12, 255) and torch.equal(out["z"], z[:, 1:])  # no preparation target
    increment = H * SCALES["s_n"] * out["z"][..., M.DENSITY].double()
    torch.testing.assert_close(out["n"], n[:, :-1] + increment, rtol=0, atol=1e-16)
    assert not torch.allclose(out["n"], n[:, 1:] + increment, rtol=0, atol=1e-6)
    # the outputs e3_train scores every epoch are these, row for row
    split = T.make_split(n.numpy(), j.numpy(), v0.numpy(), u.numpy(), ["F", "F"], ["single"] * 2,
                         ["C", "P"], SCALES, H, "cpu")
    assert np.array_equal(T.exact_outputs(net, split), out["z"].double().numpy())
    assert not np.array_equal(T.exact_outputs(net, split), z[:, :-1].double().numpy())  # broken: one row early


# ---- check 2: prefixes, perturbations, rollout

def assert_prefixes_agree(model: M.Model, rows: torch.Tensor, atol: float) -> None:
    full = model(rows)
    for length in range(1, rows.shape[1] + 1):
        worst = float((model(rows[:, :length]) - full[:, :length]).abs().max())
        assert worst <= atol, f"a pass truncated to {length} rows differs by {worst:.3g}"


def test_complete_and_truncated_exact_history_passes_agree_at_every_prefix(net64, monkeypatch):
    n, j, v0, u = trajectory(intervals=100, seed=2)
    with torch.no_grad():
        assert_prefixes_agree(net64, rows_of(n, j, v0, u), atol=1e-12)
    # the same through exact_history and propagate, for every prefix of a shorter trajectory
    n, j, v0, u = trajectory(intervals=12, seed=3)
    full = R.exact_history(net64, n, j, v0, u)
    for m in range(12):
        part = R.exact_history(net64, n[:, :m + 2], j[:, :m + 2], v0, u[:, :m + 1])
        torch.testing.assert_close(part["z"], full["z"][:, :m + 1], rtol=0, atol=1e-12)
        n_states, j_states = R.propagate(net64, n[:, :m + 1], j[:, :m + 1], v0, u, steps=1)
        torch.testing.assert_close(n_states[:, -1], full["n"][:, m], rtol=0, atol=1e-15)
        torch.testing.assert_close(j_states[:, -1], full["j"][:, m], rtol=0, atol=1e-15)
    monkeypatch.setattr(M, "causal_mask", unmasked)
    with torch.no_grad(), pytest.raises(AssertionError, match="truncated to 1 rows"):
        assert_prefixes_agree(net64, rows_of(n, j, v0, u), atol=1e-12)


def assert_causal_forecasts(forecast, n, j, v0, u) -> None:
    """forecast(n, j, v0, u) -> z (B, K, 255), row k the forecast of frame k + 1.

    In trajectory 1 only, and one at a time: the density of frame f, the current of frame f
    (f = 1 ... K, frame K being a target only) and the drive row k. Trajectory 0 must not
    change; trajectory 1's forecasts before the first row that holds the perturbed value must
    not change, bit for bit; that row's forecast must change.
    """
    base = forecast(n, j, v0, u)
    intervals = u.shape[1]
    cases = [("density", f) for f in range(1, intervals + 1)] + \
            [("current", f) for f in range(1, intervals + 1)] + [("potential", k) for k in range(intervals)]
    for kind, index in cases:
        changed = {"density": n.clone(), "current": j.clone(), "potential": u.clone()}
        changed[kind][1, index] += STEP[kind]
        out = forecast(changed["density"], changed["current"], v0, changed["potential"])
        assert torch.equal(out[0], base[0]), f"{kind} {index} of trajectory 1 changed trajectory 0"
        assert torch.equal(out[1, :index], base[1, :index]), f"{kind} {index} changed an earlier forecast"
        if index < intervals:
            assert not torch.equal(out[1, index], base[1, index]), f"{kind} {index} changed no forecast"


def test_future_densities_currents_and_potentials_each_alone_leave_earlier_forecasts_unchanged(net, monkeypatch):
    n, j, v0, u = trajectory(intervals=12, seed=4)
    exact = lambda n, j, v0, u: R.exact_history(net, n, j, v0, u)["z"]
    assert_causal_forecasts(exact, n, j, v0, u)

    def leaked(n, j, v0, u):        # rows built from the next frame: each forecast sees its target
        with torch.no_grad():
            return net(R.rows_from_states(n[:, 1:], j[:, 1:], v0, u).float())[:, 1:]

    with pytest.raises(AssertionError, match="density 1 changed an earlier forecast"):
        assert_causal_forecasts(leaked, n, j, v0, u)
    early = lambda n, j, v0, u: exact(n, j, v0, torch.roll(u, -1, dims=1))   # row k + 1 holds u[k + 1]
    with pytest.raises(AssertionError, match="potential 0 changed no forecast"):
        assert_causal_forecasts(early, n, j, v0, u)
    monkeypatch.setattr(M, "causal_mask", unmasked)
    with pytest.raises(AssertionError, match="density 1 changed an earlier forecast"):
        assert_causal_forecasts(exact, n, j, v0, u)


def test_one_field_of_a_late_row_changes_only_that_row_and_later_in_101_rows(net):
    n, j, v0, u = trajectory(intervals=100, seed=5)
    rows = rows_of(n, j, v0, u).float()
    with torch.no_grad():
        base = net(rows)
        for row in (1, 2, 51, 100):
            for field, part in SLICES.items():
                changed = rows.clone()
                changed[:, row, part] += STEP[field]
                out = net(changed)
                assert torch.equal(out[:, :row], base[:, :row]), (row, field)
                assert not torch.equal(out[:, row], base[:, row]), (row, field)


def assert_ignores_solver_states(run, n, j, v0, u) -> None:
    """run(n, j, v0, u) -> generated (n, j) must not change when every solver state after frame 0 does."""
    spoiled_n, spoiled_j = n.clone(), j.clone()
    g = torch.Generator().manual_seed(99)
    spoiled_n[:, 1:] = torch.rand(spoiled_n[:, 1:].shape, generator=g, dtype=torch.float64)
    spoiled_j[:, 1:] = torch.randn(spoiled_j[:, 1:].shape, generator=g, dtype=torch.float64)
    first, second = run(n, j, v0, u), run(spoiled_n, spoiled_j, v0, u)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1]), \
        "the generated states depend on solver states after frame zero"


# e3_score.physical takes a mean over low-density tail sites, and these synthetic densities have none
NO_TAILS = pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")


@NO_TAILS
def test_rollout_ignores_every_solver_observable_after_frame_zero(net):
    n, j, v0, u = trajectory(intervals=30, seed=6)
    direct = lambda n, j, v0, u: R.rollout(net, n[:, 0], v0, u)
    assert_ignores_solver_states(direct, n, j, v0, u)
    settings = T.Settings(model=net.config)

    def evaluated(n, j, v0, u):     # the path e3_train takes every epoch
        split = T.make_split(n.numpy(), j.numpy(), v0.numpy(), u.numpy(), ["F", "F"], ["single"] * 2,
                             ["C", "P"], SCALES, H, "cpu")
        _, n_hat, j_hat = T.rollout_record(net, split, settings, H)
        return torch.from_numpy(n_hat), torch.from_numpy(j_hat)

    assert_ignores_solver_states(evaluated, n, j, v0, u)
    n_hat, j_hat = direct(n, j, v0, u)
    assert torch.equal(n_hat[:, 0], n[:, 0]) and torch.equal(j_hat[:, 0], torch.zeros_like(j[:, 0]))

    def teacher(n, j, v0, u):       # broken: every step continues from the solver's own prefix
        steps = [R.propagate(net, n[:, :k + 1], j[:, :k + 1], v0, u, steps=1) for k in range(u.shape[1])]
        return (torch.cat([n[:, :1]] + [s[0][:, -1:] for s in steps], 1),
                torch.cat([j[:, :1]] + [s[1][:, -1:] for s in steps], 1))

    with pytest.raises(AssertionError, match="after frame zero"):
        assert_ignores_solver_states(teacher, n, j, v0, u)


def record_calls(model: M.Model, run):
    """Run `run()` and return its result with the (rows, positions) of every model call."""
    calls = []
    hook = model.register_forward_pre_hook(lambda module, args: calls.append(
        (args[0].detach().clone(), args[1].clone() if len(args) > 1 else None)))
    try:
        result = run()
    finally:
        hook.remove()
    return result, calls


def assert_rollout_calls(calls, n_hat, j_hat, v0, u, model: M.Model) -> None:
    """Call k sees k + 2 rows equal to e3_data.tokens of the generated prefix, and its output
    gives frame k + 1; the last call has K + 1 rows and its last row carries u[K - 1]."""
    intervals = u.shape[1]
    assert len(calls) == intervals, f"{len(calls)} calls for {intervals} intervals"
    for k, (rows, positions) in enumerate(calls):
        assert rows.shape[1] == k + 2, f"call {k} sees {rows.shape[1]} rows"
        assert torch.equal(positions, torch.from_numpy(e3_data.positions(k + 1))), f"positions of call {k}"
        expected = tokens(n_hat[:, :k + 1], j_hat[:, :k + 1], v0, u[:, :k + 1]).to(rows.dtype)
        assert torch.equal(rows, expected), f"rows of call {k} differ from e3_data.tokens"
        with torch.no_grad():
            z = model(rows)[:, -1]
        n_next, j_next = model.next_state(n_hat[:, k], j_hat[:, k], z)
        assert torch.equal(n_next, n_hat[:, k + 1]) and torch.equal(j_next, j_hat[:, k + 1]), f"frame {k + 1}"
    last = calls[-1][0]
    assert last.shape[1] == intervals + 1, f"the final call has {last.shape[1]} rows"
    assert torch.equal(last[:, -1, M.POTENTIAL], (v0 + u[:, intervals - 1]).to(last.dtype)), "last drive row"


def test_rollout_grows_from_two_rows_to_101_and_its_last_call_reads_u99(net):
    n, j, v0, u = trajectory(intervals=100, seed=7)
    (n_hat, j_hat), calls = record_calls(net, lambda: R.rollout(net, n[:, 0], v0, u))
    assert n_hat.shape == (2, 101, 128) and j_hat.shape == (2, 101, 127) and n_hat.dtype == torch.float64
    assert_rollout_calls(calls, n_hat, j_hat, v0, u, net)
    # broken: a rollout that stops one step short makes no call with 101 rows
    zero = torch.zeros(2, 1, 127, dtype=torch.float64)
    (n_short, j_short), short = record_calls(net, lambda: R.propagate(net, n[:, :1], zero, v0, u, steps=99))
    with pytest.raises(AssertionError, match="99 calls for 100 intervals"):
        assert_rollout_calls(short, n_short, j_short, v0, u, net)


def assert_drive_timing(run, n0, v0, u, rows) -> None:
    """Changing u[k] alone leaves frames 0 ... k equal and changes both fields at frame k + 1."""
    base_n, base_j = run(n0, v0, u)
    for k in rows:
        changed = u.clone()
        changed[:, k] += STEP["potential"]
        out_n, out_j = run(n0, v0, changed)
        assert torch.equal(out_n[:, :k + 1], base_n[:, :k + 1]) and torch.equal(out_j[:, :k + 1], base_j[:, :k + 1]), \
            f"u[{k}] changed a frame before {k + 1}"
        assert not torch.equal(out_n[:, k + 1], base_n[:, k + 1]), f"u[{k}] did not change the density of frame {k + 1}"
        assert not torch.equal(out_j[:, k + 1], base_j[:, k + 1]), f"u[{k}] did not change the current of frame {k + 1}"


def test_changing_u_k_first_changes_frame_k_plus_one(net):
    n, j, v0, u = trajectory(intervals=12, seed=8)
    real = lambda n0, v0, u: R.rollout(net, n0, v0, u)
    assert_drive_timing(real, n[:, 0], v0, u, range(12))
    early = lambda n0, v0, u: real(n0, v0, torch.roll(u, -1, dims=1))     # reads u[k + 1] at step k
    with pytest.raises(AssertionError, match=r"u\[1\] changed a frame before 2"):
        assert_drive_timing(early, n[:, 0], v0, u, range(1, 12))          # u[0] wraps to the end
    with pytest.raises(AssertionError, match=r"u\[0\] did not change the density of frame 1"):
        assert_drive_timing(early, n[:, 0], v0, u, range(12))
    late = lambda n0, v0, u: real(n0, v0, torch.roll(u, 1, dims=1))       # reads u[k - 1] at step k
    with pytest.raises(AssertionError, match=r"u\[0\] did not change the density of frame 1"):
        assert_drive_timing(late, n[:, 0], v0, u, range(12))
    # the full length: u[99] reaches frame 100 and nothing earlier
    n, j, v0, u = trajectory(intervals=100, seed=9)
    assert_drive_timing(real, n[:, 0], v0, u, (0, 99))


# ---- check 3: initial copy, first gradient, reconstruction, loss, parameters

def assert_copies(model: M.Model, n, j, v0, u) -> None:
    out = R.exact_history(model, n, j, v0, u)
    assert torch.equal(out["z"], torch.zeros_like(out["z"])), "the initial rates are not zero"
    assert torch.equal(out["n"], n[:, :-1]) and torch.equal(out["j"], j[:, :-1]), "exact history does not copy"
    n_hat, j_hat = R.rollout(model, n[:, 0], v0, u)
    assert torch.equal(n_hat, n[:, :1].expand_as(n_hat)), "the rollout does not hold the initial density"
    assert torch.equal(j_hat, torch.zeros_like(j_hat)), "the rollout does not hold zero current"


def test_the_untrained_model_copies_both_fields_exactly():
    n, j, v0, u = trajectory(intervals=100, seed=10)
    untrained = network(readout=False)
    assert_copies(untrained, n, j, v0, u)
    with torch.no_grad():
        untrained.readout.bias[200] = 1e-3          # broken: one current rate is not zero
    with pytest.raises(AssertionError, match="initial rates are not zero"):
        assert_copies(untrained, n, j, v0, u)


def gradients_by_update(model: M.Model, rows, targets, updates: int) -> list[dict[str, bool]]:
    """Which parameters get a nonzero gradient at each update, with e3_train's optimiser,
    schedule and clipping, as its training loop applies them."""
    settings = T.Settings(model=model.config)
    optimiser = T.optimiser(model, settings)
    model.train()
    seen = []
    for update in range(updates):
        for group in optimiser.param_groups:
            group["lr"] = T.learning_rate(update, 3500, settings)
        terms = M.loss_terms(model(rows), targets)
        optimiser.zero_grad(set_to_none=True)
        terms["loss"].backward()
        seen.append({name: p.grad is not None and bool(torch.count_nonzero(p.grad))
                     for name, p in model.named_parameters()})
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip_norm)
        optimiser.step()
    return seen


def assert_body_waits_one_update(seen: list[dict[str, bool]]) -> None:
    body = [name for name in seen[0] if not name.startswith("readout.")]
    moved = [name for name in body if seen[0][name]]
    assert not moved, f"the body has a nonzero gradient at the first update: {moved[:3]}"
    assert seen[0]["readout.weight"] and seen[0]["readout.bias"], "the readout gets no first gradient"
    still = [name for name in body if not seen[1][name]]
    assert not still, f"no gradient at the second update for {still}"


def test_the_first_nonzero_gradient_to_the_body_arrives_on_the_second_update():
    n, j, v0, u = trajectory(intervals=12, seed=11)
    rows = rows_of(n, j, v0, u).float()
    targets = M.normalised_rates(n, j, SCALES, H)
    assert_body_waits_one_update(gradients_by_update(network(readout=False), rows, targets, 2))
    with pytest.raises(AssertionError, match="body has a nonzero gradient at the first update"):
        assert_body_waits_one_update(gradients_by_update(network(readout=True), rows, targets, 2))


def exact_rates(n, j) -> torch.Tensor:
    """Normalised exact rates from claude-data's targets, float64."""
    rates = e3_data.targets(n.numpy(), j.numpy(), H).rates
    return torch.from_numpy(np.concatenate((rates[..., :128] / SCALES["s_n"], rates[..., 128:] / SCALES["s_j"]), -1))


def assert_reconstructs(model: M.Model, n, j) -> None:
    """next_state(q_k, exact z_k) = q_{k+1} to rounding: |error| <= 2 (4 eps |dq| + eps |q|) per field."""
    n_next, j_next = model.next_state(n[:, :-1], j[:, :-1], exact_rates(n, j))
    assert n_next.dtype == j_next.dtype == torch.float64
    eps = torch.finfo(torch.float64).eps
    for name, got, q in (("density", n_next, n), ("current", j_next, j)):
        bound = 2 * (4 * eps * float(q.diff(dim=1).abs().max()) + eps * float(q.abs().max()))
        worst = float((got - q[:, 1:]).abs().max())
        assert worst <= bound, f"{name} reconstructed with error {worst:.3g} above {bound:.3g}"


def test_exact_normalised_rates_reconstruct_the_solver_states():
    n, j, *_ = trajectory(batch=3, intervals=30, seed=12)
    assert_reconstructs(network(TINY), n, j)
    swapped = M.Model(TINY, SCALES | {"s_n": SCALES["s_j"], "s_j": SCALES["s_n"]}, H)
    with pytest.raises(AssertionError, match="density reconstructed"):
        assert_reconstructs(swapped, n, j)


@pytest.mark.xfail(strict=True, reason=(
    "e3_train.train builds the model with Model(...).to(device=device, dtype=dtype), which rounds "
    "the float64 buffers h_au, s_n, s_j and sigma_* to float32; casting them back to float64 "
    "afterwards keeps the rounded values (h_au 0.10000000149011612, s_n 0.004800000227987766). "
    "The checkpoint's buffers then differ from its own state['scales'], and exact rates miss the "
    "solver state by a relative 6.2e-8 of each density increment. Finding for the lead."))
@NO_TAILS
def test_a_training_checkpoint_keeps_the_scales_and_step_it_was_given(tmp_path):
    n, j, v0, u = trajectory(batch=2, intervals=6, seed=13)
    split = T.make_split(n.numpy(), j.numpy(), v0.numpy(), u.numpy(), ["F", "F"], ["single"] * 2,
                         ["C", "P"], SCALES, H, "cpu")
    T.train(T.Settings(model=TINY, batch_trajectories=2, max_epochs=0), SCALES, H, split, split,
            tmp_path / "run")
    saved = torch.load(tmp_path / "run" / "checkpoints" / "initial.pt", weights_only=False)
    restored = M.Model(TINY, SCALES, H)
    restored.load_state_dict(saved["model"])
    assert_reconstructs(restored, n, j)
    assert restored.scales() == SCALES | {"h_au": H} == saved["state"]["scales"] | {"h_au": saved["state"]["h_au"]}


def assert_fields_kept_apart(loss_terms, targets: torch.Tensor) -> None:
    """An error of 0.5 at the last density site appears in loss_n only, as 0.25 / 128, and one at
    the first link in loss_j only, as 0.25 / 127; the preparation output never counts."""
    perfect = torch.cat([torch.zeros_like(targets[:, :1]), targets], dim=1).float()
    for column, field, other, sites in ((127, "loss_n", "loss_j", 128), (128, "loss_j", "loss_n", 127)):
        z = perfect.clone()
        z[:, 1:, column] += 0.5
        z[:, 0] += 100.0
        terms = loss_terms(z, targets)
        assert float(terms[other]) == 0.0, f"an error in column {column} appears in {other}"
        assert float(terms[field]) == pytest.approx(0.25 / sites, rel=1e-5), f"{field} is {float(terms[field])}"
        assert float(terms["loss"]) == pytest.approx(0.5 * 0.25 / sites, rel=1e-5), "the total is not the mean"


def test_a_rate_error_in_one_field_appears_only_in_that_fields_loss_term():
    n, j, *_ = trajectory(intervals=12, seed=14)
    targets = M.normalised_rates(n, j, SCALES, H)
    assert_fields_kept_apart(M.loss_terms, targets)

    def pooled(z, targets):         # broken: one mean over all 255 rates
        e = ((z[:, 1:].float() - targets.float()) ** 2).mean()
        return {"loss": e, "loss_n": e, "loss_j": e}

    def slipped(z, targets):        # broken: the field boundary one column early
        e = (z[:, 1:].float() - targets.float()) ** 2
        n_, j_ = e[..., :127].mean(), e[..., 127:].mean()
        return {"loss": 0.5 * (n_ + j_), "loss_n": n_, "loss_j": j_}

    for broken in (pooled, slipped):
        with pytest.raises(AssertionError, match="appears in loss_j"):
            assert_fields_kept_apart(broken, targets)


# The trainable coefficients of the architecture guide, page 3.
GUIDE = {"embedding": 98_304, "marker": 256, "queries, keys and values": 789_504,
         "attention output": 263_168, "feed-forward": 2_102_272, "layer normalisations": 4_608,
         "readout": 65_535}


def by_component(model: M.Model) -> dict[str, int]:
    parts = dict.fromkeys(GUIDE, 0)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("embed."):
            part = "embedding"
        elif name == "marker":
            part = "marker"
        elif ".attention.qkv." in name:
            part = "queries, keys and values"
        elif ".attention.out." in name:
            part = "attention output"
        elif ".mlp." in name:
            part = "feed-forward"
        elif "norm" in name:
            part = "layer normalisations"
        elif name.startswith("readout."):
            part = "readout"
        else:
            raise AssertionError(f"parameter {name} is in no component of the guide")
        parts[part] += p.numel()
    return parts


def assert_guide_count(model: M.Model) -> None:
    parts = by_component(model)
    assert parts == GUIDE, f"components {parts}"
    assert sum(parts.values()) == M.count(model) == 3_323_647


def test_parameter_count_is_3323647_with_the_guides_breakdown():
    model = M.Model(M.Config(), SCALES, H)
    assert_guide_count(model)
    assert sum(p.numel() for p in model.parameters()) == 3_323_647
    buffers = {name for name, _ in model.named_buffers()}
    assert set(M.SCALE_NAMES) | {"h_au"} <= buffers
    assert not ({name for name, _ in model.named_parameters()} & buffers)
    model.marker.requires_grad_(False)              # broken: a marker that does not train
    with pytest.raises(AssertionError, match="components"):
        assert_guide_count(model)
