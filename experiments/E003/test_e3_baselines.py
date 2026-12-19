"""Tests of the exact-history baselines of E003 (copy, linear, quadratic), CPU, synthetic data.

Every check is a function that is run on the real output and again on a deliberately broken
input, which it has to reject. Polynomial states are built from small integers, so every
frame, difference and forecast is exact in float64 and the tests can use equality: a forecast
that is exact must be equal bit for bit, and one that is not misses by a known integer.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import e3_baselines as B
import e3_data
import e3_model
import e3_score
import e3_train

H, S_N, S_J = 0.1, 4.8e-3, 4.2e-3
X_BOHR = (np.arange(128) - 63.5) * 0.2


# ---- synthetic states and drives

def polynomial(frames: int, width: int, degree: int, offset: float = 0.0):
    """q_k[g] = sum_p c_p[g] k^p with small integer coefficients, exact in float64.

    Returns the states (frames, width) and the coefficients c_0 ... c_3, each (width,). The
    constant term names the site (1000 + g + offset) so a misplaced column is visible.
    """
    g = np.arange(width, dtype=np.float64)
    coefficients = [1000.0 + g + offset, 1.0 + g % 7, 1.0 + g % 5, 1.0 + g % 3]
    k = np.arange(frames, dtype=np.float64)[:, None]
    states = sum(coefficients[p][None, :] * k**p for p in range(degree + 1))
    return states, coefficients


def polynomial_pair(frames: int, degree: int):
    """Density and current markers of the same degree; the current's are offset by -0.5."""
    n, cn = polynomial(frames, 128, degree)
    j, cj = polynomial(frames, 127, degree, offset=-0.5)
    return n, j, cn, cj


def generic(trajectories: int, intervals: int, seed: int = 0):
    """States of physical size with no structure: n near 0.1 bohr^-1, j near 0.01, j_0 = 0."""
    rng = np.random.default_rng(seed)
    n = 0.1 + 0.05 * rng.random((trajectories, intervals + 1, 128))
    j = 0.01 * rng.standard_normal((trajectories, intervals + 1, 127))
    j[:, 0] = 0.0
    return n, j


def drives(intervals: int, a: int, b: int) -> dict[str, np.ndarray]:
    """The five drives of the brief's table on the v2 grid, switch indices a and b."""
    k = np.arange(intervals)[:, None]
    tilt = 2 * 0.05 * X_BOHR
    bump = lambda centre: 0.16 * np.exp(-((X_BOHR - centre) ** 2) / (2 * 0.55**2))
    right, left = bump(2.0), bump(-2.0)
    return {"Z": np.zeros((intervals, 128)),
            "C": np.tile(tilt, (intervals, 1)),
            "P": np.where((k >= a) & (k < b), tilt, 0.0),
            "L": np.tile(right, (intervals, 1)),
            "D": np.where(k < a, 0.0, np.where(k < b, right, right + left))}


def by_hand(q: np.ndarray, method: str) -> np.ndarray:
    """A loop over k written from the definitions, with the fallbacks as explicit branches."""
    rows = []
    for k in range(q.shape[-2] - 1):
        if method == "copy" or k == 0:
            rows.append(q[..., k, :])
        elif method == "linear" or k == 1:
            rows.append(q[..., k, :] + (q[..., k, :] - q[..., k - 1, :]))
        else:
            newer, older = q[..., k, :] - q[..., k - 1, :], q[..., k - 1, :] - q[..., k - 2, :]
            rows.append(q[..., k, :] + (2.0 * newer - older))
    return np.stack(rows, axis=-2)


# ---- checks, each also run on a broken input

def assert_exact_from(forecast: np.ndarray, truth: np.ndarray, first: int, name: str) -> None:
    """Rows first ... K - 1 of a forecast equal frames first + 1 ... K bit for bit."""
    assert np.array_equal(forecast[..., first:, :], truth[..., first + 1:, :]), \
        f"{name} is not exact from row {first}"


def assert_one_step(forecasts: dict, n: np.ndarray, j: np.ndarray) -> None:
    """Every method and field equals the loop over its definition, bit for bit."""
    assert tuple(forecasts) == B.METHODS
    for method, (n_next, j_next) in forecasts.items():
        for field, got, q in (("density", n_next, n), ("current", j_next, j)):
            assert got.shape == q[..., 1:, :].shape, f"{method} {field} has shape {got.shape}"
            assert np.array_equal(got, by_hand(q, method)), f"{method} {field} differs from its definition"


def mean_squared_rates(n, j, labels):
    """The copy baseline's loss by hand: the mean squared normalised rate, by field and phase."""
    rates = {"n": (n[:, 1:] - n[:, :-1]) / H / S_N, "j": (j[:, 1:] - j[:, :-1]) / H / S_J}
    out = {}
    for field, r in rates.items():
        out[field] = {"all": float(np.mean(r**2))}
        for index, phase in enumerate(e3_score.PHASES):
            out[field][phase] = float(np.mean(r[labels == index] ** 2))
    return out


def assert_copy_scores_mean_squared_rate(result: dict, expected: dict) -> None:
    for field in ("n", "j"):
        for key, value in expected[field].items():
            assert result["copy"][field][key] == pytest.approx(value, rel=1e-12, abs=0), \
                f"copy {field} {key}: {result['copy'][field][key]} against {value}"


def assert_same_numbers(a: dict, b: dict, where: str = "") -> None:
    """Equal nested dicts of floats, NaN matching NaN, compared with ==."""
    assert set(a) == set(b), f"{where} keys {sorted(a)} against {sorted(b)}"
    for key in a:
        if isinstance(a[key], dict):
            assert_same_numbers(a[key], b[key], f"{where}.{key}")
        else:
            same = a[key] == b[key] or (math.isnan(a[key]) and math.isnan(b[key]))
            assert same, f"{where}.{key}: {a[key]} against {b[key]}"


def shift_rows(array: np.ndarray, by: int) -> np.ndarray:
    return np.roll(array, by, axis=-2)


# ---- linear and quadratic are exact to their order and fail on the next

def test_linear_is_exact_on_a_linear_state_and_misses_a_quadratic_by_its_second_difference():
    n, j, cn, cj = polynomial_pair(frames=9, degree=1)
    out = B.one_step(n, j)
    assert_exact_from(out["linear"][0], n, 1, "linear density")
    assert_exact_from(out["linear"][1], j, 1, "linear current")
    assert np.array_equal(out["linear"][0][0], n[0])  # k = 0 copies, missing frame 1 by c_1
    with pytest.raises(AssertionError, match="copy density is not exact"):
        assert_exact_from(out["copy"][0], n, 1, "copy density")

    n2, j2, cn2, cj2 = polynomial_pair(frames=9, degree=2)
    out = B.one_step(n2, j2)
    with pytest.raises(AssertionError, match="linear density is not exact"):
        assert_exact_from(out["linear"][0], n2, 1, "linear density")
    # the miss is the constant second difference 2 c_2, exactly
    assert np.array_equal(n2[2:] - out["linear"][0][1:], np.broadcast_to(2 * cn2[2], (7, 128)))
    assert np.array_equal(j2[2:] - out["linear"][1][1:], np.broadcast_to(2 * cj2[2], (7, 127)))


def test_quadratic_is_exact_on_a_quadratic_state_and_misses_a_cubic_by_its_third_difference():
    n, j, cn, cj = polynomial_pair(frames=9, degree=2)
    out = B.one_step(n, j)
    assert_exact_from(out["quadratic"][0], n, 2, "quadratic density")
    assert_exact_from(out["quadratic"][1], j, 2, "quadratic current")

    n3, j3, cn3, cj3 = polynomial_pair(frames=9, degree=3)
    out = B.one_step(n3, j3)
    with pytest.raises(AssertionError, match="quadratic density is not exact"):
        assert_exact_from(out["quadratic"][0], n3, 2, "quadratic density")
    # the miss is the constant third difference 6 c_3, exactly
    assert np.array_equal(n3[3:] - out["quadratic"][0][2:], np.broadcast_to(6 * cn3[3], (6, 128)))
    assert np.array_equal(j3[3:] - out["quadratic"][1][2:], np.broadcast_to(6 * cj3[3], (6, 127)))


def test_short_prefixes_fall_back_to_copy_then_linear():
    # one interval: every method copies frame 0
    n = np.stack([np.full(128, 1.0), np.full(128, 4.0)])
    j = np.stack([np.full(127, 0.0), np.full(127, -2.0)])
    for method, (n_next, j_next) in B.one_step(n, j).items():
        assert n_next.tolist() == [[1.0] * 128] and j_next.tolist() == [[0.0] * 127], method

    # frames 1, 4, 9, 16 (the squares): by hand, row k forecasts frame k + 1
    n = np.repeat(np.array([1.0, 4.0, 9.0, 16.0])[:, None], 128, axis=1)
    j = np.repeat(np.array([0.0, -1.0, -4.0, -9.0])[:, None], 127, axis=1)
    out = B.one_step(n, j)
    expected_n = {"copy": [1, 4, 9],
                  "linear": [1, 4 + 3, 9 + 5],
                  "quadratic": [1, 4 + 3, 9 + (2 * 5 - 3)]}   # k = 1 falls back to linear
    expected_j = {"copy": [0, -1, -4],
                  "linear": [0, -1 - 1, -4 - 3],
                  "quadratic": [0, -1 - 1, -4 + (2 * -3 - -1)]}
    for method in B.METHODS:
        assert out[method][0][:, 0].tolist() == expected_n[method], method
        assert out[method][1][:, 0].tolist() == expected_j[method], method
    assert out["quadratic"][0][2, 0] == 16.0  # exact for the squares from k = 2

    # broken: a quadratic that pads the past with the rest state, q_{-1} = q_0, at k = 1
    rest_padded = out["quadratic"][0].copy()
    rest_padded[1] = n[1] + (2 * (n[1] - n[0]) - 0.0)
    with pytest.raises(AssertionError, match="quadratic density differs"):
        assert_one_step({"copy": out["copy"], "linear": out["linear"],
                         "quadratic": (rest_padded, out["quadratic"][1])}, n, j)


# ---- definitions, alignment and the planted shift

def test_every_method_matches_its_definition_on_a_generic_batch():
    n, j = generic(trajectories=3, intervals=12)
    assert_one_step(B.one_step(n, j), n, j)
    for t in range(3):
        assert_one_step(B.one_step(n[t], j[t]), n[t], j[t])


@pytest.mark.parametrize("method", B.METHODS)
@pytest.mark.parametrize("by", [1, -1])
def test_a_one_frame_shift_of_a_baseline_is_caught(method, by):
    n, j = generic(trajectories=2, intervals=10, seed=1)
    good = B.one_step(n, j)
    assert_one_step(good, n, j)
    for field in (0, 1):
        broken = dict(good)
        pair = list(good[method])
        pair[field] = shift_rows(pair[field], by)
        broken[method] = tuple(pair)
        with pytest.raises(AssertionError, match=f"{method} (density|current) differs"):
            assert_one_step(broken, n, j)


def test_copy_that_reads_its_target_scores_zero_and_is_caught(monkeypatch):
    """Row alignment: copy shifted one frame late returns the target and scores a perfect zero."""
    n, j = generic(trajectories=5, intervals=10, seed=2)
    u = np.stack(list(drives(10, 3, 7).values()))
    expected = mean_squared_rates(n, j, e3_score.phase_labels(u))
    assert_copy_scores_mean_squared_rate(B.losses(n, j, u, H, S_N, S_J), expected)

    real = B.extrapolate

    def late(q):
        out = real(q)
        out["copy"] = q[..., 1:, :].copy()
        return out

    monkeypatch.setattr(B, "extrapolate", late)
    leaked = B.losses(n, j, u, H, S_N, S_J)
    assert leaked["copy"]["n"]["all"] == 0.0
    with pytest.raises(AssertionError, match="copy n all"):
        assert_copy_scores_mean_squared_rate(leaked, expected)


# ---- units: the model's targets, means and phases

def test_copy_scores_the_mean_squared_normalised_rate_in_every_phase():
    n, j = generic(trajectories=5, intervals=12, seed=3)
    u = np.stack(list(drives(12, 3, 8).values()))
    labels = e3_score.phase_labels(u)
    assert set(np.unique(labels).tolist()) == set(range(len(e3_score.PHASES)))
    result = B.losses(n, j, u, H, S_N, S_J)
    assert_copy_scores_mean_squared_rate(result, mean_squared_rates(n, j, labels))
    # broken: the current's scale used for the density
    wrong = B.losses(n, j, u, H, S_J, S_J)
    with pytest.raises(AssertionError, match="copy n"):
        assert_copy_scores_mean_squared_rate(wrong, mean_squared_rates(n, j, labels))


def test_targets_are_the_models_training_targets_bit_for_bit():
    n, j = generic(trajectories=3, intervals=12, seed=4)
    ours = B.normalised_rates(n[:, 1:], j[:, 1:], n, j, H, S_N, S_J)
    scales = {"s_n": S_N, "s_j": S_J}
    model = e3_model.normalised_rates(torch.from_numpy(n), torch.from_numpy(j), scales, H).numpy()
    assert np.array_equal(ours, model)
    data = e3_data.targets(n, j, H).rates
    assert np.array_equal(ours[..., :128], data[..., :128] / S_N)
    assert np.array_equal(ours[..., 128:], data[..., 128:] / S_J)
    # broken: targets one interval late
    late = B.normalised_rates(n[:, 1:], j[:, 1:], n, j, H, S_N, S_J)
    assert not np.array_equal(shift_rows(late, 1), model)


def test_copy_losses_equal_the_untrained_models_exact_history_losses():
    """An untrained model copies, so its evaluation record and the copy baseline must agree."""
    n, j = generic(trajectories=5, intervals=10, seed=5)
    by_drive = drives(10, 3, 7)
    u = np.stack(list(by_drive.values()))
    v0 = np.tile(-1.0 + 0.5 * np.cos(X_BOHR), (5, 1))
    scales = {"sigma_n": 0.11, "sigma_j": 6.2e-3, "sigma_v": 0.88, "s_n": S_N, "s_j": S_J}
    split = e3_train.make_split(n, j, v0, u, ["F"] * 5, ["single"] * 5, list(by_drive), scales, H, "cpu")
    torch.manual_seed(0)
    model = e3_model.Model(e3_model.Config(width=32, blocks=1, head_width=16), scales, H)
    record = e3_train.exact_record(model, split)
    ours = B.losses(n, j, u, H, S_N, S_J)["copy"]
    assert_same_numbers(record["n"], ours["n"], "n")
    assert_same_numbers(record["j"], ours["j"], "j")
    # broken: phases taken one interval early
    shifted = B.losses(n, j, shift_rows(u, -1), H, S_N, S_J)["copy"]
    with pytest.raises(AssertionError):
        assert_same_numbers(record["n"], shifted["n"], "n")


def test_extrapolation_scores_zero_where_the_state_is_polynomial():
    """Each forecast is scored against its own frame: zero loss where the method is exact."""
    n, j, cn, cj = polynomial_pair(frames=11, degree=2)
    u = np.zeros((10, 128))
    u[2:] = 1.0                       # quiet 0-1, onset 2, free 3-9
    result = B.losses(n, j, u, H, S_N, S_J)
    for field in ("n", "j"):
        assert result["quadratic"][field]["onset"] == 0.0 and result["quadratic"][field]["free"] == 0.0
        assert result["quadratic"][field]["quiet"] > 0.0      # the fallbacks at k = 0 and 1
        assert result["linear"][field]["free"] > 0.0          # misses by 2 c_2
    # by hand: linear misses every free row by 2 c_2 / (h s)
    expected = np.mean((2 * cn[2] / H / S_N) ** 2)
    assert result["linear"]["n"]["free"] == pytest.approx(expected, rel=1e-12)

    n1, j1, *_ = polynomial_pair(frames=11, degree=1)
    result = B.losses(n1, j1, u, H, S_N, S_J)
    assert result["linear"]["n"]["free"] == 0.0 and result["linear"]["n"]["onset"] == 0.0
    # broken: a cubic state, on which the quadratic misses in every phase after k = 1
    n3, j3, *_ = polynomial_pair(frames=11, degree=3)
    assert B.losses(n3, j3, u, H, S_N, S_J)["quadratic"]["n"]["free"] > 0.0


def test_phases_of_the_baselines_agree_with_the_data_layer():
    a, b = 3, 7
    u = drives(10, a, b)
    names = np.asarray(e3_score.PHASES)
    stacked = np.stack(list(u.values()))
    assert np.array_equal(names[e3_score.phase_labels(stacked)], e3_data.phase(stacked))
    labels = dict(zip(u, names[e3_score.phase_labels(stacked)].tolist()))
    assert labels["Z"] == ["quiet"] * 10
    assert labels["C"] == labels["L"] == ["onset"] + ["free"] * 9
    assert labels["P"] == labels["D"] == ["quiet"] * a + ["onset"] + ["free"] * (b - a - 1) + \
        ["switch"] + ["free"] * (10 - b - 1)
    # broken: the drive one row early moves every switch
    assert not np.array_equal(names[e3_score.phase_labels(shift_rows(stacked, -1))],
                              e3_data.phase(stacked))


# ---- shapes and refusals

def test_shapes_for_one_trajectory_a_batch_and_extra_leading_axes():
    n, j = generic(trajectories=6, intervals=7, seed=6)
    u = np.tile(np.stack(list(drives(7, 2, 5).values()))[:3], (2, 1, 1))
    single = B.one_step(n[0], j[0])      # as the monitor calls it
    for method, (n_next, j_next) in single.items():
        assert n_next.shape == n[0, 1:].shape == (7, 128) and j_next.shape == (7, 127), method
        assert B.normalised_rates(n_next, j_next, n[0], j[0], H, S_N, S_J).shape == (7, 255)
    batch = B.one_step(n, j)
    grid = B.one_step(n.reshape(2, 3, 8, 128), j.reshape(2, 3, 8, 127))
    for method in B.METHODS:
        assert batch[method][0].shape == (6, 7, 128) and batch[method][1].shape == (6, 7, 127)
        assert grid[method][0].shape == (2, 3, 7, 128) and grid[method][1].shape == (2, 3, 7, 127)
        assert np.array_equal(grid[method][0].reshape(6, 7, 128), batch[method][0])
        for t in (0, 5):
            assert np.array_equal(batch[method][0][t], B.one_step(n[t], j[t])[method][0])
    rates = B.normalised_rates(*grid["linear"], n.reshape(2, 3, 8, 128), j.reshape(2, 3, 8, 127),
                               H, S_N, S_J)
    assert rates.shape == (2, 3, 7, 255)

    pooled = B.losses(n, j, u, H, S_N, S_J)
    assert_same_numbers(B.losses(n.reshape(2, 3, 8, 128), j.reshape(2, 3, 8, 127),
                                 u.reshape(2, 3, 7, 128), H, S_N, S_J), pooled)
    assert_same_numbers(B.losses(n[0], j[0], u[0], H, S_N, S_J), B.losses(n[:1], j[:1], u[:1], H, S_N, S_J))
    # broken: a forecast that still holds frame 0 has K + 1 rows and is refused
    with pytest.raises(ValueError, match="do not hold"):
        B.normalised_rates(n[0], j[0], n[0], j[0], H, S_N, S_J)


def test_refuses_inputs_that_are_not_float64_states_or_positive_scales():
    n, j = generic(trajectories=2, intervals=4, seed=7)
    u = np.zeros((2, 4, 128))
    with pytest.raises(TypeError, match="n must be float64"):
        B.one_step(n.astype(np.float32), j)
    with pytest.raises(ValueError, match="j must be"):
        B.one_step(n, np.zeros((2, 5, 128)))
    with pytest.raises(ValueError, match="share"):
        B.one_step(n, j[:, :4])
    with pytest.raises(ValueError, match="two frames"):
        B.one_step(n[:, :1], j[:, :1])
    with pytest.raises(ValueError, match="one row per interval"):
        B.losses(n, j, u[:, :3], H, S_N, S_J)
    with pytest.raises(ValueError, match="No trajectory"):
        B.losses(n[:0], j[:0], u[:0], H, S_N, S_J)
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive"):
            B.losses(n, j, u, bad, S_N, S_J)
        with pytest.raises(ValueError, match="positive"):
            B.normalised_rates(n[:, 1:], j[:, 1:], n, j, H, S_N, bad)
    with pytest.raises(TypeError, match="real number"):
        B.normalised_rates(n[:, 1:], j[:, 1:], n, j, True, S_N, S_J)
