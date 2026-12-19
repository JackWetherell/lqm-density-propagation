"""Exact-history one-step baselines of E003 for both fields: copying, linear and quadratic.

Brief: experiments/E003/brief.md, section 5, "Local predictions". These are the references a
model has to beat on exact histories. NumPy, float64, nothing clipped or repaired.

Definitions
-----------
For one field q of a trajectory (the density on 128 sites, or the link current on 127 links)
with frames q_0 ... q_K and interval h, write the frame difference d_m = q_{m+1} - q_m and the
rate r_m = d_m / h. Each baseline forecasts q_{k+1} from the exact frames q_0 ... q_k only:

    method      forecast of q_{k+1}               rate used        defined for
    copy        q_k                               0                k >= 0
    linear      q_k + d_{k-1}                     r_{k-1}          k >= 1
    quadratic   q_k + (2 d_{k-1} - d_{k-2})       2 r_{k-1} - r_{k-2}  k >= 2

Short prefixes: at k = 0 there is no earlier frame, so linear and quadratic both copy; at
k = 1 quadratic falls back to linear. The forecast is q_k + h * rate, and h cancels, so it is
formed from frame differences alone and does not depend on h. Adding the increment to q_k,
rather than forming 3 q_k - 3 q_{k-1} + q_{k-2}, keeps the cancellation inside the small
differences instead of between frames of order one.

Linear extrapolation reproduces every state linear in the frame index exactly (from k = 1),
and quadratic extrapolation every state quadratic in it (from k = 2), because their forecast
errors are the second and third differences of q.

Alignment
---------
A forecast array holds frames 1 ... K in rows 0 ... K - 1: row k is the forecast of frame
k + 1 from the history through frame k, the row order of the model's interval outputs
(interval k, input row k + 1). Leading axes are batch axes and are kept.

Units of the comparison
-----------------------
`normalised_rates` turns a forecast into the dimensionless rates the model outputs,
z_q = ((q_next - q_k) / h) / s_q, density first, so a baseline and the model are scored by
the same `e3_score.phase_losses` against the same targets, in the same phases
(`e3_score.phase_labels`). The target is the same expression with the true next frame.
Units: h in a.u., s_n in bohr^-1 per a.u., s_j in a.u.^-2, z dimensionless.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

import e3_score

N_SITES = 128
N_LINKS = 127
METHODS = ("copy", "linear", "quadratic")


def extrapolate(q: np.ndarray) -> dict[str, np.ndarray]:
    """Return the three forecasts of frames 1 ... K of one field q (..., K + 1, G), float64.

    Each forecast is (..., K, G), row k for frame k + 1. See the module docstring.
    """
    current = q[..., :-1, :]
    step = np.diff(q, axis=-2)  # step[..., m, :] = q_{m+1} - q_m
    copy = current.copy()
    linear = current.copy()
    linear[..., 1:, :] = current[..., 1:, :] + step[..., :-1, :]
    quadratic = linear.copy()
    quadratic[..., 2:, :] = current[..., 2:, :] + (2.0 * step[..., 1:-1, :] - step[..., :-2, :])
    return {"copy": copy, "linear": linear, "quadratic": quadratic}


def one_step(n: np.ndarray, j: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {method: (n_next, j_next)} for copy, linear and quadratic, on exact histories.

    n (..., K + 1, 128) and j (..., K + 1, 127) are float64 states of whole trajectories with
    K >= 1. Each forecast is (..., K, 128) and (..., K, 127), row k for frame k + 1.
    """
    n, j = _states(n, j)
    density, current = extrapolate(n), extrapolate(j)
    return {method: (density[method], current[method]) for method in METHODS}


def normalised_rates(n_next: np.ndarray, j_next: np.ndarray, n: np.ndarray, j: np.ndarray,
                     h: float, s_n: float, s_j: float) -> np.ndarray:
    """Return ((q_next - q_k) / h) / s_q for both fields, density first, (..., K, 255) float64.

    n_next (..., K, 128) and j_next (..., K, 127) are forecasts of frames 1 ... K, and n, j
    (..., K + 1, ...) the exact states they were made from. h (a.u.), s_n and s_j are the
    interval and the two training rate scales, positive and finite.
    """
    n, j = _states(n, j)
    n_next, j_next = _field(n_next, "n_next", N_SITES), _field(j_next, "j_next", N_LINKS)
    rows = n.shape[:-2] + (n.shape[-2] - 1,)
    if n_next.shape[:-1] != rows or j_next.shape[:-1] != rows:
        raise ValueError(f"Forecasts {n_next.shape} and {j_next.shape} do not hold the K = "
                         f"{rows[-1]} next frames of states {n.shape} and {j.shape}")
    h, s_n, s_j = _positive(h, "h"), _positive(s_n, "s_n"), _positive(s_j, "s_j")
    rate_n = ((n_next - n[..., :-1, :]) / h) / s_n
    rate_j = ((j_next - j[..., :-1, :]) / h) / s_j
    return np.concatenate((rate_n, rate_j), axis=-1)


def losses(n: np.ndarray, j: np.ndarray, u: np.ndarray, h: float, s_n: float,
           s_j: float) -> dict[str, dict[str, dict[str, float]]]:
    """Return {method: e3_score.phase_losses(...)} for the three baselines.

    n (..., K + 1, 128), j (..., K + 1, 127) and the drive u (..., K, 128) are float64; a single
    trajectory or any number of leading axes, which are pooled as trajectories. Each baseline's
    normalised rates are scored against the normalised exact rates, per field and phase, with
    the phases of `e3_score.phase_labels(u)`: the units, means and phases of the model's
    exact-history loss in evaluation.
    """
    n, j = _states(n, j)
    u = _field(u, "u", N_SITES)
    frames = n.shape[-2]
    if u.shape != n.shape[:-2] + (frames - 1, N_SITES):
        raise ValueError(f"The drive {u.shape} must have one row per interval of the states "
                         f"{n.shape}")
    n = n.reshape((-1, frames, N_SITES))
    j = j.reshape((-1, frames, N_LINKS))
    u = u.reshape((-1, frames - 1, N_SITES))
    if n.shape[0] == 0:
        raise ValueError("No trajectory to score")
    targets = normalised_rates(n[:, 1:], j[:, 1:], n, j, h, s_n, s_j)
    labels = e3_score.phase_labels(u)
    return {method: e3_score.phase_losses(normalised_rates(n_next, j_next, n, j, h, s_n, s_j),
                                          targets, labels)
            for method, (n_next, j_next) in one_step(n, j).items()}


def _field(value: object, name: str, width: int) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.float64:
        raise TypeError(f"{name} must be float64, got {array.dtype}")
    if array.ndim < 2 or array.shape[-1] != width:
        raise ValueError(f"{name} must be (..., frames, {width}), got {array.shape}")
    return array


def _states(n: object, j: object) -> tuple[np.ndarray, np.ndarray]:
    n, j = _field(n, "n", N_SITES), _field(j, "j", N_LINKS)
    if n.shape[:-1] != j.shape[:-1]:
        raise ValueError(f"n {n.shape} and j {j.shape} must share their leading axes and frames")
    if n.shape[-2] < 2:
        raise ValueError(f"Need at least two frames, got {n.shape[-2]}")
    return n, j


def _positive(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive and finite, got {value}")
    return value
