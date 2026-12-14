"""Exact-history scoring and the autonomous rollout of E001, from sections 6 and 7 of brief.md.

Two ways to run one predictor over one trajectory:

    exact_history   every prediction starts from the true frames up to k (one step ahead)
    rollout         every prediction after the seed starts from the rollout's own frames

Both obtain every input from `windows.window`, the builder the training side uses, so a
predictor is shown the same rows in the same order whichever way it is scored. Nothing here
indexes a density or a drive into a window by itself.

Conventions
-----------
- `n[k]` is the density at frame k and `u[k]` the drive on the interval from frame k to
  frame k + 1, as in windows.py. The prediction made from window k is frame k + 1.
- Both functions return an array aligned with the trajectory: row t is the forecast of frame
  t, to be compared with `n[t]`. Row 0 is always the true initial density.
- A cold rollout from rest has a seed of one frame, n[0]. It receives the drive schedule and
  nothing else. `rollout` is never handed a frame after its seed, so it cannot read one.
- A prediction is stored as the predictor returned it: float64, not clipped, not renormalised.

Hartree atomic units: densities in bohr^-1, drives in hartree, times in a.u. G is the number
of grid points and K the number of intervals.
"""

from __future__ import annotations

import logging
import operator
from collections.abc import Callable

import numpy as np

import windows

log = logging.getLogger("e001.rollout")

Predictor = Callable[[windows.Window], np.ndarray]


def exact_history(n: np.ndarray, u: np.ndarray, predictor: Predictor, *, history: int,
                  dt_au: float) -> np.ndarray:
    """Return the one-step predictions of `predictor` from the true history of a trajectory.

    Parameters
    ----------
    n
        True densities in bohr^-1, shape (K + 1, G).
    u
        Drive per interval in hartree, shape (K, G).
    predictor
        Maps a `windows.Window` to the next density, shape (G,).
    history
        Number of (density, drive) pairs in each window.
    dt_au
        Time step in a.u.

    Returns
    -------
    np.ndarray
        Shape (K + 1, G), float64. Row 0 is `n[0]`. Row k + 1 is
        `predictor(windows.window(n, u, k, history, dt_au=dt_au))` for k = 0 ... K - 1, so it
        depends on no frame after k and no drive after interval k.
    """
    n, u = _trajectory(n, u)
    if n.shape[0] != u.shape[0] + 1:
        raise ValueError(f"A trajectory of {u.shape[0]} intervals has {u.shape[0] + 1} frames, "
                         f"got {n.shape[0]}")
    prediction = np.full(n.shape, np.nan)
    prediction[0] = n[0]
    for k in range(u.shape[0]):
        window = windows.window(n, u, k, history, dt_au=dt_au)
        prediction[k + 1] = _predict(predictor, window, n.shape[1])
    return prediction


def rollout(n_seed: np.ndarray, u: np.ndarray, predictor: Predictor, *, history: int,
            dt_au: float, steps: int | None = None) -> np.ndarray:
    """Roll `predictor` forward on its own predictions from the seed frames.

    Parameters
    ----------
    n_seed
        True densities of frames 0 ... s in bohr^-1, shape (s + 1, G) with s >= 0. Its first
        row must be the trajectory's own initial density, never the first frame of a slice,
        because the window pads the stationary past with it. One row is a cold rollout from
        rest. More rows are a solver-seeded restart, to be scored separately.
    u
        The drive schedule in hartree, shape (K, G), starting at interval 0 whatever the
        length of the seed.
    predictor
        Maps a `windows.Window` to the next density, shape (G,).
    history
        Number of (density, drive) pairs in each window.
    dt_au
        Time step in a.u.
    steps
        Number of frames to predict, at most K - s. The default predicts up to frame K.

    Returns
    -------
    np.ndarray
        Shape (s + 1 + steps, G), float64. Rows 0 ... s are the seed. Row k + 1 for k >= s is
        `predictor(windows.window(frames[: k + 1], u, k, history, dt_au=dt_au))`, where
        `frames` is this array as filled so far.
    """
    n_seed, u = _trajectory(n_seed, u)
    n_seed_frames, n_intervals = n_seed.shape[0], u.shape[0]
    if n_seed_frames < 1:
        raise ValueError("A rollout needs at least the initial density as its seed")
    if n_seed_frames > n_intervals + 1:
        raise ValueError(f"A seed of {n_seed_frames} frames is longer than a trajectory of "
                         f"{n_intervals} intervals")
    last_seed = n_seed_frames - 1
    if steps is None:
        steps = n_intervals - last_seed
    steps = _index(steps, "steps")
    if steps < 0:
        raise ValueError(f"steps must not be negative, got {steps}")
    if last_seed + steps > n_intervals:
        raise ValueError(f"{steps} steps after frame {last_seed} need {last_seed + steps} "
                         f"drive rows: u has {n_intervals}")
    log.debug("Rollout of %d steps from a seed of %d frames (%s)", steps, n_seed_frames,
              "cold, from rest" if last_seed == 0 else "solver-seeded")

    # Rows not yet predicted hold NaN, and the builder is given only the rows that exist.
    frames = np.full((n_seed_frames + steps, n_seed.shape[1]), np.nan)
    frames[:n_seed_frames] = n_seed
    for k in range(last_seed, last_seed + steps):
        window = windows.window(frames[: k + 1], u, k, history, dt_au=dt_au)
        frames[k + 1] = _predict(predictor, window, n_seed.shape[1])
    return frames


def _trajectory(n: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return densities and drives as float64 arrays of shapes (frames, G) and (K, G)."""
    n, u = np.asarray(n, dtype=np.float64), np.asarray(u, dtype=np.float64)
    if n.ndim != 2 or u.ndim != 2 or n.shape[1] != u.shape[1]:
        raise ValueError(f"Need n of shape (frames, G) and u of shape (intervals, G), got "
                         f"{n.shape} and {u.shape}")
    return n, u


def _predict(predictor: Predictor, window: windows.Window, n_points: int) -> np.ndarray:
    """Return one prediction as float64, refusing a shape that would broadcast into a row."""
    prediction = np.asarray(predictor(window), dtype=np.float64)
    if prediction.shape != (n_points,):
        raise ValueError(f"A predictor must return shape ({n_points},), got {prediction.shape}")
    return prediction


def _index(value: object, name: str) -> int:
    """Return `value` as an int, refusing floats and booleans that would count by accident."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {value!r}") from None
