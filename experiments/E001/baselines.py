"""The two drive-blind baselines of E001, from section 7 of brief.md.

    copy     n[k + 1] = n[k]
    linear   n[k + 1] = 2 n[k] - n[k - 1]

A predictor maps one `windows.Window` to the density one interval ahead. Exact-history scoring
and the rollout both hand it windows from the one builder, so a baseline has no indexing of
its own: the newest row of `window.n_in` is n[k] and the row above it is n[k - 1].

Conventions
-----------
- Neither baseline reads `window.u_in`. They are the comparators that cannot see the drive.
- "At k = 0 use the stationary past": the window pads the frames before the start with n[0],
  so `linear` returns 2 n[0] - n[0] there, which is n[0] exactly in floating point. From rest
  both baselines therefore stay at n[0] for ever and count as one comparator.
- A prediction is returned raw. It is never clipped, renormalised or smoothed, because the
  negative density and the particle-number drift of `linear` are results to be measured.

Hartree atomic units: densities in bohr^-1. G is the number of grid points.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

import windows

Predictor = Callable[[windows.Window], np.ndarray]


def copy(window: windows.Window) -> np.ndarray:
    """Predict n[k + 1] = n[k], the newest row of `window.n_in`.

    Returns a new float64 array of shape (G,) in bohr^-1. Any history of at least one frame
    gives the same result.
    """
    return np.array(_rows(window, 1)[-1], dtype=np.float64)


def linear(window: windows.Window) -> np.ndarray:
    """Predict n[k + 1] = 2 n[k] - n[k - 1] from the two newest rows of `window.n_in`.

    Returns a new float64 array of shape (G,) in bohr^-1. The window must hold at least two
    frames. A longer history gives the same result. At k = 0 the row above the newest one is
    the window's stationary padding, so the result is n[0].
    """
    n_in = _rows(window, 2)
    return 2.0 * n_in[-1] - n_in[-2]


# Name -> (predictor, shortest history it needs). `linear` on a one-frame window would have to
# invent a frame, so the history is part of what a baseline is.
BASELINES: dict[str, tuple[Predictor, int]] = {"copy": (copy, 1), "linear": (linear, 2)}


def _rows(window: windows.Window, needed: int) -> np.ndarray:
    """Return `window.n_in` as float64 of shape (history, G), requiring `needed` frames."""
    n_in = np.asarray(window.n_in, dtype=np.float64)
    if n_in.ndim != 2:
        raise ValueError(f"Need window.n_in of shape (history, G), got {n_in.shape}")
    if n_in.shape[0] < needed:
        raise ValueError(f"This baseline needs a history of {needed} frames, "
                         f"got {n_in.shape[0]}")
    return n_in
