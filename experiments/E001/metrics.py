"""Forecast metrics of E001, from section 7 of brief.md.

For frames t = 1 ... h of one trajectory, with D the density distance of distance.py:

    S = mean_t D(n[t], n[0])            how far the true density moved from its start
    E = mean_t D(prediction[t], n[t])   how far the forecast is from the truth
    R = E / S                           zero for a perfect forecast, one for a forecast that
                                        stays at n[0] on a resolved driven trajectory

Conventions
-----------
- `prediction` is aligned with the trajectory: row t is the forecast of frame t and is
  compared with `n[t]`. Frame 0 is given, not forecast, and enters no mean or extremum.
- The means are plain averages over the h frames, each frame with equal weight.
- R is quoted only where the response is resolved: S > RESOLVED_FACTOR times a numerical
  floor that comes from calibration. Without a floor no R is quoted at all. An unresolved or
  undriven trajectory is read from its absolute error E. S and E are always returned.
- Nothing is renormalised or clipped before it is measured. Particle-number drift and
  negative density are properties of the forecast as it stands.
- Every horizon is measured from the start of the trajectory, t = 0.

Hartree atomic units: densities in bohr^-1, positions in bohr, times in a.u. D, S, E and R
are dimensionless. G is the number of grid points and K the number of intervals.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

import numpy as np

import schema
from distance import density_distance

# Horizons of section 7, in a.u. from the start of the trajectory.
HORIZONS_AU = (1.0, 4.0, 8.0, 16.0, 32.0)
# The numerical floor is never taken below this, however well two calculations agree.
FLOOR_MIN = 1e-12
# S must exceed this many floors before R is quoted.
RESOLVED_FACTOR = 10.0
# A horizon must be this close to a whole number of intervals, in intervals.
WHOLE_INTERVAL_ATOL = 1e-9


def numerical_floor(anchor_disagreement: float, zero_drive_drift: float) -> float:
    """Return the numerical floor of one sector on its fixed grid.

    It is the largest of the two measured distances and `FLOOR_MIN`. Both arguments are
    values of D: the largest disagreement between the solver and the independent route on
    the anchor, and the largest drift of a zero-drive trajectory from its initial density.
    A value that is negative or not finite is not a distance and raises, so that a missing
    measurement cannot pass for a floor.
    """
    for name, value in (("anchor_disagreement", anchor_disagreement),
                        ("zero_drive_drift", zero_drive_drift)):
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be a finite distance of at least zero, got {value}")
    return float(max(anchor_disagreement, zero_drive_drift, FLOOR_MIN))


def response_size(n: np.ndarray, dx_bohr: float, n_electrons: int, frames: int) -> float:
    """Return S = mean over t = 1 ... frames of D(n[t], n[0]).

    `n` holds the true densities in bohr^-1, shape (K + 1, G), and `frames` is the horizon h
    as a number of intervals, 1 <= h <= K.
    """
    n = _densities(n, "n")
    frames = _frame_count(frames, n.shape[0])
    return float(density_distance(n[1 : frames + 1], n[0], dx_bohr, n_electrons).mean())


def forecast_error(prediction: np.ndarray, n: np.ndarray, dx_bohr: float, n_electrons: int,
                   frames: int) -> float:
    """Return E = mean over t = 1 ... frames of D(prediction[t], n[t]).

    `prediction` and `n` are in bohr^-1 with shapes (frames_p, G) and (K + 1, G), row t of
    each belonging to frame t. `frames` is the horizon h as a number of intervals and both
    arrays must reach frame h.
    """
    return float(_frame_distances(prediction, n, dx_bohr, n_electrons, frames).mean())


def relative_error(error: float, response: float, floor: float | None) -> float | None:
    """Return R = error / response where the response is resolved, and None otherwise.

    The response is resolved when `response > RESOLVED_FACTOR * floor`. With no floor
    (`None`, no calibration) nothing is resolved and no R is quoted.
    """
    if not _resolved(response, floor):
        return None
    return float(error) / float(response)


def score(prediction: np.ndarray, n: np.ndarray, x_bohr: np.ndarray, n_electrons: int,
          dt_au: float, floor: float | None,
          horizons_au: Sequence[float] = HORIZONS_AU) -> list[dict]:
    """Score one forecast of one trajectory at each horizon.

    Parameters
    ----------
    prediction
        Forecast densities in bohr^-1, shape (frames_p, G). Row t is the forecast of frame t,
        as `rollout.exact_history` and `rollout.rollout` return it.
    n
        True densities in bohr^-1, shape (K + 1, G).
    x_bohr
        Grid positions in bohr, shape (G,), uniformly spaced. The spacing dx is taken from it.
    n_electrons
        Electron count N of the sector, which normalises D and anchors the number drift.
    dt_au
        Time step in a.u.
    floor
        Numerical floor of the sector from `numerical_floor`, or None without calibration.
    horizons_au
        Horizons in a.u. from t = 0. Each must be a whole number h >= 1 of intervals to
        within `WHOLE_INTERVAL_ATOL`, and both arrays must reach frame h.

    Returns
    -------
    list[dict]
        One dict per horizon, in the order given, of plain Python values. All extrema and
        means run over frames 1 ... h.

        horizon_au, frames
            The horizon and its number of intervals h.
        S, E, R
            As in the module docstring. R is None where it may not be quoted.
        resolved
            Whether S > RESOLVED_FACTOR * floor. False without a floor.
        mean_d, max_d, final_d
            D(prediction[t], n[t]): its mean (equal to E), its largest value and its value
            at frame h.
        first_moment_error_bohr
            Largest |dx sum_i x_i (prediction[t, i] - n[t, i])|.
        number_drift
            Largest |dx sum_i prediction[t, i] - N|, against the nominal electron count.
        min_density_per_bohr
            Smallest forecast density.
        negative_mass
            Largest dx sum_i max(-prediction[t, i], 0), the negative part of one frame.
    """
    prediction, n = _pair(prediction, n)
    x_bohr = np.asarray(x_bohr, dtype=np.float64)
    dx_bohr = _spacing(x_bohr, n.shape[1])

    rows = []
    for horizon_au in horizons_au:
        frames = _whole_intervals(horizon_au, dt_au)
        response = response_size(n, dx_bohr, n_electrons, frames)
        distances = _frame_distances(prediction, n, dx_bohr, n_electrons, frames)
        error = float(distances.mean())
        forecast = prediction[1 : frames + 1]
        # Differencing the densities first keeps a small moment error from being the
        # difference of two moments of order one.
        moment_error = dx_bohr * ((forecast - n[1 : frames + 1]) @ x_bohr)
        negative_part = np.where(forecast < 0.0, -forecast, 0.0)
        rows.append({
            "horizon_au": float(horizon_au),
            "frames": frames,
            "S": response,
            "E": error,
            "R": relative_error(error, response, floor),
            "resolved": _resolved(response, floor),
            "mean_d": error,
            "max_d": float(distances.max()),
            "final_d": float(distances[-1]),
            "first_moment_error_bohr": float(np.abs(moment_error).max()),
            "number_drift": float(np.abs(dx_bohr * forecast.sum(axis=1) - n_electrons).max()),
            "min_density_per_bohr": float(forecast.min()),
            "negative_mass": float((dx_bohr * negative_part.sum(axis=1)).max()),
        })
    return rows


def _resolved(response: float, floor: float | None) -> bool:
    """The one statement of the rule for quoting R: S > RESOLVED_FACTOR * floor."""
    return floor is not None and bool(response > RESOLVED_FACTOR * floor)


def _frame_distances(prediction: np.ndarray, n: np.ndarray, dx_bohr: float, n_electrons: int,
                     frames: int) -> np.ndarray:
    """Return D(prediction[t], n[t]) for t = 1 ... frames, shape (frames,)."""
    prediction, n = _pair(prediction, n)
    frames = _frame_count(frames, min(prediction.shape[0], n.shape[0]))
    return density_distance(prediction[1 : frames + 1], n[1 : frames + 1], dx_bohr, n_electrons)


def _densities(values: np.ndarray, name: str) -> np.ndarray:
    """Return a finite float64 array of shape (frames, G).

    A NaN would otherwise travel into every mean and be written out as a score.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Need {name} of shape (frames, G), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} holds values that are not finite and cannot be scored")
    return values


def _pair(prediction: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a forecast and the truth as finite float64 arrays on one grid."""
    prediction, n = _densities(prediction, "prediction"), _densities(n, "n")
    if prediction.shape[1] != n.shape[1]:
        raise ValueError(f"prediction has {prediction.shape[1]} grid points and n has "
                         f"{n.shape[1]}")
    return prediction, n


def _frame_count(frames: int, n_frames: int) -> int:
    """Return the horizon h as an int, requiring frames 1 ... h to exist among `n_frames`."""
    if isinstance(frames, (bool, np.bool_)):
        raise TypeError(f"frames must be an integer, got {frames!r}")
    try:
        frames = operator.index(frames)
    except TypeError:
        raise TypeError(f"frames must be an integer, got {frames!r}") from None
    if frames < 1:
        raise ValueError(f"A horizon needs at least one interval, got {frames}")
    if frames > n_frames - 1:
        raise ValueError(f"A horizon of {frames} intervals is longer than the trajectory, "
                         f"which ends at frame {n_frames - 1}")
    return frames


def _whole_intervals(horizon_au: float, dt_au: float) -> int:
    """Return the number of intervals in a horizon, which must be a whole number of them."""
    if not (math.isfinite(dt_au) and dt_au > 0):
        raise ValueError(f"dt_au must be positive and finite, got {dt_au}")
    ratio = horizon_au / dt_au
    if not math.isfinite(ratio):
        raise ValueError(f"horizon must be finite, got {horizon_au} a.u.")
    frames = round(ratio)
    if abs(ratio - frames) > WHOLE_INTERVAL_ATOL:
        raise ValueError(f"A horizon of {horizon_au} a.u. is {ratio} intervals of {dt_au} a.u., "
                         f"not a whole number")
    if frames < 1:
        raise ValueError(f"A horizon needs at least one interval, got {horizon_au} a.u.")
    return frames


def _spacing(x_bohr: np.ndarray, n_points: int) -> float:
    """Return the spacing dx in bohr of a uniform increasing grid of `n_points` points.

    D and the moments use one dx for every point, which is only a quadrature on a uniform
    grid. The mean spacing is used, since the difference of two neighbouring positions
    carries their rounding at full size.
    """
    if x_bohr.shape != (n_points,) or n_points < 2:
        raise ValueError(f"Need x_bohr of shape ({n_points},) with at least two points, got "
                         f"{x_bohr.shape}")
    dx_bohr = float(x_bohr[-1] - x_bohr[0]) / (n_points - 1)
    if not (math.isfinite(dx_bohr) and dx_bohr > 0):
        raise ValueError(f"x_bohr must increase, got a spacing of {dx_bohr} bohr")
    if np.abs(np.diff(x_bohr) - dx_bohr).max() > schema.GRID_ATOL:
        raise ValueError("x_bohr is not uniformly spaced")
    return dx_bohr
