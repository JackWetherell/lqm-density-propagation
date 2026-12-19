"""Autonomous rollout from rest and the selection score of E002b (brief.md, section 5).

A rollout starts from the stationary state and advances one frame per call for 640 calls. The
model is given the prescribed potential and drive and its own first forecast, and no solver
density after the start.

For one electron on the central crop, D(a, b) = (dx / 2) * sum_i |a_i - b_i|, with neither
array renormalised. The densities are n0 + y, so D between two densities is D between their
responses. For a driven trajectory and a horizon H, averaging over frames 1 ... H / dt:

    E(H) = mean D(predicted, solver)    S(H) = mean D(solver, initial)    R(H) = E(H) / S(H)

R is used where S(H) exceeds ten floors. At each horizon R is averaged over the resolved
drives of a family, the median is taken over families, and the selection score is the mean of
the five medians. A rollout that is not finite invalidates its checkpoint.

Hartree atomic units: y in bohr^-1, x in bohr, t in a.u.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

HORIZONS_AU = (1.0, 4.0, 8.0, 16.0, 32.0)
RESOLVED_FACTOR = 10.0
HISTORY = 8


@torch.no_grad()
def rollout(model, u: torch.Tensor, v0: torch.Tensor, *, batch_size: int = 512,
            dx_bohr: float = 0.2) -> tuple[torch.Tensor, torch.Tensor]:
    """Roll every trajectory out from rest. Returns the responses and the self-consistency.

    Parameters
    ----------
    u, v0
        Drive (T, K, 128) in hartree and static potential (T, 128), on the model's device.

    Returns
    -------
    y
        (T, K + 1, 128) in bohr^-1. Frame 0 is zero, the stationary start. Frame k + 1 is the
        first forecast of the call at k.
    disagreement
        (T, K): at call k, the mean D between this call's forecasts and the previous call's
        forecasts of the same frames, over the frames both forecast and that exist. NaN at
        k = 0, where there is no previous call.
    """
    was_training = model.training
    model.eval()
    n_traj, n_rows, n_points = u.shape
    y = torch.zeros(n_traj, n_rows + 1, n_points, dtype=u.dtype, device=u.device)
    disagreement = torch.full((n_traj, n_rows), float("nan"), dtype=u.dtype, device=u.device)
    for start in range(0, n_traj, batch_size):
        part = slice(start, start + batch_size)
        drive = u[part]
        count = drive.shape[0]
        # Rows k-7 ... k are drive[:, k:k+8] of the padded array, rows k+1 ... k+7 follow them.
        padded = torch.cat([drive.new_zeros(count, HISTORY - 1, n_points), drive,
                            drive.new_zeros(count, HISTORY, n_points)], dim=1)
        y_hist = drive.new_zeros(count, HISTORY, n_points)
        previous = None
        for k in range(n_rows):
            out = model.response(y_hist, padded[:, k:k + HISTORY], v0[part],
                                 padded[:, k + HISTORY:k + 2 * HISTORY - 1])
            y[part, k + 1] = out[:, 0]
            if previous is not None:
                shared = min(HISTORY - 1, n_rows - k)   # frames k+1 ... k+7 that exist
                gap = (out[:, :shared] - previous[:, 1:1 + shared]).abs().sum(dim=-1)
                disagreement[part, k] = 0.5 * dx_bohr * gap.mean(dim=1)
            previous = out
            y_hist = torch.cat([y_hist[:, 1:], out[:, :1]], dim=1)
    model.train(was_training)
    return y, disagreement


def distance(a: np.ndarray, b: np.ndarray, dx_bohr: float = 0.2) -> np.ndarray:
    """Return D(a, b) = (dx / 2) * sum |a - b| along the last axis, for one electron."""
    return 0.5 * dx_bohr * np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).sum(axis=-1)


def last_frames(dt_au: float = 0.05, horizons_au: Sequence[float] = HORIZONS_AU) -> list[int]:
    """Return the last frame of each horizon, 20, 80, 160, 320 and 640 for the brief's values."""
    frames = [round(horizon / dt_au) for horizon in horizons_au]
    for horizon, frame in zip(horizons_au, frames):
        if abs(frame * dt_au - horizon) > 1e-9 or frame < 1:
            raise ValueError(f"Horizon {horizon} a.u. is not a whole number of steps of {dt_au} a.u.")
    return frames


def score(y_predicted: np.ndarray, y_solver: np.ndarray, families: Sequence[str],
          driven: Sequence[bool], floor: float, *, dx_bohr: float = 0.2, dt_au: float = 0.05,
          horizons_au: Sequence[float] = HORIZONS_AU) -> dict:
    """Return the selection score of a set of rollouts, with everything it is made of.

    Parameters
    ----------
    y_predicted, y_solver
        Responses n - n0 in bohr^-1, shape (T, frames, points), frame 0 the start.
    families
        The family of each trajectory. Families are the units of the median.
    driven
        Whether each trajectory has a drive. Undriven ones are scored in absolute units.
    floor
        The frozen numerical floor in units of D.

    The result holds `score` (None when the rollout is not finite or a horizon has no
    resolved family), `valid`, the five `medians`, `family_means` per horizon, the arrays `E`,
    `S` and `R` of shape (T, 5) with R NaN where it is not used, and the counts.
    """
    predicted, solver = np.asarray(y_predicted, dtype=np.float64), np.asarray(y_solver, dtype=np.float64)
    if predicted.shape != solver.shape or predicted.ndim != 3:
        raise ValueError(f"Need two arrays of one shape (T, frames, points), got "
                         f"{predicted.shape} and {solver.shape}")
    frames = last_frames(dt_au, horizons_au)
    if frames[-1] > predicted.shape[1] - 1:
        raise ValueError(f"The longest horizon needs frame {frames[-1]}, the rollout has "
                         f"{predicted.shape[1] - 1}")
    driven = np.asarray(driven, dtype=bool)
    finite = bool(np.isfinite(predicted).all())
    with np.errstate(invalid="ignore"):
        error = distance(predicted, solver, dx_bohr)          # (T, frames)
    response = distance(solver, 0.0, dx_bohr)
    e = np.stack([error[:, 1:frame + 1].mean(axis=1) for frame in frames], axis=1)
    s = np.stack([response[:, 1:frame + 1].mean(axis=1) for frame in frames], axis=1)
    resolved = driven[:, None] & (s > RESOLVED_FACTOR * floor)
    r = np.full_like(e, np.nan)
    np.divide(e, s, out=r, where=resolved)

    names = sorted(set(families))
    member = {name: np.array([family == name for family in families]) for name in names}
    family_means = np.full((len(names), len(frames)), np.nan)
    for row, name in enumerate(names):
        for column in range(len(frames)):
            used = member[name] & resolved[:, column]
            if used.any():
                family_means[row, column] = r[used, column].mean()
    missing = {f"{horizon:g}": [names[row] for row in range(len(names)) if np.isnan(family_means[row, column])]
               for column, horizon in enumerate(horizons_au)}
    medians = [None if np.isnan(family_means[:, column]).all() else
               float(np.nanmedian(family_means[:, column])) for column in range(len(frames))]
    valid = finite and all(value is not None and math.isfinite(value) for value in medians)
    return {
        "score": float(np.mean(medians)) if valid else None, "valid": valid, "finite": finite,
        "horizons_au": list(horizons_au), "last_frames": frames, "medians": medians,
        "families": names, "family_means": family_means, "families_without_a_resolved_drive": missing,
        "E": e, "S": s, "R": r, "resolved": resolved,
        "counts": {"trajectories": int(len(driven)), "driven": int(driven.sum()),
                   "undriven": int((~driven).sum()),
                   "resolved_by_horizon": [int(resolved[:, column].sum()) for column in range(len(frames))],
                   "unresolved_driven_by_horizon": [int((driven & ~resolved[:, column]).sum())
                                                    for column in range(len(frames))]},
        "floor": float(floor),
    }


def diagnostics(y_predicted: np.ndarray, y_solver: np.ndarray, n0: np.ndarray, x_bohr: np.ndarray,
                dx_bohr: float = 0.2) -> dict[str, np.ndarray]:
    """Return physical diagnostics of each rollout on the crop, per trajectory.

    Nothing is clipped or renormalised. The population is that inside the crop, which charge
    may leave, so it is compared with the solver's population in the same region.
    """
    density = n0[:, None, :] + np.asarray(y_predicted, dtype=np.float64)
    solver = n0[:, None, :] + np.asarray(y_solver, dtype=np.float64)
    population, solver_population = dx_bohr * density.sum(axis=-1), dx_bohr * solver.sum(axis=-1)
    first = dx_bohr * (density * x_bohr).sum(axis=-1)
    second = dx_bohr * (density * x_bohr**2).sum(axis=-1)
    return {
        "min_density": density.min(axis=(1, 2)),
        "negative_mass": (dx_bohr * np.clip(density, None, 0.0).sum(axis=-1)).min(axis=1),
        "population_error": np.abs(population - solver_population).max(axis=1),
        "first_moment_error": np.abs(first - dx_bohr * (solver * x_bohr).sum(axis=-1)).max(axis=1),
        "second_moment_error": np.abs(second - dx_bohr * (solver * x_bohr**2).sum(axis=-1)).max(axis=1),
        "final_error": distance(density[:, -1], solver[:, -1], dx_bohr),
    }
