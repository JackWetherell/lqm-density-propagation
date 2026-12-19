"""Scores and physical diagnostics for E003. NumPy, float64, nothing clipped or repaired.

Brief: experiments/E003/brief.md, section 5. Plan: experiments/E003/plan.md, section 2.

For one trajectory and field q (density on 128 sites, current on 127 links), with frames
k = 0 ... K and the spatial one-norm on the field's own grid,

    R_q = sum_{k=1..K} ||q_hat_k - q_k||_1 / sum_{k=1..K} ||q_k - q_0||_1.

An exact prediction scores 0 and a prediction frozen at frame 0 scores 1. A trajectory is
resolved for q when the denominator is at least `resolved_min`. A prediction with any
non-finite value scores infinity in that field and stays in every count.

The checkpoint score (plan, section 2) is the median over families of max(Rbar_n, Rbar_j),
where Rbar_q is the family's mean of R_q over its resolved driven trajectories. Taking the
worse field per family means an improvement in one field cannot hide a failure in the other.

Thresholds such as `resolved_min` and the tail level are arguments: the values used for a
measured run are frozen by the reviewer before any fit and recorded with the run.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

DRIVEN = ("C", "P", "L", "D")
PHASES = ("quiet", "onset", "switch", "free")
CENTRAL_LINK = 63  # between sites 63 and 64, at x = 0
X_SITES = (np.arange(128) - 63.5) * 0.2


def one_norm_errors(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """||pred_k - ref_k||_1 for every frame, shape (..., K + 1). Non-finite stays non-finite."""
    return np.abs(np.asarray(pred, np.float64) - np.asarray(ref, np.float64)).sum(axis=-1)


def ratio(pred: np.ndarray, ref: np.ndarray, resolved_min: float) -> dict[str, np.ndarray]:
    """R for each trajectory of arrays (T, K + 1, d), with its numerator, denominator and flags."""
    pred, ref = np.asarray(pred, np.float64), np.asarray(ref, np.float64)
    if pred.shape != ref.shape or pred.ndim != 3:
        raise ValueError(f"Shapes {pred.shape} and {ref.shape} must agree and be (T, K + 1, d)")
    finite = np.isfinite(pred[:, 1:]).all(axis=(1, 2))   # frame 0 is given, not predicted
    numerator = np.where(finite, one_norm_errors(pred, ref)[:, 1:].sum(axis=1), np.inf)
    denominator = one_norm_errors(ref, ref[:, :1])[:, 1:].sum(axis=1)
    resolved = denominator >= resolved_min
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(resolved, numerator / np.where(resolved, denominator, 1.0), np.nan)
    r = np.where(resolved & ~finite, np.inf, r)
    absolute = np.where(finite, one_norm_errors(pred, ref)[:, 1:].mean(axis=1), np.inf)
    drift = np.where(finite, one_norm_errors(pred, pred[:, :1])[:, 1:].max(axis=1), np.inf)
    return {"R": r, "numerator": numerator, "denominator": denominator, "resolved": resolved,
            "finite": finite, "absolute": absolute, "drift": drift}


def trajectory_scores(n_pred, j_pred, n_ref, j_ref, resolved_min: float) -> dict[str, dict]:
    return {"n": ratio(n_pred, n_ref, resolved_min), "j": ratio(j_pred, j_ref, resolved_min)}


def family_means(r: np.ndarray, families: Sequence[str], drives: Sequence[str]) -> dict[str, float]:
    """Mean of R over each family's resolved driven trajectories (NaN marks unresolved)."""
    out: dict[str, float] = {}
    families, drives = np.asarray(families), np.asarray(drives)
    for family in dict.fromkeys(families.tolist()):
        values = r[(families == family) & np.isin(drives, DRIVEN)]
        values = values[~np.isnan(values)]
        out[family] = float(values.mean()) if values.size else float("nan")
    return out


def selection_score(scores: dict[str, dict], families: Sequence[str], drives: Sequence[str]) -> dict:
    """Median over families of the worse field's family mean, with both fields' medians."""
    mean_n = family_means(scores["n"]["R"], families, drives)
    mean_j = family_means(scores["j"]["R"], families, drives)
    ids = list(mean_n)
    # np.maximum propagates NaN from either field, where Python's max(x, nan) would return x
    worse = np.maximum(np.array([mean_n[f] for f in ids]), np.array([mean_j[f] for f in ids]))
    if np.isnan(worse).any():
        raise ValueError("A family has no resolved driven trajectory in one field")
    return {"score": float(np.median(worse)),
            "median_R_n": float(np.median([mean_n[f] for f in ids])),
            "median_R_j": float(np.median([mean_j[f] for f in ids])),
            "families": ids, "family_R_n": [mean_n[f] for f in ids],
            "family_R_j": [mean_j[f] for f in ids], "family_worse": worse.tolist(),
            "nonfinite_trajectories": int((~scores["n"]["finite"] | ~scores["j"]["finite"]).sum())}


def bootstrap(values: Sequence[float], strata: Sequence[str], statistic=np.median,
              resamples: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of `statistic` over families resampled with replacement within strata."""
    values, strata = np.asarray(values, np.float64), np.asarray(strata)
    rng = np.random.Generator(np.random.PCG64(seed))
    groups = [np.flatnonzero(strata == s) for s in dict.fromkeys(strata.tolist())]
    draws = np.empty(resamples)
    for b in range(resamples):
        picked = np.concatenate([g[rng.integers(0, g.size, g.size)] for g in groups])
        draws[b] = statistic(values[picked])
    tail = (1.0 - level) / 2.0
    return float(np.quantile(draws, tail)), float(np.quantile(draws, 1.0 - tail))


def phase_labels(u: np.ndarray) -> np.ndarray:
    """Per interval (T, K) index into PHASES. A switch is u[k] != u[k-1] with u[-1] = 0."""
    u = np.asarray(u)
    previous = np.concatenate([np.zeros_like(u[:, :1]), u[:, :-1]], axis=1)
    switch = (u != previous).any(axis=-1)
    started = np.cumsum(switch, axis=1) > 0
    first = switch & (np.cumsum(switch, axis=1) == 1)
    labels = np.full(switch.shape, PHASES.index("free"))
    labels[~started] = PHASES.index("quiet")
    labels[switch & ~first] = PHASES.index("switch")
    labels[first] = PHASES.index("onset")
    return labels


def phase_losses(z: np.ndarray, targets: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]:
    """Normalised-rate MSE per field and phase, and each phase's share of the field's summed error.

    `z` and `targets` are (T, K, 255) for interval rows only. The share of the onset and switch
    phases together is the contribution of field-switch intervals to that field's loss.
    """
    error = (np.asarray(z, np.float64) - np.asarray(targets, np.float64)) ** 2
    fields = {"n": error[..., :128], "j": error[..., 128:]}
    out: dict[str, dict[str, float]] = {}
    for name, e in fields.items():
        per_row = e.sum(axis=-1)
        total = per_row.sum()
        entry = {"all": float(e.mean())}
        for index, phase in enumerate(PHASES):
            rows = labels == index
            entry[phase] = float(e[rows].mean()) if rows.any() else float("nan")
            entry[f"share_{phase}"] = float(per_row[rows].sum() / total) if total > 0 else float("nan")
        entry["share_switch_intervals"] = entry["share_onset"] + entry["share_switch"]
        out[name] = entry
    return out


def tail_masks(n_ref: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Low-density tails from the reference: sites below level x the frame's peak, links next to one."""
    n_ref = np.asarray(n_ref, np.float64)
    sites = n_ref < level * n_ref.max(axis=-1, keepdims=True)
    links = sites[..., :-1] | sites[..., 1:]
    return sites, links


def divergence(j: np.ndarray, dx_bohr: float) -> np.ndarray:
    """Lattice divergence on sites (..., 128) of link currents (..., 127), zero wall currents."""
    padded = np.concatenate([np.zeros_like(j[..., :1]), j, np.zeros_like(j[..., :1])], axis=-1)
    return (padded[..., 1:] - padded[..., :-1]) / dx_bohr


def continuity_residual(n: np.ndarray, j: np.ndarray, h_au: float, dx_bohr: float) -> np.ndarray:
    """c_k = (n_{k+1} - n_k) / h + D_x((j_k + j_{k+1}) / 2), shape (..., K, 128)."""
    return np.diff(n, axis=-2) / h_au + divergence(0.5 * (j[..., 1:, :] + j[..., :-1, :]), dx_bohr)


def physical(n: np.ndarray, j: np.ndarray, n_ref: np.ndarray, h_au: float, dx_bohr: float,
             tail_level: float) -> dict[str, np.ndarray]:
    """Per trajectory physical diagnostics of states (T, K+1, ...), bulk and tails apart.

    The tail masks come from the reference density at each frame, so the split is the same
    for every model evaluated on that trajectory. Number, negative mass and feasibility cover
    the predicted frames 1 ... K; frame 0 is given. The continuity residual covers every step,
    the first included. A trajectory with any non-finite predicted value has every diagnostic
    set to infinity, so it can never read as physically clean (claude-numerics-model, F1).
    """
    n, j, n_ref = (np.asarray(a, np.float64) for a in (n, j, n_ref))
    sites, links = tail_masks(n_ref, tail_level)
    bad = ~(np.isfinite(n[..., 1:, :]).all(axis=(-1, -2)) & np.isfinite(j[..., 1:, :]).all(axis=(-1, -2)))
    pn, pj, ps, pl = n[..., 1:, :], j[..., 1:, :], sites[..., 1:, :], links[..., 1:, :]
    negative = np.clip(-pn, 0.0, None) * dx_bohr
    violated = dx_bohr**2 * pj**2 - pn[..., :-1] * pn[..., 1:] > 0
    residual = continuity_residual(n, j, h_au, dx_bohr)
    mid_sites = sites[..., 1:, :] | sites[..., :-1, :]
    with np.errstate(invalid="ignore"):
        out = {
            "number_error": np.abs(dx_bohr * pn.sum(axis=-1) - 1.0).max(axis=-1),
            "negative_mass_bulk": (negative * ~ps).sum(axis=-1).max(axis=-1),
            "negative_mass_tail": (negative * ps).sum(axis=-1).max(axis=-1),
            "feasibility_violations_bulk": (violated & ~pl).sum(axis=(-1, -2)).astype(np.float64),
            "feasibility_violations_tail": (violated & pl).sum(axis=(-1, -2)).astype(np.float64),
            "continuity_rms_bulk": np.sqrt(np.nanmean(np.where(~mid_sites, residual, np.nan) ** 2, axis=(-1, -2))),
            "continuity_rms_tail": np.sqrt(np.nanmean(np.where(mid_sites, residual, np.nan) ** 2, axis=(-1, -2))),
            "left_population": dx_bohr * n[..., X_SITES < 0].sum(axis=-1),
            "central_current": j[..., CENTRAL_LINK],
        }
    for key in ("number_error", "negative_mass_bulk", "negative_mass_tail", "feasibility_violations_bulk",
                "feasibility_violations_tail", "continuity_rms_bulk", "continuity_rms_tail"):
        out[key] = np.where(bad, np.inf, out[key])
    return out


def branch_errors(model_actual: np.ndarray, model_alternative: np.ndarray, ref_actual: np.ndarray,
                  ref_alternative: np.ndarray, steps: Sequence[int] = (1, 4, 8)) -> dict[int, np.ndarray]:
    """Field-change test: ||Delta_model - Delta_ref||_1 / ||Delta_ref||_1 per trajectory after s steps.

    Arrays (T, S, d) hold frames b+1 ... b+S of each branch; Delta is actual minus alternative.
    A model that ignores the field change has Delta_model = 0 and scores 1.
    """
    d_model = np.asarray(model_actual, np.float64) - np.asarray(model_alternative, np.float64)
    d_ref = np.asarray(ref_actual, np.float64) - np.asarray(ref_alternative, np.float64)
    out = {}
    for s in steps:
        size = np.abs(d_ref[:, s - 1]).sum(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[s] = np.abs(d_model[:, s - 1] - d_ref[:, s - 1]).sum(axis=-1) / size
    return out
