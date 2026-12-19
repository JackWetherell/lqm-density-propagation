"""Independent E003 scorer, written by the reviewer from the definitions alone.

Written from brief section 5, proposal page 4 and plan section 2, before `e3_score.py`
was opened, and never importing it. Hartree atomic units throughout: densities in
bohr^-1, link currents in atomic units, `dx_bohr` in bohr and `h_au` in atomic units of
time. All scalar reductions use `math.fsum`, so every sum here is correctly rounded and
the route differs from a NumPy pairwise sum.

Conventions (frozen in `review/e3_predictions.md`, section 1):

- One-norm: plain sum of absolute values over the 128 sites or 127 links, no dx factor.
- R_q = sum_{k=1..100} ||qhat_k - q_k||_1 / sum_{k=1..100} ||q_k - q_0||_1, the
  denominator from the reference only. Resolved when the denominator >= `resolved_min`.
- Absolute error: mean over k = 1..100 of ||qhat_k - q_k||_1. Drift: max over k = 1..100
  of ||qhat_k - qhat_0||_1.
- Non-finite predictions score +inf in the field where they occur and stay in every count.
- Checkpoint score: median over families of max(Rbar_n, Rbar_j), Rbar_q the family mean
  of R_q over its resolved driven trajectories (C, P, L, D).
- Phases per interval k: a switch interval has u[k] != u[k-1] with u[-1] = 0. The first
  is the onset, later ones are switches, intervals before the onset are quiet, the rest free.
- Tails: a site is tail at frame k when n_ref[k, i] < tail_level * max_i n_ref[k, i]; a
  link when either of its sites is; a continuity site when it is tail at frame k or k+1.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

DRIVEN = ("C", "P", "L", "D")
PHASES = ("quiet", "onset", "switch", "free")
PHASE_CODE = {name: code for code, name in enumerate(PHASES)}
FIELDS = ("n", "j")


def _fsum(values: np.ndarray) -> float:
    """Correctly rounded sum of every element of a float64 array, read in bounded chunks."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    step = 1 << 20
    chunks = (flat[i:i + step].tolist() for i in range(0, flat.size, step))
    return math.fsum(itertools.chain.from_iterable(chunks))


def _finite(a: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(a)))


def field_errors(pred: np.ndarray, ref: np.ndarray, resolved_min: float) -> dict:
    """R, absolute error and drift of one field of one trajectory.

    Parameters
    ----------
    pred, ref : ndarray, shape (101, M)
        Predicted and reference field on frames 0..100 (density on sites, bohr^-1, or link
        current, a.u.). Only `ref` enters the denominator.
    resolved_min : float
        Smallest denominator (plain-sum one-norm) for which R is reported.

    Returns
    -------
    dict
        numerator, denominator, resolved, R (NaN when unresolved, +inf when the prediction
        is non-finite and the field is resolved), abs_error, drift, finite.
    """
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if pred.shape != ref.shape or pred.ndim != 2 or pred.shape[0] < 2:
        raise ValueError(f"shapes {pred.shape} and {ref.shape} are not one (frames, points) pair")
    if not _finite(ref):
        raise ValueError("reference field is not finite")
    frames = range(1, ref.shape[0])
    denominator = math.fsum(_fsum(np.abs(ref[k] - ref[0])) for k in frames)
    resolved = denominator >= resolved_min
    finite_pred = _finite(pred[1:])
    if finite_pred:
        per_frame = [_fsum(np.abs(pred[k] - ref[k])) for k in frames]
        numerator = math.fsum(per_frame)
        abs_error = numerator / len(per_frame)
    else:
        numerator = math.inf
        abs_error = math.inf
    if _finite(pred):
        drift = max(_fsum(np.abs(pred[k] - pred[0])) for k in frames)
    else:
        drift = math.inf
    if not resolved:
        r_value = math.nan
    elif not finite_pred:
        r_value = math.inf
    else:
        r_value = numerator / denominator
    return {
        "numerator": numerator,
        "denominator": denominator,
        "resolved": bool(resolved),
        "R": r_value,
        "abs_error": abs_error,
        "drift": drift,
        "finite": finite_pred,
    }


def trajectory_errors(
    pred_n: np.ndarray,
    pred_j: np.ndarray,
    ref_n: np.ndarray,
    ref_j: np.ndarray,
    resolved_min: float,
) -> dict:
    """`field_errors` for density (101, 128) and link current (101, 127)."""
    return {
        "n": field_errors(pred_n, ref_n, resolved_min),
        "j": field_errors(pred_j, ref_j, resolved_min),
    }


def family_means(records: Sequence[dict]) -> dict:
    """Family means of R over resolved driven trajectories.

    Parameters
    ----------
    records : sequence of dict
        Each has keys ``family``, ``drive`` and the output of `trajectory_errors` under
        ``n`` and ``j``.

    Returns
    -------
    dict
        family -> {"n": Rbar_n, "j": Rbar_j, "count_n": int, "count_j": int}. A field with
        no resolved driven trajectory has Rbar = NaN and count 0. +inf propagates.
    """
    out: dict = {}
    for rec in records:
        fam = out.setdefault(rec["family"], {"n": [], "j": []})
        if rec["drive"] not in DRIVEN:
            continue
        for field in FIELDS:
            if rec[field]["resolved"]:
                fam[field].append(rec[field]["R"])
    means = {}
    for family, values in out.items():
        entry = {}
        for field in FIELDS:
            vals = values[field]
            entry[f"count_{field}"] = len(vals)
            if not vals:
                entry[field] = math.nan
            elif any(math.isinf(v) for v in vals):
                entry[field] = math.inf
            else:
                entry[field] = math.fsum(vals) / len(vals)
        means[family] = entry
    return means


def family_worst(entry: dict) -> float:
    """max(Rbar_n, Rbar_j), ignoring a field that has no resolved trajectory."""
    vals = [entry[f] for f in FIELDS if not math.isnan(entry[f])]
    return max(vals) if vals else math.nan


def median(values: Sequence[float]) -> float:
    """Median by sorting; +inf sorts last and NaN is refused; even count: mean of the middle two."""
    vals = sorted(values)
    if not vals:
        return math.nan
    if any(math.isnan(v) for v in vals):
        raise ValueError("median of a list holding NaN")
    m = len(vals)
    if m % 2:
        return vals[m // 2]
    lo, hi = vals[m // 2 - 1], vals[m // 2]
    if math.isinf(hi):
        return math.inf
    return 0.5 * (lo + hi)


def checkpoint_score(means: dict) -> dict:
    """Median over families of max(Rbar_n, Rbar_j).

    Families with no resolved driven trajectory in either field are left out of the median
    and counted in ``dropped``.
    """
    worst = {fam: family_worst(entry) for fam, entry in means.items()}
    kept = [v for v in worst.values() if not math.isnan(v)]
    return {
        "score": median(kept),
        "families": len(kept),
        "dropped": len(worst) - len(kept),
        "nonfinite_families": sum(1 for v in kept if math.isinf(v)),
        "worst": worst,
    }


def score_split(
    pred_n: np.ndarray,
    pred_j: np.ndarray,
    ref_n: np.ndarray,
    ref_j: np.ndarray,
    families: Sequence,
    drives: Sequence[str],
    resolved_min: float,
) -> dict:
    """Per-trajectory errors, family means and checkpoint score for a stack of trajectories.

    Arrays have a leading trajectory axis: (T, 101, 128) and (T, 101, 127).
    """
    records = []
    for t in range(len(families)):
        rec = trajectory_errors(pred_n[t], pred_j[t], ref_n[t], ref_j[t], resolved_min)
        rec["family"] = families[t]
        rec["drive"] = drives[t]
        records.append(rec)
    means = family_means(records)
    return {
        "records": records,
        "family_means": means,
        "checkpoint": checkpoint_score(means),
        "nonfinite_trajectories": {
            field: sum(1 for r in records if not r[field]["finite"]) for field in FIELDS
        },
    }


def phase_labels(u: np.ndarray) -> np.ndarray:
    """Phase code of each interval from the drive rows.

    Parameters
    ----------
    u : ndarray, shape (100, 128)
        Drive potential (Ha) held on each interval.

    Returns
    -------
    ndarray of int, shape (100,)
        Codes of `PHASES`: 0 quiet, 1 onset, 2 switch, 3 free.
    """
    u = np.asarray(u, dtype=np.float64)
    previous = np.vstack([np.zeros((1, u.shape[1])), u[:-1]])
    changed = np.any(u != previous, axis=1)
    labels = np.full(u.shape[0], PHASE_CODE["free"], dtype=np.int64)
    hits = np.flatnonzero(changed)
    if hits.size == 0:
        labels[:] = PHASE_CODE["quiet"]
        return labels
    onset = int(hits[0])
    labels[:onset] = PHASE_CODE["quiet"]
    labels[onset] = PHASE_CODE["onset"]
    labels[hits[1:]] = PHASE_CODE["switch"]
    return labels


def rates(q: np.ndarray, h_au: float) -> np.ndarray:
    """(q_{k+1} - q_k) / h along the frame axis (axis -2), in float64."""
    q = np.asarray(q, dtype=np.float64)
    return (q[..., 1:, :] - q[..., :-1, :]) / h_au


def phase_losses(
    z_n: np.ndarray,
    z_j: np.ndarray,
    ref_n: np.ndarray,
    ref_j: np.ndarray,
    u: np.ndarray,
    s_n: float,
    s_j: float,
    h_au: float,
) -> dict:
    """Exact-history losses by field and phase, and the onset-plus-switch share.

    Parameters
    ----------
    z_n, z_j : ndarray, shapes (T, 100, 128) and (T, 100, 127)
        Normalised rates returned by the model for each interval.
    ref_n, ref_j : ndarray, shapes (T, 101, 128) and (T, 101, 127)
        Reference fields.
    u : ndarray, shape (T, 100, 128)
        Drive rows, used only to label phases.
    s_n, s_j : float
        Rate scales (bohr^-1 per a.u. of time, and a.u.).
    h_au : float
        Interval length.

    Returns
    -------
    dict
        ``loss`` (0.5 L_n + 0.5 L_j), ``loss_n``, ``loss_j``; ``phase`` -> name ->
        {loss, loss_n, loss_j, intervals}; ``share_n`` and ``share_j``, the fraction of each
        field's summed squared error that falls in onset and switch intervals; ``sse`` sums.
    """
    z = {"n": np.asarray(z_n, dtype=np.float64), "j": np.asarray(z_j, dtype=np.float64)}
    target = {"n": rates(ref_n, h_au) / s_n, "j": rates(ref_j, h_au) / s_j}
    labels = np.stack([phase_labels(row) for row in np.asarray(u)])  # (T, 100)
    out: dict = {"phase": {}, "sse": {}}
    sq = {f: (z[f] - target[f]) ** 2 for f in FIELDS}
    width = {f: sq[f].shape[-1] for f in FIELDS}
    total = {f: _fsum(sq[f]) for f in FIELDS}
    n_all = labels.size
    for f in FIELDS:
        out[f"loss_{f}"] = total[f] / (n_all * width[f])
        out["sse"][f] = total[f]
    out["loss"] = 0.5 * out["loss_n"] + 0.5 * out["loss_j"]
    burst = {f: 0.0 for f in FIELDS}
    for name in PHASES:
        mask = labels == PHASE_CODE[name]
        count = int(mask.sum())
        entry = {"intervals": count}
        for f in FIELDS:
            part = _fsum(sq[f][mask]) if count else 0.0
            entry[f"sse_{f}"] = part
            entry[f"loss_{f}"] = part / (count * width[f]) if count else math.nan
            if name in ("onset", "switch"):
                burst[f] = math.fsum([burst[f], part])
        entry["loss"] = 0.5 * entry["loss_n"] + 0.5 * entry["loss_j"]
        out["phase"][name] = entry
    for f in FIELDS:
        out[f"share_{f}"] = burst[f] / total[f] if total[f] > 0 else math.nan
    return out


def tail_sites(ref_n: np.ndarray, tail_level: float) -> np.ndarray:
    """Boolean (frames, 128): reference density below tail_level times that frame's peak."""
    ref_n = np.asarray(ref_n, dtype=np.float64)
    peak = ref_n.max(axis=-1, keepdims=True)
    return ref_n < tail_level * peak


def tail_links(site_tail: np.ndarray) -> np.ndarray:
    """Boolean (frames, 127): a link is tail when either of its sites is."""
    return site_tail[..., :-1] | site_tail[..., 1:]


def site_divergence(j_link: np.ndarray, dx_bohr: float) -> np.ndarray:
    """(J_{i+1/2} - J_{i-1/2}) / dx on the 128 sites with zero flux through both walls."""
    j_link = np.asarray(j_link, dtype=np.float64)
    pad = np.zeros(j_link.shape[:-1] + (1,))
    padded = np.concatenate([pad, j_link, pad], axis=-1)
    return (padded[..., 1:] - padded[..., :-1]) / dx_bohr


def continuity_residual(
    n: np.ndarray, j_link: np.ndarray, h_au: float, dx_bohr: float
) -> np.ndarray:
    """Trapezoid residual (n_{k+1} - n_k)/h + D_x((j_k + j_{k+1})/2), shape (frames - 1, 128)."""
    n = np.asarray(n, dtype=np.float64)
    j_link = np.asarray(j_link, dtype=np.float64)
    mean_j = 0.5 * (j_link[1:] + j_link[:-1])
    return (n[1:] - n[:-1]) / h_au + site_divergence(mean_j, dx_bohr)


def _region_sum(values: np.ndarray, tail: np.ndarray) -> dict:
    return {"bulk": _fsum(values[~tail]), "tail": _fsum(values[tail]), "all": _fsum(values)}


def physical_diagnostics(
    pred_n: np.ndarray,
    pred_j: np.ndarray,
    ref_n: np.ndarray,
    ref_j: np.ndarray,
    dx_bohr: float,
    h_au: float,
    tail_level: float,
) -> dict:
    """Physical diagnostics of one predicted trajectory, split into bulk and tail.

    Parameters
    ----------
    pred_n, ref_n : ndarray, shape (101, 128)
    pred_j, ref_j : ndarray, shape (101, 127)
    dx_bohr, h_au, tail_level : float

    Returns
    -------
    dict
        ``number_error``: max over k = 1..100 of |dx sum n_k - 1| (global).
        ``negative_mass``: region -> max over k = 1..100 of dx sum max(-n, 0).
        ``feasibility``: region -> count of (k, link), k = 1..100, with dx^2 j^2 > n_i n_{i+1};
        ``feasibility_excess``: region -> largest dx^2 j^2 - n_i n_{i+1} among them (0 if none).
        ``continuity_model`` and ``continuity_ref``: region -> sum over k = 0..99 and sites of
        |c|; ``continuity_ratio``: region -> model over reference (inf if the reference is 0
        and the model is not, NaN if both are 0). Non-finite predictions give inf throughout.
    """
    pred_n = np.asarray(pred_n, dtype=np.float64)
    pred_j = np.asarray(pred_j, dtype=np.float64)
    ref_n = np.asarray(ref_n, dtype=np.float64)
    ref_j = np.asarray(ref_j, dtype=np.float64)
    regions = ("bulk", "tail", "all")
    site_tail = tail_sites(ref_n, tail_level)
    link_tail = tail_links(site_tail)
    if not (_finite(pred_n) and _finite(pred_j)):
        inf_regions = {r: math.inf for r in regions}
        return {
            "number_error": math.inf,
            "negative_mass": dict(inf_regions),
            "feasibility": dict(inf_regions),
            "feasibility_excess": dict(inf_regions),
            "continuity_model": dict(inf_regions),
            "continuity_ref": _region_sum(
                np.abs(continuity_residual(ref_n, ref_j, h_au, dx_bohr)),
                site_tail[:-1] | site_tail[1:],
            ),
            "continuity_ratio": dict(inf_regions),
            "finite": False,
        }
    frames = range(1, pred_n.shape[0])
    number_error = max(abs(math.fsum([dx_bohr * _fsum(pred_n[k]), -1.0])) for k in frames)
    negative = np.maximum(-pred_n, 0.0)
    negative_mass = {r: 0.0 for r in regions}
    for k in frames:
        sums = _region_sum(negative[k], site_tail[k])
        for r in regions:
            negative_mass[r] = max(negative_mass[r], dx_bohr * sums[r])
    excess = dx_bohr**2 * pred_j**2 - pred_n[:, :-1] * pred_n[:, 1:]
    violated = excess > 0.0
    violated[0] = False  # frame 0 is the given state, not a prediction
    feasibility = {
        "bulk": int(np.sum(violated & ~link_tail)),
        "tail": int(np.sum(violated & link_tail)),
        "all": int(np.sum(violated)),
    }
    feasibility_excess = {}
    masks = (("bulk", violated & ~link_tail), ("tail", violated & link_tail), ("all", violated))
    for r, mask in masks:
        feasibility_excess[r] = float(excess[mask].max()) if mask.any() else 0.0
    cont_tail = site_tail[:-1] | site_tail[1:]
    c_model = _region_sum(np.abs(continuity_residual(pred_n, pred_j, h_au, dx_bohr)), cont_tail)
    c_ref = _region_sum(np.abs(continuity_residual(ref_n, ref_j, h_au, dx_bohr)), cont_tail)
    ratio = {}
    for r in regions:
        if c_ref[r] > 0:
            ratio[r] = c_model[r] / c_ref[r]
        else:
            ratio[r] = math.nan if c_model[r] == 0 else math.inf
    return {
        "number_error": number_error,
        "negative_mass": negative_mass,
        "feasibility": feasibility,
        "feasibility_excess": feasibility_excess,
        "continuity_model": c_model,
        "continuity_ref": c_ref,
        "continuity_ratio": ratio,
        "finite": True,
    }


def rate_scales(ref_n: np.ndarray, ref_j: np.ndarray, h_au: float) -> tuple[float, float]:
    """RMS of the exact rates over every trajectory, interval and component of a stack."""
    out = []
    for q in (ref_n, ref_j):
        r = rates(q, h_au)
        out.append(math.sqrt(_fsum(r**2) / r.size))
    return out[0], out[1]


def flags(diagnostics: dict, thresholds: dict, region: str = "all") -> dict:
    """Physical flags of one trajectory against the frozen levels (reported, never enforced).

    A non-finite prediction raises every flag. A continuity ratio of NaN (model and
    reference residuals both exactly zero) raises none.
    """
    names = ("number_error", "negative_mass", "feasibility", "continuity")
    if not diagnostics["finite"]:
        return {name: True for name in names}
    ratio = diagnostics["continuity_ratio"][region]
    return {
        "number_error": diagnostics["number_error"] > thresholds["number_error"],
        "negative_mass": diagnostics["negative_mass"][region] > thresholds["negative_mass"],
        "feasibility": diagnostics["feasibility"][region] > thresholds["feasibility"],
        "continuity": (not math.isnan(ratio)) and ratio > thresholds["continuity_ratio"],
    }
