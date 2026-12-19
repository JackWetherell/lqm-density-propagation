"""Evaluation of trained E003 models on validation families, and on training families where stated.

Run from the main checkout, so that every recorded path is relative:

    OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments/E003/e3_eval.py \
        --runs runs/E003/train/e003-lr1e-3-s42 ... --sweep runs/E003/train/e003-lr3e-4-s42 ... \
        --out runs/E003/eval/e003-001 --report experiments/E003/report-e003-001

Brief: experiments/E003/brief.md, section 5. Plan: experiments/E003/plan.md, sections 2 and 3 and
stage M6, with Jack's approval of 18 December 2026. Thresholds: review/e3_thresholds.json, frozen
by claude-numerics-model before any fit and used as given.

This module measures and never repairs. It calls the model, rollout, score and data code of
E003 and reimplements none of it: rollouts come from `e3_rollout`, scores from `e3_score`, the
baselines from `e3_baselines`, the branch inputs and the data from `run_e003` and `e3_data`. What
is here is the accounting around them:

1. Primary. Autonomous rollout from rest of every validation trajectory, scored by R_n and R_j
   per trajectory, family means over the four driven trajectories, the checkpoint score, and 95 %
   intervals for the median over families from `e3_score.bootstrap` (whole families resampled
   within each well class). The frozen verdict rule: "beats frozen" needs both medians below 1
   and the upper end of both intervals below 1. Distributions by drive and class, the ten worst
   trajectories per field, every non-finite trajectory, and Z by absolute error and drift.
2. The same on the training families, beside validation.
3. Local predictions on exact histories: the model against copying, linear and quadratic
   extrapolation, in the normalised loss and as one-norm errors, per field and phase.
4. Field change at b = J of every validation P and D trajectory, from the solver's exact prefix
   (primary) and from the model's own autonomous prefix (secondary), after 1, 4 and 8 steps.
5. Stability: two continuations from the solver's prefix through frame J + 10 under the same
   field, one with the last state perturbed, followed for min(30, K - J - 10) steps.
6. Physical diagnostics of the autonomous rollouts, bulk and tails apart, with the frozen flags.
7. Learning curves from each run's history and the learning-rate sweep's best scores.

Pooling over seeds. Each family's value pooled over the seeds is the mean of its per-seed family
means. The pooled median and its interval are taken over these 36 values, families resampled
within classes, with the seeds held fixed. The spread over seeds is reported beside it.

Non-finite numbers. A prediction with a non-finite value scores infinity (e3_score) and stays in
every count, median and interval. JSON cannot hold infinity, so this module writes non-finite
floats as the strings "inf", "-inf" and "nan".

Determinism. The bootstrap seed is fixed, TF32 is off, and PyTorch runs with deterministic
algorithms, so a repeat on the same device gives the same numbers bit for bit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS, before CUDA starts

import numpy as np  # noqa: E402
import torch  # noqa: E402

import e3_baselines as B  # noqa: E402
import e3_rollout as R  # noqa: E402
import e3_score as S  # noqa: E402
import e3_train as T  # noqa: E402
import run_e003  # noqa: E402
from e3_model import SCALE_NAMES, Config, Model  # noqa: E402

HERE = Path(__file__).resolve().parent
log = logging.getLogger("e003.eval")

BOOTSTRAP_SEED = 20261219
RESAMPLES = 10_000
BRANCH_STEPS = (1, 4, 8)
STABILITY_OFFSET = 10      # frames after b = J where the perturbation is made
STABILITY_HORIZON = 30     # steps followed, at most
STABILITY_SIZE = 1e-3      # relative one-norm of each field's perturbation
WORST = 10
FIELDS = ("n", "j")
CLASSES = ("single", "symmetric", "asymmetric")
PHYSICAL_KEYS = ("number_error", "negative_mass_bulk", "negative_mass_tail", "feasibility_violations_bulk",
                 "feasibility_violations_tail", "continuity_rms_bulk", "continuity_rms_tail")


# ---- loading

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(path: Path, scales: dict[str, float], h_au: float, device) -> tuple[Model, dict]:
    """A checkpoint's network in eval mode, refused if its scales or interval are not the dataset's."""
    saved = torch.load(path, map_location=device, weights_only=False)
    describe = saved["describe"]
    for name in SCALE_NAMES:
        if describe["scales"][name] != scales[name]:
            raise RuntimeError(f"{path}: scale {name} {describe['scales'][name]} is not the dataset's {scales[name]}")
    if describe["scales"]["h_au"] != h_au:
        raise RuntimeError(f"{path}: h = {describe['scales']['h_au']} a.u. is not the dataset's {h_au}")
    model = Model(Config(**describe["config"]), scales, h_au)
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    meta = {"epoch": saved["state"]["epoch"], "update": saved["state"]["update"], "best": saved["state"]["best"],
            "parameters": describe["parameters"], "network_dtype": str(model.embed.weight.dtype)}
    return model, meta


# ---- families, intervals and the verdict

def family_classes(families: Sequence[str], classes: Sequence[str]) -> dict[str, str]:
    """Each family's well class, refused if one family carries two classes."""
    out: dict[str, str] = {}
    for family, cls in zip(families, classes):
        if out.setdefault(family, cls) != cls:
            raise ValueError(f"Family {family} is labelled both {out[family]} and {cls}")
    return out


def interval(values: Sequence[float], strata: Sequence[str], seed: int = BOOTSTRAP_SEED,
             resamples: int = RESAMPLES) -> dict:
    """Median over families with a 95 % interval from e3_score.bootstrap, one value per family.

    `values` and `strata` must have one entry per family (the class of that family). The interval
    resamples whole families within each class. When infinite values reach a quantile,
    e3_score.bootstrap interpolates inf - inf and returns NaN for that end; it is kept as returned,
    and `nonfinite` counts the infinite family values so that a reader can see why.
    """
    values, strata = np.asarray(values, np.float64), np.asarray(strata)
    if values.ndim != 1 or values.shape != strata.shape:
        raise ValueError(f"One value and one class per family, got {values.shape} and {strata.shape}")
    with np.errstate(invalid="ignore"):
        low, high = S.bootstrap(values, strata, np.median, resamples, seed)
    return {"median": float(np.median(values)), "low": low, "high": high, "families": int(values.size),
            "per_class": {c: int((strata == c).sum()) for c in dict.fromkeys(strata.tolist())},
            "nonfinite": int(np.isinf(values).sum())}


def verdict(n: dict, j: dict) -> dict:
    """The frozen rule: beats frozen when both medians and both upper ends are below 1."""
    beats = bool(n["median"] < 1 and n["high"] < 1 and j["median"] < 1 and j["high"] < 1)
    level = lambda v: "strong" if v < 0.1 else "useful" if v < 0.5 else "below frozen" if v < 1 else "not below frozen"
    return {"beats_frozen": beats,
            "level_of_median": {"n": level(n["median"]), "j": level(j["median"])},
            "level_of_upper_end": {"n": level(n["high"]), "j": level(j["high"])}}


def describe_values(values: np.ndarray) -> dict:
    """Quartiles over present values (NaN absent), with counts. Infinity stays in the quantiles."""
    values = np.asarray(values, np.float64)
    present = values[~np.isnan(values)]
    if present.size == 0:
        return {"count": 0, "absent": int(values.size)}
    q = np.quantile(present, (0.0, 0.25, 0.5, 0.75, 1.0)) if np.isfinite(present).all() else \
        np.array([np.quantile(np.sort(present), p, method="inverted_cdf") for p in (0.0, 0.25, 0.5, 0.75, 1.0)])
    return {"count": int(present.size), "absent": int(values.size - present.size),
            "nonfinite": int(np.isinf(present).sum()), "min": float(q[0]), "q25": float(q[1]),
            "median": float(np.median(present)), "q75": float(q[3]), "max": float(q[4]),
            "above_1": int((present > 1).sum())}


def ranked(names: Sequence[str], values: np.ndarray, count: int = WORST) -> list[dict]:
    """The `count` largest present values with their names, infinity first, NaN left out."""
    values = np.asarray(values, np.float64)
    order = [i for i in np.argsort(-np.where(np.isnan(values), -np.inf, values), kind="stable")
             if not np.isnan(values[i])]
    return [{"trajectory": names[i], "value": float(values[i])} for i in order[:count]]


# ---- 1 and 2: autonomous propagation from rest

def primary(n_hat: np.ndarray, j_hat: np.ndarray, stack: dict, resolved_min: float, *,
            seed: int = BOOTSTRAP_SEED, resamples: int = RESAMPLES) -> tuple[dict, dict]:
    """Scores of autonomous rollouts against the solver for one split. Returns (summary, arrays)."""
    ids = list(stack["trajectory_ids"])
    families, drives = np.asarray(stack["family"]), np.asarray(stack["drive"])
    cls_of = family_classes(stack["family"], stack["class"])
    scores = S.trajectory_scores(n_hat, j_hat, stack["n"], stack["j"], resolved_min)
    selected = S.selection_score(scores, stack["family"], stack["drive"])
    fam = selected["families"]
    strata = [cls_of[f] for f in fam]
    family_values = {"n": np.array(selected["family_R_n"]), "j": np.array(selected["family_R_j"]),
                     "worse": np.array(selected["family_worse"])}
    medians = {q: interval(family_values[q], strata, seed, resamples) for q in ("n", "j", "worse")}
    nonfinite = ~(scores["n"]["finite"] & scores["j"]["finite"])
    driven = np.isin(drives, S.DRIVEN)
    by_drive, by_class = {}, {}
    for d in S.DRIVEN:
        rows = np.flatnonzero(drives == d)
        if [families[r] for r in rows] != fam:
            raise ValueError(f"Drive {d} does not have exactly one trajectory per family in family order")
        by_drive[d] = {q: describe_values(scores[q]["R"][rows]) | {"interval": interval(
            scores[q]["R"][rows], strata, seed, resamples)} for q in FIELDS}
    for c in dict.fromkeys(strata):
        members = np.array([s == c for s in strata])
        by_class[c] = {q: describe_values(family_values[q][members]) | {"interval": interval(
            family_values[q][members], np.asarray(strata)[members], seed, resamples)} for q in FIELDS}
    zero = drives == "Z"
    reference = {q: S.ratio(stack[q], stack[q], resolved_min) for q in FIELDS}
    summary = {
        "trajectories": len(ids), "families": len(fam),
        "checkpoint_score": selected["score"], "median_R_n": selected["median_R_n"],
        "median_R_j": selected["median_R_j"],
        "interval_R_n": medians["n"], "interval_R_j": medians["j"], "interval_score": medians["worse"],
        "verdict": verdict(medians["n"], medians["j"]),
        "unresolved_driven": {q: int((driven & ~scores[q]["resolved"]).sum()) for q in FIELDS},
        "resolved_Z": {q: int((zero & scores[q]["resolved"]).sum()) for q in FIELDS},
        "trajectory_R": {q: describe_values(scores[q]["R"][driven]) for q in FIELDS},
        "by_drive": by_drive, "by_class": by_class,
        "worst": {q: ranked(ids, np.where(driven, scores[q]["R"], np.nan)) for q in FIELDS},
        "worst_families": {q: ranked(fam, family_values[q]) for q in ("n", "j", "worse")},
        "nonfinite": [ids[i] for i in np.flatnonzero(nonfinite)],
        "nonfinite_count": int(nonfinite.sum()),
        "Z": {q: {"absolute": describe_values(scores[q]["absolute"][zero]),
                  "drift": describe_values(scores[q]["drift"][zero]),
                  "reference_drift": describe_values(reference[q]["drift"][zero])} for q in FIELDS},
    }
    arrays = {"trajectory_ids": np.array(ids), "family": families, "class": np.asarray(stack["class"]),
              "drive": drives, "family_ids": np.array(fam), "family_class": np.array(strata),
              **{f"family_R_{q}": family_values[q] for q in ("n", "j", "worse")},
              **{f"{key}_{q}": scores[q][key] for q in FIELDS
                 for key in ("R", "numerator", "denominator", "absolute", "drift", "finite", "resolved")}}
    return summary, arrays


def pooled(per_seed: list[dict], *, seed: int = BOOTSTRAP_SEED, resamples: int = RESAMPLES) -> tuple[dict, dict]:
    """Seed-pooled family values (mean over seeds of each family's mean) and their medians.

    `per_seed` holds the `arrays` of `primary` for each seed, all on the same split.
    """
    first = per_seed[0]
    for other in per_seed[1:]:
        if not (np.array_equal(other["family_ids"], first["family_ids"])
                and np.array_equal(other["trajectory_ids"], first["trajectory_ids"])):
            raise ValueError("Seeds were evaluated on different families or trajectories")
    strata = first["family_class"]
    values = {q: np.mean([a[f"family_R_{q}"] for a in per_seed], axis=0) for q in ("n", "j", "worse")}
    medians = {q: interval(values[q], strata, seed, resamples) for q in ("n", "j", "worse")}
    drives, families = first["drive"], first["family"]
    by_drive = {}
    for d in S.DRIVEN:
        rows = np.flatnonzero(drives == d)
        by_drive[d] = {q: describe_values(np.mean([a[f"R_{q}"][rows] for a in per_seed], axis=0)) | {
            "interval": interval(np.mean([a[f"R_{q}"][rows] for a in per_seed], axis=0), strata, seed, resamples)}
            for q in FIELDS}
    by_class = {}
    for c in dict.fromkeys(strata.tolist()):
        members = strata == c
        by_class[c] = {q: describe_values(values[q][members]) | {"interval": interval(
            values[q][members], strata[members], seed, resamples)} for q in FIELDS}
    trajectory = {q: np.mean([a[f"R_{q}"] for a in per_seed], axis=0) for q in FIELDS}
    driven = np.isin(drives, S.DRIVEN)
    seed_medians = {q: [float(np.median(a[f"family_R_{q}"])) for a in per_seed] for q in ("n", "j", "worse")}
    summary = {"seeds": len(per_seed), "median_R_n": medians["n"]["median"], "median_R_j": medians["j"]["median"],
               "checkpoint_score": medians["worse"]["median"],
               "interval_R_n": medians["n"], "interval_R_j": medians["j"], "interval_score": medians["worse"],
               "verdict": verdict(medians["n"], medians["j"]),
               "seed_medians": seed_medians,
               "seed_spread": {q: {"min": min(v), "max": max(v)} for q, v in seed_medians.items()},
               "by_drive": by_drive, "by_class": by_class,
               "worst": {q: ranked(list(first["trajectory_ids"]), np.where(driven, trajectory[q], np.nan))
                         for q in FIELDS},
               "worst_families": {q: ranked(list(first["family_ids"]), values[q]) for q in ("n", "j", "worse")},
               "nonfinite_count_per_seed": [int((~(a["finite_n"] & a["finite_j"])).sum()) for a in per_seed]}
    arrays = {"family_ids": first["family_ids"], "family_class": strata,
              **{f"family_R_{q}": values[q] for q in values}, **{f"R_{q}": trajectory[q] for q in FIELDS},
              "trajectory_ids": first["trajectory_ids"], "drive": drives, "family": families}
    return summary, arrays


# ---- 3: local predictions on exact histories

def local_predictions(model: Model, split: T.Split, stack: dict, scales: dict, h_au: float,
                      batch: int = 64) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    """One-step errors on exact histories for the model and the three baselines, per field and phase.

    Returns the summary and the model's one-step forecasts of frames 1 ... K, (T, K, 128) and
    (T, K, 127). One-norm errors are the mean over the phase's interval rows of ||q_hat - q||_1.
    """
    record = T.exact_record(model, split)
    baselines = B.losses(stack["n"], stack["j"], stack["u"], h_au, scales["s_n"], scales["s_j"])
    forecasts = {method: pair for method, pair in B.one_step(stack["n"], stack["j"]).items()}
    parts = [R.exact_history(model, split.n[s:s + batch], split.j[s:s + batch], split.v0[s:s + batch],
                             split.u[s:s + batch]) for s in range(0, split.n.shape[0], batch)]
    forecasts["model"] = (torch.cat([p["n"] for p in parts]).cpu().numpy(),
                          torch.cat([p["j"] for p in parts]).cpu().numpy())
    labels = split.labels
    one_norm = {}
    for method, (n_next, j_next) in forecasts.items():
        entry = {}
        for q, pred in (("n", n_next), ("j", j_next)):
            error = S.one_norm_errors(pred, stack[q][:, 1:])          # (T, K), one row per interval
            entry[q] = {"all": float(error.mean()), **{
                phase: float(error[labels == i].mean()) if (labels == i).any() else float("nan")
                for i, phase in enumerate(S.PHASES)}}
        one_norm[method] = entry
    losses = {"model": {q: record[q] for q in FIELDS}, **{m: baselines[m] for m in B.METHODS}}
    rows = {phase: int((labels == i).sum()) for i, phase in enumerate(S.PHASES)}
    return {"loss": losses, "one_norm": one_norm, "rows_per_phase": rows,
            "model_loss": record["loss"]}, forecasts["model"]


# ---- 4: field change

PREFIX_TOLERANCE = 1e-10   # the dataset's two-route tolerance for n and j (review of Dataset v2)


def field_change(model: Model, stack: dict, split: T.Split, n_prefix: torch.Tensor | None = None,
                 j_prefix: torch.Tensor | None = None, *, null: bool = False,
                 branch: T.Branches | None = None) -> tuple[dict, dict]:
    """Branch test at b = J of every P and D trajectory. The prefix is the solver's unless given.

    The inputs are `run_e003.branch_inputs` unless `branch` is given. The reference under the
    alternative drive must equal the actual reference through frame b (the branch point) within
    PREFIX_TOLERANCE, or the test is refused. Both model branches receive the same prefix states,
    and `e3_rollout.branches` refuses drives that differ before b. With `null`, both branches
    receive the actual drive, so the predicted difference must be zero.
    """
    branch = run_e003.branch_inputs(stack, split) if branch is None else branch
    index = branch.index
    n_src = split.n if n_prefix is None else n_prefix
    j_src = split.j if j_prefix is None else j_prefix
    u_alternative = split.u[index] if null else branch.u_alternative
    out = R.branches(model, n_src[index], j_src[index], split.v0[index], split.u[index], u_alternative,
                     branch.branch_frame, max(BRANCH_STEPS))
    b = branch.branch_frame.cpu().numpy()
    rows = index.cpu().numpy()
    take = lambda states: np.stack([states[t, b[t] + 1: b[t] + 1 + max(BRANCH_STEPS)] for t in range(len(b))])
    ids = [stack["trajectory_ids"][t] for t in rows]
    drives = np.array([stack["drive"][t] for t in rows])
    strata = np.array([stack["class"][t] for t in rows])
    summary: dict = {"trajectories": len(ids), "branch_frames": {"min": int(b.min()), "max": int(b.max())}}
    arrays: dict = {"trajectory_ids": np.array(ids), "drive": drives}
    for q in FIELDS:
        ref = split.n if q == "n" else split.j
        alternative = branch.n_alternative if q == "n" else branch.j_alternative
        ref_actual, ref_alt = take(ref[index].cpu().numpy()), take(alternative.cpu().numpy())
        model_actual, model_alt = out[f"{q}_actual"].cpu().numpy(), out[f"{q}_alternative"].cpu().numpy()
        errors = S.branch_errors(model_actual, model_alt, ref_actual, ref_alt, BRANCH_STEPS)
        prefix = max(float(np.abs(alternative[t, : b[t] + 1].cpu().numpy() - ref[index][t, : b[t] + 1].cpu().numpy()).max())
                     for t in range(len(b)))
        if not prefix <= PREFIX_TOLERANCE:
            raise RuntimeError(f"The alternative reference of {q} differs from the actual one by {prefix:.3g} "
                               f"before or at the branch point")
        summary[q] = {"reference_prefix_max_difference": prefix,
                      "model_difference_max": float(np.abs(model_actual - model_alt).max())}
        if null:
            continue
        for s in BRANCH_STEPS:
            e = errors[s]
            reference_size = np.abs(ref_actual[:, s - 1] - ref_alt[:, s - 1]).sum(axis=-1)
            model_size = np.abs(model_actual[:, s - 1] - model_alt[:, s - 1]).sum(axis=-1)
            arrays[f"error_{q}_{s}"], arrays[f"reference_size_{q}_{s}"] = e, reference_size
            arrays[f"model_size_{q}_{s}"] = model_size
            summary[q][str(s)] = {d: describe_values(e[drives == d]) | {"interval": interval(
                e[drives == d], strata[drives == d])} for d in ("P", "D")}
            summary[q][str(s)]["reference_size"] = {d: describe_values(reference_size[drives == d]) for d in ("P", "D")}
            summary[q][str(s)]["size_ratio"] = {d: describe_values(model_size[drives == d] / reference_size[drives == d])
                                                for d in ("P", "D")}
    return summary, arrays


# ---- 5: stability

def perturbation(n: np.ndarray, j: np.ndarray, x_bohr: np.ndarray, size: float = STABILITY_SIZE
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Smooth perturbations of states n (..., 128) and j (..., 127), each of relative one-norm `size`.

    dn is proportional to n (x - <x>), a dipole of the density itself: smooth, zero-sum (the
    particle number is kept), and nowhere larger than a small fraction of n, so it never makes a
    positive density negative. dj is proportional to sqrt(n_i n_{i+1}) on each link, the shape of
    the current of a uniform boost, also smooth and confined to where the density is.
    """
    n, j = np.asarray(n, np.float64), np.asarray(j, np.float64)
    centre = (n * x_bohr).sum(-1, keepdims=True) / n.sum(-1, keepdims=True)
    dn = n * (x_bohr - centre)
    dn *= size * np.abs(n).sum(-1, keepdims=True) / np.abs(dn).sum(-1, keepdims=True)
    shape = np.sqrt(np.abs(n[..., :-1] * n[..., 1:]))
    dj = shape * (size * np.abs(j).sum(-1, keepdims=True) / shape.sum(-1, keepdims=True))
    return dn, dj


def stability(model: Model, stack: dict, split: T.Split, *, offset: int = STABILITY_OFFSET,
              horizon: int = STABILITY_HORIZON, size: float = STABILITY_SIZE) -> tuple[dict, dict]:
    """Separation of two continuations from the solver's prefix through frame J + offset of P and D.

    Both continue under the actual drive. One starts from the solver's state at m = J + offset, the
    other from that state plus `perturbation`. Separation s_q(i) = ||q'_{m+i} - q_{m+i}||_1 for
    i = 0 ... steps, steps = min(horizon, K - m); the growth per step is (s(steps) / s(0))^(1/steps).
    """
    drives = np.asarray(stack["drive"])
    rows = np.flatnonzero(np.isin(drives, ("P", "D")))
    K = split.u.shape[1]
    start = np.array([int(stack["J"][t]) + offset for t in rows])
    steps = np.minimum(horizon, K - start)
    if (steps < 1).any():
        raise ValueError("A perturbation frame leaves no step to follow")
    x = np.asarray(stack["x"], np.float64)
    separation = {q: np.full((rows.size, horizon + 1), np.nan) for q in FIELDS}
    initial_size = {q: np.empty(rows.size) for q in FIELDS}
    number_change = np.empty(rows.size)
    for m in np.unique(start).tolist():
        members = np.flatnonzero(start == m)
        t = torch.as_tensor(rows[members], device=split.n.device)
        count = int(min(horizon, K - m))
        n_given, j_given = split.n[t, : m + 1], split.j[t, : m + 1]
        dn, dj = perturbation(n_given[:, -1].cpu().numpy(), j_given[:, -1].cpu().numpy(), x, size)
        number_change[members] = np.abs(dn.sum(-1)) / np.abs(n_given[:, -1].cpu().numpy()).sum(-1)
        n_pert, j_pert = n_given.clone(), j_given.clone()
        n_pert[:, -1] += torch.as_tensor(dn, device=n_pert.device)
        j_pert[:, -1] += torch.as_tensor(dj, device=j_pert.device)
        base = R.propagate(model, n_given, j_given, split.v0[t], split.u[t], count)
        moved = R.propagate(model, n_pert, j_pert, split.v0[t], split.u[t], count)
        for q, a, b in (("n", base[0], moved[0]), ("j", base[1], moved[1])):
            gap = S.one_norm_errors(b[:, m:].cpu().numpy(), a[:, m:].cpu().numpy())   # (members, count + 1)
            separation[q][members, : count + 1] = gap
            initial_size[q][members] = gap[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        growth = {q: (separation[q][np.arange(rows.size), steps] / separation[q][:, 0]) ** (1.0 / steps)
                  for q in FIELDS}
        # NaN pads the steps beyond a trajectory's last frame; an infinite separation is kept.
        ratio_max = {q: np.array([np.max(r[~np.isnan(r)]) if (~np.isnan(r)).any() else np.nan
                                  for r in separation[q] / separation[q][:, :1]]) for q in FIELDS}
    ids = [stack["trajectory_ids"][t] for t in rows]
    sub_drives = drives[rows]
    strata = np.asarray(stack["class"])[rows]
    relative = {"n": initial_size["n"] / np.abs(stack["n"][rows, start]).sum(-1),
                "j": initial_size["j"] / np.abs(stack["j"][rows, start]).sum(-1)}
    summary = {"trajectories": int(rows.size), "offset": offset, "horizon": horizon, "size": size,
               "steps": {"min": int(steps.min()), "max": int(steps.max())},
               "initial_relative_size": {q: describe_values(relative[q]) for q in FIELDS},
               "number_change_relative_max": float(number_change.max())}
    for q in FIELDS:
        summary[q] = {"growth_per_step": {d: describe_values(growth[q][sub_drives == d]) | {"interval": interval(
            growth[q][sub_drives == d], strata[sub_drives == d])} for d in ("P", "D")},
            "growth_per_step_all": describe_values(growth[q]),
            "final_over_initial": describe_values(growth[q] ** steps),
            "max_over_initial": describe_values(ratio_max[q]),
            "worst": ranked(ids, growth[q], 5)}
    arrays = {"trajectory_ids": np.array(ids), "drive": sub_drives, "start": start, "steps": steps,
              **{f"separation_{q}": separation[q] for q in FIELDS}, **{f"growth_{q}": growth[q] for q in FIELDS}}
    return summary, arrays


# ---- 6: physical diagnostics

def assert_partition(bulk: np.ndarray, tail: np.ndarray) -> None:
    """Raise unless every grid point is in exactly one of the two masks."""
    bulk, tail = np.asarray(bulk, bool), np.asarray(tail, bool)
    if bulk.shape != tail.shape:
        raise ValueError(f"Masks of shapes {bulk.shape} and {tail.shape} cannot partition one grid")
    both, neither = int((bulk & tail).sum()), int((~bulk & ~tail).sum())
    if both or neither:
        raise ValueError(f"The bulk and tail masks overlap at {both} points and miss {neither}")


def physical_summary(n_hat: np.ndarray, j_hat: np.ndarray, stack: dict, h_au: float, dx_bohr: float,
                     thresholds: dict, labels: np.ndarray) -> tuple[dict, dict]:
    """e3_score.physical for model and solver, the frozen flags, bulk and tails apart."""
    level = thresholds["tail_level"]
    sites, links = S.tail_masks(stack["n"], level)
    assert_partition(~sites, sites)
    assert_partition(~links, links)
    model = S.physical(n_hat, j_hat, stack["n"], h_au, dx_bohr, level)
    ref = S.physical(stack["n"], stack["j"], stack["n"], h_au, dx_bohr, level)
    with np.errstate(divide="ignore", invalid="ignore"):   # a solver residual of exactly 0 gives inf or NaN
        ratio = {part: model[f"continuity_rms_{part}"] / ref[f"continuity_rms_{part}"] for part in ("bulk", "tail")}
    flags = {
        "number_error": model["number_error"] > thresholds["number_error"],
        "negative_mass_bulk": model["negative_mass_bulk"] > thresholds["negative_mass"],
        "negative_mass_tail": model["negative_mass_tail"] > thresholds["negative_mass"],
        "feasibility_bulk": model["feasibility_violations_bulk"] > thresholds["feasibility"],
        "feasibility_tail": model["feasibility_violations_tail"] > thresholds["feasibility"],
        "continuity_bulk": ratio["bulk"] > thresholds["continuity_ratio"],
        "continuity_tail": ratio["tail"] > thresholds["continuity_ratio"],
    }
    # A comparison with NaN (a trajectory without tail sites) is False, so no tail flag fires there;
    # a non-finite prediction has every diagnostic infinite (e3_score.physical), so every flag fires.
    any_flag = np.any(np.stack(list(flags.values())), axis=0)
    ids = list(stack["trajectory_ids"])
    drives = np.asarray(stack["drive"])
    free = np.concatenate([np.zeros((labels.shape[0], 1), bool), labels == S.PHASES.index("free")], axis=1)
    disagree = np.sign(model["central_current"]) != np.sign(ref["central_current"])
    with np.errstate(invalid="ignore", divide="ignore"):
        sign_share = np.where(free.any(1), (disagree & free).sum(1) / free.sum(1), np.nan)
    left_error = np.abs(model["left_population"] - ref["left_population"])[:, 1:].max(axis=1)
    frames = sites.shape[1] - 1
    summary = {
        "tail_level": level,
        "tail_share": {"sites": float(sites[:, 1:].mean()), "links": float(links[:, 1:].mean())},
        "model": {key: describe_values(model[key]) for key in PHYSICAL_KEYS},
        "reference": {key: describe_values(ref[key]) for key in PHYSICAL_KEYS},
        "continuity_ratio": {part: describe_values(ratio[part]) for part in ratio},
        "flags": {key: {"count": int(v.sum()), "by_drive": {d: int(v[drives == d].sum()) for d in ("Z",) + S.DRIVEN},
                        "trajectories": [ids[i] for i in np.flatnonzero(v)]} for key, v in flags.items()},
        "any_flag": int(any_flag.sum()), "trajectories": len(ids), "frames_checked": frames,
        "reference_flags": {"number_error": int((ref["number_error"] > thresholds["number_error"]).sum()),
                            "negative_mass": int(((ref["negative_mass_bulk"] > thresholds["negative_mass"])
                                                  | (ref["negative_mass_tail"] > thresholds["negative_mass"])).sum()),
                            "feasibility": int(((ref["feasibility_violations_bulk"] > 0)
                                                | (ref["feasibility_violations_tail"] > 0)).sum())},
        "central_current_sign_disagreement_free": describe_values(sign_share),
        "left_population_error_max": describe_values(left_error),
    }
    arrays = {**{f"model_{k}": model[k] for k in PHYSICAL_KEYS}, **{f"reference_{k}": ref[k] for k in PHYSICAL_KEYS},
              **{f"flag_{k}": v for k, v in flags.items()}, "sign_share": sign_share, "left_error": left_error}
    return summary, arrays


# ---- 7: learning curves

def curves(run_dir: Path) -> dict:
    """Per-epoch series from a run's history.json, both fields apart. Train rollouts every few epochs."""
    history = json.loads((Path(run_dir) / "history.json").read_text(encoding="utf-8"))
    out: dict = {"epoch": [e["epoch"] for e in history], "learning_rate": [e["learning_rate"] for e in history],
                 "batch_loss": [e.get("batch_loss") for e in history]}
    for split in ("train", "validation"):
        for q in FIELDS:
            out[f"exact_{split}_{q}"] = [e["exact"][split][q]["all"] for e in history]
            out[f"switch_share_{split}_{q}"] = [e["exact"][split][q]["share_switch_intervals"] for e in history]
            for phase in S.PHASES:
                out[f"exact_{split}_{q}_{phase}"] = [e["exact"][split][q][phase] for e in history]
        present = [e for e in history if split in e["rollout"]]
        out[f"rollout_epoch_{split}"] = [e["epoch"] for e in present]
        for key in ("score", "median_R_n", "median_R_j", "nonfinite_trajectories"):
            out[f"rollout_{split}_{key}"] = [e["rollout"][split][key] for e in present]
        for key in ("number_error", "negative_mass_bulk", "negative_mass_tail", "feasibility_violations_bulk",
                    "feasibility_violations_tail", "continuity_rms_bulk", "continuity_rms_tail"):
            out[f"physical_{split}_{key}"] = [e["rollout"][split]["physical"][key]["median"] for e in present]
        for part in ("bulk", "tail"):
            out[f"reference_continuity_{split}_{part}"] = [e["rollout"][split]["reference_continuity_rms"][part]["median"]
                                                           for e in present]
    for q in FIELDS:
        for s in BRANCH_STEPS:
            out[f"branch_{q}_{s}"] = [e["branches"][q][str(s)]["median"] if e.get("branches") else None
                                      for e in history]
    out["baselines"] = history[0].get("baselines")
    return out


def sweep(run_dirs: Sequence[Path]) -> list[dict]:
    """Best checkpoint score of each sweep run, with its rate and the validation score per epoch."""
    out = []
    for run_dir in run_dirs:
        record = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
        history = json.loads((Path(run_dir) / "history.json").read_text(encoding="utf-8"))
        out.append({"run_id": record["run_id"], "learning_rate": record["settings"]["learning_rate"],
                    "seed": record["settings"]["seed"], "best": record["best"],
                    "score": [e["rollout"]["validation"]["score"] for e in history],
                    "epoch": [e["epoch"] for e in history]})
    return out


# ---- one checkpoint

def evaluate_checkpoint(model: Model, data: dict, settings: T.Settings, thresholds: dict, scales: dict,
                        h_au: float, *, train: bool = True, seed: int = BOOTSTRAP_SEED,
                        resamples: int = RESAMPLES) -> tuple[dict, dict]:
    """Every measurement of one checkpoint. Returns (summary, arrays)."""
    stacks, splits = data["stacks"], data["splits"]
    val_stack, val = stacks["validation"], splits["validation"]
    out: dict = {}
    arrays: dict = {}
    started = time.perf_counter()
    record, n_hat, j_hat = T.rollout_record(model, val, settings, h_au)
    out["validation"], arrays["validation"] = primary(n_hat, j_hat, val_stack, settings.resolved_min,
                                                      seed=seed, resamples=resamples)
    out["validation"]["training_record_score"] = record["score"]
    out["physical"], arrays["physical"] = physical_summary(n_hat, j_hat, val_stack, h_au, settings.dx_bohr,
                                                           thresholds, val.labels)
    arrays["states"] = {"n_auto": n_hat, "j_auto": j_hat}
    if train:
        _, n_tr, j_tr = T.rollout_record(model, splits["train"], settings, h_au)
        out["train"], arrays["train"] = primary(n_tr, j_tr, stacks["train"], settings.resolved_min,
                                                seed=seed, resamples=resamples)
        out["physical_train"], _ = physical_summary(n_tr, j_tr, stacks["train"], h_au, settings.dx_bohr,
                                                    thresholds, splits["train"].labels)
        del n_tr, j_tr
    out["local"], (n_exact, j_exact) = local_predictions(model, val, val_stack, scales, h_au)
    arrays["states"] |= {"n_exact": n_exact, "j_exact": j_exact}
    out["field_change"], arrays["field_change"] = field_change(model, val_stack, val)
    device = val.n.device
    out["field_change_autonomous"], arrays["field_change_autonomous"] = field_change(
        model, val_stack, val, torch.as_tensor(n_hat, device=device), torch.as_tensor(j_hat, device=device))
    null, _ = field_change(model, val_stack, val, null=True)
    out["field_change_null"] = {q: null[q]["model_difference_max"] for q in FIELDS}
    out["stability"], arrays["stability"] = stability(model, val_stack, val)
    out["seconds"] = time.perf_counter() - started
    return out, arrays


# ---- output

def plain(value):
    """JSON-safe copy: NumPy numbers become Python ones, non-finite floats the strings inf and nan."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        value = float(value)
        if np.isnan(value):
            return "nan"
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    return value


def write_json(path: Path, value) -> None:
    Path(path).write_text(json.dumps(plain(value), indent=1, allow_nan=False) + "\n", encoding="utf-8")


def flat_arrays(arrays: dict, prefix: str = "") -> dict[str, np.ndarray]:
    out = {}
    for key, value in arrays.items():
        if isinstance(value, dict):
            out |= flat_arrays(value, f"{prefix}{key}.")
        else:
            out[f"{prefix}{key}"] = np.asarray(value)
    return out


def compact(evaluations: dict, pooled_summary: dict, sweep_record: list[dict], record: dict,
            curves_by_run: dict) -> dict:
    """The numbers a report quotes: no per-trajectory arrays, the worst trajectories by name."""
    seeds = {}
    for run_id, checkpoints in evaluations.items():
        entry = {}
        for name, ev in checkpoints.items():
            v, t = ev["validation"], ev.get("train")
            entry[name] = {
                "epoch": ev["checkpoint"]["epoch"],
                "validation": {k: v[k] for k in ("checkpoint_score", "median_R_n", "median_R_j", "interval_R_n",
                                                 "interval_R_j", "interval_score", "verdict", "nonfinite_count",
                                                 "nonfinite", "unresolved_driven", "trajectory_R", "Z")}
                | {"by_drive": {d: {q: {k: v["by_drive"][d][q][k] for k in ("median", "q25", "q75", "max",
                                                                              "above_1", "nonfinite", "interval")}
                                    for q in FIELDS} for d in v["by_drive"]},
                   "by_class": {c: {q: {k: v["by_class"][c][q][k] for k in ("median", "max", "interval")}
                                    for q in FIELDS} for c in v["by_class"]},
                   "worst": v["worst"], "worst_families": v["worst_families"]},
                "train": None if t is None else {k: t[k] for k in ("checkpoint_score", "median_R_n", "median_R_j",
                                                                   "interval_R_n", "interval_R_j", "verdict",
                                                                   "nonfinite_count", "trajectory_R")},
                "local": ev["local"],
                "field_change": strip_trajectories(ev["field_change"]),
                "field_change_autonomous": strip_trajectories(ev["field_change_autonomous"]),
                "field_change_null": ev["field_change_null"],
                "stability": ev["stability"],
                "physical": {k: v2 for k, v2 in ev["physical"].items() if k != "flags"}
                | {"flags": {k: {"count": f["count"], "by_drive": f["by_drive"]} for k, f in ev["physical"]["flags"].items()}},
                "physical_train": None if ev.get("physical_train") is None else
                {k: v2 for k, v2 in ev["physical_train"].items() if k != "flags"}
                | {"flags": {k: {"count": f["count"]} for k, f in ev["physical_train"]["flags"].items()}},
                "matches_training_history": v["matches_training_history"],
            }
            if name != "best":
                # Other checkpoints are for comparison: their primary numbers and flag counts only.
                kept = entry[name]
                entry[name] = {"epoch": kept["epoch"], "train": kept["train"],
                               "matches_training_history": kept["matches_training_history"],
                               "validation": {k: kept["validation"][k] for k in (
                                   "checkpoint_score", "median_R_n", "median_R_j", "interval_R_n", "interval_R_j",
                                   "interval_score", "verdict", "nonfinite_count", "by_drive")},
                               "local": {"loss": {"model": kept["local"]["loss"]["model"]}},
                               "field_change": {q: {s: {d: kept["field_change"][q][s][d]["median"] for d in ("P", "D")}
                                                    for s in map(str, BRANCH_STEPS)} for q in FIELDS},
                               "physical": {"flags": kept["physical"]["flags"], "any_flag": kept["physical"]["any_flag"]}}
        seeds[run_id] = entry
    curve_summary = {}
    for run_id, c in curves_by_run.items():
        last = len(c["epoch"]) - 1
        curve_summary[run_id] = {
            "final_epoch": c["epoch"][last],
            "exact_final": {f"{s}_{q}": c[f"exact_{s}_{q}"][last] for s in ("train", "validation") for q in FIELDS},
            "exact_min": {f"{s}_{q}": min(c[f"exact_{s}_{q}"]) for s in ("train", "validation") for q in FIELDS},
            "rollout_final": {f"{s}_{k}": c[f"rollout_{s}_{k}"][-1] for s in ("train", "validation")
                              for k in ("score", "median_R_n", "median_R_j")},
            "switch_share_final": {f"{s}_{q}": c[f"switch_share_{s}_{q}"][last] for s in ("train", "validation")
                                   for q in FIELDS},
            "switch_share_epoch0": {f"{s}_{q}": c[f"switch_share_{s}_{q}"][0] for s in ("train", "validation")
                                    for q in FIELDS},
        }
    return {"record": record, "pooled": pooled_summary, "seeds": seeds,
            "sweep": [{k: s[k] for k in ("run_id", "learning_rate", "seed", "best")} for s in sweep_record],
            "curves": curve_summary}


def strip_trajectories(summary: dict) -> dict:
    return {k: v for k, v in summary.items() if k != "trajectory_ids"}


def choose_maps(arrays: dict) -> list[dict]:
    """Three representative validation trajectories (one per class, nearest its class median of
    max(R_n, R_j) over driven trajectories) and the three worst by max(R_n, R_j)."""
    worse = np.fmax(arrays["R_n"], arrays["R_j"])
    worse = np.where(~(arrays["finite_n"] & arrays["finite_j"]), np.inf, worse)
    driven = np.isin(arrays["drive"], S.DRIVEN)
    picked = []
    for c in CLASSES:
        rows = np.flatnonzero(driven & (arrays["class"] == c))
        if rows.size == 0:
            continue
        values = worse[rows]
        target = np.median(values)
        best = rows[np.argsort(np.abs(values - target), kind="stable")[0]]
        picked.append({"index": int(best), "role": f"representative {c}"})
    order = [i for i in np.argsort(-np.where(driven, worse, -np.inf), kind="stable") if driven[i]]
    for i in order[:3]:
        picked.append({"index": int(i), "role": "worst"})
    for p in picked:
        i = p["index"]
        p |= {"trajectory": str(arrays["trajectory_ids"][i]), "R_n": float(arrays["R_n"][i]),
              "R_j": float(arrays["R_j"][i])}
    return picked


def git_revision() -> tuple[str, bool]:
    run = lambda *a: subprocess.run(("git", *a), cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--", "."))


def relative(path: Path) -> str:
    """A path as given when relative, else its name only: tracked files hold no absolute path."""
    path = Path(path)
    return str(path) if not path.is_absolute() else path.name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="Run directories of the seeds")
    parser.add_argument("--checkpoints", nargs="+", default=["best", "final"])
    parser.add_argument("--sweep", type=Path, nargs="*", default=[], help="Run directories of the rate sweep")
    parser.add_argument("--out", type=Path, required=True, help="A fresh directory under runs/E003/eval")
    parser.add_argument("--report", type=Path, help="Where the compact metrics.json is also written")
    parser.add_argument("--data-run", type=Path, default=run_e003.DATA_RUN)
    parser.add_argument("--index", type=Path, default=run_e003.INDEX)
    parser.add_argument("--scales", type=Path, default=run_e003.SCALES)
    parser.add_argument("--thresholds", type=Path, default=run_e003.THRESHOLDS)
    parser.add_argument("--family-table", type=Path, help="Another family table, for tests on a synthetic run")
    parser.add_argument("--drive-table", type=Path, help="Another drive table, for tests on a synthetic run")
    parser.add_argument("--family-table-sha256", help="The pinned hash of --family-table")
    parser.add_argument("--no-train", action="store_true", help="Skip the rollouts of the training families")
    parser.add_argument("--bootstrap-seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists. Evaluation directories are written once.")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    started = time.perf_counter()
    tables = {key: value for key, value in (("family_table", args.family_table), ("drive_table", args.drive_table),
                                            ("family_table_sha256", args.family_table_sha256)) if value is not None}
    loaded = run_e003.load(args.device, args.data_run, args.index, tables)
    h, stacks = loaded["h"], loaded["stacks"]
    scales = run_e003.read_scales(args.scales, loaded["source"])
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    threshold_hash = sha256(args.thresholds)
    settings = replace(T.Settings(), resolved_min=thresholds["resolved_min"], tail_level=thresholds["tail_level"])
    splits = {name: run_e003.split_from(stacks[name], scales, h, args.device) for name in ("train", "validation")}
    data = {"stacks": stacks, "splits": splits}

    revision, dirty = git_revision()
    args.out.mkdir(parents=True)
    evaluations, primaries, runs = {}, [], []
    for run_dir in args.runs:
        run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if run["thresholds_sha256"] != threshold_hash:
            raise RuntimeError(f"{run_dir} was trained with other thresholds than {args.thresholds}")
        if run["scales"] != scales:
            raise RuntimeError(f"{run_dir} was trained with other scales")
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        runs.append({"run_id": run["run_id"], "source_revision": run["source_revision"], "dirty": run["dirty"],
                     "seed": run["settings"]["seed"], "learning_rate": run["settings"]["learning_rate"],
                     "best": run["best"], "data_run": run["data_run"]})
        evaluations[run["run_id"]] = {}
        for name in args.checkpoints:
            path = run_dir / "checkpoints" / f"{name}.pt"
            model, meta = load_model(path, scales, h, args.device)
            log.info("Evaluating %s %s (epoch %d)", run["run_id"], name, meta["epoch"])
            summary, arrays = evaluate_checkpoint(model, data, settings, thresholds, scales, h,
                                                  train=not args.no_train, seed=args.bootstrap_seed,
                                                  resamples=args.resamples)
            summary["checkpoint"] = meta | {"name": name, "sha256": sha256(path)}
            # The training loop scored this checkpoint's weights at its epoch; the two must agree.
            logged = history[meta["epoch"]]["rollout"]["validation"]["score"]
            summary["validation"]["training_history_score"] = logged
            summary["validation"]["matches_training_history"] = summary["validation"]["checkpoint_score"] == logged
            if name == "best":
                if meta["epoch"] != run["best"]["epoch"]:
                    raise RuntimeError(f"{path} holds epoch {meta['epoch']}, the run's best is {run['best']['epoch']}")
                primaries.append(arrays["validation"])
            evaluations[run["run_id"]][name] = summary
            states = arrays.pop("states") if name == "best" else None
            arrays.pop("states", None)
            np.savez(args.out / f"{run['run_id']}.{name}.npz", **flat_arrays(arrays))
            if states is not None:
                np.savez(args.out / f"{run['run_id']}.{name}.states.npz", **states)
            write_json(args.out / f"{run['run_id']}.{name}.json", summary)
            log.info("%s %s: score %.4g, R_n %.4g [%.4g, %.4g], R_j %.4g [%.4g, %.4g], %.1f s", run["run_id"], name,
                     summary["validation"]["checkpoint_score"], summary["validation"]["median_R_n"],
                     summary["validation"]["interval_R_n"]["low"], summary["validation"]["interval_R_n"]["high"],
                     summary["validation"]["median_R_j"], summary["validation"]["interval_R_j"]["low"],
                     summary["validation"]["interval_R_j"]["high"], summary["seconds"])
            del model

    pooled_summary, pooled_arrays = pooled(primaries, seed=args.bootstrap_seed, resamples=args.resamples) \
        if primaries else ({}, {})
    if pooled_arrays:
        np.savez(args.out / "pooled.npz", **pooled_arrays)
    if primaries:
        # The space-time maps come from the seed whose best checkpoint has the median score of the seeds.
        scores = [evaluations[r["run_id"]]["best"]["validation"]["checkpoint_score"] for r in runs]
        middle = int(np.argsort(scores, kind="stable")[len(scores) // 2])
        chosen = runs[middle]["run_id"]
        picks = choose_maps(primaries[middle])
        states = np.load(args.out / f"{chosen}.best.states.npz")
        index = [p["index"] for p in picks]
        val = stacks["validation"]
        np.savez(args.out / "maps.npz", run_id=np.array(chosen), trajectory=np.array([p["trajectory"] for p in picks]),
                 role=np.array([p["role"] for p in picks]), R_n=np.array([p["R_n"] for p in picks]),
                 R_j=np.array([p["R_j"] for p in picks]), x=val["x"], t=val["t"],
                 A=val["A"][index], J=val["J"][index], drive=np.array([val["drive"][i] for i in index]),
                 n_ref=val["n"][index], j_ref=val["j"][index], n_auto=states["n_auto"][index],
                 j_auto=states["j_auto"][index], n_exact=states["n_exact"][index], j_exact=states["j_exact"][index])
        pooled_summary["maps"] = {"run_id": chosen, "picked": picks}
    curves_by_run = {r.name: curves(r) for r in list(args.runs) + [s for s in args.sweep if s not in args.runs]}
    sweep_record = sweep(args.sweep)
    write_json(args.out / "curves.json", curves_by_run)
    write_json(args.out / "sweep.json", sweep_record)
    record = {
        "experiment": "E003", "eval_id": args.out.name, "source_revision": revision, "dirty": dirty,
        "command": " ".join(["python", "experiments/E003/e3_eval.py", *[relative(Path(a)) if os.path.isabs(a) else a
                                                                         for a in (argv if argv is not None else sys.argv[1:])]]),
        "runs": runs, "checkpoints": args.checkpoints, "data_run": loaded["verified"].get("run_id", args.data_run.name),
        "index_sha256": sha256(args.index), "scales_sha256": sha256(args.scales), "thresholds_sha256": threshold_hash,
        "thresholds": {k: thresholds[k] for k in ("resolved_min", "tail_level", "number_error", "negative_mass",
                                                  "continuity_ratio", "feasibility")},
        "split": "validation, and train where stated; the test split is sealed and never opened",
        "test_archives_opened": 0, "bootstrap": {"seed": args.bootstrap_seed, "resamples": args.resamples,
                                                 "level": 0.95, "strata": "well class", "statistic": "median"},
        "branch_steps": list(BRANCH_STEPS),
        "stability": {"offset": STABILITY_OFFSET, "horizon": STABILITY_HORIZON, "size": STABILITY_SIZE,
                      "perturbation": "dn ~ n (x - <x>), dj ~ sqrt(n_i n_i+1), each of relative one-norm size"},
        "precision": {"network": "float32", "states_and_metrics": "float64", "tf32": False,
                      "deterministic_algorithms": True},
        "threads": {"torch": torch.get_num_threads(), "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
                    "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")},
        "device": str(args.device), "gpu": torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") else None,
        "packages": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version()},
        "wall_s": time.perf_counter() - started,
    }
    write_json(args.out / "record.json", record)
    write_json(args.out / "evaluation.json", {"record": record, "pooled": pooled_summary, "seeds": evaluations})
    metrics = compact(evaluations, pooled_summary, sweep_record, record, curves_by_run)
    write_json(args.out / "metrics.json", metrics)
    if args.report is not None:
        args.report.mkdir(parents=True, exist_ok=True)
        write_json(args.report / "metrics.json", metrics)
    log.info("Evaluation %s written in %.0f s", args.out, record["wall_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
