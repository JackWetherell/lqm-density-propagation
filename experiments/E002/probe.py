"""The current probe of E002b: what a linear readout recovers of the link current, layer by layer.

Section 6 of brief.md asks whether a single patch reveals the direction and magnitude of the
current. This module builds the fixed examples, reads the tokens of a checkpoint at nine points
of the network, fits one linear ridge readout per point and scores it on held-out families. It
decides nothing about model selection and it never trains the network.

    python experiments/E002/probe.py --save-families probe-families.json
    python experiments/E002/probe.py --checkpoint <run>/checkpoints/initial.pt --out <new file>

Protocol, as this module takes the brief's proposal
---------------------------------------------------
Families    `probe_families`: per well class, the first 12 training and the first 4 validation
            family IDs in sorted order. 36 training and 12 validation families.
Examples    All six driven trajectories of each family, starts k = 8, 24, ..., 632 (40 starts),
            exact solver histories y[k-7 ... k] assembled by `loss.gather`, the trainer's own
            window function. Each window gives 16 rows, one per patch. The examples depend on
            the families and on nothing else, so they are the same for every checkpoint.
Label       For patch p (points 8p ... 8p+7 of the crop) at frame k: the seven internal link
            currents `j_link[k, 8p : 8p+7]`, and separately the current across the right patch
            boundary `j_link[k, 8p+7]` for p = 0 ... 14. The last patch has no right boundary
            inside the crop. `j_link` is a label only: nothing here hands it to the network.
Features    The token of the patch at `measurement_points`: the input embedding and the
            residual stream after attention and after the MLP of each block. Read twice: on the
            newest history row (frame k) and on the oldest row (frame k-7, the row that supplies
            the forecast used in rollout). The label is the current at frame k in both.
Controls    `raw_newest_token`: the 28 values of the patch's newest input token as the model
            sees them. `raw_history`: the patch's eight input tokens, 8 x 28 values, oldest
            first. Every readout is also fitted on shuffled labels: the training label rows
            permuted with a fixed seed, scored on the true validation labels. The network with
            random weights is the same `run` on `initial.pt`.
Readout     Per feature set and per target, with z the standardised features of a row:

                minimise over W, b   (1 / N) sum_rows (y - b - W z)^2  +  0.001 * sum(W^2)

            for each link separately. N is the number of training rows of the fit, so the
            penalty is 0.001 per unit of mean squared error and not per unit of summed squared
            error. The intercept b is free. Solved in closed form in float64:
            W = (Z'Z / N + 0.001 I)^-1 Z'(Y - mean Y) / N. Features are standardised with the
            mean and the population standard deviation of the training rows of the fit. A
            feature that takes one value on every training row is dropped (weight zero). One
            readout is shared by all patch positions. The boundary link is its own fit on the
            rows of patches 0 ... 14, standardised on those rows.
Scores      On validation rows only. RMSE in a.u.^-1 over rows and links. R^2 is
            1 - SS_res / SS_tot summed over the links of the target, with SS_tot taken about
            the mean of the scored validation rows, link by link. It may be negative. Where
            every scored label is one value R^2 is undefined and reported as None. Given for
            all classes and by well class, for all patches and for the well region.
Well region Patches whose centre lies within 4 bohr (inclusive, tolerance 1e-9 bohr) of the
            centre of the wells, taken as the depth-weighted centroid of the static potential
            on the crop, sum(x * -v0) / sum(-v0). For the boundary link the patch on the left
            of the boundary decides.
Uncertainty Bootstrap over validation families: 200 resamples with a fixed seed, families
            drawn with replacement from those of the group, every row of a drawn family kept.
            The 5th and 95th percentiles of R^2 and RMSE are reported. The draws depend only on
            the seed and the number of families in the group, so they are the same at every
            layer and for every checkpoint.

Precision: the network runs in the precision of its checkpoint (float32) and the features are
kept as float32. Labels, standardisation, the ridge solve and the scores are float64.

Hartree atomic units: currents in a.u.^-1, positions in bohr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import scipy
import scipy.linalg
import torch

import data
import loss as losses
from model import Config, Model

import schema  # noqa: E402  (experiments/E001, put on the path by `data`)

log = logging.getLogger("e002.probe")

RECORD_VERSION = "lqm-e002b-probe-1"

CLASSES = ("single", "symmetric", "asymmetric")
TRAIN_PER_CLASS = 12
VALIDATION_PER_CLASS = 4
DRIVEN = tuple(drive for drive in data.DRIVES if drive != "Z")
STARTS = tuple(range(8, losses.LAST_SINGLE_START + 1, 16))      # 8, 24, ..., 632
PENALTY = 1e-3
WELL_RADIUS_BOHR = 4.0
WELL_TOLERANCE_BOHR = 1e-9
BOOTSTRAP_RESAMPLES = 200
BOOTSTRAP_SEED = 20261219
PERCENTILES = (5.0, 95.0)
SHUFFLE_SEED = 20261218
TIME_ROWS = ("newest", "oldest")
CONTROLS = ("raw_newest_token", "raw_history")
REGIONS = ("all_patches", "well_region")
TARGETS = ("internal", "boundary")
BATCH_WINDOWS = 64


# ---- the fixed families and examples

def probe_families(source, *, train_per_class: int = TRAIN_PER_CLASS,
                   validation_per_class: int = VALIDATION_PER_CLASS) -> dict:
    """Return the fixed families of the probe, to be saved before any fit.

    Per well class, the first `train_per_class` training and the first `validation_per_class`
    validation family IDs in sorted order. Only the two allowed splits are asked for, and only
    the documents of the source are read. A class with too few families raises.
    """
    chosen: dict[str, dict[str, list[str]]] = {}
    for split, count in ((data.TRAIN, train_per_class), (data.VALIDATION, validation_per_class)):
        by_class: dict[str, list[str]] = {cls: [] for cls in CLASSES}
        for family_id in sorted(source.family_ids(split)):
            cls = source.family(family_id)["class"]
            if cls not in by_class:
                raise ValueError(f"Family {family_id} has the class {cls!r}, expected one of {CLASSES}")
            by_class[cls].append(family_id)
        for cls, ids in by_class.items():
            if len(ids) < count:
                raise ValueError(f"The {split} split has {len(ids)} {cls} families, the probe "
                                 f"needs {count}")
            by_class[cls] = ids[:count]
        chosen[split] = by_class
    return {"record_version": RECORD_VERSION, "run_id": source.run_id,
            "rule": "per class, the first family IDs in sorted order",
            "per_class": {data.TRAIN: train_per_class, data.VALIDATION: validation_per_class},
            "drives": list(DRIVEN), "starts": list(STARTS),
            data.TRAIN: chosen[data.TRAIN], data.VALIDATION: chosen[data.VALIDATION]}


def families_sha256(families: Mapping) -> str:
    """Return the SHA-256 of the family list in a canonical JSON form."""
    text = json.dumps(families, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Rows(NamedTuple):
    """What is known of each probe row. N rows, ordered by window and then by patch.

    train     (N,) bool    a row of a training family. Every other row is a validation row
    family    (N,) int64   index of the row's family in `Examples.family_ids`
    cls       (N,) int64   index of the family's class in `CLASSES`
    patch     (N,) int64   patch index, 0 on the left
    well      (N,) bool    the patch centre lies in the well region of its family
    internal  (N, 7)       j_link[k, 8p : 8p+7], a.u.^-1, float64
    boundary  (N,)         j_link[k, 8p+7], a.u.^-1, float64. NaN on the last patch
    """

    train: np.ndarray
    family: np.ndarray
    cls: np.ndarray
    patch: np.ndarray
    well: np.ndarray
    internal: np.ndarray
    boundary: np.ndarray


class Examples(NamedTuple):
    """The fixed inputs of the probe, the same for every checkpoint.

    y, u, v0     the trajectories as the trainer holds them: (T, 641, 128), (T, 640, 128) and
                 (T, 128), float32, cast from the stored float64
    x_bohr       (128,) float64, the crop
    trajectory   (W,) int64 and `k` (W,) int64: the trajectory and the start of each window
    rows         the W * 16 rows, see `Rows`
    family_ids   the families, training first, and `trajectory_ids` the T trajectories
    """

    y: torch.Tensor
    u: torch.Tensor
    v0: torch.Tensor
    x_bohr: np.ndarray
    trajectory: np.ndarray
    k: np.ndarray
    rows: Rows
    family_ids: list[str]
    trajectory_ids: list[str]


def patch_labels(j_link: np.ndarray, patch: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Split the link currents of the crop into the labels of each patch.

    `j_link` is (..., P * patch - 1): link i joins point i and point i + 1 of the crop.
    Returns `internal` (..., P, patch - 1), the links between the points of each patch, and
    `boundary` (..., P - 1), the link between patch p and patch p + 1. Every link appears in
    exactly one of the two, once.
    """
    j_link = np.asarray(j_link, dtype=np.float64)
    n_links = j_link.shape[-1]
    if patch < 2 or (n_links + 1) % patch:
        raise ValueError(f"{n_links} links are not the links of whole patches of {patch} points")
    patches = (n_links + 1) // patch
    padded = np.concatenate([j_link, np.full(j_link.shape[:-1] + (1,), np.nan)], axis=-1)
    by_patch = padded.reshape(j_link.shape[:-1] + (patches, patch))
    return by_patch[..., : patch - 1].copy(), by_patch[..., : patches - 1, patch - 1].copy()


def well_centre_bohr(x_bohr: np.ndarray, v0: np.ndarray) -> float:
    """Return the depth-weighted centroid of the wells, sum(x * -v0) / sum(-v0), in bohr.

    For one Gaussian well this is its centre. For two it lies between them, nearer the well
    with the larger depth times width. The potential must be attractive everywhere, as a sum of
    Gaussian wells is: a positive value raises, because the weight would be negative.
    """
    x_bohr, depth = np.asarray(x_bohr, dtype=np.float64), -np.asarray(v0, dtype=np.float64)
    if x_bohr.shape != depth.shape or not np.isfinite(depth).all():
        raise ValueError("x and v0 must be finite arrays of one shape")
    if (depth < 0).any() or not depth.sum() > 0:
        raise ValueError("The well centre needs a potential that is nowhere positive and not zero")
    return float((x_bohr * depth).sum() / depth.sum())


def well_region(x_bohr: np.ndarray, v0: np.ndarray, patch: int = 8,
                radius_bohr: float = WELL_RADIUS_BOHR) -> np.ndarray:
    """Return which patches have their centre within `radius_bohr` of the well centre, (P,) bool."""
    centres = np.asarray(x_bohr, dtype=np.float64).reshape(-1, patch).mean(axis=1)
    distance = np.abs(centres - well_centre_bohr(x_bohr, v0))
    return distance <= radius_bohr + WELL_TOLERANCE_BOHR


def check_families(source, families: Mapping) -> list[tuple[str, str, str]]:
    """Return (split, class, family ID) of every probe family, after holding each to the source.

    A family of the sealed split raises `data.Sealed` here, before any archive is opened. A
    family listed under another split or class than the source gives it raises ValueError.
    """
    listed = []
    for split in (data.TRAIN, data.VALIDATION):
        for cls in CLASSES:
            for family_id in families[split].get(cls, []):
                known = source.family(family_id)          # raises Sealed for a test family
                if known["split"] != split or known["class"] != cls:
                    raise ValueError(f"Family {family_id} is listed as {split}, {cls} and is "
                                     f"{known['split']}, {known['class']} in the source")
                listed.append((split, cls, family_id))
    ids = [family_id for _, _, family_id in listed]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("The family list is empty or names a family twice")
    return listed


def load_examples(source, families: Mapping, *, starts: Sequence[int] = STARTS) -> Examples:
    """Load the driven trajectories of the probe families and lay out the rows.

    Windows are ordered by family (training first, then by class and ID), by trajectory ID and
    by start. Reads through `source.load`, which checks every archive against the index.
    """
    listed = check_families(source, families)
    y, u, v0, trajectory_ids = [], [], [], []
    trajectory, starts_of, parts = [], [], {name: [] for name in Rows._fields}
    x_bohr = None
    starts = np.asarray(starts, dtype=np.int64)
    for family_index, (split, cls, family_id) in enumerate(listed):
        for trajectory_id in source.family(family_id)["trajectory_ids"]:
            if schema.parse_trajectory_id(trajectory_id)[3] not in DRIVEN:
                continue
            one = source.load(trajectory_id)
            if one["split"] != split or one["class"] != cls or one["family_id"] != family_id:
                raise ValueError(f"{trajectory_id} is not of {split}, {cls}, {family_id}")
            if x_bohr is None:
                x_bohr = one["x"]
            elif not np.array_equal(x_bohr, one["x"]):
                raise ValueError(f"{trajectory_id} is stored on another grid")
            internal, boundary = patch_labels(one["j_link"][starts])        # (S, P, 7), (S, P-1)
            patches = internal.shape[1]
            last = np.full((starts.size, 1), np.nan)
            in_well = well_region(one["x"], one["v0"], one["x"].size // patches)
            n_rows = starts.size * patches
            parts["train"].append(np.full(n_rows, split == data.TRAIN))
            parts["family"].append(np.full(n_rows, family_index, dtype=np.int64))
            parts["cls"].append(np.full(n_rows, CLASSES.index(cls), dtype=np.int64))
            parts["patch"].append(np.tile(np.arange(patches, dtype=np.int64), starts.size))
            parts["well"].append(np.tile(in_well, starts.size))
            parts["internal"].append(internal.reshape(n_rows, -1))
            parts["boundary"].append(np.concatenate([boundary, last], axis=1).reshape(n_rows))
            trajectory.append(np.full(starts.size, len(trajectory_ids), dtype=np.int64))
            starts_of.append(starts)
            trajectory_ids.append(trajectory_id)
            y.append(torch.as_tensor(one["y"], dtype=torch.float32))
            u.append(torch.as_tensor(one["u"], dtype=torch.float32))
            v0.append(torch.as_tensor(one["v0"], dtype=torch.float32))
    rows = Rows(**{name: np.concatenate(values) for name, values in parts.items()})
    log.info("Probe examples: %d trajectories of %d families, %d rows", len(trajectory_ids),
             len(listed), rows.train.size)
    return Examples(torch.stack(y), torch.stack(u), torch.stack(v0), x_bohr,
                    np.concatenate(trajectory), np.concatenate(starts_of), rows,
                    [family_id for _, _, family_id in listed], trajectory_ids)


# ---- features

def measurement_points(config: Config) -> tuple[str, ...]:
    """Return the capture keys of the measurement points: the embedding, then two per block."""
    return ("embed",) + tuple(f"block{index}.{stage}" for index in range(config.blocks)
                              for stage in ("after_attention", "after_mlp"))


def extract(model: Model, examples: Examples, *, device: str | torch.device = "cpu",
            batch_windows: int = BATCH_WINDOWS) -> tuple[dict[tuple[str, str], np.ndarray], float]:
    """Return the features of every probe row and how far capturing moved the forecasts.

    The features are float32 arrays of shape (rows, F) under the keys (point, time row) for
    every measurement point and both time rows, and (control, "input") for the two controls.
    The second value is the largest absolute difference, in scaled units, between the forecasts
    of the model called with and without capture, over every window.
    """
    c = model.config
    points = measurement_points(c)
    n_windows = examples.k.size
    n_rows = n_windows * c.patches
    features = {(point, row): np.empty((n_rows, c.width), dtype=np.float32)
                for point in points for row in TIME_ROWS}
    features[("raw_newest_token", "input")] = np.empty((n_rows, c.token_values), dtype=np.float32)
    features[("raw_history", "input")] = np.empty((n_rows, c.history * c.token_values),
                                                  dtype=np.float32)
    difference = 0.0
    model.eval()
    with torch.no_grad():
        for first in range(0, n_windows, batch_windows):
            part = slice(first, min(first + batch_windows, n_windows))
            window = losses.gather(examples.y, examples.u, examples.v0,
                                   torch.as_tensor(examples.trajectory[part]),
                                   torch.as_tensor(examples.k[part]))
            call = tuple(value.to(device) for value in (
                window.y_hist, window.u_hist, window.v0, window.u_future[:, : c.history - 1]))
            capture: dict[str, torch.Tensor] = {}
            captured = model(*call, capture)
            difference = max(difference, float((captured - model(*call)).abs().max()))
            batch = captured.shape[0]
            out = slice(first * c.patches, (first + batch) * c.patches)

            def by_frame(name: str) -> torch.Tensor:            # (B, frame, patch, values)
                return capture[name].view(batch, c.history, c.patches, -1)

            for point in points:
                stream = by_frame(point)
                features[(point, "newest")][out] = stream[:, -1].reshape(-1, c.width).cpu().numpy()
                features[(point, "oldest")][out] = stream[:, 0].reshape(-1, c.width).cpu().numpy()
            tokens = by_frame("tokens")
            features[("raw_newest_token", "input")][out] = (
                tokens[:, -1].reshape(-1, c.token_values).cpu().numpy())
            features[("raw_history", "input")][out] = (
                tokens.transpose(1, 2).reshape(batch * c.patches, -1).cpu().numpy())
    for key, values in features.items():
        if not np.isfinite(values).all():
            raise ValueError(f"The features at {key} hold a value that is not finite")
    return features, difference


# ---- the readout

class Readout(NamedTuple):
    """A fitted readout: y = intercept + ((x - mean) / scale) @ weights on the kept features.

    mean, scale (F,) of the training rows. kept (F,) bool, False for a feature that is constant
    on the training rows. weights (F, L) for standardised features, zero where not kept.
    intercept (L,).
    """

    mean: np.ndarray
    scale: np.ndarray
    kept: np.ndarray
    weights: np.ndarray
    intercept: np.ndarray


def fit_ridge(x_train: np.ndarray, y_train: np.ndarray, penalty: float = PENALTY) -> Readout:
    """Fit the ridge readout of the module docstring on training rows, in closed form.

    `x_train` is (N, F) and `y_train` (N, L). Each of the L columns is its own problem,
    (1 / N) sum (y - b - W z)^2 + penalty * sum(W^2), sharing one factorisation.
    """
    y = np.asarray(y_train, dtype=np.float64)
    x = np.asarray(x_train, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x):
        raise ValueError(f"Need x (N, F) and y (N, L) with N > 0, got {x.shape} and {y.shape}")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("The training rows hold a value that is not finite")
    n_rows = len(x)
    kept = x.max(axis=0) > x.min(axis=0)             # exact: a constant feature has max == min
    mean = x.mean(axis=0)
    z = x[:, kept] - mean[kept]
    scale = np.ones(x.shape[1])
    scale[kept] = np.sqrt(np.mean(z * z, axis=0))
    z /= scale[kept]
    intercept = y.mean(axis=0)
    weights = np.zeros((x.shape[1], y.shape[1]))
    if kept.any():
        gram = z.T @ z / n_rows
        gram[np.diag_indices_from(gram)] += penalty
        weights[kept] = scipy.linalg.cho_solve(scipy.linalg.cho_factor(gram),
                                               z.T @ (y - intercept) / n_rows)
    return Readout(mean, scale, kept, weights, intercept)


def predict(readout: Readout, x: np.ndarray) -> np.ndarray:
    """Return the readout's prediction for rows `x` (N, F), shape (N, L), float64."""
    z = (np.asarray(x, dtype=np.float64) - readout.mean) / readout.scale
    return readout.intercept + z[:, readout.kept] @ readout.weights[readout.kept]


# ---- scores

class _Sums(NamedTuple):
    """Per validation family: what a score of any set of families is made of. G families, L links.

    n (G,) rows. d (G, L) and dd (G, L): sums of (y - reference) and of its square. res (G, L):
    sums of squared errors. lo, hi (G, L): the smallest and largest label, +inf and -inf where
    the family has no row.
    """

    n: np.ndarray
    d: np.ndarray
    dd: np.ndarray
    res: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


def _family_sums(y: np.ndarray, predicted: np.ndarray, family: np.ndarray, n_families: int) -> _Sums:
    n_links = y.shape[1]
    sums = _Sums(np.zeros(n_families), *(np.zeros((n_families, n_links)) for _ in range(3)),
                 np.full((n_families, n_links), np.inf), np.full((n_families, n_links), -np.inf))
    if not len(y):
        return sums
    reference = y.mean(axis=0)     # only to keep the sums small: it cancels in SS_tot
    for index in np.unique(family):
        rows = family == index
        shifted = y[rows] - reference
        sums.n[index] = rows.sum()
        sums.d[index], sums.dd[index] = shifted.sum(axis=0), (shifted * shifted).sum(axis=0)
        sums.res[index] = ((predicted[rows] - y[rows]) ** 2).sum(axis=0)
        sums.lo[index], sums.hi[index] = y[rows].min(axis=0), y[rows].max(axis=0)
    return sums


def _scores(sums: _Sums, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score R resamples. `counts` is (R, G): how often each family is drawn.

    Returns R^2 over the links together (R,), RMSE (R,) and R^2 link by link (R, L), with NaN
    where a score is undefined: no row, or labels of one value only.
    """
    counts = np.asarray(counts, dtype=np.float64)
    n = counts @ sums.n
    drawn = counts[:, :, None] > 0
    varies = (np.where(drawn, sums.hi, -np.inf).max(axis=1)
              > np.where(drawn, sums.lo, np.inf).min(axis=1))                  # (R, L), exact
    with np.errstate(invalid="ignore", divide="ignore"):
        d, res = counts @ sums.d, counts @ sums.res
        total = np.where(varies, counts @ sums.dd - d * d / n[:, None], 0.0)
        by_link = np.where(varies, 1.0 - res / total, np.nan)
        together = np.where(varies.any(axis=1), 1.0 - res.sum(axis=1) / total.sum(axis=1), np.nan)
        rmse = np.where(n > 0, np.sqrt(res.sum(axis=1) / (n * res.shape[1])), np.nan)
    return together, rmse, by_link


def bootstrap_counts(n_members: int, group: int, *, resamples: int = BOOTSTRAP_RESAMPLES,
                     seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Return how often each of `n_members` families is drawn in each resample, (R, n_members).

    Each resample draws `n_members` families with replacement. The generator is seeded with
    (`seed`, `group`), so a group's draws do not depend on anything that was scored before it.
    """
    generator = np.random.default_rng([seed, group])
    drawn = generator.integers(0, n_members, size=(resamples, n_members))
    return np.stack([np.bincount(row, minlength=n_members) for row in drawn])


def _number(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def score(y: np.ndarray, predicted: np.ndarray, family: np.ndarray, cls: np.ndarray,
          well: np.ndarray) -> dict:
    """Score held-out predictions by well class and region, with a bootstrap over families.

    `y` and `predicted` are (N, L); `family`, `cls` and `well` are (N,). Returns
    {class or "all": {region: {...}}} with R^2, RMSE, their percentiles over the resamples, the
    R^2 of each link and the counts of rows and families. An undefined number is None.
    """
    n_families = int(family.max()) + 1 if len(family) else 0
    class_of = np.full(n_families, -1)
    class_of[family] = cls
    out: dict[str, dict] = {}
    for region in REGIONS:
        rows = well if region == "well_region" else np.ones(len(y), dtype=bool)
        sums = _family_sums(y[rows], predicted[rows], family[rows], n_families)
        for group, name in enumerate(("all",) + CLASSES):
            members = np.flatnonzero(class_of >= 0 if name == "all" else class_of == group - 1)
            entry = {"r2": None, "rmse": None, "r2_p05": None, "r2_p95": None, "rmse_p05": None,
                     "rmse_p95": None, "r2_by_link": [None] * y.shape[1], "r2_resamples_defined": 0,
                     "rows": int(sums.n[members].sum()), "families": int(members.size)}
            if members.size:
                counts = np.zeros((1 + BOOTSTRAP_RESAMPLES, n_families))
                counts[0, members] = 1.0                                     # the point estimate
                counts[1:, members] = bootstrap_counts(members.size, group)
                together, rmse, by_link = _scores(sums, counts)
                entry["r2"], entry["rmse"] = _number(together[0]), _number(rmse[0])
                entry["r2_by_link"] = [_number(value) for value in by_link[0]]
                defined = together[1:][np.isfinite(together[1:])]
                entry["r2_resamples_defined"] = int(defined.size)
                if defined.size:
                    entry["r2_p05"], entry["r2_p95"] = (float(value) for value
                                                        in np.percentile(defined, PERCENTILES))
                if np.isfinite(rmse[1:]).all():
                    entry["rmse_p05"], entry["rmse_p95"] = (float(value) for value
                                                            in np.percentile(rmse[1:], PERCENTILES))
            out.setdefault(name, {})[region] = entry
    return out


def shuffled(y_train: np.ndarray, seed: int = SHUFFLE_SEED) -> np.ndarray:
    """Return the training label rows in a fixed random order. A row stays whole."""
    return y_train[np.random.default_rng(seed).permutation(len(y_train))]


def probe(x: np.ndarray, y: np.ndarray, rows: Rows, use: np.ndarray | None = None
          ) -> tuple[dict, Readout]:
    """Fit one readout on the training rows and score it on the validation rows.

    `x` is (N, F) and `y` (N, L) for the N rows of `rows`. `use` selects the rows that take
    part, all of them by default. Only training rows reach the fit: its standardisation and its
    coefficients cannot depend on a validation row. The shuffled-label control is fitted on the
    same features with the training label rows permuted and scored on the true validation
    labels. Returns the scores and the readout of the true labels.
    """
    use = np.ones(len(x), dtype=bool) if use is None else np.asarray(use, dtype=bool)
    fit_rows, held_out = use & rows.train, use & ~rows.train
    if not fit_rows.any() or not held_out.any():
        raise ValueError("A probe needs training rows to fit and validation rows to score")
    y_train = np.asarray(y[fit_rows], dtype=np.float64)
    y_held = np.asarray(y[held_out], dtype=np.float64)
    n_links = y_train.shape[1]
    both = fit_ridge(x[fit_rows], np.concatenate([y_train, shuffled(y_train)], axis=1))
    readout = both._replace(weights=both.weights[:, :n_links], intercept=both.intercept[:n_links])
    predicted = predict(both, x[held_out])
    in_sample = predict(readout, x[fit_rows])
    one_family = np.zeros(len(y_train), dtype=np.int64)
    train_r2, train_rmse, _ = _scores(_family_sums(y_train, in_sample, one_family, 1), np.ones((1, 1)))
    groups = (rows.family[held_out], rows.cls[held_out], rows.well[held_out])
    return {
        "features": int(x.shape[1]), "features_constant_on_training_rows": int((~readout.kept).sum()),
        "train": {"rows": int(fit_rows.sum()), "r2": _number(train_r2[0]), "rmse": _number(train_rmse[0])},
        "validation": score(y_held, predicted[:, :n_links], *groups),
        "shuffled_labels": score(y_held, predicted[:, n_links:], *groups),
    }, readout


def evaluate(features: Mapping[tuple[str, str], np.ndarray], rows: Rows) -> dict:
    """Probe every feature set for both targets. Returns {point: {time row: {target: scores}}}."""
    has_boundary = np.isfinite(rows.boundary)
    if not np.array_equal(has_boundary, rows.patch < rows.patch.max()):
        raise ValueError("The boundary label must exist for every patch but the last")
    out: dict[str, dict] = {}
    for (point, time_row), x in features.items():
        internal, _ = probe(x, rows.internal, rows)
        boundary, _ = probe(x, rows.boundary[:, None], rows, has_boundary)
        out.setdefault(point, {})[time_row] = {"internal": internal, "boundary": boundary}
    return out


def row_counts(rows: Rows) -> dict:
    """Return the counts of rows by split, target, class and region."""
    counts = {}
    for split, of_split in ((data.TRAIN, rows.train), (data.VALIDATION, ~rows.train)):
        with_boundary = of_split & np.isfinite(rows.boundary)
        counts[split] = {
            "families": int(np.unique(rows.family[of_split]).size),
            "internal": int(of_split.sum()), "boundary": int(with_boundary.sum()),
            "internal_well_region": int((of_split & rows.well).sum()),
            "boundary_well_region": int((with_boundary & rows.well).sum()),
            "internal_by_class": {cls: int((of_split & (rows.cls == index)).sum())
                                  for index, cls in enumerate(CLASSES)}}
    return counts


# ---- the label check

def label_check(source, trajectory_ids: Sequence[str]) -> float:
    """Return the largest |stored j_link - independent j_link| on the crop, in a.u.^-1.

    The stored current is that of `source.load`, the 127 links inside the crop. The other is the
    reviewer's independent route, `v1_independent.diagnostics`, on the 408-point grid, cropped
    to link columns 140 to 266. The trajectory is loaded first, so an ID of the sealed split
    raises `data.Sealed` before the independent route computes anything.
    """
    import v1_independent  # experiments/E001: the reviewer's route, imported only for this check

    largest = 0.0
    for trajectory_id in trajectory_ids:
        stored = source.load(trajectory_id)["j_link"]
        independent = v1_independent.diagnostics(*schema.parse_trajectory_id(trajectory_id))["j_link"]
        if independent.shape != (data.N_FRAMES, data.N_POINTS - 1):
            raise ValueError(f"{trajectory_id}: the independent route returned {independent.shape}")
        largest = max(largest, float(np.abs(stored - independent[:, data.LINK_CROP]).max()))
    return largest


# ---- one checkpoint

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(checkpoint_path: Path, scales: Mapping[str, float] | None, x_bohr: np.ndarray,
               device: str | torch.device = "cpu") -> tuple[Model, dict]:
    """Rebuild the model of a checkpoint. Returns it with the checkpoint's `state` and `describe`.

    `scales` are the scales the caller holds. They must be the checkpoint's own, to float32:
    another value raises. None takes the checkpoint's.
    """
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    described = saved["describe"]
    model = Model(Config(**described["config"]), dict(scales or described["scales"]),
                  torch.as_tensor(x_bohr))
    built_centres = model.patch_centre_bohr.clone()
    model.load_state_dict(saved["model"])
    for name in ("y_rms", "u_rms", "v0_rms"):
        stored = float(getattr(model, name))
        if scales is not None and float(np.float32(scales[name])) != stored:
            raise ValueError(f"The scale {name} given, {scales[name]}, is not the checkpoint's, {stored}")
    # The checkpoint keeps its own float32 patch centres. They must be those of the examples'
    # grid to well within the spacing: a tenth of a millibohr allows for float32 rounding only.
    if not torch.allclose(built_centres, model.patch_centre_bohr, rtol=0.0, atol=1e-4):
        raise ValueError("The checkpoint was trained on another grid than the probe examples")
    return model.to(device).eval(), {"state": saved.get("state", {}), "describe": described}


def run(checkpoint_path: Path, source, scales: Mapping[str, float] | None, families: Mapping, *,
        device: str | torch.device = "cpu", examples: Examples | None = None) -> dict:
    """Probe one checkpoint and return a JSON-serialisable record.

    Parameters
    ----------
    checkpoint_path
        A checkpoint of `train.save`: `model`, `state` and `describe`.
    source
        The sealed loader. Unused when `examples` is given.
    scales
        `y_rms`, `u_rms` and `v0_rms` as fitted on the training crop, or None for the
        checkpoint's own. They are checked against the checkpoint.
    families
        The saved result of `probe_families`.
    examples
        The result of `load_examples(source, families)`, to share between checkpoints.
    """
    started = time.perf_counter()
    checkpoint_path = Path(checkpoint_path)
    if examples is None:
        examples = load_examples(source, families)
    elif examples.family_ids != [family_id for split in (data.TRAIN, data.VALIDATION)
                                 for cls in CLASSES for family_id in families[split].get(cls, [])]:
        raise ValueError("The examples given are not those of the family list")
    loaded_s = time.perf_counter() - started
    model, saved = load_model(checkpoint_path, scales, examples.x_bohr, device)
    features, difference = extract(model, examples, device=device)
    extracted_s = time.perf_counter() - started - loaded_s
    scores = evaluate(features, examples.rows)
    state, described = saved["state"], saved["describe"]
    return {
        "record_version": RECORD_VERSION,
        "checkpoint": {"file": checkpoint_path.name, "sha256": sha256_file(checkpoint_path),
                       "epoch": state.get("epoch"), "update": state.get("update"),
                       "run_id": (state.get("record") or {}).get("run_id"),
                       "parameters": described["parameters"]["total"],
                       "config": described["config"], "scales": described["scales"]},
        "families": dict(families), "families_sha256": families_sha256(families),
        "protocol": {
            "starts": [int(k) for k in np.unique(examples.k)], "drives": list(DRIVEN),
            "measurement_points": list(measurement_points(model.config)),
            "time_rows": list(TIME_ROWS), "controls": list(CONTROLS),
            "label": "j_link[k, 8p:8p+7] (internal) and j_link[k, 8p+7] for p <= 14 (boundary), a.u.^-1",
            "objective": "(1/N) sum over training rows of squared error + penalty * sum of squared "
                         "weights, per link, on features standardised by training rows, free intercept",
            "penalty": PENALTY, "penalty_scaling": "per unit of mean squared error (not summed)",
            "r2": "1 - SS_res / SS_tot over the links of the target, SS_tot about the mean of the "
                  "scored validation rows per link; None where every scored label is one value",
            "well_region": f"patch centre within {WELL_RADIUS_BOHR} bohr of sum(x * -v0) / sum(-v0) on the crop",
            "bootstrap": {"unit": "validation family", "resamples": BOOTSTRAP_RESAMPLES,
                          "seed": BOOTSTRAP_SEED, "percentiles": list(PERCENTILES)},
            "shuffled_labels": {"seed": SHUFFLE_SEED, "what": "training label rows permuted"}},
        "rows": row_counts(examples.rows),
        "windows": int(examples.k.size), "trajectories": len(examples.trajectory_ids),
        "capture_max_abs_difference_scaled": difference,
        "scores": {point: scores[point] for point in measurement_points(model.config)},
        "controls": {control: scores[control]["input"] for control in CONTROLS},
        "environment": {"device": str(device), "network_precision": str(next(model.parameters()).dtype),
                        "readout_precision": "float64", "torch_threads": torch.get_num_threads(),
                        "torch": torch.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                        "python": platform.python_version(),
                        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024},
        "wall_s": {"examples": loaded_s, "features": extracted_s,
                   "readouts": time.perf_counter() - started - loaded_s - extracted_s,
                   "total": time.perf_counter() - started},
    }


# ---- command line

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _write_new(path: Path, document: dict) -> None:
    """Write a JSON document to a path that must not exist yet."""
    text = json.dumps(document, indent=1, allow_nan=False) + "\n"
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="A checkpoint written by train.py")
    parser.add_argument("--out", type=Path, help="Where to write the record. It must not exist.")
    parser.add_argument("--save-families", type=Path,
                        help="Write the family list to this new file and stop")
    parser.add_argument("--families", type=Path,
                        help="The saved family list. It must be the one the source gives now.")
    parser.add_argument("--source-run", type=Path, default=ROOT / "runs" / "E001" / data.OFFICIAL.run_id)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(args.threads)
    source = data.Source(args.source_run, ROOT / "experiments" / "E001" / "report-v1-1e" / "index.json",
                         ROOT / "experiments" / "E001" / "v1_families.csv")
    families = probe_families(source)
    if args.save_families is not None:
        _write_new(args.save_families, families)
        return 0
    if args.checkpoint is None or args.out is None:
        parser.error("--checkpoint and --out are required unless --save-families is given")
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists. A record is written once.")
    if args.families is not None and json.loads(args.families.read_text(encoding="utf-8")) != families:
        raise ValueError(f"{args.families} is not the family list the source gives")
    record = run(args.checkpoint, source, None, families, device=args.device)

    def git(*words: str) -> str:
        return subprocess.run(("git", *words), cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()

    record["environment"].update({"command": " ".join(["python", *sys.argv]),
                                  "code_revision": git("rev-parse", "HEAD"),
                                  "tree_clean": not git("status", "--porcelain")})
    _write_new(args.out, record)
    print(f"{args.checkpoint.name}: {record['rows']['validation']['internal']} validation rows, "
          f"{record['wall_s']['total']:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
