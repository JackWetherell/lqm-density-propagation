"""How much distinct physics a set of E001 trajectories holds, measured on reduced arrays only.

Everything here works on the stored densities and drives. With `dn[t, i] = n[t, i] - n[0, i]`
the induced response of one trajectory (frames as rows, grid points as columns), five
questions are asked:

1. Modes per trajectory. The squared singular values of `dn` are its weights. How many
   modes hold 99 % and 99.99 % of the weight, and the participation ratio
   `(sum s^2)^2 / sum s^4`.
2. Redundancy in time. How far one frame, and one training example, is from the next, and
   how many linearly independent examples one trajectory holds (see `time_redundancy`), one
   family holds and the whole set holds (see `example_covariance`).
3. Linearity. The part of the tilt response that is not odd under the sign of the tilt, the
   mirror relation between the two tilts, and whether the reversed-pulse response B follows
   from the tilt response T by superposition.
4. Novelty across families. The share of one family's response that lies outside the span
   of the leading modes of the other families, beside the same share inside a family with
   one drive held out.
5. One against two electrons. How close the two-electron response per electron is to the
   one-electron response of the same family and drive.

Conventions
-----------
- Hartree atomic units: densities in bohr^-1, positions in bohr, drives in hartree, times in
  a.u. Every ratio below is dimensionless. G is the number of grid points and K the number
  of intervals. `u[k]` acts on the interval from frame k to frame k + 1, as in schema.py.
- "Driven" is read from the drive array (any nonzero element), never from a drive label.
- A driven trajectory is "resolved" when its response size, the S of metrics.py at the full
  horizon, exceeds `metrics.RESOLVED_FACTOR` times a floor. The floor here is the largest
  drift D(n[t], n[0]) of the undriven trajectories of the same sector, and never below
  `metrics.FLOOR_MIN`. It leaves out the anchor disagreement of the calibration, which a set
  of trajectories does not carry. An unresolved trajectory is listed and enters no mode
  count, since the singular modes of rounding noise would count as physics.
- Sums of absolute values run over every frame and grid point unless stated otherwise, so a
  ratio of two of them needs no dx or electron count.
- Examples are assembled by `windows.window` and `windows.target`, the builder the training
  side uses. Nothing here indexes a density into a window by itself.
- Nothing is renormalised, clipped or smoothed before it is measured.

These are measures of linear structure. A shape that is a shifted or stretched copy of
another counts as new in a linear span, and a model may still relate the two.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from statistics import median
from typing import NamedTuple

import numpy as np

import metrics
import schema
import windows
from distance import density_distance

# The proposed scheme of 14 December 2026: eight frames in, eight frames predicted.
HISTORY, HORIZON = 8, 8
# Shares of the squared weight at which modes are counted.
WEIGHTS = (0.99, 0.9999)
# Numbers of leading modes of the other families that a family's response is projected on.
RANKS = (4, 8, 16, 32)
# Two example sets count as decorrelated at the first lag where their cosine falls below this.
DECORRELATION_COSINE = 0.5
# A cumulative weight within this relative distance of a threshold has reached it.
WEIGHT_RTOL = 1e-12
# The drive of B must equal the drive of T minus its shifted copy to within this, relative
# to the largest drive value.
DRIVE_RTOL = 1e-12
# Tilt drives of the pilot, and the reversed-pulse drive that shares the past of each.
TILT_PLUS, TILT_MINUS = "T+", "T-"
REVERSALS = {"B+": "T+", "B-": "T-"}


# --- single arrays -------------------------------------------------------------------------------


def induced_response(n: np.ndarray) -> np.ndarray:
    """Return dn[t] = n[t] - n[0] in bohr^-1, shape (K + 1, G). Row 0 is zero.

    `n` holds the densities of one trajectory in bohr^-1, shape (K + 1, G) with K >= 1, and
    must be finite.
    """
    n = np.asarray(n, dtype=np.float64)
    if n.ndim != 2 or n.shape[0] < 2:
        raise ValueError(f"Need n of shape (K + 1, G) with at least two frames, got {n.shape}")
    if not np.isfinite(n).all():
        raise ValueError("n holds values that are not finite")
    return n - n[0]


def mode_weights(rows: np.ndarray) -> np.ndarray:
    """Return the squared singular values of `rows` as shares of their sum, largest first.

    `rows` has shape (samples, G). The shares sum to one. A matrix that is identically zero
    has no modes and raises, so that a frozen response cannot be given a mode count.
    """
    rows = _matrix(rows, "rows")
    squared = np.linalg.svd(rows, compute_uv=False) ** 2
    total = float(squared.sum())
    if not total > 0.0:
        raise ValueError("The response is identically zero and has no modes")
    return squared / total


def modes_for_weight(weights: np.ndarray, share: float) -> int:
    """Return the smallest number of leading modes whose weights sum to at least `share`.

    `weights` are shares that sum to one, largest first, and 0 < share <= 1. A cumulative
    weight within `WEIGHT_RTOL` of `share` counts as having reached it.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError(f"Need a vector of weights, got shape {weights.shape}")
    if not 0.0 < share <= 1.0:
        raise ValueError(f"share must lie in (0, 1], got {share}")
    if np.any(np.diff(weights) > 0) or abs(float(weights.sum()) - 1.0) > 1e-9:
        raise ValueError("weights must be shares that sum to one, largest first")
    reached = np.cumsum(weights) >= share * (1.0 - WEIGHT_RTOL)
    # The sum is one to rounding, so the last mode always reaches any share.
    return int(np.argmax(reached)) + 1 if reached.any() else int(weights.size)


def participation_ratio(weights: np.ndarray) -> float:
    """Return (sum w)^2 / sum w^2 of a vector of non-negative weights.

    For the squared singular values of a matrix this is (sum s^2)^2 / sum s^4: m for m equal
    modes and one for a single mode.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0 or np.any(weights < 0) or not weights.sum() > 0:
        raise ValueError("Need a vector of non-negative weights that are not all zero")
    return float(weights.sum() ** 2 / np.square(weights).sum())


def mode_counts(rows: np.ndarray) -> dict:
    """Return the mode counts of one matrix of samples, shape (samples, G).

    Returns `{"modes_99": int, "modes_9999": int, "participation_ratio": float}`: the number
    of singular modes that hold 99 % and 99.99 % of the squared weight, and the
    participation ratio of the squared singular values.
    """
    weights = mode_weights(rows)
    return {"modes_99": modes_for_weight(weights, WEIGHTS[0]),
            "modes_9999": modes_for_weight(weights, WEIGHTS[1]),
            "participation_ratio": participation_ratio(weights)}


# --- redundancy in time --------------------------------------------------------------------------


def example_vectors(n: np.ndarray, u: np.ndarray, *, dt_au: float, history: int = HISTORY,
                    horizon: int = HORIZON) -> np.ndarray:
    """Return the density part of every stride-one training example of one trajectory.

    Example k is the `history` input frames and the `horizon` target frames of interval k,
    each with n[0] subtracted and laid end to end, oldest first:

        [n[k - history + 1] ... n[k] | n[k + 1] ... n[k + horizon]] - n[0]

    The inputs come from `windows.window` and the targets from `windows.target`, for the
    starts `windows.valid_intervals(K, history, horizon, stationary_start=True)`. Frames
    before the start are the stationary past, so their response is zero. The drive is left
    out: it has other units, and after the pulse it is zero.

    Returns shape (K - horizon + 1, (history + horizon) * G), in bohr^-1.
    """
    n, u = _matrix(n, "n"), _matrix(u, "u")
    if n.shape[0] != u.shape[0] + 1 or n.shape[1] != u.shape[1]:
        raise ValueError(f"Need n of shape (K + 1, G) and u of shape (K, G), got {n.shape} and "
                         f"{u.shape}")
    starts = windows.valid_intervals(u.shape[0], history, horizon, stationary_start=True)
    if len(starts) == 0:
        raise ValueError(f"A trajectory of {u.shape[0]} intervals has no example with "
                         f"{horizon} targets")
    examples = np.empty((len(starts), history + horizon, n.shape[1]))
    for row, k in enumerate(starts):
        examples[row, :history] = windows.window(n, u, k, history, dt_au=dt_au).n_in
        for h in range(1, horizon + 1):
            examples[row, history + h - 1] = windows.target(n, k, h)
    return (examples - n[0]).reshape(len(starts), -1)


def time_redundancy(n: np.ndarray, u: np.ndarray, *, dt_au: float, history: int = HISTORY,
                    horizon: int = HORIZON) -> dict:
    """Measure how much consecutive frames and consecutive examples of one trajectory repeat.

    With `e[k]` the example vectors of `example_vectors`, M of them, and `Gram[k, l]` their
    inner products:

    frame_step_ratio
        sum_{t=0}^{K-1} |n[t+1] - n[t]| / sum_{t=1}^{K} |n[t] - n[0]|. The one-step change
        relative to the response. It is the relative error R of the copy baseline scored one
        step ahead on exact frames over the whole trajectory.
    example_step_ratio
        sum_{k=0}^{M-2} |e[k+1] - e[k]| / sum_{k=1}^{M-1} |e[k]|. The same for whole examples,
        compared slot by slot as a model receives them.
    consecutive_cosine
        sum_k Gram[k, k+1] / sqrt(sum_{k<M-1} Gram[k, k] * sum_{k>=1} Gram[k, k]). One for
        examples that repeat, zero for orthogonal ones.
    decorrelation_lag
        The first lag in frames at which the same cosine, taken between e[k] and e[k + lag],
        falls below `DECORRELATION_COSINE`. None if it never does.
    n_starts
        M, the stride-one examples with `horizon` targets and a stationary start.
    n_disjoint_targets, n_disjoint_blocks
        Examples whose target frames do not overlap (every `horizon`-th start), and examples
        that share no frame at all (every `history + horizon`-th start).
    n_effective
        The estimate of independent examples: the participation ratio
        (trace Gram)^2 / sum Gram^2 of the eigenvalues of the Gram matrix. It is M for
        orthogonal examples of equal size and one when every example is a multiple of one
        vector. It is weighted by the size of the response, so examples that hold no
        response count for nothing, and it counts linear independence only.
    example_modes_99, example_modes_9999
        The number of eigenmodes of the Gram matrix that hold 99 % and 99.99 % of its trace:
        the dimension of the space the M examples span, to that weight.
    redundancy_factor
        n_starts / n_effective.
    """
    n = _matrix(n, "n")
    examples = example_vectors(n, u, dt_au=dt_au, history=history, horizon=horizon)
    n_starts = examples.shape[0]
    dn = n - n[0]
    response = float(np.abs(dn[1:]).sum())
    gram = examples @ examples.T
    diagonal = np.diagonal(gram)
    if not (response > 0.0 and diagonal.sum() > 0.0):
        raise ValueError("The response is identically zero and has no redundancy to measure")

    def cosine(lag: int) -> float:
        norm = math.sqrt(float(diagonal[:n_starts - lag].sum()) * float(diagonal[lag:].sum()))
        return float(np.diagonal(gram, offset=lag).sum()) / norm if norm > 0.0 else 0.0

    lag = next((lag for lag in range(1, n_starts) if cosine(lag) < DECORRELATION_COSINE), None)
    eigenvalues = np.clip(np.linalg.eigvalsh(gram)[::-1], 0.0, None)
    weights = eigenvalues / eigenvalues.sum()
    n_effective = float(diagonal.sum() ** 2 / np.square(gram).sum())
    result = {
        "frame_step_ratio": float(np.abs(np.diff(n, axis=0)).sum()) / response,
        "n_starts": int(n_starts),
        "n_disjoint_targets": len(range(0, n_starts, horizon)),
        "n_disjoint_blocks": len(range(0, n_starts, history + horizon)),
        "n_effective": n_effective,
        "example_modes_99": modes_for_weight(weights, WEIGHTS[0]),
        "example_modes_9999": modes_for_weight(weights, WEIGHTS[1]),
        "redundancy_factor": n_starts / n_effective,
        "decorrelation_lag": lag,
        "example_step_ratio": None,
        "consecutive_cosine": None,
    }
    if n_starts > 1:
        result["example_step_ratio"] = (float(np.abs(np.diff(examples, axis=0)).sum())
                                        / float(np.abs(examples[1:]).sum()))
        result["consecutive_cosine"] = cosine(1)
    return result


def example_covariance(examples: np.ndarray) -> np.ndarray:
    """Return E^T E / |E|_F^2 for example vectors E of shape (M, D): shape (D, D), trace one.

    Its nonzero eigenvalues are those of the Gram matrix E E^T divided by its trace. Unlike
    the Gram matrix, covariances of several trajectories can be added, which pools their
    examples with one unit of weight each without holding all of them at once.
    """
    examples = _matrix(examples, "examples")
    size = float(np.square(examples).sum())
    if not size > 0.0:
        raise ValueError("The examples are identically zero and cannot be given unit weight")
    return (examples.T @ examples) / size


def covariance_mode_counts(covariance: np.ndarray) -> dict:
    """Return the mode counts of `mode_counts` for the eigenvalues of a summed covariance.

    `covariance` is a sum of `example_covariance` matrices, shape (D, D). The counts are the
    dimension of the space the pooled examples span, to 99 % and 99.99 % of their weight,
    and the participation ratio of the eigenvalues.
    """
    covariance = _matrix(covariance, "covariance")
    if covariance.shape[0] != covariance.shape[1]:
        raise ValueError(f"Need a square covariance, got {covariance.shape}")
    eigenvalues = np.clip(np.linalg.eigvalsh(covariance)[::-1], 0.0, None)
    if not eigenvalues.sum() > 0.0:
        raise ValueError("The covariance is identically zero")
    weights = eigenvalues / eigenvalues.sum()
    return {"modes_99": modes_for_weight(weights, WEIGHTS[0]),
            "modes_9999": modes_for_weight(weights, WEIGHTS[1]),
            "participation_ratio": participation_ratio(weights)}


# --- linearity -----------------------------------------------------------------------------------


def tilt_even_ratio(dn_plus: np.ndarray, dn_minus: np.ndarray) -> float:
    """Return sum |dn_plus + dn_minus| / sum |dn_plus - dn_minus|.

    The two arguments are the responses to a drive and to its negative, shape (K + 1, G).
    In exact linear response they are opposite and the ratio is zero. The numerator is the
    part of the response that is even in the drive amplitude, which starts at second order.
    Two responses that are identical have no odd part and raise.
    """
    dn_plus, dn_minus = _pair(dn_plus, dn_minus)
    odd = float(np.abs(dn_plus - dn_minus).sum())
    if not odd > 0.0:
        raise ValueError("The two responses are identical, so there is no odd part to divide by")
    return float(np.abs(dn_plus + dn_minus).sum()) / odd


def mirror_residual(dn_plus: np.ndarray, dn_minus: np.ndarray) -> float:
    """Return sum |dn_minus[t, i] - dn_plus[t, G - 1 - i]| / sum |dn_plus|.

    For a static potential that is mirror-symmetric on a grid symmetric about zero, the
    response to the tilt -F x is the mirror image of the response to +F x and this is zero:
    the second tilt then holds no shape the first does not. The caller checks the grid.
    """
    dn_plus, dn_minus = _pair(dn_plus, dn_minus)
    size = float(np.abs(dn_plus).sum())
    if not size > 0.0:
        raise ValueError("The response is identically zero")
    return float(np.abs(dn_minus - dn_plus[:, ::-1]).sum()) / size


def second_pulse_start(u_t: np.ndarray, u_b: np.ndarray) -> int:
    """Return q, the first interval at which the drive arrays of B and T differ.

    Both have shape (K, G) in hartree. Arrays that never differ raise: they are one drive.
    """
    u_t, u_b = _pair(u_t, u_b, what="drive")
    differs = np.nonzero(np.any(u_t != u_b, axis=1))[0]
    if differs.size == 0:
        raise ValueError("The two drives never differ, so there is no second pulse")
    return int(differs[0])


def superposition_residual(dn_t: np.ndarray, dn_b: np.ndarray, u_t: np.ndarray,
                           u_b: np.ndarray) -> dict:
    """Test whether the response to B follows from the response to T by superposition.

    If the drive of B is the drive of T minus the same drive delayed by q intervals,

        u_b[k] = u_t[k] - u_t[k - q]   (the last term zero for k < q),

    then in linear response from a stationary state of a time-independent Hamiltonian

        dn_b[j] = dn_t[j] - dn_t[j - q]   for every frame j >= q,

    and dn_b[j] = dn_t[j] before. q is read from the drive arrays (`second_pulse_start`),
    and the relation between the two drives is checked before anything is compared. Drives
    that do not obey it raise, since the formula would not apply to them.

    Returns
    -------
    dict
        q
            The second pulse start in intervals.
        residual_ratio
            sum |dn_b[j] - (dn_t[j] - dn_t[j - q])| / sum |dn_b[j]| over frames j > q, the
            frames the second pulse can have reached. Zero for exact linear response.
        residual_ratio_all_frames
            The same with both sums over frames 1 ... K, which adds the shared past to the
            denominator.
        separation_ratio
            sum |dn_b[j] - dn_t[j]| / sum |dn_b[j]| over frames j > q: how far B is from T
            there, which is what the superposition has to explain.
    """
    dn_t, dn_b = _pair(dn_t, dn_b)
    u_t, u_b = _pair(u_t, u_b, what="drive")
    if dn_t.shape[0] != u_t.shape[0] + 1 or dn_t.shape[1] != u_t.shape[1]:
        raise ValueError(f"Need responses of shape (K + 1, G) and drives of shape (K, G), got "
                         f"{dn_t.shape} and {u_t.shape}")
    q = second_pulse_start(u_t, u_b)
    delayed = np.zeros_like(u_t)
    delayed[q:] = u_t[: u_t.shape[0] - q]
    scale = float(np.abs(u_t).max())
    if np.abs(u_b - (u_t - delayed)).max() > DRIVE_RTOL * scale:
        raise ValueError(f"The drive of B is not the drive of T minus its copy delayed by "
                         f"{q} intervals, so the superposition formula does not apply")
    predicted = dn_t.copy()
    predicted[q:] -= dn_t[: dn_t.shape[0] - q]
    after = slice(q + 1, None)
    size_after, size_all = float(np.abs(dn_b[after]).sum()), float(np.abs(dn_b[1:]).sum())
    if not size_after > 0.0:
        raise ValueError("The response to B after the second pulse is identically zero")
    residual = np.abs(dn_b - predicted)
    return {"q": q,
            "residual_ratio": float(residual[after].sum()) / size_after,
            "residual_ratio_all_frames": float(residual[1:].sum()) / size_all,
            "separation_ratio": float(np.abs(dn_b[after] - dn_t[after]).sum()) / size_after}


# --- novelty -------------------------------------------------------------------------------------


def unit_response(dn: np.ndarray) -> np.ndarray:
    """Return `dn` divided by its Frobenius norm, so that every trajectory pools with weight one."""
    dn = _matrix(dn, "dn")
    norm = float(np.linalg.norm(dn))
    if not norm > 0.0:
        raise ValueError("The response is identically zero and cannot be given unit weight")
    return dn / norm


def outside_share(target: np.ndarray, basis: np.ndarray, ranks: Sequence[int]) -> dict:
    """Return the share of `target` outside the span of the leading modes of `basis`.

    Parameters
    ----------
    target, basis
        Samples as rows, shapes (samples_t, G) and (samples_b, G).
    ranks
        Numbers r of leading right singular vectors of `basis` to project on, each
        1 <= r <= min(samples_b, G).

    Returns
    -------
    dict
        outside
            `{r: |target (1 - P_r)|_F^2 / |target|_F^2}` with P_r the projector on the r
            leading right singular vectors of `basis`. Zero when the span holds the target
            and one when it is orthogonal to it.
        basis_unexplained
            `{r: sum_{i >= r} s_i^2 / sum s_i^2}` for the singular values of `basis`: the
            same share for the samples the modes were fitted to. A target is new to the
            extent that its share exceeds this one.
    """
    modes, weights = _leading_modes(basis)
    return _shares(target, modes, weights, ranks)


def _leading_modes(basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the right singular vectors of `basis` as rows, and its squared singular values."""
    basis = _matrix(basis, "basis")
    _, singular, modes = np.linalg.svd(basis, full_matrices=False)
    weights = singular**2
    if not weights.sum() > 0.0:
        raise ValueError("The basis is identically zero")
    return modes, weights


def _shares(target: np.ndarray, modes: np.ndarray, weights: np.ndarray,
            ranks: Sequence[int]) -> dict:
    """Return the shares of `outside_share` for modes that are already decomposed."""
    target = _matrix(target, "target")
    if target.shape[1] != modes.shape[1]:
        raise ValueError(f"target has {target.shape[1]} grid points and basis has {modes.shape[1]}")
    size = float(np.square(target).sum())
    if not size > 0.0:
        raise ValueError("The target is identically zero")
    outside, unexplained = {}, {}
    for r in ranks:
        if not 1 <= r <= modes.shape[0]:
            raise ValueError(f"rank {r} is not among 1 ... {modes.shape[0]}")
        leading = modes[:r]
        # The residual is formed and squared, never 1 - (captured share), which would lose
        # a small share to cancellation.
        rest = target - (target @ leading.T) @ leading
        outside[int(r)] = float(np.square(rest).sum()) / size
        unexplained[int(r)] = float(weights[r:].sum() / weights.sum())
    return {"outside": outside, "basis_unexplained": unexplained}


# --- one against two electrons -------------------------------------------------------------------


def electron_comparison(dn_one: np.ndarray, dn_other: np.ndarray, n_one: int, n_other: int) -> dict:
    """Compare two responses per electron, the first being the reference.

    `dn_one` and `dn_other` have shape (K + 1, G) and belong to sectors of `n_one` and
    `n_other` electrons. With a = dn_one / n_one and b = dn_other / n_other:

    difference_ratio
        sum |b - a| / sum |a|. Zero when the response per electron is the same, as it is for
        electrons that do not interact and share one orbital.
    amplitude_ratio
        sum |b| / sum |a|.
    cosine
        sum a b / sqrt(sum a^2 sum b^2), over space and time. It ignores the amplitude.
    """
    dn_one, dn_other = _pair(dn_one, dn_other)
    if n_one < 1 or n_other < 1:
        raise ValueError(f"Need at least one electron in each sector, got {n_one} and {n_other}")
    a, b = dn_one / n_one, dn_other / n_other
    size_a, size_b = float(np.abs(a).sum()), float(np.abs(b).sum())
    if not (size_a > 0.0 and size_b > 0.0):
        raise ValueError("A response is identically zero")
    return {"difference_ratio": float(np.abs(b - a).sum()) / size_a,
            "amplitude_ratio": size_b / size_a,
            "cosine": float((a * b).sum()) / math.sqrt(float(np.square(a).sum())
                                                         * float(np.square(b).sum()))}


# --- the whole set -------------------------------------------------------------------------------


class _Trajectory(NamedTuple):
    """The fields of one trajectory that the measures use."""

    trajectory_id: str
    family: str
    sector: str
    drive: str
    x_bohr: np.ndarray
    dx_bohr: float
    dt_au: float
    n: np.ndarray
    u: np.ndarray
    dn: np.ndarray
    driven: bool
    response: float  # S at the full horizon
    drift: float  # largest D(n[t], n[0])


def summarise(trajectories: Mapping[str, Mapping], *, class_of: Mapping[str, str] | None = None,
              ranks: Sequence[int] = RANKS, history: int = HISTORY,
              horizon: int = HORIZON) -> dict:
    """Measure the diversity of a set of trajectories and return it as JSON data.

    Parameters
    ----------
    trajectories
        Trajectory ID -> mapping with the schema's keys, for example an open archive. Read
        from each: `trajectory_id`, `family_id`, `sector`, `drive_id`, `x`, `t`, `n` and `u`.
        One trajectory per family, sector and drive: a second variant of the same case
        raises. Every trajectory of a sector must be on one grid.
    class_of
        Family ID -> class, for the tables by class. An archive does not carry the class of
        its family (the manifest does), so without this every family is put in one class
        named "all".
    ranks
        Numbers of leading modes for the novelty measure, each at most G.
    history, horizon
        Frames in and frames predicted of one training example.

    Returns
    -------
    dict
        Plain JSON data (str, int, float, bool, None, list, dict).

        settings, definitions, counts
            What was measured and on how many trajectories.
        trajectories
            Trajectory ID -> family, sector, drive, driven, resolved, response_S, and for a
            resolved one `modes` (`mode_counts`) and `time` (`time_redundancy`).
        linearity
            Sector -> family -> `tilt_even_ratio`, `mirror_residual` and `superposition`
            (one entry per reversed-pulse drive). A measure whose trajectories are missing
            or unresolved is None, with the reason under `missing`.
        novelty
            Sector -> family -> `across` (the family's pooled response against the leading
            modes of all other families: `outside` and `basis_unexplained` by rank),
            `across_by_drive`, `within` (each drive against the other drives of its own
            family) and `family_modes` (mode counts of the family's pooled response).
            Sector -> "all families" holds the mode counts of everything pooled. Every
            response is given unit Frobenius norm before pooling.
        example_space
            Sector -> the dimension of the space spanned by the stride-one examples of
            `example_vectors`, pooled with unit weight per trajectory: `families` (each
            family's resolved driven trajectories), `all families`, `without_family` (all but
            one) and `sum_over_families`. If families held independent examples the pooled
            count would approach the sum.
        electrons
            `pairs`: family -> drive -> `electron_comparison` of the 2e response against the
            1e response, and the distance between the two initial densities per electron.
            `families`: the median of each over the drives. `classes`: as below.
        families
            Sector -> family -> one number per measure: the median over the family's
            resolved driven trajectories where a measure is per trajectory.
        classes
            Sector -> class -> measure -> median, min and max over families, with the
            families at the extremes. Families are the independent samples.
    """
    if history < 1 or horizon < 1:
        raise ValueError("history and horizon must each be at least 1")
    ranks = [int(r) for r in ranks]
    loaded = [_load(trajectory_id, record) for trajectory_id, record in trajectories.items()]
    if not loaded:
        raise ValueError("No trajectory was given")
    case: dict[tuple[str, str, str], _Trajectory] = {}
    for trajectory in loaded:
        key = (trajectory.sector, trajectory.family, trajectory.drive)
        if key in case:
            raise ValueError(f"{trajectory.trajectory_id} and {case[key].trajectory_id} are the "
                             f"same family, sector and drive. Give one variant only")
        case[key] = trajectory
    sectors = sorted({t.sector for t in loaded})
    families = sorted({t.family for t in loaded})
    for sector in sectors:
        grids = [t.x_bohr for t in loaded if t.sector == sector]
        if any(g.shape != grids[0].shape or np.abs(g - grids[0]).max() > schema.GRID_ATOL
               for g in grids[1:]):
            raise ValueError(f"The trajectories of sector {sector} are not on one grid")
    class_of = {family: "all" for family in families} if class_of is None else dict(class_of)
    unknown = [family for family in families if family not in class_of]
    if unknown:
        raise ValueError(f"No class was given for families {unknown}")

    # The floor of each sector: the largest drift of an undriven trajectory, bounded below.
    floors = {sector: max([metrics.FLOOR_MIN] + [t.drift for t in loaded
                                                 if t.sector == sector and not t.driven])
              for sector in sectors}
    resolved = {t.trajectory_id: (t.driven
                                  and t.response > metrics.RESOLVED_FACTOR * floors[t.sector])
                for t in loaded}
    usable = {key: t for key, t in case.items() if resolved[t.trajectory_id]}

    def drives_of(sector: str, family: str) -> list[str]:
        return sorted(drive for (s, f, drive) in usable if s == sector and f == family)

    per_trajectory = {}
    for trajectory in sorted(loaded, key=lambda t: t.trajectory_id):
        entry = {"family": trajectory.family, "sector": trajectory.sector,
                 "drive": trajectory.drive, "driven": trajectory.driven,
                 "resolved": resolved[trajectory.trajectory_id],
                 "response_S": trajectory.response, "modes": None, "time": None}
        if entry["resolved"]:
            entry["modes"] = mode_counts(trajectory.dn)
            entry["time"] = time_redundancy(trajectory.n, trajectory.u, dt_au=trajectory.dt_au,
                                            history=history, horizon=horizon)
        per_trajectory[trajectory.trajectory_id] = entry

    linearity = {sector: {family: _linearity(sector, family, case, usable)
                          for family in families if _has(case, sector, family)}
                 for sector in sectors}
    novelty = {sector: _novelty(sector, families, usable, drives_of, ranks) for sector in sectors}
    electrons = _electrons(families, usable)
    example_space = {sector: _example_space(sector, families, usable, history, horizon)
                     for sector in sectors}

    family_table = {sector: {family: _family_row(sector, family, per_trajectory, linearity,
                                                 novelty, example_space, ranks)
                             for family in families if _has(case, sector, family)}
                    for sector in sectors}
    classes = {sector: _class_table(family_table[sector], class_of) for sector in sectors}
    electron_rows = {family: _median_of(electrons[family], ("difference_ratio", "amplitude_ratio",
                                                            "cosine"))
                     for family in electrons}
    return {
        "settings": {"history": int(history), "horizon": int(horizon), "ranks": ranks,
                     "weights": list(WEIGHTS), "decorrelation_cosine": DECORRELATION_COSINE,
                     "resolved_factor": metrics.RESOLVED_FACTOR, "floor_min": metrics.FLOOR_MIN},
        "definitions": dict(DEFINITIONS),
        "counts": {
            "trajectories": len(loaded),
            "driven": sum(t.driven for t in loaded),
            "resolved": sum(resolved.values()),
            "unresolved_driven": sorted(t.trajectory_id for t in loaded
                                        if t.driven and not resolved[t.trajectory_id]),
            "families": len(families), "sectors": sectors,
            "floor": {sector: float(floors[sector]) for sector in sectors},
            "class_of": {family: class_of[family] for family in families},
        },
        "trajectories": per_trajectory,
        "linearity": linearity,
        "novelty": novelty,
        "example_space": example_space,
        "electrons": {"pairs": electrons, "families": electron_rows,
                      "classes": _class_table(electron_rows, class_of)},
        "families": family_table,
        "classes": classes,
    }


DEFINITIONS = {
    "dn": "n[t] - n[0], the induced response of one trajectory, frames as rows",
    "modes_99, modes_9999": "singular modes of dn holding 99 % and 99.99 % of sum s^2",
    "participation_ratio": "(sum s^2)^2 / sum s^4 over the singular values of dn",
    "frame_step_ratio": "sum |n[t+1] - n[t]| / sum |n[t] - n[0]|, the copy baseline's one-step R",
    "n_effective": "(trace Gram)^2 / sum Gram^2 of the Gram matrix of the stride-one examples "
                   "(history input frames and horizon target frames, n[0] subtracted)",
    "redundancy_factor": "n_starts / n_effective",
    "example_space modes": "eigenmodes of the summed unit-trace covariance of the examples of "
                           "several trajectories holding 99 % and 99.99 % of its trace",
    "tilt_even_ratio": "sum |dn_T+ + dn_T-| / sum |dn_T+ - dn_T-|, zero in linear response",
    "mirror_residual": "sum |dn_T-(x) - dn_T+(-x)| / sum |dn_T+|, zero for a mirror-symmetric "
                       "potential",
    "superposition residual_ratio": "sum |dn_B[j] - (dn_T[j] - dn_T[j-q])| / sum |dn_B[j]| over "
                                    "frames j > q, with q read from the drive arrays",
    "novelty outside": "share of the squared weight of a pooled response outside the r leading "
                       "modes of the other pooled responses, each response at unit norm",
    "electron difference_ratio": "sum |dn_2e / 2 - dn_1e| / sum |dn_1e|",
}


def _load(trajectory_id: str, record: Mapping) -> _Trajectory:
    """Read one trajectory's fields once and derive what the measures need."""
    stated = str(np.asarray(record["trajectory_id"])[()])
    if stated != str(trajectory_id):
        raise ValueError(f"Trajectory {trajectory_id} carries the ID {stated}")
    family, sector, drive = (str(np.asarray(record[key])[()])
                             for key in ("family_id", "sector", "drive_id"))
    if sector not in schema.N_ELECTRONS:
        raise ValueError(f"Trajectory {trajectory_id} has the unknown sector {sector!r}")
    x = np.asarray(record["x"], dtype=np.float64)
    t = np.asarray(record["t"], dtype=np.float64)
    n = np.asarray(record["n"], dtype=np.float64)
    u = _matrix(record["u"], "u")
    dn = induced_response(n)
    if x.shape != (n.shape[1],) or t.shape != (n.shape[0],) or u.shape != (n.shape[0] - 1,
                                                                           n.shape[1]):
        raise ValueError(f"Trajectory {trajectory_id} has inconsistent shapes: x {x.shape}, "
                         f"t {t.shape}, n {n.shape}, u {u.shape}")
    dx_bohr = float(x[-1] - x[0]) / (x.size - 1)
    dt_au = float(t[-1] - t[0]) / (t.size - 1)
    if not (dx_bohr > 0 and np.abs(np.diff(x) - dx_bohr).max() <= schema.GRID_ATOL):
        raise ValueError(f"Trajectory {trajectory_id}: x is not a uniform increasing grid")
    if not (dt_au > 0 and np.abs(np.diff(t) - dt_au).max() <= schema.GRID_ATOL):
        raise ValueError(f"Trajectory {trajectory_id}: t is not uniformly spaced")
    distances = density_distance(n[1:], n[0], dx_bohr, schema.N_ELECTRONS[sector])
    return _Trajectory(str(trajectory_id), family, sector, drive, x, dx_bohr, dt_au, n, u, dn,
                       bool(np.any(u != 0)), float(distances.mean()), float(distances.max()))


def _has(case: Mapping, sector: str, family: str) -> bool:
    return any(s == sector and f == family for (s, f, _) in case)


def _linearity(sector: str, family: str, case: Mapping, usable: Mapping) -> dict:
    """Linearity measures of one family in one sector, None where a trajectory is not usable."""
    entry = {"tilt_even_ratio": None, "mirror_residual": None, "superposition": {}, "missing": []}

    def get(drive: str) -> _Trajectory | None:
        trajectory = usable.get((sector, family, drive))
        if trajectory is None:
            reason = "is unresolved" if (sector, family, drive) in case else "was not given"
            entry["missing"].append(f"{drive} {reason}")
        return trajectory

    plus, minus = get(TILT_PLUS), get(TILT_MINUS)
    if plus is not None and minus is not None:
        entry["tilt_even_ratio"] = tilt_even_ratio(plus.dn, minus.dn)
        if np.abs(plus.x_bohr + plus.x_bohr[::-1]).max() <= schema.GRID_ATOL:
            entry["mirror_residual"] = mirror_residual(plus.dn, minus.dn)
        else:
            entry["missing"].append("the grid is not symmetric about zero, so no mirror image")
    for reversal, tilt in REVERSALS.items():
        b = get(reversal)
        t = usable.get((sector, family, tilt))
        entry["superposition"][reversal] = (
            None if b is None or t is None else superposition_residual(t.dn, b.dn, t.u, b.u))
    entry["missing"] = sorted(set(entry["missing"]))
    return entry


def _novelty(sector: str, families: Sequence[str], usable: Mapping, drives_of, ranks: list[int],
             ) -> dict:
    """Novelty of every family of one sector, across families and inside each family."""
    unit = {(family, drive): unit_response(usable[(sector, family, drive)].dn)
            for family in families for drive in drives_of(sector, family)}
    result: dict[str, dict] = {}
    if not unit:
        return result
    result["all families"] = mode_counts(np.vstack(list(unit.values())))
    for family in families:
        own = [key for key in unit if key[0] == family]
        others = [key for key in unit if key[0] != family]
        if not own:
            continue
        entry = {"family_modes": mode_counts(np.vstack([unit[key] for key in own])),
                 "across": None, "across_by_drive": {}, "within": {}}
        if others:
            # One decomposition of the other families serves the pooled family and each drive.
            modes, weights = _leading_modes(np.vstack([unit[key] for key in others]))
            entry["across"] = _keyed(_shares(np.vstack([unit[key] for key in own]), modes,
                                             weights, ranks))
            entry["across_by_drive"] = {
                drive: _keyed(_shares(unit[(family, drive)], modes, weights, ranks))["outside"]
                for (_, drive) in own}
        for (_, drive) in own:
            rest = [unit[key] for key in own if key[1] != drive]
            entry["within"][drive] = (_keyed(outside_share(unit[(family, drive)], np.vstack(rest),
                                                           ranks))["outside"] if rest else None)
        result[family] = entry
    return result


def _example_space(sector: str, families: Sequence[str], usable: Mapping, history: int,
                   horizon: int) -> dict:
    """Dimension of the example space of one sector, family by family and pooled.

    Two passes over the families, so that at most three covariances are held at a time: the
    first counts each family and sums the total, the second counts the total without each.
    """

    def covariance_of(family: str) -> np.ndarray | None:
        members = [trajectory for (s, f, _), trajectory in sorted(usable.items())
                   if s == sector and f == family]
        if not members:
            return None
        return sum(example_covariance(example_vectors(t.n, t.u, dt_au=t.dt_au, history=history,
                                                      horizon=horizon)) for t in members)

    result: dict = {"families": {}, "without_family": {}, "all families": None,
                    "sum_over_families": None}
    total = None
    for family in families:
        own = covariance_of(family)
        if own is not None:
            result["families"][family] = covariance_mode_counts(own)
            total = own if total is None else total + own
    if total is None:
        return result
    result["all families"] = covariance_mode_counts(total)
    result["sum_over_families"] = {key: sum(entry[key] for entry in result["families"].values())
                                   for key in ("modes_99", "modes_9999")}
    if len(result["families"]) > 1:
        for family in result["families"]:
            result["without_family"][family] = covariance_mode_counts(total - covariance_of(family))
    return result


def _electrons(families: Sequence[str], usable: Mapping) -> dict:
    """Compare the 2e response per electron with the 1e response, family by family.

    A drive whose 1e or 2e trajectory is missing or unresolved leaves no pair.
    """
    pairs: dict[str, dict] = {}
    for family in families:
        entry = {}
        for drive in sorted(d for (s, f, d) in usable if s == "1e" and f == family):
            one, two = usable[("1e", family, drive)], usable.get(("2e", family, drive))
            if two is None:
                continue
            if one.dn.shape != two.dn.shape:
                raise ValueError(f"{one.trajectory_id} and {two.trajectory_id} differ in shape")
            comparison = electron_comparison(one.dn, two.dn, schema.N_ELECTRONS["1e"],
                                             schema.N_ELECTRONS["2e"])
            # D between the two initial densities per electron, as for one electron.
            comparison["initial_density_distance"] = float(density_distance(
                two.n[0] / schema.N_ELECTRONS["2e"], one.n[0] / schema.N_ELECTRONS["1e"],
                one.dx_bohr, 1))
            entry[drive] = comparison
        if entry:
            pairs[family] = entry
    return pairs


def _family_row(sector: str, family: str, per_trajectory: Mapping, linearity: Mapping,
                novelty: Mapping, example_space: Mapping, ranks: list[int]) -> dict:
    """One number per measure for one family in one sector."""
    own = [entry for entry in per_trajectory.values()
           if entry["sector"] == sector and entry["family"] == family and entry["resolved"]]
    row: dict[str, float | int | None] = {"resolved_driven": len(own)}
    for group, keys in (("modes", ("modes_99", "modes_9999", "participation_ratio")),
                        ("time", ("frame_step_ratio", "example_step_ratio", "consecutive_cosine",
                                  "n_effective", "example_modes_99", "example_modes_9999",
                                  "redundancy_factor"))):
        for key in keys:
            values = [entry[group][key] for entry in own if entry[group][key] is not None]
            row[key] = median(values) if values else None
    line = linearity[sector][family]
    row["tilt_even_ratio"] = line["tilt_even_ratio"]
    row["mirror_residual"] = line["mirror_residual"]
    for key in ("residual_ratio", "separation_ratio"):
        values = [entry[key] for entry in line["superposition"].values() if entry is not None]
        row[f"superposition_{key}"] = max(values) if values else None
    new = novelty[sector].get(family)
    for r in ranks:
        row[f"novelty_across_r{r}"] = None
        row[f"novelty_within_r{r}"] = None
        if new is None:
            continue
        if new["across"] is not None:
            row[f"novelty_across_r{r}"] = new["across"]["outside"][str(r)]
        inside = [shares[str(r)] for shares in new["within"].values() if shares is not None]
        row[f"novelty_within_r{r}"] = median(inside) if inside else None
    pooled = example_space[sector]["families"].get(family)
    for key in ("modes_99", "modes_9999"):
        row[f"family_{key}"] = None if new is None else new["family_modes"][key]
        row[f"family_example_{key}"] = None if pooled is None else pooled[key]
    return row


def _class_table(rows: Mapping[str, Mapping], class_of: Mapping[str, str]) -> dict:
    """Median, smallest and largest of each measure over the families of each class."""
    table: dict[str, dict] = {}
    for cls in sorted({class_of[family] for family in rows}):
        members = [family for family in sorted(rows) if class_of[family] == cls]
        measures = sorted({key for family in members for key in rows[family]})
        table[cls] = {}
        for measure in measures:
            values = {family: rows[family].get(measure) for family in members
                      if rows[family].get(measure) is not None}
            if not values:
                table[cls][measure] = {"n_families": 0, "median": None, "min": None, "max": None,
                                       "min_family": None, "max_family": None}
                continue
            low, high = min(values, key=values.get), max(values, key=values.get)
            table[cls][measure] = {"n_families": len(values), "median": median(values.values()),
                                   "min": values[low], "max": values[high],
                                   "min_family": low, "max_family": high}
    return table


def _median_of(entries: Mapping[str, Mapping], keys: Iterable[str]) -> dict:
    """Median over the entries of a family (one per drive) of each key."""
    return {key: median(entry[key] for entry in entries.values()) for key in keys}


def _keyed(shares: Mapping[str, Mapping[int, float]]) -> dict:
    """Return rank-keyed tables with string keys, as JSON objects need."""
    return {name: {str(r): value for r, value in table.items()} for name, table in shares.items()}


def _matrix(values: np.ndarray, name: str) -> np.ndarray:
    """Return a finite float64 array of shape (rows, G)."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(f"Need {name} of shape (rows, G), got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} holds values that are not finite")
    return values


def _pair(a: np.ndarray, b: np.ndarray, what: str = "response") -> tuple[np.ndarray, np.ndarray]:
    """Return two finite float64 arrays of one shape."""
    a, b = _matrix(a, what), _matrix(b, what)
    if a.shape != b.shape:
        raise ValueError(f"The two {what} arrays differ in shape: {a.shape} and {b.shape}")
    return a, b
