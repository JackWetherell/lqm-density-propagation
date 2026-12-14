"""Calibration comparison and physical diagnostics for E001a (brief.md, section 3).

Written by the independent numerical reviewer. Two things live here:

* `compare_case` measures a candidate trajectory against an independent reference with the
  density distance ``D(a, b) = dx * sum(abs(a - b)) / (2 N)`` of the brief, after checking that
  both were computed from the same inputs.
* `tilt_diagnostics` evaluates the reference-free physical diagnostics of the last paragraph of
  section 3 on one tilt trajectory: the sign and leading magnitude of the first-moment response
  against the lattice double commutator, the frames at which the first moment shows the pulse
  edges, and the work-energy relation on each constant-tilt segment.

Units: Hartree atomic units. Positions in bohr, times in a.u., energies and potentials in hartree,
densities in bohr^-1. G is the number of grid points and K the number of intervals. A candidate is
a mapping with the stored arrays of ``schema.py``. Nothing here reads or writes a file.

Lattice double commutator (derived in review/predictions.md, section 3)
-----------------------------------------------------------------------
With the three-point kinetic matrix T (diagonal ``1 / dx**2``, neighbours ``-1 / (2 dx**2)``),
``[x, [T, x]] = 1 - dx**2 T``. For a tilt ``F * x`` per electron switched on at frame ``fa`` on a
state that was stationary until then, and ``tau = t - t[fa]``,

    X(t) - X(t[fa]) = -(F M tau**2 / 2) * (1 - Omega2 * tau**2 / 12 + ...),
    M = N * norm2 - dx**2 * E_kin    at frame fa,

where ``Omega2 = Q / M`` and ``Q`` tends to ``integral n v0'' dx`` in the continuum. The response
has the sign of ``-F`` on every frame of the active segment, because the field-free energy cannot
fall below its ground value and changes by ``-F * (X(t) - X(t[fa]))`` there.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import numpy as np

LOGGER = logging.getLogger(__name__)

# Sector ID -> number of electrons N.
N_ELECTRONS: dict[str, int] = {"1e": 1, "2e": 2}

# Brief, section 3: maximum D against the independent density.
DENSITY_LIMIT = 1e-6

# Largest allowed absolute difference between the candidate's and the reference's x (bohr),
# t (a.u.), v0 and u (hartree). Set by the reviewer's task, not by the brief. Two correct builds of
# these inputs differ by a few ulp (below 1e-13), and any real mismatch (a shifted row, a flipped
# sign, another grid) is at least 1e-3.
INPUT_ATOL = 1e-11

INPUT_KEYS: tuple[str, ...] = ("x", "t", "v0", "u")

# Own diagnostic threshold. The first frame whose first moment differs from frame 0 by more than
# this fraction of the predicted first driven step counts as the departure. The predicted step is
# F M dt**2 / 2. A drive one interval early shows the full step one frame too soon and a drive one
# interval late shows nothing at the predicted frame, so any fraction well inside (0, 1) separates
# the three. One tenth also stays above a stationary drift at the brief's own limit.
DEPARTURE_FRACTION = 0.1

# Own diagnostic threshold: a drive row counts as tilted when its fitted slope exceeds this
# magnitude in hartree per bohr. Round-off of an untilted row is below 1e-15.
SLOPE_FLOOR_HA_PER_BOHR = 1e-12


def density_distance(
    a: np.ndarray, b: np.ndarray, dx_bohr: float, n_electrons: int
) -> np.ndarray:
    """Return ``D(a, b) = dx * sum_i abs(a_i - b_i) / (2 N)`` along the last axis.

    ``a`` and ``b`` are densities in bohr^-1 with broadcastable shapes (..., G). The result is
    dimensionless with shape (...). D is 0 for equal densities and at most 1 for two normalised
    non-negative densities.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return dx_bohr * np.abs(a - b).sum(axis=-1) / (2.0 * n_electrons)


def _n_electrons(sector: str) -> int:
    if sector not in N_ELECTRONS:
        raise ValueError(f"Unknown sector {sector!r}. Expected one of {sorted(N_ELECTRONS)}")
    return N_ELECTRONS[sector]


def _input_problem(
    key: str, candidate: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray]
) -> tuple[dict[str, Any] | None, float | None]:
    """Compare one array of the candidate with the reference. Return (problem or None, max diff)."""
    if key not in candidate:
        return {"key": key, "problem": "missing from candidate"}, None
    cand = np.asarray(candidate[key])
    ref = np.asarray(reference[key])
    if cand.shape != ref.shape:
        return {"key": key, "problem": "shape", "candidate_shape": list(cand.shape),
                "reference_shape": list(ref.shape)}, None
    if not np.isrealobj(cand) or cand.dtype.kind not in "fiu":
        return {"key": key, "problem": "not a real numeric array", "dtype": str(cand.dtype)}, None
    if not np.isfinite(cand).all():
        return {"key": key, "problem": "non-finite values"}, None
    difference = np.abs(cand.astype(np.float64) - ref)
    worst = int(np.argmax(difference))
    largest = float(difference.ravel()[worst])
    if not largest <= INPUT_ATOL:
        return {"key": key, "problem": "values", "max_abs_difference": largest,
                "index_of_max": [int(i) for i in np.unravel_index(worst, difference.shape)],
                "tolerance": INPUT_ATOL}, largest
    return None, largest


def compare_case(
    candidate: Mapping[str, np.ndarray],
    reference: Mapping[str, np.ndarray],
    sector: str,
    *,
    limit: float = DENSITY_LIMIT,
) -> dict[str, Any]:
    """Compare a candidate trajectory with an independent reference at every frame.

    Parameters
    ----------
    candidate
        Stored arrays of one trajectory: at least ``x`` (G,), ``t`` (K+1,), ``v0`` (G,),
        ``u`` (K, G) and ``n`` (K+1, G).
    reference
        The same five arrays from the independent route (``independent.reference``).
    sector
        ``"1e"`` or ``"2e"``. Sets N in the distance.
    limit
        Bound on D. The brief's value is 1e-6.

    Returns
    -------
    dict
        JSON-serialisable. ``inputs_match`` is True when the candidate's x, t, v0 and u have the
        reference's shapes and agree within INPUT_ATOL; ``input_mismatches`` lists every failure.
        ``d`` is the per-frame distance (None for a non-finite value, empty when the densities
        cannot be compared), ``max_d`` and ``argmax_frame`` its largest finite value and frame,
        ``first_frame_above_limit`` the first frame that is not within the limit (None if every
        frame is), and ``within_limit`` whether every frame is finite and within the limit. The
        comparison is still made when the inputs disagree, so that both findings are visible.
    """
    n_electrons = _n_electrons(sector)
    mismatches: list[dict[str, Any]] = []
    input_differences: dict[str, float | None] = {}
    for key in INPUT_KEYS:
        problem, largest = _input_problem(key, candidate, reference)
        input_differences[key] = largest
        if problem is not None:
            LOGGER.debug("input mismatch: %s", problem)
            mismatches.append(problem)

    result: dict[str, Any] = {
        "sector": sector,
        "n_electrons": n_electrons,
        "limit": float(limit),
        "input_atol": INPUT_ATOL,
        "inputs_match": not mismatches,
        "input_mismatches": mismatches,
        "input_max_abs_difference": input_differences,
        "density_comparable": False,
        "density_problem": None,
        "dx_bohr": None,
        "n_frames": 0,
        "d": [],
        "max_d": None,
        "argmax_frame": None,
        "first_frame_above_limit": None,
        "n_frames_above_limit": 0,
        "n_nonfinite_frames": 0,
        "within_limit": False,
    }

    ref_n = np.asarray(reference["n"], dtype=np.float64)
    ref_x = np.asarray(reference["x"], dtype=np.float64)
    if "n" not in candidate:
        result["density_problem"] = "n missing from candidate"
        return result
    cand_n = np.asarray(candidate["n"])
    if cand_n.shape != ref_n.shape:
        result["density_problem"] = (
            f"shape {list(cand_n.shape)} against reference {list(ref_n.shape)}"
        )
        return result
    if not np.isrealobj(cand_n) or cand_n.dtype.kind not in "fiu":
        result["density_problem"] = f"n is not a real numeric array ({cand_n.dtype})"
        return result

    dx_bohr = float(ref_x[1] - ref_x[0])
    distance = density_distance(cand_n, ref_n, dx_bohr, n_electrons)
    finite = np.isfinite(distance)
    above = ~(distance <= limit)  # a non-finite distance counts as above the limit
    result.update(
        density_comparable=True,
        dx_bohr=dx_bohr,
        n_frames=int(distance.size),
        d=[float(value) if ok else None for value, ok in zip(distance, finite)],
        n_frames_above_limit=int(above.sum()),
        n_nonfinite_frames=int((~finite).sum()),
        first_frame_above_limit=int(np.argmax(above)) if above.any() else None,
        within_limit=bool(not above.any()),
    )
    if finite.any():
        worst = int(np.argmax(np.where(finite, distance, -np.inf)))
        result["max_d"] = float(distance[worst])
        result["argmax_frame"] = worst
    return result


def _fitted_slopes(u: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit ``u[k] = constant + slope * x`` to every drive row.

    Returns ``(slope, deviation)``, each (K,): the least-squares slope in hartree per bohr and the
    largest absolute departure of the row from the fitted straight line in hartree.
    """
    centred_x = x - x.mean()
    centred_u = u - u.mean(axis=1, keepdims=True)
    slope = centred_u @ centred_x / (centred_x @ centred_x)
    deviation = np.abs(centred_u - slope[:, None] * centred_x[None, :]).max(axis=1)
    return slope, deviation


def tilt_diagnostics(
    candidate: Mapping[str, np.ndarray],
    sector: str,
    *,
    slope_ha_per_bohr: float,
    first_active: int,
    last_active: int,
) -> dict[str, Any]:
    """Evaluate the physical diagnostics of brief section 3 on one tilt trajectory.

    Parameters
    ----------
    candidate
        Stored arrays of the trajectory: ``x``, ``v0``, ``t``, ``u``, ``n``, ``norm2``, ``X``,
        ``E_kin`` and ``E_int`` with the shapes of ``schema.py``.
    sector
        ``"1e"`` or ``"2e"``.
    slope_ha_per_bohr
        The intended tilt slope F, signed, in hartree per bohr.
    first_active, last_active
        The intended first and last driven intervals ``fa`` and ``la``, inclusive. The field is on
        from frame ``fa`` to frame ``la + 1``.

    Returns
    -------
    dict
        JSON-serialisable, with measured values beside predicted ones in five groups.

        ``first_moment``: the mass term M, the first driven step ``X[fa+1] - X[fa]`` and the step
        over two intervals against ``-F M tau**2 / 2`` (leading) and with the quartic correction,
        the change over the whole pulse against the short-time law (an estimate only), and the
        sign of ``X[k] - X[fa]`` on every frame of the active segment against ``-sign(F)``.

        ``switch``: the first frame at which the first moment leaves its initial value (predicted
        ``fa + 1``), and the frames of the two extrema of the centred jump of the discrete
        acceleration, ``J[k] = a[k+1] - a[k-1]`` with ``a[k] = (X[k+1] - 2 X[k] + X[k-1]) / dt**2``
        and a stationary past before frame 0 (predicted ``fa`` and ``la + 1``, with jumps ``-F M``
        and ``+F M``). ``frame_error_*`` is measured minus predicted.

        ``work_energy``: for each segment of constant slope, the change of the field-free energy
        ``E0 = E_kin + E_int + dx * sum(v0 * n)`` against ``-F_segment * (X[b] - X[a])``, and the
        largest residual over the frames of the segment.

        ``array_mapping``: the tilted rows of the stored ``u`` and their fitted slopes against the
        intended ones.

        ``consistency``: the stored X against ``dx * sum(x * n)``.

        The only verdicts are the ones the brief states: ``sign_opposite_to_slope`` and the edge
        frame errors. ``edges_at_predicted_frames`` is the reading "exact at one-frame resolution"
        and ``edges_within_one_frame`` the reading "tolerance of one frame"; the second cannot
        reject a one-interval shift. Everything else is a measured value beside a prediction.
    """
    n_electrons = _n_electrons(sector)
    slope = float(slope_ha_per_bohr)
    if slope == 0.0:
        raise ValueError("tilt_diagnostics needs a nonzero slope")
    x = np.asarray(candidate["x"], dtype=np.float64)
    t = np.asarray(candidate["t"], dtype=np.float64)
    v0 = np.asarray(candidate["v0"], dtype=np.float64)
    u = np.asarray(candidate["u"], dtype=np.float64)
    n = np.asarray(candidate["n"], dtype=np.float64)
    norm2 = np.asarray(candidate["norm2"], dtype=np.float64)
    moment = np.asarray(candidate["X"], dtype=np.float64)
    e_kin = np.asarray(candidate["E_kin"], dtype=np.float64)
    e_int = np.asarray(candidate["E_int"], dtype=np.float64)

    n_intervals = t.size - 1
    fa, la = int(first_active), int(last_active)
    if n_intervals < 3:
        raise ValueError("tilt_diagnostics needs at least three intervals")
    if not 0 <= fa <= la < n_intervals:
        raise ValueError(f"Active intervals {fa}...{la} do not fit in 0...{n_intervals - 1}")
    off = la + 1  # first frame after the last driven interval
    dx = float(x[1] - x[0])
    dt = float(t[1] - t[0])
    sign_f = 1.0 if slope > 0.0 else -1.0

    # ---- first moment against the lattice double commutator -----------------------------------
    mass_on = n_electrons * float(norm2[fa]) - dx**2 * float(e_kin[fa])
    mass_off = n_electrons * float(norm2[off]) - dx**2 * float(e_kin[off])
    curvature = np.zeros_like(v0)  # second difference of v0; the density is negligible at the ends
    curvature[1:-1] = (v0[2:] - 2.0 * v0[1:-1] + v0[:-2]) / dx**2
    omega2 = dx * float(n[fa] @ curvature) / mass_on

    def short_time(n_steps: int) -> dict[str, Any]:
        tau = n_steps * dt
        measured = float(moment[fa + n_steps] - moment[fa])
        leading = -slope * mass_on * tau**2 / 2.0
        return {
            "frame": fa + n_steps,
            "tau_au": tau,
            "measured_bohr": measured,
            "predicted_leading_bohr": leading,
            "predicted_with_quartic_bohr": leading * (1.0 - omega2 * tau**2 / 12.0),
            "measured_over_leading": measured / leading,
            "expected_relative_correction": -omega2 * tau**2 / 12.0,
        }

    active_change = moment[fa + 1 : off + 1] - moment[fa]
    wrong_sign = np.flatnonzero(np.sign(active_change) != -sign_f)
    first_moment = {
        "mass_term_at_switch_on": mass_on,
        "mass_term_at_switch_off": mass_off,
        "continuum_mass_term": float(n_electrons),
        "omega2_ha_per_bohr2": omega2,
        "first_step": short_time(1),
        "second_step": short_time(2) if fa + 2 <= off else None,
        "whole_pulse_short_time_estimate": short_time(off - fa),
        "expected_sign": -sign_f,
        "sign_opposite_to_slope": bool(wrong_sign.size == 0),
        "first_frame_with_wrong_sign": int(fa + 1 + wrong_sign[0]) if wrong_sign.size else None,
        "n_active_frames_checked": int(active_change.size),
    }

    # ---- pulse edges from the first moment ------------------------------------------------------
    predicted_step = abs(slope) * abs(mass_on) * dt**2 / 2.0
    threshold = DEPARTURE_FRACTION * predicted_step
    departed = np.flatnonzero(np.abs(moment - moment[0]) > threshold)
    departure = int(departed[0]) if departed.size else None

    padded = np.concatenate([[moment[0], moment[0]], moment])  # stationary past: frames -2 and -1
    acceleration = (padded[2:] - 2.0 * padded[1:-1] + padded[:-2]) / dt**2  # frames -1...K-1
    jump = acceleration[2:] - acceleration[:-2]  # frames 0...K-2
    signed_jump = sign_f * jump
    on_measured = int(np.argmin(signed_jump))
    off_measured = int(np.argmax(signed_jump))
    near_edges = np.zeros(jump.size, dtype=bool)
    for edge in (fa, off):
        near_edges[max(edge - 1, 0) : edge + 2] = True
    background = float(np.abs(jump[~near_edges]).max()) if (~near_edges).any() else 0.0
    off_locatable = off <= jump.size - 1
    frame_error_departure = None if departure is None else departure - (fa + 1)
    frame_error_on = on_measured - fa
    frame_error_off = off_measured - off if off_locatable else None
    errors = [frame_error_departure, frame_error_on, frame_error_off]
    switch = {
        "departure_threshold_bohr": threshold,
        "departure_frame_measured": departure,
        "departure_frame_predicted": fa + 1,
        "frame_error_departure": frame_error_departure,
        "max_abs_moment_change_before_switch_on_bohr": float(
            np.abs(moment[: fa + 1] - moment[0]).max()
        ),
        "on_frame_measured": on_measured,
        "on_frame_predicted": fa,
        "frame_error_on": frame_error_on,
        "jump_on_measured": float(jump[on_measured]),
        "jump_on_predicted": -slope * mass_on,
        "off_frame_measured": off_measured if off_locatable else None,
        "off_frame_predicted": off,
        "frame_error_off": frame_error_off,
        "jump_off_measured": float(jump[off_measured]) if off_locatable else None,
        "jump_off_predicted": slope * mass_off,
        "largest_background_jump": background,
        "edges_at_predicted_frames": bool(all(e == 0 for e in errors)),
        "edges_within_one_frame": bool(all(e is not None and abs(e) <= 1 for e in errors)),
    }

    # ---- work-energy relation on each constant-tilt segment -----------------------------------
    field_free = e_kin + e_int + dx * (n @ v0)
    work_energy = []
    for a, b, segment_slope in ((0, fa, 0.0), (fa, off, slope), (off, n_intervals, 0.0)):
        if b <= a:
            continue
        residual = (field_free[a : b + 1] - field_free[a]
                    + segment_slope * (moment[a : b + 1] - moment[a]))
        worst = int(np.argmax(np.abs(residual)))
        work_energy.append({
            "first_frame": a,
            "last_frame": b,
            "slope_ha_per_bohr": segment_slope,
            "energy_change_measured_ha": float(field_free[b] - field_free[a]),
            "energy_change_predicted_ha": float(-segment_slope * (moment[b] - moment[a])),
            "residual_at_end_ha": float(residual[-1]),
            "max_abs_residual_ha": float(np.abs(residual[worst])),
            "frame_of_max_residual": a + worst,
        })

    # ---- stored drive against the intended pulse ------------------------------------------------
    fitted, deviation = _fitted_slopes(u, x)
    tilted = np.flatnonzero(np.abs(fitted) > SLOPE_FLOOR_HA_PER_BOHR)
    active = np.zeros(n_intervals, dtype=bool)
    active[fa : la + 1] = True
    array_mapping = {
        "first_tilted_interval_measured": int(tilted[0]) if tilted.size else None,
        "last_tilted_interval_measured": int(tilted[-1]) if tilted.size else None,
        "n_tilted_intervals_measured": int(tilted.size),
        "first_tilted_interval_predicted": fa,
        "last_tilted_interval_predicted": la,
        "n_tilted_intervals_predicted": la - fa + 1,
        "max_abs_slope_error_on_active_ha_per_bohr": float(np.abs(fitted[active] - slope).max()),
        "max_abs_slope_on_inactive_ha_per_bohr": (
            float(np.abs(fitted[~active]).max()) if (~active).any() else 0.0
        ),
        "max_abs_departure_from_linear_ha": float(deviation.max()),
    }

    consistency = {
        "max_abs_stored_X_minus_dx_sum_x_n_bohr": float(np.abs(moment - dx * (n @ x)).max()),
        "max_abs_norm2_times_N_minus_dx_sum_n": float(
            np.abs(n_electrons * norm2 - dx * n.sum(axis=1)).max()
        ),
    }

    return {
        "sector": sector,
        "n_electrons": n_electrons,
        "slope_ha_per_bohr": slope,
        "first_active": fa,
        "last_active": la,
        "dx_bohr": dx,
        "dt_au": dt,
        "first_moment": first_moment,
        "switch": switch,
        "work_energy": work_energy,
        "array_mapping": array_mapping,
        "consistency": consistency,
    }
