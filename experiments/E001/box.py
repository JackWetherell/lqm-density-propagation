"""Comparisons between simulation boxes for the E001 box study (box_protocol.md, sections 2 to 5).

Pure functions on reduced arrays: densities, link fluxes, grids and times. Nothing here reads or
writes a file, and nothing here knows a variant name. The checker (check.py, stage box) decides
which runs are compared, and the report reads what it stored.

Conventions
-----------
- Hartree atomic units: positions in bohr, times in a.u., densities in bohr^-1, link fluxes in
  a.u.^-1 (electrons per unit time), masses in electrons.
- Box a lies inside box b. Both use one spacing, and the grid of a is the central block of the
  grid of b, with `pad` further sites at each end of b. The wall of a, where its wavefunction
  is zero, sits on a grid point of b.
- A density on a is compared on the grid of b after extension with zeros. Nothing is
  renormalised or interpolated (section 4 of brief.md).
- `n` has shape (frames, G). `j_link[f, i]` is the flux on the link from point i to point
  i + 1, positive towards larger x, and satisfies d(dx n[i])/dt = -(j_link[i] - j_link[i-1])
  exactly on the lattice (observables.py).
"""

from __future__ import annotations

import numpy as np

from distance import density_distance

# The two levels of D at which the protocol reports a first crossing.
LEVELS = (1e-6, 1e-4)
# The level whose first crossing is recorded as the earliest sign of a departure.
EARLY_LEVEL = 1e-10
# The reference is certified at a level while its certificate bound is at most this share of it.
CERTIFICATE_MARGIN = 0.1
# Two grids count as nested when their shared points agree to this, in bohr.
NEST_ATOL_BOHR = 1e-9
# Slack on relations that hold exactly in real arithmetic. Each sum has a few hundred terms of
# order one or less, so its rounding error is orders of magnitude below this.
EXACT_SLACK = 1e-12


def padding(x_small_bohr: np.ndarray, x_large_bohr: np.ndarray) -> int:
    """Return how many sites the larger grid has beyond each end of the smaller one.

    Raises ValueError unless the smaller grid is the central block of the larger one. A grid
    is nested in itself with a padding of zero.
    """
    small, large = np.asarray(x_small_bohr, dtype=np.float64), np.asarray(x_large_bohr, dtype=np.float64)
    if small.ndim != 1 or large.ndim != 1 or small.size < 2:
        raise ValueError(f"Grids must be one-dimensional, got shapes {small.shape} and {large.shape}")
    extra = large.size - small.size
    if extra < 0 or extra % 2:
        raise ValueError(f"A grid of {small.size} points is not the central block of one of "
                         f"{large.size} points")
    pad = extra // 2
    if np.abs(large[pad: pad + small.size] - small).max() > NEST_ATOL_BOHR:
        raise ValueError("The smaller grid is not the central block of the larger one: the shared "
                         "points differ")
    return pad


def zero_extend(values: np.ndarray, pad: int) -> np.ndarray:
    """Extend an array with `pad` zeros at each end of its last axis."""
    if pad < 0:
        raise ValueError(f"pad must not be negative, got {pad}")
    values = np.asarray(values, dtype=np.float64)
    return np.pad(values, [(0, 0)] * (values.ndim - 1) + [(pad, pad)])


def _same_frames(n_small: np.ndarray, n_large: np.ndarray, pad: int) -> tuple[np.ndarray, np.ndarray]:
    """Return both densities as float64, after checking that they describe the same frames."""
    small, large = np.asarray(n_small, dtype=np.float64), np.asarray(n_large, dtype=np.float64)
    if small.ndim != 2 or large.ndim != 2 or small.shape[0] != large.shape[0]:
        raise ValueError(f"Need densities of shape (frames, G) with equal frames, got "
                         f"{small.shape} and {large.shape}")
    if large.shape[1] != small.shape[1] + 2 * pad:
        raise ValueError(f"{small.shape[1]} points with {pad} more at each end do not make "
                         f"{large.shape[1]}")
    return small, large


def pair_distance(n_small: np.ndarray, n_large: np.ndarray, pad: int, dx_bohr: float,
                  n_electrons: int) -> np.ndarray:
    """Return D_ab at every frame: dx sum |ext(n_a) - n_b| / (2 N) over the larger grid.

    Shape (frames,), dimensionless. It counts the mass of b beyond the walls of a in full,
    and the change that the walls make inside them.
    """
    small, large = _same_frames(n_small, n_large, pad)
    return density_distance(zero_extend(small, pad), large, dx_bohr, n_electrons)


def first_crossing(d: np.ndarray, t_au: np.ndarray, level: float) -> tuple[int | None, float | None]:
    """Return the first frame, and its time in a.u., at which `d` exceeds `level`.

    (None, None) when it never does. The comparison is strict, so a distance exactly at the
    level has not crossed. A value that is not finite counts as a crossing: an unmeasured
    distance must not read as agreement.
    """
    d, t_au = np.asarray(d, dtype=np.float64), np.asarray(t_au, dtype=np.float64)
    if d.shape != t_au.shape or d.ndim != 1:
        raise ValueError(f"Need one distance per time, got shapes {d.shape} and {t_au.shape}")
    above = np.flatnonzero(~(d <= level))
    if above.size == 0:
        return None, None
    return int(above[0]), float(t_au[above[0]])


def outside_mass(n_large: np.ndarray, pad: int, dx_bohr: float) -> np.ndarray:
    """Return the mass of the larger box on the sites the smaller box does not have.

    Shape (frames,), in electrons. Those sites include the wall position of the smaller box.
    """
    large = np.asarray(n_large, dtype=np.float64)
    if pad == 0:
        return np.zeros(large.shape[0])
    return dx_bohr * (large[:, :pad].sum(axis=1) + large[:, -pad:].sum(axis=1))


def response_ratio(n_small: np.ndarray, n_large: np.ndarray, pad: int) -> float:
    """Return the induced-response discrepancy of section 4 of brief.md for a pair of boxes.

    sum |dn_b - ext(dn_a)| / sum |dn_a| over space and time, with dn(t) = n(t) - n(0) taken
    from each run's own initial density and the smaller box in the denominator. NaN when the
    smaller box has no response at all.
    """
    small, large = _same_frames(n_small, n_large, pad)
    d_small, d_large = small - small[0], large - large[0]
    denominator = np.abs(d_small).sum()
    if denominator == 0:
        return float("nan")
    return float(np.abs(d_large - zero_extend(d_small, pad)).sum() / denominator)


def largest_pointwise(n_small: np.ndarray, n_large: np.ndarray, pad: int, x_large_bohr: np.ndarray,
                      t_au: np.ndarray) -> dict:
    """Return the largest |n_b - ext(n_a)| in bohr^-1, with the frame, time and position."""
    small, large = _same_frames(n_small, n_large, pad)
    difference = np.abs(large - zero_extend(small, pad))
    frame, site = np.unravel_index(int(difference.argmax()), difference.shape)
    return {"value_per_bohr": float(difference[frame, site]), "step": int(frame),
            "time_au": float(np.asarray(t_au)[frame]), "x_bohr": float(np.asarray(x_large_bohr)[site])}


def first_moment_difference(n_small: np.ndarray, n_large: np.ndarray, pad: int,
                            x_large_bohr: np.ndarray, dx_bohr: float) -> np.ndarray:
    """Return |X_b - X_a| at every frame in bohr, with X = dx sum x n the unnormalised moment."""
    small, large = _same_frames(n_small, n_large, pad)
    x = np.asarray(x_large_bohr, dtype=np.float64)
    return np.abs(dx_bohr * ((large - zero_extend(small, pad)) * x).sum(axis=1))


def triangle_excess(d_ab: np.ndarray, d_bc: np.ndarray, d_ac: np.ndarray) -> np.ndarray:
    """Return D_ac - D_ab - D_bc at every frame, which is never positive for nested boxes.

    D on zero-extended densities is a scaled L1 distance on the grid of c, and extending by
    zeros adds nothing to a difference, so the triangle inequality holds exactly. An excess
    above round-off means two of the three comparisons are not of the same frames or boxes.
    """
    return np.asarray(d_ac, dtype=np.float64) - np.asarray(d_ab, dtype=np.float64) - np.asarray(
        d_bc, dtype=np.float64)


def mass_bound_deficit(d_ab: np.ndarray, n_small: np.ndarray, n_large: np.ndarray, pad: int,
                       dx_bohr: float, n_electrons: int) -> np.ndarray:
    """Return how far D_ab falls below its lower bound at every frame. Never positive.

    With M the mass of b beyond the walls of a, and N_a, N_b the particle numbers of the two
    stored densities:

        2 N D_ab = M + dx sum_inside |n_a - n_b| >= M + |N_a - (N_b - M)| >= 2 M - |N_a - N_b|

    so D_ab >= M / N - |N_a - N_b| / (2 N). For densities that conserve number this is the
    protocol's D_ab >= M / N. The measured numbers are used, so the bound holds to round-off
    whatever the number error.
    """
    small, large = _same_frames(n_small, n_large, pad)
    number_gap = np.abs(dx_bohr * (small.sum(axis=1) - large.sum(axis=1)))
    bound = outside_mass(large, pad, dx_bohr) / n_electrons - number_gap / (2 * n_electrons)
    return bound - np.asarray(d_ab, dtype=np.float64)


def mass_beyond(n: np.ndarray, x_bohr: np.ndarray, radius_bohr: float) -> np.ndarray:
    """Return the mass at |x| >= radius at every frame, in electrons.

    A point within NEST_ATOL_BOHR of the radius counts as beyond it, so that a radius equal to
    a wall position includes the site at the wall.
    """
    n, x = np.asarray(n, dtype=np.float64), np.asarray(x_bohr, dtype=np.float64)
    return (x[1] - x[0]) * n[:, np.abs(x) >= radius_bohr - NEST_ATOL_BOHR].sum(axis=1)


def arrival_time(n: np.ndarray, x_bohr: np.ndarray, t_au: np.ndarray, radius_bohr: float,
                 level: float) -> float | None:
    """Return the first time at which the mass at |x| >= radius exceeds `level`, or None."""
    return first_crossing(mass_beyond(n, x_bohr, radius_bohr), t_au, level)[1]


def surface_links(x_bohr: np.ndarray, wall_bohr: float) -> tuple[int, int]:
    """Return the two links of a larger grid that cross into the wall sites of a smaller box.

    The left link runs from the site at -wall to its inner neighbour, the right link from the
    last site inside to the site at +wall. Raises ValueError when the walls are not sites of
    this grid, or lie at its ends.
    """
    x = np.asarray(x_bohr, dtype=np.float64)
    left = np.flatnonzero(np.abs(x + wall_bohr) <= NEST_ATOL_BOHR)
    right = np.flatnonzero(np.abs(x - wall_bohr) <= NEST_ATOL_BOHR)
    if left.size != 1 or right.size != 1:
        raise ValueError(f"±{wall_bohr} bohr are not sites of this grid")
    return int(left[0]), int(right[0]) - 1


def outward_flux(j_link: np.ndarray, x_bohr: np.ndarray, wall_bohr: float) -> np.ndarray:
    """Return the net flux out of the region inside ±wall at every frame, in a.u.^-1.

    Its time integral is the growth of `mass_beyond(n, x, wall)`, exactly on the lattice. The
    flux is a net current: where an outgoing and a returning wave overlap, its sign follows the
    stronger one, so it cannot be used to measure what comes back.
    """
    left, right = surface_links(x_bohr, wall_bohr)
    j = np.asarray(j_link, dtype=np.float64)
    return j[:, right] - j[:, left]


def cumulative(rate: np.ndarray, t_au: np.ndarray) -> np.ndarray:
    """Return the running time integral of `rate` by the trapezoid rule. Zero at the first time."""
    rate, t_au = np.asarray(rate, dtype=np.float64), np.asarray(t_au, dtype=np.float64)
    if rate.shape != t_au.shape or rate.ndim != 1:
        raise ValueError(f"Need one rate per time, got shapes {rate.shape} and {t_au.shape}")
    steps = 0.5 * (rate[1:] + rate[:-1]) * np.diff(t_au)
    return np.concatenate([[0.0], np.cumsum(steps)])


def restricted_distance(n_first: np.ndarray, n_second: np.ndarray, pad_first: int, pad_second: int,
                        dx_bohr: float, n_electrons: int) -> np.ndarray:
    """Return dx sum |n_first - n_second| / (2 N) over the grid of a smaller box, at every frame.

    The two densities live on boxes that both contain a smaller box a. `pad_first` and
    `pad_second` say how many sites each has beyond each end of the grid of a. Only the sites
    of a are summed, so mass that either box holds beyond the walls of a does not count.
    Shape (frames,), dimensionless.
    """
    first, second = np.asarray(n_first, dtype=np.float64), np.asarray(n_second, dtype=np.float64)
    if first.ndim != 2 or second.ndim != 2 or first.shape[0] != second.shape[0]:
        raise ValueError(f"Need densities of shape (frames, G) with equal frames, got "
                         f"{first.shape} and {second.shape}")
    if pad_first < 0 or pad_second < 0:
        raise ValueError(f"The paddings must not be negative, got {pad_first} and {pad_second}")
    width = first.shape[1] - 2 * pad_first
    if width < 1 or second.shape[1] - 2 * pad_second != width:
        raise ValueError(f"The two boxes do not share one inner grid: {first.shape[1]} points with "
                         f"{pad_first} beyond each end, {second.shape[1]} with {pad_second}")
    return density_distance(first[:, pad_first: pad_first + width],
                            second[:, pad_second: pad_second + width], dx_bohr, n_electrons)


def certificate_bound(n_reference: np.ndarray, n_certifier: np.ndarray, pad_reference: int,
                      pad_certifier: int, dx_bohr: float, n_electrons: int) -> np.ndarray:
    """Return a bound on how far the reference can mislead about one candidate box.

    For a candidate a, the reference R and a larger certifier C:

        2 N D_aR = dx sum_a |n_a - n_R| + N_R - dx sum_a n_R

    because the mass of R beyond the walls of a is its number minus its mass inside them. The
    same holds for C. Subtracting, each of the two differences inside a is at most
    dx sum_a |n_R - n_C|, so

        |D_aR - D_aC| <= 2 * restricted_distance(R, C on the grid of a) + |N_R - N_C| / (2 N)

    This is that right-hand side at every frame, with the measured numbers. It holds for any
    non-negative arrays, and the factor 2 cannot be made smaller (the independent reviewer
    attains it to within a tenth on squeezed grids). `pad_reference` and `pad_certifier` are
    the sites each box has beyond each end of the candidate's grid. The bound compares the
    reference with the certifier. What the certifier's own walls can do is a separate term,
    `return_bound`, which applies after `first_return_time`.
    """
    reference = np.asarray(n_reference, dtype=np.float64)
    certifier = np.asarray(n_certifier, dtype=np.float64)
    number_gap = np.abs(dx_bohr * (reference.sum(axis=1) - certifier.sum(axis=1)))
    return 2.0 * restricted_distance(reference, certifier, pad_reference, pad_certifier, dx_bohr,
                                     n_electrons) + number_gap / (2 * n_electrons)


def first_return_time(outer_wall_bohr: float, inner_wall_bohr: float, source_wall_bohr: float,
                      dx_bohr: float) -> float:
    """Return the earliest time at which a box's own walls can be felt inside a smaller box.

    A wave on this lattice travels no faster than 1 / dx, the largest group velocity of the
    three-point kinetic operator. To come back inside ±inner_wall it has to start within
    ±source_wall, reach ±outer_wall and return, a path of at least
    2 outer - inner - source. Before this time the outer box is free of its walls inside the
    inner one, up to tails that fall off exponentially beyond the fastest wave.
    """
    path_bohr = 2 * outer_wall_bohr - inner_wall_bohr - source_wall_bohr
    if path_bohr <= 0 or dx_bohr <= 0:
        raise ValueError("The outer wall must lie beyond the inner one, and dx must be positive")
    return path_bohr * dx_bohr


def return_probe(outer_wall_bohr: float, inner_wall_bohr: float, source_wall_bohr: float,
                 dx_bohr: float, run_end_au: float) -> tuple[float, float] | None:
    """Return the time and the radius at which to read what an outer box's walls can send back.

    From the lattice's largest group velocity alone, v = 1 / dx. What a drive sheds starts
    within ±source_wall at t >= 0, so it cannot reach the outer wall before
    t_e = (outer - source) / v. To be back inside ±inner_wall by the end of the run it has to
    reach that wall by t_l = run_end - (outer - inner) / v. At the time t_p = (t_e + t_l) / 2,
    a part that has not yet reached the wall lies within v (t_l - t_p) of it, and a part that
    has already turned round has come back at most v (t_p - t_e). Both distances are
    v (t_l - t_e) / 2, so everything that can return in time is at or beyond
    r_p = outer - v (t_l - t_e) / 2 at t_p, whichever way it is moving.

    Returns (t_p in a.u., r_p in bohr), or None when t_l <= t_e: nothing can return in time,
    and no probe is needed. An estimate, not a strict limit: the lattice propagator has a
    small tail ahead of the fastest wave packet.
    """
    if not outer_wall_bohr > inner_wall_bohr >= source_wall_bohr > 0 or dx_bohr <= 0:
        raise ValueError("Need outer > inner >= source > 0 and a positive dx")
    speed = 1.0 / dx_bohr
    earliest = (outer_wall_bohr - source_wall_bohr) / speed
    latest = run_end_au - (outer_wall_bohr - inner_wall_bohr) / speed
    if latest <= earliest:
        return None
    return 0.5 * (earliest + latest), outer_wall_bohr - 0.5 * speed * (latest - earliest)


def return_bound(returning_mass: float, n_electrons: int) -> float:
    """Return a limit on the D that a returning mass M can cause inside: 2 sqrt(M / N).

    The independent reviewer's bound, derived before any result existed. The reflected part of
    the state interferes with the part that never left, so the density changes by an
    amplitude and not by a probability, which is where the square root comes from. It is
    exact for one electron. For two there is a further term linear in the escaped mass.
    """
    return 2.0 * float(np.sqrt(max(returning_mass, 0.0) / n_electrons))


def certificate_lapse(bound: np.ndarray, t_au: np.ndarray,
                      level: float) -> tuple[int | None, float | None]:
    """Return the first frame and time at which the reference stops being certified at `level`.

    That is the first time the bound exceeds CERTIFICATE_MARGIN times the level. (None, None)
    when the reference is certified throughout.
    """
    return first_crossing(bound, t_au, CERTIFICATE_MARGIN * level)
