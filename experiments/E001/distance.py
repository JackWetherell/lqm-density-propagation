"""The density distance of E001, from section 3 of brief.md.

Kept in one place so that the checker, the leak tests and the forecast metrics cannot drift
apart on its normalisation. The independent reviewer writes its own.
"""

from __future__ import annotations

import numpy as np


def density_distance(a: np.ndarray, b: np.ndarray, dx_bohr: float, n_electrons: int) -> np.ndarray:
    """Return D(a, b) = dx * sum_i |a_i - b_i| / (2 N) along the last axis.

    `a` and `b` are densities in bohr^-1 on the same grid and broadcast against each other.
    D is dimensionless and lies between 0 and 1 for two non-negative densities that each
    integrate to N.
    """
    if n_electrons < 1:
        raise ValueError(f"Need at least one electron, got {n_electrons}")
    difference = np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))
    return dx_bohr * difference.sum(axis=-1) / (2 * n_electrons)
