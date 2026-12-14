r"""Reduction of a time-dependent state to the stored fields of E001, from section 5 of brief.md.

The state stays in RAM. This module turns it into the density and a few diagnostics and
returns those alone. It never writes, and it must not import iDEA.

Hartree atomic units and float64 outputs. With dx the grid spacing and N the electron count,
a state normalised to one satisfies sum |psi|^2 dx^N = 1.

Nothing is renormalised
-----------------------
Every output is the raw sum over the state as given. Scaling the state by a constant c scales
every output by |c|^2, so a loss of norm shows in `norm2` and in the particle number.

Definitions
-----------
One electron, psi[i]:

    n[i]      = |psi[i]|^2
    j_link[i] = Im(conj(psi[i]) psi[i+1]) / dx                         link i -> i+1

Two electrons, psi[i, k] with i the first coordinate and k the second:

    n[i]      = dx (sum_k |psi[i, k]|^2 + sum_k |psi[k, i]|^2)
    j_link[i] = dx sum_k (Im(conj(psi[i, k]) psi[i+1, k]) + Im(conj(psi[k, i]) psi[k, i+1])) / dx
              = sum_k (...)        the dx of the spectator sum cancels the 1 / dx of the link

Both:

    norm2  = dx^N sum |psi|^2
    X      = dx sum_i x[i] n[i]            X2 = dx sum_i x[i]^2 n[i]
    N_left = dx sum_{x[i] < 0} n[i]
    E_kin  = <psi| sum_e T_e |psi>         T the tridiagonal matrix with 1/dx^2 on the diagonal
                                           and -1/(2 dx^2) beside it, psi zero beyond each end
    E_int  = dx^2 sum_{i,k} |psi[i, k]|^2 / (1 + |x[i] - x[k]|)       zero for one electron
    P_same = dx^2 sum |psi[i, k]|^2 over x[i], x[k] on the same side of zero    two electrons

`j_link` is the flux that the lattice Hamiltonian conserves exactly:
d n[i] / dt = -(j_link[i] - j_link[i-1]) / dx, with no flux through the walls. It is positive
for flow towards larger x: psi = exp(i k x) gives sin(k dx) / dx.

The kinetic energy reuses the link products. For one coordinate,
sum_i conj(psi[i]) (T psi)[i] = (sum_i |psi[i]|^2 - Re sum_i conj(psi[i]) psi[i+1]) / dx^2,
because the two neighbour terms are complex conjugates of each other.
"""

from __future__ import annotations

import numpy as np

import schema

# Frames are reduced in chunks of at most this many complex numbers (16 MiB), so that the
# temporaries stay small beside the evolution itself.
CHUNK_ELEMENTS = 2**20


def reduce(psi_t: np.ndarray, x_bohr: np.ndarray, sector: str) -> dict[str, np.ndarray]:
    """Reduce a time-dependent state to the stored fields.

    Parameters
    ----------
    psi_t
        The state at each frame, shape (F, G) for sector "1e" or (F, G, G) for "2e", in
        bohr^(-N/2). Not modified.
    x_bohr
        The uniform grid, shape (G,), in bohr.
    sector
        "1e" or "2e".

    Returns
    -------
    dict
        float64 arrays `n` (F, G) in bohr^-1, `j_link` (F, G - 1) in a.u.^-1, and `norm2`,
        `X` (bohr), `X2` (bohr^2), `N_left`, `E_kin` (hartree) and `E_int` (hartree) of shape
        (F,), with `P_same` (F,) for two electrons only. For F = K + 1 these are the shapes of
        `schema.expected_shapes`.
    """
    if sector not in schema.N_ELECTRONS:
        raise ValueError(f"Unknown sector {sector!r}. Expected one of {sorted(schema.N_ELECTRONS)}")
    n_electrons = schema.N_ELECTRONS[sector]
    x = np.asarray(x_bohr, dtype=np.float64)
    psi_t = np.asarray(psi_t)
    if x.ndim != 1 or x.size < 2:
        raise ValueError(f"The grid must be one-dimensional with two points or more, got {x.shape}")
    if psi_t.ndim != 1 + n_electrons or psi_t.shape[1:] != (x.size,) * n_electrons:
        raise ValueError(f"A {sector} state on {x.size} points needs shape "
                         f"{('F',) + (x.size,) * n_electrons}, got {psi_t.shape}")
    dx_bohr = _uniform_spacing(x)
    is_left = x < schema.X_CUT_BOHR

    n_frames = psi_t.shape[0]
    out = {"n": np.empty((n_frames, x.size)), "j_link": np.empty((n_frames, x.size - 1))}
    for name in ("norm2", "X", "X2", "N_left", "E_kin", "E_int"):
        out[name] = np.empty(n_frames)
    if n_electrons == 2:
        out["P_same"] = np.empty(n_frames)
    weight = None if n_electrons == 1 else 1.0 / (1.0 + np.abs(x[:, None] - x[None, :]))

    step = max(1, CHUNK_ELEMENTS // x.size**n_electrons)
    for start in range(0, n_frames, step):
        frames = slice(start, start + step)
        psi = np.asarray(psi_t[frames], dtype=np.complex128)
        if n_electrons == 1:
            chunk = _reduce_one_electron(psi, dx_bohr)
        else:
            chunk = _reduce_two_electrons(psi, dx_bohr, weight, is_left)
        n = chunk["n"]
        chunk["X"] = dx_bohr * (n @ x)
        chunk["X2"] = dx_bohr * (n @ x**2)
        chunk["N_left"] = dx_bohr * n[:, is_left].sum(axis=1)
        for name, values in chunk.items():
            out[name][frames] = values
    return out


def _uniform_spacing(x: np.ndarray) -> float:
    """Return the spacing of a uniform increasing grid, or raise ValueError.

    Every sum here weights each point by one dx, which is wrong on a non-uniform grid. The
    check uses the mean spacing, which does not accumulate rounding along the grid. The value
    returned is x[1] - x[0], the number the solver normalises with, so that a state it
    normalised to one has `norm2` equal to one to rounding.
    """
    mean = (x[-1] - x[0]) / (x.size - 1)
    if not mean > 0 or np.abs(x - (x[0] + mean * np.arange(x.size))).max() > schema.GRID_ATOL:
        raise ValueError("The grid must increase with uniform spacing")
    return float(x[1] - x[0])


def _reduce_one_electron(psi: np.ndarray, dx_bohr: float) -> dict[str, np.ndarray]:
    """Reduce frames psi[f, i] of one electron."""
    p = psi.real**2 + psi.imag**2
    link = np.conj(psi[:, :-1]) * psi[:, 1:]
    total = p.sum(axis=1)
    return {
        "n": p,
        "j_link": link.imag / dx_bohr,
        "norm2": dx_bohr * total,
        # Measure dx times operator scale 1 / dx^2.
        "E_kin": (total - link.real.sum(axis=1)) / dx_bohr,
        "E_int": np.zeros(psi.shape[0]),
    }


def _reduce_two_electrons(psi: np.ndarray, dx_bohr: float, weight: np.ndarray,
                          is_left: np.ndarray) -> dict[str, np.ndarray]:
    """Reduce frames psi[f, i, k] of two electrons, i the first coordinate and k the second."""
    p = psi.real**2 + psi.imag**2
    first = p.sum(axis=2)  # the second coordinate summed out
    second = p.sum(axis=1)  # the first coordinate summed out
    total = first.sum(axis=1)
    # Link products along each coordinate, with the spectator coordinate summed out.
    link_first = (np.conj(psi[:, :-1, :]) * psi[:, 1:, :]).sum(axis=2)
    link_second = (np.conj(psi[:, :, :-1]) * psi[:, :, 1:]).sum(axis=1)
    same_side = np.equal.outer(is_left, is_left)
    return {
        "n": dx_bohr * (first + second),
        # The dx of the spectator sum cancels the 1 / dx of the link exactly.
        "j_link": link_first.imag + link_second.imag,
        "norm2": dx_bohr**2 * total,
        # Likewise the measure dx^2 cancels the operator scale 1 / dx^2.
        "E_kin": 2 * total - link_first.real.sum(axis=1) - link_second.real.sum(axis=1),
        "E_int": dx_bohr**2 * (p * weight).sum(axis=(1, 2)),
        "P_same": dx_bohr**2 * (p * same_side).sum(axis=(1, 2)),
    }
