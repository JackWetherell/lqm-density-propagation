"""Synthetic trajectories that satisfy the E001 file contract, for interface tests.

Nothing here solves a Schrodinger equation. The arrays are smooth, positive where a density
must be, and consistent with each other (the moments are computed from the density), so that
writers, validators, window builders and metrics can be tested before any solver output
exists. Atomic units as in schema.py.
"""

from __future__ import annotations

import numpy as np

import schema


def make_trajectory(sector: str = "2e", n_points: int = 16, n_intervals: int = 12, *,
                    family_id: str = "X1", variant: str = "syn", drive_id: str = "T+",
                    run_id: str = "syn-001", dx_bohr: float = 0.2, dt_au: float = 0.05,
                    pulse_intervals: int = 4, tilt_ha_per_bohr: float = 0.05,
                    seed: int = 0) -> dict[str, np.ndarray]:
    """Return a payload with every key of `schema.expected_keys(sector)`.

    The density is a Gaussian of fixed width whose centre moves smoothly once the drive is
    on, scaled so that dx * sum n equals the electron count at every frame. The drive is
    `tilt_ha_per_bohr * x` on the first `pulse_intervals` intervals and zero afterwards. The
    seed sets small smooth differences between trajectories and nothing else.
    """
    n_electrons = schema.N_ELECTRONS[sector]
    rng = np.random.default_rng(seed)
    x = (np.arange(n_points) - (n_points - 1) / 2) * dx_bohr
    t = np.arange(n_intervals + 1) * dt_au

    width_bohr = 0.2 * n_points * dx_bohr * (1 + 0.1 * rng.random())
    v0 = -2.0 * np.exp(-(x**2) / (2 * width_bohr**2))
    u = np.zeros((n_intervals, n_points))
    u[:pulse_intervals] = tilt_ha_per_bohr * x

    # The centre accelerates against the tilt while the drive is on, then coasts.
    drive_on = (np.arange(n_intervals) < pulse_intervals).astype(float)
    velocity = np.concatenate([[0.0], np.cumsum(-tilt_ha_per_bohr * drive_on * dt_au)])
    centre_bohr = np.concatenate([[0.0], np.cumsum(0.5 * (velocity[1:] + velocity[:-1]) * dt_au)])
    shape = np.exp(-((x[None, :] - centre_bohr[:, None]) ** 2) / (2 * width_bohr**2))
    n = n_electrons * shape / (dx_bohr * shape.sum(axis=1, keepdims=True))

    link_density = 0.5 * (n[:, 1:] + n[:, :-1])
    payload = {
        "schema_version": np.array(schema.SCHEMA_VERSION),
        "run_id": np.array(run_id),
        "family_id": np.array(family_id),
        "system_id": np.array(schema.make_system_id(family_id, sector, variant)),
        "drive_id": np.array(drive_id),
        "sector": np.array(sector),
        "x": x,
        "v0": v0,
        "t": t,
        "u": u,
        "n": n,
        "j_link": velocity[:, None] * link_density,
        "norm2": np.ones(n_intervals + 1),
        "X": dx_bohr * (n @ x),
        "X2": dx_bohr * (n @ x**2),
        "N_left": dx_bohr * n[:, x < schema.X_CUT_BOHR].sum(axis=1),
        "E_kin": n_electrons * (0.125 / width_bohr**2 + 0.5 * velocity**2),
        "E_int": np.full(n_intervals + 1, 0.3 if n_electrons == 2 else 0.0),
    }
    payload["trajectory_id"] = np.array(
        schema.make_trajectory_id(str(payload["system_id"]), drive_id))
    if sector == "2e":
        left = payload["N_left"] / n_electrons
        payload["P_same"] = left**2 + (1 - left) ** 2
    return {key: payload[key] for key in schema.expected_keys(sector)}
