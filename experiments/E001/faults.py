"""Planted faults for the E001 calibration check, from section 3 of brief.md.

"The checker must reject swapped signs, a frozen driven density, a one-interval shift, a 1%
norm loss introduced in RAM, and an unexpected state field at the writer boundary. No
corrupted state may be serialised."

Every fault is built in RAM and handed to the same checks that a stored trajectory gets. A
fault that no mandatory check rejects is a failure of the checker. Nothing here writes a
trajectory. The one fault that involves the writer offers it a stand-in array of random
numbers in a temporary directory, so that even a broken writer could not put a real state on
disk. Hartree atomic units.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

import blocks
import observables
import recipes
import schema
import solver_idea
import writer

FAMILY = "CAL"
NORM_LOSS = 0.01
STAND_IN_SEED = 20261214

Evaluate = Callable[[str, dict, dict], list]


def _trajectory_id(sector: str, variant: str, drive: str) -> str:
    return schema.make_trajectory_id(schema.make_system_id(FAMILY, sector, variant), drive)


def shifted(u: np.ndarray, intervals: int) -> np.ndarray:
    """Return a drive moved later by `intervals` rows (earlier when negative), zero-filled."""
    moved = np.zeros_like(u)
    if intervals > 0:
        moved[intervals:] = u[:-intervals]
    elif intervals < 0:
        moved[:intervals] = u[-intervals:]
    else:
        moved[:] = u
    return moved


def _with_reduced(stored: dict, reduced: dict) -> dict:
    """Return a candidate that keeps the stored inputs and IDs and takes its outputs from a
    corrupted run. This is what a faulty generator would have written under the same name."""
    return {**stored, **reduced}


def _result(fault: str, sector: str, claims: str, evaluated: list) -> dict:
    summary = blocks.summarise(evaluated)
    failed = [record["id"] for record in summary
              if record["mandatory"] and record["status"] in ("FAIL", "MISSING")]
    worst = {record["id"]: record["worst"]["value"] for record in summary
             if record["id"] in failed and record["worst"] is not None}
    return {"fault": fault, "sector": sector, "claims_to_be": claims, "failed_checks": failed,
            "worst_values": worst, "caught": bool(failed), "serialised": False}


def planted_faults(stored: dict[tuple[str, str, str], dict | None],
                   references: dict[tuple[str, str, str], dict],
                   evaluate: Evaluate) -> list[dict]:
    """Build each fault of section 3 in both sectors and report which checks reject it.

    `stored` and `references` are keyed by (sector, variant, drive). `evaluate` applies the
    stage-a checks to a candidate held in RAM. A fault whose ingredients are missing from the
    run is reported as not caught, with the reason.
    """
    results = []
    for sector in schema.N_ELECTRONS:
        plus, minus = stored.get((sector, "nom", "T+")), stored.get((sector, "nom", "T-"))
        diagnostic = stored.get((sector, "k40", "D+"))
        if plus is None or minus is None or diagnostic is None:
            for fault in ("swapped_signs", "frozen_density", "shift_late_nominal",
                          "shift_early_diagnostic", "shift_late_diagnostic", "norm_loss"):
                results.append({"fault": fault, "sector": sector, "claims_to_be": "",
                                "failed_checks": [], "worst_values": {}, "caught": False,
                                "serialised": False,
                                "reason": "the run lacks a trajectory the fault is built from"})
            results.append(state_field_fault(sector))
            continue

        # Swapped signs: the density of the positive tilt filed under the negative one.
        claims = _trajectory_id(sector, "nom", "T-")
        swapped = {**plus, **{key: minus[key] for key in ("u", "drive_id", "trajectory_id")}}
        results.append(_result("swapped_signs", sector, claims,
                               evaluate(claims, swapped, references[sector, "nom", "T-"])))

        # Frozen density: the driven run never leaves its initial density.
        claims = _trajectory_id(sector, "nom", "T+")
        frozen = {**plus, "n": np.repeat(plus["n"][:1], plus["n"].shape[0], axis=0)}
        results.append(_result("frozen_density", sector, claims,
                               evaluate(claims, frozen, references[sector, "nom", "T+"])))

        # One-interval shifts: the state is propagated with the pulse one row away from where
        # the stored drive says it is.
        system = solver_idea.build_system(FAMILY, sector, "nom")
        state, _ = solver_idea.ground_state(system)
        late = solver_idea.trajectory(system, state, shifted(recipes.drive(FAMILY, "T+", "nom"), 1),
                                      recipes.VARIANTS["nom"].dt_au)
        results.append(_result("shift_late_nominal", sector, claims,
                               evaluate(claims, _with_reduced(plus, late),
                                        references[sector, "nom", "T+"])))
        claims = _trajectory_id(sector, "k40", "D+")
        diagnostic_u, dt_au = recipes.drive(FAMILY, "D+", "k40"), recipes.VARIANTS["k40"].dt_au
        for name, intervals in (("shift_early_diagnostic", -1), ("shift_late_diagnostic", 1)):
            moved = solver_idea.trajectory(system, state, shifted(diagnostic_u, intervals), dt_au)
            results.append(_result(name, sector, claims,
                                   evaluate(claims, _with_reduced(diagnostic, moved),
                                            references[sector, "k40", "D+"])))

        # Norm loss: the right drive, with the state scaled in RAM before it is reduced.
        psi_t = solver_idea.evolve(system, state, diagnostic_u, dt_au)
        psi_t *= np.sqrt(1 - NORM_LOSS)
        lossy = observables.reduce(psi_t, recipes.grid("k40"), sector)
        del psi_t
        results.append(_result("norm_loss", sector, claims,
                               evaluate(claims, _with_reduced(diagnostic, lossy),
                                        references[sector, "k40", "D+"])))
        del system, state
        results.append(state_field_fault(sector, diagnostic))
    return results


def state_field_fault(sector: str, payload: dict | None = None) -> dict:
    """Offer the writer a payload with a state-shaped extra field and confirm nothing is written.

    Two disguises are tried: a complex array, and a real array of configuration-space size
    under a diagnostic-sounding name. The arrays are random numbers, never a state.
    """
    if payload is None:
        import synthetic  # a stand-in payload when the run has none to offer
        payload = synthetic.make_trajectory(sector, family_id=FAMILY, variant="k40", drive_id="D+")
    rng = np.random.default_rng(STAND_IN_SEED)
    n_points = payload["x"].size
    shape = (n_points,) * schema.N_ELECTRONS[sector]
    disguises = {
        "psi": rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        "pair_density_diagnostic": rng.random((n_points, n_points)),
    }
    rejected, files_created = [], 0
    for key, array in disguises.items():
        with tempfile.TemporaryDirectory() as scratch:
            try:
                writer.write_trajectory(Path(scratch), {**payload, key: array})
            except writer.RejectedPayload:
                rejected.append(key)
            files_created += len(list(Path(scratch).iterdir()))
    caught = len(rejected) == len(disguises) and files_created == 0
    return {"fault": "state_field_at_writer", "sector": sector,
            "claims_to_be": str(payload["trajectory_id"]),
            "failed_checks": ["writer.check_payload"] if caught else [],
            "worst_values": {"fields_rejected": len(rejected), "files_created": files_created},
            "caught": caught, "serialised": files_created > 0}
