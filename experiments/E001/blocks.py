"""Residual blocks for the E001 checkers: one measured series against one threshold.

A block is one check applied to one case: a quantity at every frame (or a single value), the
limit it is held to and whether the check is mandatory. The checkers build blocks, the
verdict and the headline numbers are derived from them, and they are written out as the
residual table of section 9 of brief.md, one row per case, check and frame. Missing evidence
is a block of its own with a reason, and it never counts as a pass.

Hartree atomic units. Densities in bohr^-1, times in a.u.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

import schema
from distance import density_distance

# Limits of section 3 of brief.md, "Every output".
NUMBER_TOL = 1e-8
NORM_TOL = 1e-8
MIN_DENSITY_PER_BOHR = -1e-12
# Limit on every density comparison of sections 3 and 4.
DISTANCE_TOL = 1e-6

CSV_COLUMNS = ("stage", "run_id", "family", "sector", "drive", "grid", "comparison_id", "step",
               "time_au", "quantity", "units", "measured", "threshold", "status", "reason")


class Block(NamedTuple):
    """One check on one case.

    direction "max" passes where value <= threshold, "min" where value >= threshold, and
    "info" records a diagnostic with no decision. `steps` and `times_au` are empty for a single
    value that belongs to no frame. A block with no values is missing evidence and carries the
    reason.
    """

    comparison_id: str
    family: str
    sector: str
    drive: str
    grid: str
    quantity: str
    units: str
    threshold: float | None
    direction: str
    mandatory: bool
    values: np.ndarray
    steps: np.ndarray
    times_au: np.ndarray
    reason: str = ""

    @property
    def case(self) -> str:
        parts = (self.family, self.sector, self.grid, self.drive)
        return ".".join(part for part in parts if part) or "run"

    @property
    def missing(self) -> bool:
        return self.values.size == 0

    def passes(self) -> np.ndarray:
        """Return, for each value, whether it meets the threshold. NaN never passes."""
        if self.direction == "info":
            return np.ones(self.values.shape, dtype=bool)
        if self.direction == "max":
            return self.values <= self.threshold
        if self.direction == "min":
            return self.values >= self.threshold
        raise ValueError(f"Unknown direction {self.direction!r}")

    @property
    def ok(self) -> bool:
        """True when the evidence exists and every value passes."""
        return not self.missing and bool(self.passes().all())


def ids_of(trajectory_id: str) -> dict[str, str]:
    """Return the family, sector, grid and drive of a trajectory ID as block fields."""
    family, sector, variant, drive = schema.parse_trajectory_id(trajectory_id)
    return {"family": family, "sector": sector, "grid": variant, "drive": drive}


def frame_block(trajectory_id: str, comparison_id: str, quantity: str, units: str,
                values: np.ndarray, times_au: np.ndarray, threshold: float | None,
                direction: str, *, mandatory: bool = True, first_step: int = 0) -> Block:
    """Build a block with one value per frame, starting at frame `first_step`."""
    values = np.asarray(values, dtype=np.float64)
    steps = first_step + np.arange(values.size)
    return Block(comparison_id, quantity=quantity, units=units, threshold=threshold,
                 direction=direction, mandatory=mandatory, values=values, steps=steps,
                 times_au=np.asarray(times_au, dtype=np.float64)[steps], **ids_of(trajectory_id))


def value_block(trajectory_id: str, comparison_id: str, quantity: str, units: str, value: float,
                threshold: float | None, direction: str, *, mandatory: bool = True) -> Block:
    """Build a block holding one value that belongs to the whole case and to no frame."""
    return Block(comparison_id, quantity=quantity, units=units, threshold=threshold,
                 direction=direction, mandatory=mandatory, values=np.array([float(value)]),
                 steps=np.array([], dtype=int), times_au=np.array([]), **ids_of(trajectory_id))


def scope_block(comparison_id: str, quantity: str, units: str, value: float,
                threshold: float | None, direction: str, *, family: str = "", sector: str = "",
                grid: str = "", drive: str = "", mandatory: bool = True, reason: str = "") -> Block:
    """Build a one-value block for something wider than a trajectory: a system, a family, a
    sector or the whole run. Fields that do not apply stay empty. Pass NaN with a reason to
    record that the value could not be measured, which fails a threshold."""
    return Block(comparison_id, family, sector, drive, grid, quantity, units, threshold,
                 direction, mandatory, np.array([float(value)]), np.array([], dtype=int),
                 np.array([]), reason)


def missing_block(trajectory_id: str, comparison_id: str, quantity: str, units: str,
                  threshold: float | None, reason: str, *, mandatory: bool = True) -> Block:
    """Build a block that records evidence which should exist and does not."""
    return Block(comparison_id, quantity=quantity, units=units, threshold=threshold,
                 direction="max", mandatory=mandatory, values=np.array([]),
                 steps=np.array([], dtype=int), times_au=np.array([]), reason=reason,
                 **ids_of(trajectory_id))


def output_blocks(trajectory_id: str, trajectory: dict[str, np.ndarray]) -> list[Block]:
    """Check one stored trajectory against "Every output" of section 3.

    Particle number from the stored density, norm from the stored squared norm, and the
    smallest density, at every frame. Nothing is renormalised.
    """
    sector = ids_of(trajectory_id)["sector"]
    x, t, n = trajectory["x"], trajectory["t"], trajectory["n"]
    dx_bohr = x[1] - x[0]
    number_error = np.abs(dx_bohr * n.sum(axis=1) - schema.N_ELECTRONS[sector])
    return [
        frame_block(trajectory_id, "output.number", "abs(particle number - N)", "1",
                    number_error, t, NUMBER_TOL, "max"),
        frame_block(trajectory_id, "output.norm", "abs(norm2 - 1)", "1",
                    np.abs(trajectory["norm2"] - 1), t, NORM_TOL, "max"),
        frame_block(trajectory_id, "output.min_density", "min density", "bohr^-1",
                    n.min(axis=1), t, MIN_DENSITY_PER_BOHR, "min"),
    ]


def distance_block(trajectory_id: str, comparison_id: str, n: np.ndarray, other: np.ndarray,
                   trajectory: dict[str, np.ndarray], *, mandatory: bool = True,
                   threshold: float | None = DISTANCE_TOL, first_step: int = 0) -> Block:
    """Return D(n, other) at every frame, held to the density limit of the brief."""
    sector = ids_of(trajectory_id)["sector"]
    x = trajectory["x"]
    d = density_distance(n, other, x[1] - x[0], schema.N_ELECTRONS[sector])
    direction = "info" if threshold is None else "max"
    return frame_block(trajectory_id, comparison_id, "D", "1", d, trajectory["t"], threshold,
                       direction, mandatory=mandatory, first_step=first_step)


def summarise(blocks: list[Block]) -> list[dict]:
    """Reduce blocks to one record per check: status, the worst case and the first failure.

    The worst value is the one furthest on the failing side of its threshold. The first
    failure is the failing row with the earliest frame, then the earliest case. Both come
    from the rows themselves, so the headline numbers cannot disagree with the table.
    """
    records = []
    for comparison_id in dict.fromkeys(block.comparison_id for block in blocks):
        group = [block for block in blocks if block.comparison_id == comparison_id]
        present = [block for block in group if not block.missing]
        missing = [block for block in group if block.missing]
        head = group[0]
        record = {
            "id": comparison_id, "quantity": head.quantity, "units": head.units,
            "threshold": head.threshold, "direction": head.direction,
            "mandatory": head.mandatory, "cases": len(group),
            "rows": int(sum(block.values.size for block in present)),
            "missing": [{"case": block.case, "reason": block.reason} for block in missing],
            "worst": None, "first_failure": None,
        }
        if present:
            sign = -1.0 if head.direction == "min" else 1.0
            worst = max(present, key=lambda block: _ranked(block, sign).max())
            record["worst"] = _locate(worst, int(_ranked(worst, sign).argmax()))
            failures = []
            for order, block in enumerate(present):
                failing = np.flatnonzero(~block.passes())
                if failing.size:
                    step = int(block.steps[failing[0]]) if block.steps.size else -1
                    failures.append((step, order, block, int(failing[0])))
            if failures:
                _, _, block, index = min(failures, key=lambda item: item[:2])
                record["first_failure"] = _locate(block, index)
        if head.direction == "info":
            record["status"] = "INFO"
        elif missing:
            record["status"] = "MISSING"
        else:
            record["status"] = "PASS" if all(block.ok for block in present) else "FAIL"
        records.append(record)
    return records


def _ranked(block: Block, sign: float) -> np.ndarray:
    """Return a block's values ordered so that larger is worse. A value that could not be
    measured ranks worst of all."""
    return np.where(np.isnan(block.values), np.inf, sign * block.values)


def _locate(block: Block, index: int) -> dict:
    """Describe one value of a block: its case, frame, time and value.

    A value that could not be measured is reported as None, with the block's reason.
    """
    in_frame = block.steps.size > 0
    value = float(block.values[index])
    located = {"case": block.case, "step": int(block.steps[index]) if in_frame else None,
               "time_au": float(block.times_au[index]) if in_frame else None,
               "value": None if np.isnan(value) else value}
    if block.reason:
        located["reason"] = block.reason
    return located


def mandatory_failures(blocks: list[Block]) -> list[str]:
    """Return the IDs of mandatory checks that fail or lack evidence."""
    return [record["id"] for record in summarise(blocks)
            if record["mandatory"] and record["status"] in ("FAIL", "MISSING")]


def strict_json(value):
    """Return a copy that is strict JSON: NumPy types converted, and a number that could not be
    measured (NaN or infinity) written as null instead of a token JSON does not define."""
    if isinstance(value, dict):
        return {str(key): strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return strict_json(value.tolist())
    if isinstance(value, np.generic):
        return strict_json(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_csv(path: Path, blocks: list[Block], stage: str, run_id: str) -> int:
    """Write the residual table, one row per case, check and frame. Returns the row count.

    Missing evidence is written as a row with empty measured value, status MISSING and the
    reason. Creation is exclusive: a check never overwrites an earlier table.
    """
    rows = 0
    with path.open("x", newline="", encoding="utf-8") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(CSV_COLUMNS)
        for block in blocks:
            head = [stage, run_id, block.family, block.sector, block.drive, block.grid,
                    block.comparison_id]
            threshold = "" if block.threshold is None else f"{block.threshold:.6e}"
            if block.missing:
                out.writerow([*head, "", "", block.quantity, block.units, "", threshold,
                              "MISSING", block.reason])
                rows += 1
                continue
            passes = block.passes()
            for index, value in enumerate(block.values):
                in_frame = block.steps.size > 0
                if block.direction == "info":
                    status = "INFO"
                else:
                    status = "PASS" if passes[index] else "FAIL"
                out.writerow([*head, int(block.steps[index]) if in_frame else "",
                              f"{block.times_au[index]:.6f}" if in_frame else "",
                              block.quantity, block.units, f"{value:.9e}", threshold, status,
                              block.reason])
                rows += 1
    return rows
