"""Check an E001 run against section 3 (stage a) or section 4 (stage b) of brief.md.

Run from the project root after run.py:

    python experiments/E001/check.py --stage a --run-dir runs/E001/cal-001
    python experiments/E001/check.py --stage b --run-dir runs/E001/pilot-001 --calibration runs/E001/cal-001

The checker reads the stored archives and nothing the generator kept in memory. What a case
should contain is stated here a second time, from the brief: the grids and the calibration
pulses as literals, and the pilot table parsed from the csv block of brief.md itself. It never
takes an expected array from recipes.py, the module that generated the run.

Each check produces residual blocks. The verdict, the first failure and the worst case are
derived from those blocks, and they are written as residuals.csv beside outcome.json in a new
checks/<check-id>/ directory. A missing trajectory is missing evidence and fails. The exit
status is nonzero when any mandatory check fails. Hartree atomic units.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np

import blocks
import calibration
import evidence
import families
import faults
import independent
import manifest
import run as generator
import schema
import validate
import windows
from blocks import Block, DISTANCE_TOL
from distance import density_distance

log = logging.getLogger("e001.check")

BRIEF = Path(__file__).with_name("brief.md")
FROZEN_HASHES = Path(__file__).with_name("review") / "independent_outputs.sha256"

# Grids and time steps of sections 2 to 4, restated from the brief: interior points, wall
# position in bohr, time step in a.u. and number of intervals. dx = 2 * wall / (points + 1).
VARIANTS = {"nom": (128, 12.9, 0.05, 640), "red": (32, 12.9, 0.05, 640),
            "wide": (168, 16.9, 0.05, 640), "fine": (257, 12.9, 0.05, 640),
            "hdt": (128, 12.9, 0.025, 1280), "k40": (128, 12.9, 0.05, 40)}
SECTORS = ("1e", "2e")

# Section 3. The anchor's tilt and the intervals on which each calibration drive is nonzero.
CALIBRATION_FAMILY = "CAL"
CALIBRATION_SLOPE_HA_PER_BOHR = 0.05
CALIBRATION_DRIVES = {"nom": ("Z", "T+", "T-", "T+U"), "red": ("Z", "T+", "T-"), "k40": ("D+",)}
CALIBRATION_ACTIVE = {"Z": None, "T+": (0, 19), "T-": (0, 19), "T+U": (0, 19), "D+": (5, 24)}

# Section 4.
PILOT_DRIVES = ("Z", "T+", "T-", "B+", "B-", "L", "W")
SENTINELS = ("S3", "D3", "A3")
RESOLUTION_VARIANTS = ("wide", "fine", "hdt")
RESOLUTION_DRIVES = ("Z", "B+")
READINESS_RATIO = 0.10
LOCAL_AMPLITUDE_HA, LOCAL_OFFSET_BOHR, LOCAL_WIDTH_BOHR, DEEPEN_FACTOR = 0.08, 0.5, 0.55, 0.04

# Admission limits of section 2.
RESIDUAL_TOL_HA, STATE_NORM_TOL, EXCHANGE_TOL, NODE_TOL, GAP_MIN_HA = 1e-9, 1e-10, 1e-10, 1e-10, 1e-4

# The stored inputs must be the brief's arrays to this accuracy.
INPUT_ATOL = 1e-12
# Width of the strip next to each wall whose population the box study reports, in bohr.
EDGE_STRIP_BOHR = 1.0


class Run(NamedTuple):
    """A run directory as the checker sees it.

    `unreadable` collects, per trajectory ID, why an archive that exists could not be loaded.
    `manifest_problem` says why a manifest that exists could not be read.
    """

    run_dir: Path
    run_id: str
    record: dict | None
    manifest: dict | None
    archives: dict[str, Path]
    unreadable: dict[str, str]
    manifest_problem: str | None

    def trajectory(self, trajectory_id: str) -> dict[str, np.ndarray] | None:
        """Load one stored trajectory, or return None when it is absent or cannot be read.

        A damaged archive is recorded in `unreadable` and treated as missing evidence, so the
        check finishes with a failure on record instead of stopping half way.
        """
        path = self.archives.get(trajectory_id)
        if path is None or trajectory_id in self.unreadable:
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                return {key: archive[key] for key in archive.files}
        except (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile) as error:
            self.unreadable[trajectory_id] = f"{type(error).__name__}: {error}"
            return None


def load_run(run_dir: Path) -> Run:
    """Open a run directory without trusting it: archives are found by listing the folder."""
    record_path, manifest_path = run_dir / "run.json", run_dir / "manifest.json"
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else None
    document, manifest_problem = None, None
    if manifest_path.exists():
        try:
            document = manifest.load(manifest_path)
        except (OSError, ValueError, TypeError) as error:
            manifest_problem = f"{type(error).__name__}: {error}"
    archives = {}
    for path in sorted((run_dir / "trajectories").glob("*.npz")):
        try:
            archives[schema.trajectory_id_from_archive_name(path.name)] = path
        except ValueError:
            continue  # the storage audit reports a file with a name outside the grammar
    return Run(run_dir, run_dir.name, record, document, archives, {}, manifest_problem)


def tid(family: str, sector: str, variant: str, drive: str) -> str:
    return schema.make_trajectory_id(schema.make_system_id(family, sector, variant), drive)


def expected_grid(variant: str) -> tuple[np.ndarray, np.ndarray]:
    """Return x in bohr and t in a.u. for a variant, from the literals above."""
    n_points, wall_bohr, dt_au, n_intervals = VARIANTS[variant]
    dx_bohr = 2 * wall_bohr / (n_points + 1)
    return -wall_bohr + dx_bohr * np.arange(1, n_points + 1), dt_au * np.arange(n_intervals + 1)


def gaussian(x_bohr: np.ndarray, centre_bohr: float, width_bohr: float) -> np.ndarray:
    """g(x, c, w) = exp(-(x - c)^2 / (2 w^2)), the convention of section 4."""
    return np.exp(-((x_bohr - centre_bohr) ** 2) / (2 * width_bohr**2))


def pilot_table() -> dict[str, dict]:
    """Parse the twelve pilot families from the csv block of brief.md.

    Returns family ID -> class, wells as (depth Ha, centre bohr, width bohr) triples, tilt F in
    Ha/bohr, pulse length m and second pulse start q in intervals.
    """
    text = BRIEF.read_text(encoding="utf-8")
    match = re.search(r"```csv\n(id,class,A1,c1,w1,A2,c2,w2,F,m,q\n.*?)```", text, re.DOTALL)
    if match is None:
        raise RuntimeError("brief.md has no pilot table")
    table = {}
    for line in match.group(1).strip().splitlines()[1:]:
        cells = line.split(",")
        wells = [tuple(float(v) for v in cells[2:5])]
        if cells[5]:
            wells.append(tuple(float(v) for v in cells[5:8]))
        table[cells[0]] = {"class": cells[1], "wells": tuple(wells), "tilt": float(cells[8]),
                           "m": int(cells[9]), "q": int(cells[10])}
    return table


def expected_v0(wells: tuple, x_bohr: np.ndarray) -> np.ndarray:
    """v0(x) = -sum_r A_r g(x, c_r, w_r) in hartree."""
    return -sum(depth * gaussian(x_bohr, centre, width) for depth, centre, width in wells)


def expected_pilot_drive(row: dict, drive_id: str, variant: str) -> np.ndarray:
    """Return u of section 4 for one pilot family, shape (K, G), in hartree.

    On the half-step variant each original row is repeated twice, so the physical drive is
    unchanged.
    """
    x, t = expected_grid(variant)
    repeat = 2 if variant == "hdt" else 1
    k = np.arange((t.size - 1) // repeat)
    first = (k < row["m"]).astype(float)
    second = ((k >= row["q"]) & (k < row["q"] + row["m"])).astype(float)
    tilt = row["tilt"] * x
    rightmost = max(centre for _, centre, _ in row["wells"])
    profiles = {
        "Z": (0 * first, tilt), "T+": (first, tilt), "T-": (-first, tilt),
        "B+": (first - second, tilt), "B-": (second - first, tilt),
        "L": (first, LOCAL_AMPLITUDE_HA * gaussian(x, rightmost + LOCAL_OFFSET_BOHR,
                                                  LOCAL_WIDTH_BOHR)),
        "W": (first, DEEPEN_FACTOR * expected_v0(row["wells"], x)),
    }
    in_time, in_space = profiles[drive_id]
    return np.repeat(np.outer(in_time, in_space), repeat, axis=0)


def active_intervals(u: np.ndarray) -> tuple[int, int] | None:
    """Return the first and last interval on which a drive is nonzero, or None for no drive."""
    rows = np.flatnonzero(np.abs(u).max(axis=1) > 0)
    return (int(rows[0]), int(rows[-1])) if rows.size else None


def input_blocks(trajectory_id: str, trajectory: dict, x: np.ndarray, t: np.ndarray,
                 v0: np.ndarray, u: np.ndarray | None) -> list[Block]:
    """Hold the stored grid, times, potential and drive to the arrays the brief defines.

    This is "correct shapes, units, intervals and ordering" for a case. A wrong shape is
    reported as a value that cannot be measured.
    """
    result = []
    expected = {"x": (x, "bohr"), "t": (t, "a.u."), "v0": (v0, "hartree")}
    if u is not None:
        expected["u"] = (u, "hartree")
    for name, (want, units) in expected.items():
        have = trajectory[name]
        ids = blocks.ids_of(trajectory_id)
        if have.shape != want.shape:
            result.append(blocks.scope_block(
                f"input.{name}", f"max abs({name} - brief)", units, float("nan"), INPUT_ATOL,
                "max", reason=f"shape {have.shape}, expected {want.shape}", **ids))
        else:
            result.append(blocks.value_block(
                trajectory_id, f"input.{name}", f"max abs({name} - brief)", units,
                float(np.abs(have - want).max()), INPUT_ATOL, "max"))
    return result


def admission_blocks(run: Run, system_id: str) -> list[Block]:
    """Hold a system's recorded ground state to section 2, and fail on any recorded rejection.

    The measured diagnostics are held to their limits one by one. The last block is the
    admission decision itself, with the generator's reasons: a state can be rejected for an
    ordering, phase, shape or finiteness reason while every number here is inside its limit,
    and a family with a rejected state is quarantined and has no trajectory to check. Without
    this block such a run would have nothing left that could fail.
    """
    family, sector, variant = system_id.split(".")
    scope = {"family": family, "sector": sector, "grid": variant}
    admission = ((run.record or {}).get("admissions") or {}).get(system_id)
    limits = [("residual_ha", "eigenpair residual", "hartree", RESIDUAL_TOL_HA, "max"),
              ("norm_error", "abs(state norm - 1)", "1", STATE_NORM_TOL, "max"),
              ("min_signed_amplitude", "smallest signed amplitude", "a.u.", -NODE_TOL, "min"),
              ("max_imaginary_amplitude", "largest imaginary amplitude", "a.u.", NODE_TOL, "max"),
              ("gap_ha", "excitation gap", "hartree", GAP_MIN_HA, "min"),
              ("energy_error_ha", "abs(iDEA energy - independent lowest energy)", "hartree",
               RESIDUAL_TOL_HA, "max")]
    if sector == "2e":
        limits.append(("exchange_asymmetry", "exchange asymmetry", "a.u.", EXCHANGE_TOL, "max"))
    result = []
    for key, quantity, units, threshold, direction in limits:
        value = float("nan") if admission is None or admission.get(key) is None else admission[key]
        reason = "" if admission is not None else "no admission record in run.json"
        result.append(blocks.scope_block(f"admission.{key}", quantity, units, value, threshold,
                                         direction, reason=reason, **scope))
    if admission is None:
        admitted, reason = float("nan"), "no admission record in run.json"
    else:
        admitted = 1.0 if admission.get("admitted") is True else 0.0
        reason = "; ".join(admission.get("reasons") or []) or (
            "" if admitted else "rejected with no reason recorded")
    result.append(blocks.scope_block("admission.admitted", "ground state admitted", "1 = yes",
                                     admitted, 1, "min", reason=reason, **scope))
    return result


def absent(trajectory_id: str, run: Run, comparison_id: str, quantity: str = "D",
           units: str = "1", threshold: float | None = DISTANCE_TOL) -> Block:
    """Record that a comparison could not be made because a trajectory is not stored."""
    family = schema.parse_trajectory_id(trajectory_id)[0]
    record = run.record or {}
    if family in record.get("quarantined", {}):
        reason = f"family {family} is quarantined: {record['quarantined'][family]}"
    elif trajectory_id in record.get("not_admitted", {}):
        reason = f"ground state not admitted: {record['not_admitted'][trajectory_id]}"
    elif trajectory_id in run.unreadable:
        reason = f"archive cannot be read: {run.unreadable[trajectory_id]}"
    else:
        reason = "trajectory archive not found"
    return blocks.missing_block(trajectory_id, comparison_id, quantity, units, threshold, reason)


def storage_blocks(run: Run) -> tuple[list[Block], dict]:
    """Audit the run directory: allowlisted files only, no state, and files as the manifest
    lists them. Returns the blocks and the audit summary."""
    tree = validate.audit_run_tree(run.run_dir)
    result = [
        blocks.scope_block("storage.state_files", "files that hold or could hold a state",
                           "files", tree["state_files"], 0, "max"),
        blocks.scope_block("storage.problems", "storage audit problems", "problems",
                           len(tree["problems"]), 0, "max",
                           reason="; ".join(tree["problems"][:5])),
    ]
    if run.manifest is None:
        reason = (f"the manifest cannot be read: {run.manifest_problem}" if run.manifest_problem
                  else "no manifest: the run did not complete")
        result.append(blocks.scope_block("storage.manifest", "manifest problems", "problems",
                                         float("nan"), 0, "max", reason=reason))
    else:
        problems = manifest.verify(run.run_dir, run.manifest)
        result.append(blocks.scope_block("storage.manifest", "manifest problems", "problems",
                                         len(problems), 0, "max", reason="; ".join(problems[:5])))
    return result, tree


# --------------------------------------------------------------------------------------------
# Stage a
# --------------------------------------------------------------------------------------------

def calibration_ids() -> list[str]:
    """Return the sixteen trajectory IDs of the calibration."""
    return [tid(CALIBRATION_FAMILY, sector, variant, drive) for sector in SECTORS
            for variant, drives in CALIBRATION_DRIVES.items() for drive in drives]


def reference_name(sector: str, variant: str, drive: str, kind: str) -> str:
    """Return the file name of an independent output, as the reviewer named its frozen ones."""
    return f"{sector}.{variant}.{drive.replace('+', 'p').replace('-', 'm')}.{kind}.npz"


def stage_a(run: Run, check_dir: Path) -> tuple[list[Block], dict]:
    """Run every check of section 3 on a calibration run."""
    result, extra = [], {"diagnostics": {}, "kernels": dict(independent.KERNELS)}
    storage, tree = storage_blocks(run)
    result += storage
    independent_dir = check_dir / "independent"
    independent_dir.mkdir()
    references: dict[tuple[str, str, str], dict] = {}

    for sector in SECTORS:
        for variant in CALIBRATION_DRIVES:
            result += admission_blocks(run, schema.make_system_id(CALIBRATION_FAMILY, sector,
                                                                  variant))
        for variant, drives in CALIBRATION_DRIVES.items():
            for drive in drives:
                trajectory_id = tid(CALIBRATION_FAMILY, sector, variant, drive)
                # One propagation gives the density and the diagnostics of the independent route.
                reference = independent.observables(sector, variant, drive)
                references[sector, variant, drive] = reference
                np.savez(independent_dir / reference_name(sector, variant, drive, "reference"),
                         **{key: reference[key] for key in ("x", "t", "v0", "u", "n")})
                stored = run.trajectory(trajectory_id)
                if stored is None:
                    result += [absent(trajectory_id, run, check) for check in
                               ("output.number", "independent.reference")]
                    continue
                result += blocks.output_blocks(trajectory_id, stored)
                result += independent_blocks(trajectory_id, stored, reference, "reference")
                try:
                    second = independent.cross_check(sector, variant, drive)
                except NotImplementedError:
                    second = None
                if second is not None:
                    np.savez(independent_dir / reference_name(sector, variant, drive,
                                                              "cross_check"),
                             **{key: second[key] for key in ("x", "t", "v0", "u", "n")})
                    result += independent_blocks(trajectory_id, stored, second, "cross_check")
                timing, tilt = timing_blocks(trajectory_id, stored)
                result += timing
                if tilt is not None:
                    extra["diagnostics"][trajectory_id] = tilt
                result += diagnostic_blocks(trajectory_id, stored, reference)

        result += symmetry_blocks(run, sector)
        result += energy_blocks(run, sector)

    extra["frozen_hashes"] = compare_frozen_hashes(independent_dir)
    extra["faults"] = faults.planted_faults(
        {key: run.trajectory(tid(CALIBRATION_FAMILY, *key)) for key in references}, references,
        evaluate_candidate)
    for fault in extra["faults"]:
        result.append(blocks.scope_block(
            f"fault.{fault['fault']}", "mandatory checks that reject the planted fault", "checks",
            len(fault["failed_checks"]), 1, "min", family=CALIBRATION_FAMILY,
            sector=fault["sector"], reason=", ".join(fault["failed_checks"]) or "not rejected"))
    extra["storage"] = tree
    return result, extra


def independent_blocks(trajectory_id: str, stored: dict, reference: dict, kind: str) -> list[Block]:
    """Compare a stored trajectory with an independent result through the reviewer's own code.

    The reviewer's comparison first confirms that both sides describe the same grid, times,
    potential and drive, so an agreement in density cannot come from a shared wrong input.
    """
    sector = blocks.ids_of(trajectory_id)["sector"]
    comparison = calibration.compare_case(stored, reference, sector, limit=DISTANCE_TOL)
    mismatches = [item["key"] for item in comparison["input_mismatches"]]
    result = [blocks.value_block(
        trajectory_id, f"independent.{kind}.inputs", "inputs that differ from the independent route",
        "arrays", len(mismatches), 0, "max")]
    if comparison["density_comparable"]:
        # The reviewer reports a non-finite distance as None. NaN fails the limit here.
        d = np.array([np.nan if value is None else value for value in comparison["d"]])
        result.append(blocks.frame_block(trajectory_id, f"independent.{kind}", "D", "1", d,
                                         stored["t"], DISTANCE_TOL, "max"))
    else:
        result.append(blocks.missing_block(trajectory_id, f"independent.{kind}", "D", "1",
                                           DISTANCE_TOL, comparison["density_problem"]))
    return result


def timing_blocks(trajectory_id: str, stored: dict) -> tuple[list[Block], dict | None]:
    """Hold a calibration case to the intervals section 3 names, in its drive and its response.

    The stored drive must be nonzero on exactly the brief's intervals. For a tilt, the first
    moment must then show the switch on and off at the frames those intervals imply. "Within
    one frame" is read as exact at one-frame resolution: a tolerance of one frame would accept
    the one-interval shift that the brief requires the checker to reject. Returns the blocks
    and the reviewer's tilt diagnostics, which are recorded whole.
    """
    ids = blocks.ids_of(trajectory_id)
    expected, found = CALIBRATION_ACTIVE[ids["drive"]], active_intervals(stored["u"])
    if expected is None:
        return [blocks.value_block(trajectory_id, "timing.active_intervals",
                                   "nonzero drive rows where none belong", "rows",
                                   0 if found is None else found[1] - found[0] + 1, 0, "max")], None
    if found is None:
        return [blocks.missing_block(trajectory_id, "timing.first_active", "interval offset",
                                     "intervals", 0, "the stored drive is zero everywhere")], None
    result = [
        blocks.value_block(trajectory_id, "timing.first_active",
                           "abs(first nonzero interval - brief)", "intervals",
                           abs(found[0] - expected[0]), 0, "max"),
        blocks.value_block(trajectory_id, "timing.last_active",
                           "abs(last nonzero interval - brief)", "intervals",
                           abs(found[1] - expected[1]), 0, "max"),
    ]
    slope = CALIBRATION_SLOPE_HA_PER_BOHR * (-1 if ids["drive"] == "T-" else 1)
    tilt = calibration.tilt_diagnostics(stored, ids["sector"], slope_ha_per_bohr=slope,
                                        first_active=expected[0], last_active=expected[1])
    switch = tilt["switch"]
    for name, quantity in (("departure", "first frame that leaves the initial first moment"),
                           ("on", "frame of the switch-on jump in acceleration"),
                           ("off", "frame of the switch-off jump in acceleration")):
        error = switch[f"frame_error_{name}"]
        result.append(blocks.scope_block(
            f"timing.switch_{name}", f"abs({quantity} - brief)", "frames",
            float("nan") if error is None else abs(error), 0, "max",
            reason="" if error is not None else "the first moment shows no such frame", **ids))
    first = tilt["first_moment"]
    result.append(blocks.value_block(
        trajectory_id, "diagnostic.response_sign", "first moment moves against the tilt", "1 = yes",
        1.0 if first["sign_opposite_to_slope"] else 0.0, None, "info", mandatory=False))
    result.append(blocks.value_block(
        trajectory_id, "diagnostic.first_step_ratio", "first driven step over the lattice "
        "double-commutator prediction", "1", first["first_step"]["measured_over_leading"], None,
        "info", mandatory=False))
    result.append(blocks.value_block(
        trajectory_id, "diagnostic.work_energy", "largest work-energy residual", "hartree",
        max(segment["max_abs_residual_ha"] for segment in tilt["work_energy"]), None, "info",
        mandatory=False))
    return result, tilt


def diagnostic_blocks(trajectory_id: str, stored: dict, reference: dict) -> list[Block]:
    """Compare the stored diagnostics with the independent route's, frame by frame.

    The brief sets no limit on these fields, so the differences are recorded and decide
    nothing. They cover what no density check can see: a reversed time direction changes only
    the sign of the flux.
    """
    result = []
    for name, units in (("j_link", "a.u.^-1"), ("X2", "bohr^2"), ("N_left", "1"),
                        ("E_kin", "hartree"), ("E_int", "hartree"), ("P_same", "1")):
        if name not in stored or name not in reference or stored[name].shape != reference[name].shape:
            continue
        difference = np.abs(stored[name] - reference[name])
        if difference.ndim == 2:
            difference = difference.max(axis=1)
        result.append(blocks.frame_block(trajectory_id, f"diagnostic.{name}",
                                         f"max abs({name} - independent route)", units, difference,
                                         stored["t"], None, "info", mandatory=False))
    return result


def energy_blocks(run: Run, sector: str) -> list[Block]:
    """Record the adapter's ground-state energies against the reviewer's own, for each grid."""
    result = []
    for variant in ("nom", "red"):
        system_id = schema.make_system_id(CALIBRATION_FAMILY, sector, variant)
        admission = ((run.record or {}).get("admissions") or {}).get(system_id)
        if admission is None or admission.get("energy_ha") is None:
            continue
        theirs = independent.lowest_energies(sector, variant)
        scope = {"family": CALIBRATION_FAMILY, "sector": sector, "grid": variant}
        result.append(blocks.scope_block(
            "diagnostic.ground_energy", "abs(iDEA ground energy - independent route)", "hartree",
            abs(admission["energy_ha"] - theirs["E0"]), None, "info", mandatory=False, **scope))
        if admission.get("gap_ha") is not None:
            result.append(blocks.scope_block(
                "diagnostic.gap", "abs(adapter gap - independent route)", "hartree",
                abs(admission["gap_ha"] - theirs["gap"]), None, "info", mandatory=False, **scope))
    return result


def symmetry_blocks(run: Run, sector: str) -> list[Block]:
    """Stationarity, reflection and the uniform potential of section 3, for one sector."""
    result = []
    for variant in ("nom", "red"):
        zero_id = tid(CALIBRATION_FAMILY, sector, variant, "Z")
        zero = run.trajectory(zero_id)
        if zero is None:
            result.append(absent(zero_id, run, "stationarity"))
        else:
            result.append(blocks.distance_block(zero_id, "stationarity", zero["n"], zero["n"][0],
                                                zero))
        plus_id = tid(CALIBRATION_FAMILY, sector, variant, "T+")
        plus, minus = run.trajectory(plus_id), run.trajectory(
            tid(CALIBRATION_FAMILY, sector, variant, "T-"))
        if plus is None or minus is None:
            result.append(absent(plus_id, run, "reflection"))
        else:
            # The anchor is symmetric, so the opposite tilt reversed in space is the same run.
            result.append(blocks.distance_block(plus_id, "reflection", plus["n"],
                                                minus["n"][:, ::-1], plus))
    offset_id = tid(CALIBRATION_FAMILY, sector, "nom", "T+U")
    offset, plain = run.trajectory(offset_id), run.trajectory(
        tid(CALIBRATION_FAMILY, sector, "nom", "T+"))
    if offset is None or plain is None:
        result.append(absent(offset_id, run, "uniform_potential"))
    else:
        result.append(blocks.distance_block(offset_id, "uniform_potential", offset["n"],
                                            plain["n"], offset))
    return result


def evaluate_candidate(trajectory_id: str, candidate: dict, reference: dict) -> list[Block]:
    """Apply to a trajectory held in RAM the checks a stored one gets. Used for planted faults."""
    return (blocks.output_blocks(trajectory_id, candidate)
            + independent_blocks(trajectory_id, candidate, reference, "reference")
            + timing_blocks(trajectory_id, candidate)[0])


def compare_frozen_hashes(independent_dir: Path) -> dict:
    """Compare the independent outputs just recomputed with the hashes the reviewer froze.

    Informational: a different BLAS or machine can change the last bits, and the density
    comparison itself does not depend on this.
    """
    if not FROZEN_HASHES.exists():
        return {"status": "NOT RUN", "reason": f"{FROZEN_HASHES.name} is not in this checkout"}
    frozen = dict(reversed(line.split()) for line in
                  FROZEN_HASHES.read_text(encoding="utf-8").splitlines() if line.strip())
    files = {}
    for path in sorted(independent_dir.glob("*.npz")):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files[path.name] = ("not frozen" if path.name not in frozen
                            else "match" if frozen[path.name] == digest else "differs")
    return {"status": "RUN", "files": files,
            "all_match": bool(files) and all(state == "match" for state in files.values())}


# --------------------------------------------------------------------------------------------
# Stage b
# --------------------------------------------------------------------------------------------

def stage_b(run: Run, family_filter: tuple[str, ...] | None) -> tuple[list[Block], dict]:
    """Run every check of section 4 on a pilot run, and the dataset checks of section 6."""
    table = pilot_table()
    family_ids = [f for f in table if family_filter is None or f in family_filter]
    result, extra = [], {"resolution": {}, "separation": {}}
    storage, tree = storage_blocks(run)
    result += storage
    extra["storage"] = tree

    quarantined = (run.record or {}).get("quarantined", {})
    for family in family_ids:
        row = table[family]
        for sector in SECTORS:
            result += admission_blocks(run, schema.make_system_id(family, sector, "nom"))
        if family in quarantined:
            # Nothing was written for a quarantined family. Its admission blocks above carry
            # the failure, and the coverage record keeps its ID with the reasons.
            continue
        for sector in SECTORS:
            for drive in PILOT_DRIVES:
                trajectory_id = tid(family, sector, "nom", drive)
                stored = run.trajectory(trajectory_id)
                if stored is None:
                    result.append(absent(trajectory_id, run, "output.number",
                                         "abs(particle number - N)", "1", blocks.NUMBER_TOL))
                    continue
                x, t = expected_grid("nom")
                result += blocks.output_blocks(trajectory_id, stored)
                result += input_blocks(trajectory_id, stored, x, t, expected_v0(row["wells"], x),
                                       expected_pilot_drive(row, drive, "nom"))
            result += pilot_symmetry_blocks(run, family, sector, row)
            prefix, separation = branch_blocks(run, family, sector, row)
            result += prefix
            extra["separation"].update(separation)
            if family in SENTINELS:
                study, summary = resolution_blocks(run, family, sector, row)
                result += study
                extra["resolution"][f"{family}.{sector}"] = summary

    dataset, audit = dataset_blocks(run, table, family_ids)
    result += dataset
    extra["dataset"] = audit
    return result, extra


def pilot_symmetry_blocks(run: Run, family: str, sector: str, row: dict) -> list[Block]:
    """Zero-drive stationarity for every system, and reflection where v0 is symmetric."""
    result = []
    zero_id = tid(family, sector, "nom", "Z")
    zero = run.trajectory(zero_id)
    if zero is None:
        result.append(absent(zero_id, run, "stationarity"))
    else:
        result.append(blocks.distance_block(zero_id, "stationarity", zero["n"], zero["n"][0], zero))
    x, _ = expected_grid("nom")
    v0 = expected_v0(row["wells"], x)
    if np.abs(v0 - v0[::-1]).max() <= INPUT_ATOL:
        plus_id = tid(family, sector, "nom", "T+")
        plus, minus = run.trajectory(plus_id), run.trajectory(tid(family, sector, "nom", "T-"))
        if plus is None or minus is None:
            result.append(absent(plus_id, run, "reflection"))
        else:
            result.append(blocks.distance_block(plus_id, "reflection", plus["n"],
                                                minus["n"][:, ::-1], plus))
    return result


def branch_blocks(run: Run, family: str, sector: str, row: dict) -> tuple[list[Block], dict]:
    """Compare each reversal drive B with its tilt T: one past, then different futures.

    The drives must be identical before interval q and differ at q, and the densities must
    agree through frame q, the last frame that the shared past determines. A difference above
    tolerance there would mean leakage of the future or a misaligned drive. The separation
    afterwards is measured and decides nothing.
    """
    result, separation = [], {}
    q = row["q"]
    for sign in "+-":
        branch_id, tilt_id = tid(family, sector, "nom", f"B{sign}"), tid(family, sector, "nom",
                                                                         f"T{sign}")
        branch, tilt = run.trajectory(branch_id), run.trajectory(tilt_id)
        if branch is None or tilt is None:
            result.append(absent(branch_id, run, "branch.density_through_q"))
            continue
        result += [
            blocks.value_block(branch_id, "branch.drive_before_q", "max abs(u_B - u_T) before q",
                               "hartree", float(np.abs(branch["u"][:q] - tilt["u"][:q]).max()),
                               0.0, "max"),
            blocks.value_block(branch_id, "branch.drive_at_q", "max abs(u_B - u_T) at q",
                               "hartree", float(np.abs(branch["u"][q] - tilt["u"][q]).max()),
                               INPUT_ATOL, "min"),
            blocks.distance_block(branch_id, "branch.density_through_q", branch["n"][: q + 1],
                                  tilt["n"][: q + 1], branch),
        ]
        after = blocks.distance_block(branch_id, "branch.separation_after_q", branch["n"][q + 1:],
                                      tilt["n"][q + 1:], branch, mandatory=False, threshold=None,
                                      first_step=q + 1)
        result.append(after)
        separation[branch_id] = {"max_d": float(after.values.max()),
                                 "final_d": float(after.values[-1])}
    return result, separation


def response_ratio(variant_n: np.ndarray, nominal_n: np.ndarray) -> float:
    """Return the induced-response discrepancy of section 4 on a common grid.

    sum |dn_variant - dn_nominal| / sum |dn_nominal| over space and time, with each induced
    response dn(t) = n(t) - n(0) taken from its own run. NaN when the nominal response is
    exactly zero.
    """
    d_variant, d_nominal = variant_n - variant_n[0], nominal_n - nominal_n[0]
    denominator = np.abs(d_nominal).sum()
    return float(np.abs(d_variant - d_nominal).sum() / denominator) if denominator > 0 else float("nan")


def edge_population(n: np.ndarray, x_bohr: np.ndarray, wall_bohr: float) -> tuple[float, float]:
    """Return the largest population, over time, within EDGE_STRIP_BOHR of each wall."""
    dx_bohr = x_bohr[1] - x_bohr[0]
    left = x_bohr <= -wall_bohr + EDGE_STRIP_BOHR + 1e-9
    right = x_bohr >= wall_bohr - EDGE_STRIP_BOHR - 1e-9
    return (float(dx_bohr * n[:, left].sum(axis=1).max()),
            float(dx_bohr * n[:, right].sum(axis=1).max()))


def resolution_blocks(run: Run, family: str, sector: str, row: dict) -> tuple[list[Block], dict]:
    """The resolution study of section 4 for one sentinel and sector.

    Half time step: every second frame against the nominal run, held to the density limit.
    Wider box and finer grid: raw distance at every frame, and for B+ the induced-response
    ratio against the proposed readiness criterion, which informs the scale-up decision and is
    not a mandatory check. Nothing is renormalised or interpolated: the wide box is compared
    on its own grid with the nominal density zero-extended, and the fine grid at the points it
    shares with the nominal one.
    """
    result, summary = [], {}
    n_electrons = schema.N_ELECTRONS[sector]
    nominal_wall = VARIANTS["nom"][1]
    # Each variant is a system of its own, with its own ground state and its own undriven run.
    # Both are held to the same checks as a nominal system, on the variant's own grid, before
    # anything is compared across grids.
    for variant in RESOLUTION_VARIANTS:
        result += admission_blocks(run, schema.make_system_id(family, sector, variant))
        zero_id = tid(family, sector, variant, "Z")
        zero = run.trajectory(zero_id)
        if zero is None:
            result.append(absent(zero_id, run, "stationarity"))
        else:
            result.append(blocks.distance_block(zero_id, "stationarity", zero["n"], zero["n"][0],
                                                zero))
    for drive in RESOLUTION_DRIVES:
        nominal_id = tid(family, sector, "nom", drive)
        nominal = run.trajectory(nominal_id)
        for variant in RESOLUTION_VARIANTS:
            variant_id = tid(family, sector, variant, drive)
            stored = run.trajectory(variant_id)
            if stored is None or nominal is None:
                result.append(absent(variant_id, run, f"resolution.{variant}"))
                continue
            x, t = expected_grid(variant)
            result += blocks.output_blocks(variant_id, stored)
            result += input_blocks(variant_id, stored, x, t, expected_v0(row["wells"], x),
                                   expected_pilot_drive(row, drive, variant))
            entry = {}
            if variant == "hdt":
                common_variant, common_nominal = stored["n"][::2], nominal["n"]
                result.append(blocks.frame_block(
                    variant_id, "resolution.hdt", "D", "1",
                    density_distance(common_variant, common_nominal, x[1] - x[0],
                                            n_electrons), nominal["t"], DISTANCE_TOL, "max"))
            else:
                if variant == "wide":
                    pad = (stored["n"].shape[1] - nominal["n"].shape[1]) // 2
                    common_variant = stored["n"]
                    common_nominal = np.pad(nominal["n"], ((0, 0), (pad, pad)))
                    dx_common = x[1] - x[0]
                    outside = np.abs(x) > nominal_wall
                    entry["max_mass_outside_nominal_box"] = float(
                        dx_common * stored["n"][:, outside].sum(axis=1).max())
                    entry["edge_population_nominal"] = edge_population(nominal["n"], nominal["x"],
                                                                       nominal_wall)
                    entry["edge_population_wide"] = edge_population(stored["n"], x, VARIANTS["wide"][1])
                else:
                    common_variant, common_nominal = stored["n"][:, 1::2], nominal["n"]
                    dx_common = nominal["x"][1] - nominal["x"][0]
                    entry["max_number_error_fine_grid"] = float(np.abs(
                        (x[1] - x[0]) * stored["n"].sum(axis=1) - n_electrons).max())
                    entry["max_number_error_restricted"] = float(np.abs(
                        dx_common * common_variant.sum(axis=1) - n_electrons).max())
                raw = density_distance(common_variant, common_nominal, dx_common, n_electrons)
                result.append(blocks.frame_block(variant_id, f"resolution.{variant}.raw", "D", "1",
                                                 raw, nominal["t"], None, "info", mandatory=False))
                entry["max_raw_d"] = float(raw.max())
                if drive == "B+":
                    ratio = response_ratio(common_variant, common_nominal)
                    entry["response_ratio"] = ratio
                    result.append(blocks.value_block(
                        variant_id, f"resolution.{variant}.response_ratio",
                        "induced-response discrepancy", "1", ratio, READINESS_RATIO, "max",
                        mandatory=False))
            summary[f"{variant}.{drive}"] = entry
    return result, summary


def dataset_blocks(run: Run, table: dict, family_ids: list[str]) -> tuple[list[Block], dict]:
    """Exercise the split and leak code on the pilot, as the software check of section 6.

    All pilot families are development cases. The partition here only proves that the
    isolation code runs on real initial densities and finds nothing shared.
    """
    by_class: dict[str, list[str]] = {}
    for family in table:
        by_class.setdefault(table[family]["class"], []).append(family)
    partition = families.dry_pilot_partition(by_class)
    entries = []
    for family in family_ids:
        for sector in SECTORS:
            zero_id = tid(family, sector, "nom", "Z")
            stored = run.trajectory(zero_id)
            if stored is None:
                continue
            entries.append({
                "family_id": family, "system_id": schema.make_system_id(family, sector, "nom"),
                "sector": sector, "split": partition[family],
                "file_sha256": hashlib.sha256(run.archives[zero_id].read_bytes()).hexdigest(),
                "group": families.group_key(table[family]["wells"]), "x": stored["x"],
                "n0": stored["n"][0]})
    report = families.leak_report(entries)
    # Section 6: K one-step windows with a stationary start, K - 7 without it for eight frames.
    n_intervals, history = VARIANTS["nom"][3], 8
    counts = {"one_step_with_stationary_start": len(windows.valid_intervals(n_intervals, history)),
              "one_step_without": len(windows.valid_intervals(n_intervals, history,
                                                              stationary_start=False))}
    result = [
        blocks.scope_block("dataset.leaks", "overlaps and duplicates across the dry partition",
                           "findings", leak_count(report), 0, "max"),
        blocks.scope_block("dataset.near_duplicates", "pairs for manual near-duplicate review",
                           "pairs", len(report["review"]), None, "info", mandatory=False),
        blocks.scope_block("dataset.window_count", f"abs(one-step windows - {n_intervals})",
                           "windows", abs(counts["one_step_with_stationary_start"] - n_intervals),
                           0, "max"),
        blocks.scope_block("dataset.window_count_unpadded",
                           f"abs(unpadded windows - {n_intervals - history + 1})", "windows",
                           abs(counts["one_step_without"] - (n_intervals - history + 1)), 0, "max"),
    ]
    return result, {"partition": partition, "leak_report": report, "window_counts": counts,
                    "label": "software check on development families, not a benchmark split"}


def leak_count(report: dict) -> int:
    """Count the findings in a leak report that would break isolation."""
    return len(report["overlap"]) + len(report["duplicates"]) + len(report["asymmetric_grids"])


# --------------------------------------------------------------------------------------------
# Outcome
# --------------------------------------------------------------------------------------------

def coverage(run: Run, expected: list[str]) -> dict:
    """Compare the trajectories stored with those the stage plans."""
    record = run.record or {}
    quarantined = sorted(record.get("quarantined", {}))
    excused = [t for t in expected if schema.parse_trajectory_id(t)[0] in quarantined]
    missing = [t for t in expected if t not in run.archives and t not in excused]
    return {"expected": len(expected), "present": len([t for t in expected if t in run.archives]),
            "missing": missing, "quarantined_families": quarantined,
            "quarantined_trajectories": excused,
            "unexpected": sorted(set(run.archives) - set(expected))}


def pilot_ids(family_filter: tuple[str, ...] | None) -> list[str]:
    """Return every trajectory ID stage b plans, the resolution study included."""
    family_ids = [f for f in pilot_table() if family_filter is None or f in family_filter]
    ids = [tid(f, s, "nom", d) for f in family_ids for s in SECTORS for d in PILOT_DRIVES]
    ids += [tid(f, s, v, d) for f in family_ids if f in SENTINELS for s in SECTORS
            for d in RESOLUTION_DRIVES for v in RESOLUTION_VARIANTS]
    return ids


def next_check_dir(run_dir: Path) -> Path:
    """Create and return a new checks/check-NNN directory. A check never replaces another."""
    parent = run_dir / "checks"
    parent.mkdir(exist_ok=True)
    numbers = [number for path in parent.glob("check-*")
               if (number := evidence.check_number(path)) is not None]
    path = parent / f"check-{max(numbers, default=0) + 1:03d}"
    path.mkdir()
    return path


def provenance_blocks(run: Run) -> list[Block]:
    """Hold a run to one source revision: every session, and the manifest, name the same commit.

    A run resumed at another commit would hold archives from two versions of the code under
    one manifest that names only the last.
    """
    sessions = (run.record or {}).get("sessions") or []
    revisions = sorted({str(session.get("code_sha")) for session in sessions})
    header = (run.manifest or {}).get("header", {})
    if run.manifest is not None and header.get("source_revision") is not None:
        revisions = sorted(set(revisions) | {str(header["source_revision"])})
    return [blocks.scope_block(
        "provenance.revisions", "distinct source revisions among sessions and manifest",
        "revisions", len(revisions) if sessions else float("nan"), 1, "max",
        reason=", ".join(revision[:7] for revision in revisions) if sessions
        else "no session is recorded in run.json")]


def prerequisite_blocks(calibration_dir: Path) -> tuple[list[Block], dict | None]:
    """Hold the pilot to a calibration whose latest check is a finished, current PASS."""
    try:
        provenance, reason = generator.passed_calibration(calibration_dir), ""
    except evidence.EvidenceError as error:
        provenance, reason = None, str(error)
    return [blocks.scope_block("prerequisite.calibration", "calibration accepted as passed",
                               "1 = yes", 1.0 if provenance else 0.0, 1, "min",
                               family=CALIBRATION_FAMILY, reason=reason)], provenance


def check(stage: str, run_dir: Path, *, calibration_dir: Path | None = None,
          family_filter: tuple[str, ...] | None = None) -> dict:
    """Check one run and write its outcome. Returns the outcome.

    An attempt always ends with an outcome on disk. If the checks themselves cannot be
    completed, the outcome says so, with verdict REVIEW and the error, so that an unfinished
    directory never stands between an older PASS and whoever asks for the run's evidence.
    """
    run = load_run(run_dir)
    check_dir = next_check_dir(run_dir)
    record = run.record or {}
    sessions = record.get("sessions") or [{}]
    outcome = {
        "experiment": "E001", "stage": stage, "run_id": run.run_id, "check_id": check_dir.name,
        "checked_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checker_code_sha": generator.git("rev-parse", "HEAD"),
        "checker_code_dirty": bool(generator.git("status", "--porcelain")),
        "run_code_sha": sessions[-1].get("code_sha"), "run_status": record.get("status"),
        "manifest_sha256": manifest.sha256(run.manifest) if run.manifest else None,
        "brief_sha256": generator.sha256_file(BRIEF),
        "partial": bool(family_filter), "family_filter": list(family_filter or []),
        "calibration": None,
    }
    try:
        if stage == "a":
            expected = calibration_ids()
            result, extra = stage_a(run, check_dir)
        else:
            expected = pilot_ids(family_filter)
            result, extra = stage_b(run, family_filter)
            if calibration_dir is not None:
                prerequisite, outcome["calibration"] = prerequisite_blocks(calibration_dir)
                result += prerequisite
        result += provenance_blocks(run)
        covered = coverage(run, expected)
        result.append(blocks.scope_block(
            "coverage.missing", "planned trajectories not stored", "trajectories",
            len(covered["missing"]), 0, "max", reason=", ".join(covered["missing"][:8])))
        result.append(blocks.scope_block(
            "coverage.unexpected", "stored trajectories the stage does not plan", "trajectories",
            len(covered["unexpected"]), 0, "max", reason=", ".join(covered["unexpected"][:8])))
        result.append(blocks.scope_block(
            "storage.unreadable", "archives that cannot be read", "files", len(run.unreadable),
            0, "max", reason="; ".join(f"{key}: {why}" for key, why in
                                       sorted(run.unreadable.items())[:5])))
        failures = blocks.mandatory_failures(result)
        outcome.update({"verdict": "PASS" if not failures else "REVIEW", "failed_checks": failures,
                        "coverage": covered, "checks": blocks.summarise(result),
                        "unreadable": dict(run.unreadable), **extra})
        outcome["residual_rows"] = blocks.write_csv(check_dir / "residuals.csv", result, stage,
                                                    run.run_id)
    except Exception as error:  # noqa: BLE001 - whatever stops the check must be put on record
        log.exception("The check could not be completed")
        outcome.update({"verdict": "REVIEW", "failed_checks": ["checker.error"],
                        "error": f"{type(error).__name__}: {error}",
                        "coverage": {"expected": 0, "present": len(run.archives), "missing": [],
                                     "quarantined_families": [], "quarantined_trajectories": [],
                                     "unexpected": []},
                        "checks": [], "residual_rows": 0, "unreadable": dict(run.unreadable)})
    with (check_dir / "outcome.json").open("x", encoding="utf-8") as handle:
        json.dump(blocks.strict_json(outcome), handle, indent=2, sort_keys=True,
                  allow_nan=False)
        handle.write("\n")
    return outcome


def _number(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.3e}"


def print_summary(outcome: dict) -> None:
    """Print one line per check, then the verdict."""
    covered = outcome["coverage"]
    print(f"Stage {outcome['stage']}, run {outcome['run_id']}, {outcome['check_id']}: "
          f"{covered['present']} of {covered['expected']} trajectories present"
          + (" (partial run)" if outcome["partial"] else ""))
    for record in outcome["checks"]:
        worst = record["worst"]
        where = "" if worst is None else (
            f"worst {_number(worst['value'])} at {worst['case']}"
            + ("" if worst["step"] is None else f", t = {worst['time_au']:.2f} a.u.")
            + (f" ({worst['reason']})" if worst.get("reason") else ""))
        limit = "" if record["threshold"] is None else f" (limit {record['threshold']:.0e})"
        kind = "" if record["mandatory"] else " [not mandatory]"
        print(f"  {record['status']:7s} {record['id']}: {where}{limit}{kind}")
        if record["first_failure"]:
            first = record["first_failure"]
            print(f"          first failure {_number(first['value'])} at {first['case']}"
                  + ("" if first["step"] is None else f", t = {first['time_au']:.2f} a.u."))
        for item in record["missing"]:
            print(f"          missing {item['case']}: {item['reason']}")
    if outcome.get("error"):
        print(f"  The check could not be completed: {outcome['error']}")
    print(outcome["verdict"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=("a", "b"))
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, help="Stage b: the passed calibration run")
    parser.add_argument("--families", help="Stage b: the families of a partial reproduction")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if not (args.run_dir / "trajectories").is_dir():
        print(f"{args.run_dir} is not a run directory", file=sys.stderr)
        return 2
    outcome = check(args.stage, args.run_dir, calibration_dir=args.calibration,
                    family_filter=generator.parse_families(args.families))
    print_summary(outcome)
    return 0 if outcome["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
