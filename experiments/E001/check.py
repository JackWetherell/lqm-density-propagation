"""Check an E001 run against section 3 (stage a) or section 4 (stage b) of brief.md, or
against box_protocol.md (stage box).

Run from the project root after run.py:

    python experiments/E001/check.py --stage a --run-dir runs/E001/cal-001
    python experiments/E001/check.py --stage b --run-dir runs/E001/pilot-001 --calibration runs/E001/cal-001
    python experiments/E001/check.py --stage box --run-dir runs/E001/box-001 --pilot runs/E001/pilot-001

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
import box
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

try:  # the reviewer's route for the box study, absent from a checkout made before its freeze
    import box_independent
except ImportError:
    box_independent = None
try:  # the reviewer's route for the L and W validation, likewise
    import lw_independent
except ImportError:
    lw_independent = None
try:  # the reviewer's route for the one-electron part of Dataset v1, likewise
    import v1_independent
except ImportError:
    v1_independent = None

log = logging.getLogger("e001.check")

BRIEF = Path(__file__).with_name("brief.md")
PROTOCOL = Path(__file__).with_name("box_protocol.md")
FROZEN_HASHES = Path(__file__).with_name("review") / "independent_outputs.sha256"
BOX_FROZEN_HASHES = Path(__file__).with_name("review") / "box_independent_outputs.sha256"
LW_FROZEN_HASHES = Path(__file__).with_name("review") / "lw_independent_outputs.sha256"

# Grids and time steps of sections 2 to 4, restated from the brief: interior points, wall
# position in bohr, time step in a.u. and number of intervals. dx = 2 * wall / (points + 1).
VARIANTS = {"nom": (128, 12.9, 0.05, 640), "red": (32, 12.9, 0.05, 640),
            "wide": (168, 16.9, 0.05, 640), "fine": (257, 12.9, 0.05, 640),
            "hdt": (128, 12.9, 0.025, 1280), "k40": (128, 12.9, 0.05, 40),
            # The larger boxes of box_protocol.md, section 1.
            "g208": (208, 20.9, 0.05, 640), "g408": (408, 40.9, 0.05, 640),
            "g808": (808, 80.9, 0.05, 640)}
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

# box_protocol.md, sections 1 to 5. Candidates from the smallest box up, then the reference,
# then the box that certifies the reference.
BOX_CANDIDATES = ("nom", "wide", "g208")
BOX_REFERENCE, BOX_CERTIFIER = "g408", "g808"
BOX_REUSED, BOX_NEW = ("nom", "wide"), ("g208", "g408", "g808")
BOX_ORDER = BOX_CANDIDATES + (BOX_REFERENCE, BOX_CERTIFIER)
BOX_DRIVES = ("Z", "B+")
BOX_PAIRS = tuple((a, b) for i, a in enumerate(BOX_ORDER) for b in BOX_ORDER[i + 1:])
BOX_TRIPLES = tuple((a, b, c) for i, a in enumerate(BOX_ORDER)
                    for j, b in enumerate(BOX_ORDER[i + 1:], start=i + 1) for c in BOX_ORDER[j + 1:])
# Escaped masses, in electrons, whose arrival beyond each wall the study reports.
BOX_MASS_LEVELS = (1e-12, 1e-10, 1e-8, 1e-6)
# The time, in a.u., at which the mass far out in the certifier is read (protocol section 5).
# Nothing has yet come back from its walls, and whatever could be back inside a candidate by
# the end of the run is by then beyond the half-way point between reference and certifier.
BOX_PROBE_AU = 15.0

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


def compare_frozen_hashes(independent_dir: Path, frozen_hashes: Path | None = None) -> dict:
    """Compare the independent outputs just recomputed with the hashes the reviewer froze.

    Informational: a different BLAS or machine can change the last bits, and the density
    comparison itself does not depend on this. `frozen_hashes` defaults to the calibration's
    list.
    """
    frozen_hashes = FROZEN_HASHES if frozen_hashes is None else frozen_hashes
    if not frozen_hashes.exists():
        return {"status": "NOT RUN", "reason": f"{frozen_hashes.name} is not in this checkout"}
    frozen = dict(reversed(line.split()) for line in
                  frozen_hashes.read_text(encoding="utf-8").splitlines() if line.strip())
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


def pilot_symmetry_blocks(run: Run, family: str, sector: str, row: dict,
                          variant: str = "nom") -> list[Block]:
    """Zero-drive stationarity for every system, and reflection where v0 is symmetric."""
    result = []
    zero_id = tid(family, sector, variant, "Z")
    zero = run.trajectory(zero_id)
    if zero is None:
        result.append(absent(zero_id, run, "stationarity"))
    else:
        result.append(blocks.distance_block(zero_id, "stationarity", zero["n"], zero["n"][0], zero))
    x, _ = expected_grid(variant)
    v0 = expected_v0(row["wells"], x)
    if np.abs(v0 - v0[::-1]).max() <= INPUT_ATOL:
        plus_id = tid(family, sector, variant, "T+")
        plus, minus = run.trajectory(plus_id), run.trajectory(tid(family, sector, variant, "T-"))
        if plus is None or minus is None:
            result.append(absent(plus_id, run, "reflection"))
        else:
            result.append(blocks.distance_block(plus_id, "reflection", plus["n"],
                                                minus["n"][:, ::-1], plus))
    return result


def branch_blocks(run: Run, family: str, sector: str, row: dict,
                  variant: str = "nom", explored: bool = True) -> tuple[list[Block], dict]:
    """Compare each reversal drive B with its tilt T: one past, then different futures.

    The drives must be identical before interval q and differ at q, and the densities must
    agree through frame q, the last frame that the shared past determines. A difference above
    tolerance there would mean leakage of the future or a misaligned drive. The separation
    afterwards is measured and decides nothing.
    """
    result, separation = [], {}
    q = row["q"]
    for sign in "+-":
        branch_id = tid(family, sector, variant, f"B{sign}")
        tilt_id = tid(family, sector, variant, f"T{sign}")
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
        if not explored:
            continue  # the separation describes the physics: not computed for a sealed family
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


# --------------------------------------------------------------------------------------------
# Stage box
# --------------------------------------------------------------------------------------------

def box_ids(family_filter: tuple[str, ...] | None) -> list[str]:
    """Return the trajectory IDs the box stage plans: the sentinels on the two new grids."""
    return [tid(family, sector, variant, drive)
            for family in SENTINELS if family_filter is None or family in family_filter
            for sector in SECTORS for variant in BOX_NEW for drive in BOX_DRIVES]


# L and W on the production box, lw_protocol.md. The production box, the box twice its size,
# the drives, and the sets of central points on which the restricted distance is reported,
# each named by the box whose grid they are.
LW_PROTOCOL = generator.LW_PROTOCOL
LW_SMALL, LW_LARGE = "g408", "g808"
LW_VARIANTS = (LW_SMALL, LW_LARGE)
LW_DRIVES = ("Z", "L", "W")
LW_DRIVEN = ("L", "W")
LW_WINDOWS = ("g408", "g208", "wide", "nom")
LW_PROBED = ("g408", "nom")


def lw_ids(family_filter: tuple[str, ...] | None) -> list[str]:
    """Return the trajectory IDs the L and W stage plans: the sentinels on its two grids."""
    return [tid(family, sector, variant, drive)
            for family in SENTINELS if family_filter is None or family in family_filter
            for sector in SECTORS for variant in LW_VARIANTS for drive in LW_DRIVES]


def level_key(level: float) -> str:
    """Return a level of D or of mass as the key used in outcome.json, for example "1e-06"."""
    return f"{level:.0e}"


def pair_block(comparison_id: str, family: str, sector: str, drive: str, label: str,
               quantity: str, units: str, values: np.ndarray, times_au: np.ndarray,
               threshold: float | None, direction: str, *, mandatory: bool = True) -> Block:
    """Build a block with one value per frame for a comparison between boxes.

    `label` names the boxes, smallest first, joined by "|". It goes in the grid column.
    """
    values = np.asarray(values, dtype=np.float64)
    steps = np.arange(values.size)
    return Block(comparison_id, family, sector, drive, label, quantity, units, threshold,
                 direction, mandatory, values, steps, np.asarray(times_au, dtype=np.float64)[steps])


def pair_missing(comparison_id: str, family: str, sector: str, drive: str, label: str,
                 quantity: str, units: str, threshold: float | None, reason: str, *,
                 mandatory: bool = True) -> Block:
    """Record that a comparison between boxes could not be made."""
    return Block(comparison_id, family, sector, drive, label, quantity, units, threshold, "max",
                 mandatory, np.array([]), np.array([], dtype=int), np.array([]), reason)


def pilot_blocks(run: Run, pilot_dir: Path | None,
                 family_ids: list[str]) -> tuple[list[Block], Run | None, dict | None]:
    """Hold the box study to a pilot whose latest check is a finished, current PASS.

    The pilot must cover the sentinel families checked here, and it must be the pilot the box
    run was generated against. Returns the block, the pilot as a run to read from, and its
    provenance. The run is None when the pilot cannot be relied on, so that nothing is
    compared with it.
    """
    if pilot_dir is None:
        provenance, reason = None, "no pilot run was named with --pilot"
    else:
        try:
            provenance, reason = generator.passed_pilot(pilot_dir, family_ids), ""
        except evidence.EvidenceError as error:
            provenance, reason = None, str(error)
    recorded = (run.record or {}).get("pilot")
    if provenance is not None and recorded is not None and any(
            recorded.get(key) != provenance[key] for key in ("run_id", "manifest_sha256")):
        reason = (f"the run was generated against pilot {recorded.get('run_id')} with manifest "
                  f"{str(recorded.get('manifest_sha256'))[:12]}, and the check was given "
                  f"{provenance['run_id']} with {provenance['manifest_sha256'][:12]}")
        provenance = None
    block = blocks.scope_block("prerequisite.pilot", "pilot accepted as passed", "1 = yes",
                               1.0 if provenance else 0.0, 1, "min", reason=reason)
    return [block], (load_run(pilot_dir) if provenance else None), provenance


def reused_trajectory(pilot: Run | None, trajectory_id: str) -> tuple[dict | None, Block, str]:
    """Load one trajectory of the pilot, only if its archive is the one its manifest lists.

    Returns the trajectory (None when it cannot be used), the block that records the decision
    and the reason when it cannot.
    """
    def decided(value: float, reason: str = "") -> Block:
        return blocks.scope_block("reuse.sha256", "reused archive matches the pilot manifest",
                                  "1 = yes", value, 1, "min", reason=reason,
                                  **blocks.ids_of(trajectory_id))

    if pilot is None:
        reason = "the pilot is not accepted"
        return None, decided(float("nan"), reason), reason
    rows = {row["trajectory_id"]: row for row in (pilot.manifest or {}).get("trajectories", [])}
    path = pilot.archives.get(trajectory_id)
    if path is None or trajectory_id not in rows:
        reason = "not in the pilot run or its manifest"
        return None, decided(float("nan"), reason), reason
    if hashlib.sha256(path.read_bytes()).hexdigest() != rows[trajectory_id]["sha256"]:
        reason = "the archive differs from the hash in the pilot manifest"
        return None, decided(0.0, reason), reason
    stored = pilot.trajectory(trajectory_id)
    if stored is None:
        reason = f"archive cannot be read: {pilot.unreadable.get(trajectory_id)}"
        return None, decided(float("nan"), reason), reason
    return stored, decided(1.0), ""


def box_reference_name(family: str, sector: str, variant: str, drive: str) -> str:
    """Return the file name of an independent output, as the reviewer named its frozen ones."""
    return f"{family}.{sector}.{variant}.{drive.replace('+', 'p').replace('-', 'm')}.reference.npz"


def box_independent_blocks(family: str, sector: str, loaded: dict, why: dict,
                           independent_dir: Path) -> tuple[list[Block], list[str]]:
    """Compare stored densities with the reviewer's independent route, for the cases it froze.

    Mandatory on every grid, the reused ones included: the pilot's own check never compared
    the sentinels with an independent density. Returns the blocks and the IDs of the cases
    that were compared.
    """
    result, compared = [], []
    for case in tuple(box_independent.CASES) + tuple(getattr(box_independent, "EXTRA_CASES", ())):
        case_family, case_sector, variant, drive = case
        if (case_family, case_sector) != (family, sector) or variant not in BOX_ORDER:
            continue
        trajectory_id = tid(family, sector, variant, drive)
        comparison_id = "box.independent"
        reference = box_independent.reference(family, sector, variant, drive)
        np.savez(independent_dir / box_reference_name(family, sector, variant, drive),
                 **{key: reference[key] for key in ("x", "t", "v0", "u", "n")})
        stored = loaded.get((variant, drive))
        if stored is None:
            result.append(blocks.missing_block(trajectory_id, comparison_id, "D", "1", DISTANCE_TOL,
                                               why.get((variant, drive), "trajectory not available")))
            continue
        if stored["n"].shape != reference["n"].shape:
            result.append(blocks.scope_block(
                comparison_id, "D", "1", float("nan"), DISTANCE_TOL, "max",
                reason=f"shape {stored['n'].shape}, the independent route gives "
                       f"{reference['n'].shape}", **blocks.ids_of(trajectory_id)))
            continue
        result.append(blocks.distance_block(trajectory_id, comparison_id, stored["n"],
                                            reference["n"], stored))
        compared.append(trajectory_id)
    return result, compared


def box_pair_blocks(family: str, sector: str, loaded: dict, why: dict) -> tuple[list[Block], dict]:
    """Compare every pair of boxes for one sentinel and sector (box_protocol.md, sections 2 to 4).

    Mandatory: agreement at frame 0, agreement of the undriven runs at every frame, and the
    two exact relations. Measured and deciding nothing: the distance of the driven runs at
    every frame with its first crossings and maximum, the induced-response ratio, the largest
    pointwise and first-moment differences and the mass beyond the smaller wall.
    """
    result, summary, distances = [], {}, {}
    n_electrons = schema.N_ELECTRONS[sector]
    grids = {variant: expected_grid(variant)[0] for variant in BOX_ORDER}
    t = expected_grid(BOX_ORDER[0])[1]
    dx_bohr = grids[BOX_ORDER[0]][1] - grids[BOX_ORDER[0]][0]

    for small_box, large_box in BOX_PAIRS:
        label = f"{small_box}|{large_box}"
        pad = box.padding(grids[small_box], grids[large_box])
        entry: dict = {}
        for drive in BOX_DRIVES:
            small, large = loaded.get((small_box, drive)), loaded.get((large_box, drive))
            if small is None or large is None:
                reason = "; ".join(f"{name}.{drive}: {why.get((name, drive), 'not available')}"
                                   for name, held in ((small_box, small), (large_box, large))
                                   if held is None)
                result += [pair_missing(check_id, family, sector, drive, label, quantity, units,
                                        limit, reason)
                           for check_id, quantity, units, limit in (
                               ("box.initial", "D at frame 0", "1", DISTANCE_TOL),
                               ("box.mass_bound", "(mass outside) / N - D", "1", box.EXACT_SLACK),
                               ("box.undriven" if drive == "Z" else "box.distance", "D", "1",
                                DISTANCE_TOL if drive == "Z" else None))]
                continue
            d = box.pair_distance(small["n"], large["n"], pad, dx_bohr, n_electrons)
            distances[small_box, large_box, drive] = d
            result += [
                pair_block("box.initial", family, sector, drive, label, "D at frame 0", "1",
                           d[:1], t, DISTANCE_TOL, "max"),
                pair_block("box.mass_bound", family, sector, drive, label, "(mass outside) / N - D",
                           "1", box.mass_bound_deficit(d, small["n"], large["n"], pad, dx_bohr,
                                                       n_electrons), t, box.EXACT_SLACK, "max"),
            ]
            if drive == "Z":
                result.append(pair_block("box.undriven", family, sector, drive, label, "D", "1", d,
                                         t, DISTANCE_TOL, "max"))
                entry["undriven_max_d"] = float(d.max())
                continue
            result.append(pair_block("box.distance", family, sector, drive, label, "D", "1", d, t,
                                     None, "info", mandatory=False))
            moment = box.first_moment_difference(small["n"], large["n"], pad, grids[large_box],
                                                 dx_bohr)
            outside = box.outside_mass(large["n"], pad, dx_bohr)
            entry.update({
                "max_d": float(d.max()), "time_of_max_au": float(t[int(d.argmax())]),
                "final_d": float(d[-1]), "crossing": {},
                "response_ratio": box.response_ratio(small["n"], large["n"], pad),
                "largest_pointwise": box.largest_pointwise(small["n"], large["n"], pad,
                                                           grids[large_box], t),
                "max_first_moment_difference_bohr": float(moment.max()),
                "max_outside_mass": float(outside.max()),
            })
            # Measured from frame 0, so that a pair whose ground states already differ by more
            # than the level at rest does not read as departed at once.
            early_step, early_au = box.first_crossing(d - d[0], t, box.EARLY_LEVEL)
            entry["first_departure"] = {"level": box.EARLY_LEVEL, "step": early_step,
                                        "time_au": early_au}
            for level in box.LEVELS:
                step, time_au = box.first_crossing(d, t, level)
                entry["crossing"][level_key(level)] = {"step": step, "time_au": time_au}
                result.append(blocks.scope_block(
                    f"box.first_crossing.{level_key(level)}", f"first time D exceeds {level:.0e}",
                    "a.u.", float("nan") if time_au is None else time_au, None, "info",
                    family=family, sector=sector, grid=label, drive=drive, mandatory=False,
                    reason="" if time_au is not None else "not crossed within the run"))
            result.append(blocks.scope_block(
                "box.response_ratio", "induced-response discrepancy", "1", entry["response_ratio"],
                READINESS_RATIO, "max", family=family, sector=sector, grid=label, drive=drive,
                mandatory=False))
        summary[label] = entry

    for first, second, third in BOX_TRIPLES:
        label = f"{first}|{second}|{third}"
        for drive in BOX_DRIVES:
            parts = [distances.get((a, b, drive))
                     for a, b in ((first, second), (second, third), (first, third))]
            if any(part is None for part in parts):
                result.append(pair_missing("box.triangle", family, sector, drive, label,
                                           "D_ac - D_ab - D_bc", "1", box.EXACT_SLACK,
                                           "a distance of this triple could not be measured"))
            else:
                result.append(pair_block("box.triangle", family, sector, drive, label,
                                         "D_ac - D_ab - D_bc", "1", box.triangle_excess(*parts), t,
                                         box.EXACT_SLACK, "max"))
    return result, summary


def certifier_probe(certifier: dict, sector: str) -> dict:
    """Read the mass far out in the certifier at BOX_PROBE_AU and bound what can come back.

    The mass on the outer half of the sites the certifier has beyond the reference, at the
    stored frame nearest BOX_PROBE_AU (or the last frame of a shorter run), and the reviewer's
    bound on the D it could cause inside once it has returned.
    """
    x, t = expected_grid(BOX_CERTIFIER)
    dx_bohr = x[1] - x[0]
    outer_half = box.padding(expected_grid(BOX_REFERENCE)[0], x) // 2
    frame = min(int(round(BOX_PROBE_AU / (t[1] - t[0]))), t.size - 1)
    n = certifier["n"][frame]
    mass = float(dx_bohr * (n[:outer_half].sum() + n[x.size - outer_half:].sum()))
    return {"time_au": float(t[frame]), "step": frame, "from_bohr": float(x[x.size - outer_half]),
            "mass": mass, "bound": box.return_bound(mass, schema.N_ELECTRONS[sector])}


def box_certificate_blocks(family: str, sector: str, loaded: dict) -> tuple[list[Block], dict]:
    """Measure how far the reference can be trusted for each candidate (protocol section 5).

    For each candidate box, under B+, at every frame:

    - the measured bound: twice the distance between the reference and the certifier
      restricted to the candidate's grid, plus the number slack;
    - the certificate bound: the measured bound, to which the bound on the certifier's own
      error is added from the time its walls can first be felt inside the candidate.

    The summary gives the largest value of each and when the certificate bound first exceeds
    a tenth of each level. Measured and deciding nothing in the check.
    """
    reference, certifier = loaded.get((BOX_REFERENCE, "B+")), loaded.get((BOX_CERTIFIER, "B+"))
    if reference is None or certifier is None:
        return [], {}
    n_electrons = schema.N_ELECTRONS[sector]
    grids = {variant: expected_grid(variant)[0] for variant in BOX_ORDER}
    t = expected_grid(BOX_REFERENCE)[1]
    dx_bohr = grids[BOX_REFERENCE][1] - grids[BOX_REFERENCE][0]
    probe = certifier_probe(certifier, sector)
    result, summary = [], {"probe": probe, "candidates": {}}
    for candidate in BOX_CANDIDATES:
        label = f"{BOX_REFERENCE}|{BOX_CERTIFIER}@{candidate}"
        measured = box.certificate_bound(
            reference["n"], certifier["n"], box.padding(grids[candidate], grids[BOX_REFERENCE]),
            box.padding(grids[candidate], grids[BOX_CERTIFIER]), dx_bohr, n_electrons)
        returns_at = box.first_return_time(VARIANTS[BOX_CERTIFIER][1], VARIANTS[candidate][1],
                                           VARIANTS[BOX_CANDIDATES[0]][1], dx_bohr)
        bound = measured + np.where(t >= returns_at, probe["bound"], 0.0)
        result += [
            pair_block("box.certificate.measured", family, sector, "B+", label,
                       "twice the restricted distance of reference and certifier", "1", measured, t,
                       None, "info", mandatory=False),
            pair_block("box.certificate", family, sector, "B+", label, "certificate bound on D", "1",
                       bound, t, None, "info", mandatory=False),
        ]
        lapses = {}
        for level in box.LEVELS:
            step, time_au = box.certificate_lapse(bound, t, level)
            lapses[level_key(level)] = {"step": step, "time_au": time_au}
        summary["candidates"][candidate] = {
            "max_measured": float(measured.max()), "max_bound": float(bound.max()),
            "time_of_max_au": float(t[int(bound.argmax())]),
            "certifier_walls_felt_from_au": returns_at, "lapse": lapses}
    return result, summary


def box_escape_blocks(family: str, sector: str, loaded: dict) -> tuple[list[Block], dict]:
    """Measure what leaves each box, in the certifier run under B+, and the certifier's own walls.

    For the wall of each candidate and of the reference: the mass on the certifier's sites
    beyond it at every frame, its maximum and when it first exceeds each of BOX_MASS_LEVELS.
    For the certifier itself: the largest population within EDGE_STRIP_BOHR of its walls, for
    the record. It does not say whether the certifier is spoiled, since most of what reaches
    the far region is too slow to come back in time (see `certifier_probe` for what does).
    Also how well the time integral of the stored flux reproduces the mass beyond the largest
    candidate wall, a check of the stored flux that needs no reference. Nothing here is
    mandatory.
    """
    certifier = loaded.get((BOX_CERTIFIER, "B+"))
    if certifier is None:
        return [], {}
    grids = {variant: expected_grid(variant)[0] for variant in BOX_ORDER}
    x, t = expected_grid(BOX_CERTIFIER)
    dx_bohr = x[1] - x[0]
    result, summary = [], {"walls": {}}
    for inner in BOX_CANDIDATES + (BOX_REFERENCE,):
        beyond = box.outside_mass(certifier["n"], box.padding(grids[inner], x), dx_bohr)
        result.append(pair_block("box.escape", family, sector, "B+", f"{BOX_CERTIFIER}@{inner}",
                                 "mass beyond the wall", "electrons", beyond, t, None, "info",
                                 mandatory=False))
        summary["walls"][inner] = {
            "wall_bohr": VARIANTS[inner][1], "max_mass": float(beyond.max()),
            "final_mass": float(beyond[-1]),
            "arrival_time_au": {level_key(level): box.first_crossing(beyond, t, level)[1]
                                for level in BOX_MASS_LEVELS}}
    summary["certifier"] = {
        "wall_bohr": VARIANTS[BOX_CERTIFIER][1],
        "edge_population": max(edge_population(certifier["n"], x, VARIANTS[BOX_CERTIFIER][1])),
    }
    reference = loaded.get((BOX_REFERENCE, "B+"))
    if reference is not None:
        summary["reference_edge_population"] = max(
            edge_population(reference["n"], grids[BOX_REFERENCE], VARIANTS[BOX_REFERENCE][1]))
    surface_bohr = VARIANTS[BOX_CANDIDATES[-1]][1]
    net = box.cumulative(box.outward_flux(certifier["j_link"], x, surface_bohr), t)
    beyond = box.mass_beyond(certifier["n"], x, surface_bohr)
    summary["flux_continuity"] = {
        "surface_bohr": surface_bohr,
        "max_abs_error": float(np.abs(net - (beyond - beyond[0])).max()),
        "max_mass": float(beyond.max())}
    return result, summary


def stage_box(run: Run, pilot_dir: Path | None, check_dir: Path,
              family_filter: tuple[str, ...] | None) -> tuple[list[Block], dict]:
    """Run every check of box_protocol.md, section 4, and take its measurements."""
    table = pilot_table()
    family_ids = [family for family in SENTINELS
                  if family_filter is None or family in family_filter]
    result, extra = [], {"pairs": {}, "certificate": {}, "escape": {}, "independent_cases": []}
    storage, tree = storage_blocks(run)
    result += storage
    extra["storage"] = tree
    prerequisite, pilot, extra["pilot"] = pilot_blocks(run, pilot_dir, family_ids)
    result += prerequisite
    independent_dir = check_dir / "independent"
    independent_dir.mkdir()

    for family in family_ids:
        row = table[family]
        for sector in SECTORS:
            loaded, why = {}, {}
            for variant in BOX_NEW:
                result += admission_blocks(run, schema.make_system_id(family, sector, variant))
                x, t = expected_grid(variant)
                for drive in BOX_DRIVES:
                    trajectory_id = tid(family, sector, variant, drive)
                    stored = run.trajectory(trajectory_id)
                    loaded[variant, drive] = stored
                    if stored is None:
                        missing = absent(trajectory_id, run, "output.number",
                                         "abs(particle number - N)", "1", blocks.NUMBER_TOL)
                        why[variant, drive] = missing.reason
                        result.append(missing)
                        continue
                    result += blocks.output_blocks(trajectory_id, stored)
                    result += input_blocks(trajectory_id, stored, x, t,
                                           expected_v0(row["wells"], x),
                                           expected_pilot_drive(row, drive, variant))
                zero_id = tid(family, sector, variant, "Z")
                zero = loaded[variant, "Z"]
                if zero is None:
                    result.append(absent(zero_id, run, "stationarity"))
                else:
                    result.append(blocks.distance_block(zero_id, "stationarity", zero["n"],
                                                        zero["n"][0], zero))
            for variant in BOX_REUSED:
                for drive in BOX_DRIVES:
                    stored, decision, reason = reused_trajectory(
                        pilot, tid(family, sector, variant, drive))
                    loaded[variant, drive] = stored
                    result.append(decision)
                    if stored is None:
                        why[variant, drive] = reason

            if box_independent is not None:
                independent_result, compared = box_independent_blocks(family, sector, loaded, why,
                                                                      independent_dir)
                result += independent_result
                extra["independent_cases"] += compared
            pairs, summary = box_pair_blocks(family, sector, loaded, why)
            result += pairs
            extra["pairs"][f"{family}.{sector}"] = summary
            for name, measure in (("certificate", box_certificate_blocks),
                                  ("escape", box_escape_blocks)):
                measured_blocks, measured = measure(family, sector, loaded)
                result += measured_blocks
                extra[name][f"{family}.{sector}"] = measured

    result.append(blocks.scope_block(
        "box.independent_cases", "cases compared with the independent route", "cases",
        len(extra["independent_cases"]), 1, "min",
        reason="" if box_independent is not None else "box_independent.py is not in this checkout"))
    if box_independent is not None:
        extra["kernels"] = dict(box_independent.KERNELS)
    extra["frozen_hashes"] = compare_frozen_hashes(independent_dir, BOX_FROZEN_HASHES)
    return result, extra


# --------------------------------------------------------------------------------------------
# L and W on the production box (lw_protocol.md)
# --------------------------------------------------------------------------------------------

def lw_frozen_ids(family_ids: list[str]) -> list[str]:
    """Return the trajectory IDs of the stage that the reviewer froze, for some families.

    Read from the committed list of output hashes, which is the reviewer's own record of what
    it froze, and not from the list of cases in its module. Every planned trajectory counts
    when the hash list is not in the checkout.
    """
    planned = [tid(family, sector, variant, drive) for family in family_ids for sector in SECTORS
               for variant in LW_VARIANTS for drive in LW_DRIVES]
    if not LW_FROZEN_HASHES.exists():
        return planned
    names = {line.split()[-1] for line in LW_FROZEN_HASHES.read_text(encoding="utf-8").splitlines()
             if line.strip()}
    return [trajectory_id for trajectory_id in planned
            if box_reference_name(*schema.parse_trajectory_id(trajectory_id)) in names]


def lw_independent_blocks(family: str, sector: str, loaded: dict, why: dict,
                          independent_dir: Path) -> tuple[list[Block], list[str]]:
    """Compare stored densities with the reviewer's independent route, for the cases it froze.

    Returns the blocks and the IDs of the cases that were compared.
    """
    result, compared = [], []
    for case_family, case_sector, variant, drive in tuple(lw_independent.CASES):
        if (case_family, case_sector) != (family, sector) or variant not in LW_VARIANTS:
            continue
        trajectory_id = tid(family, sector, variant, drive)
        reference = lw_independent.reference(family, sector, variant, drive)
        np.savez(independent_dir / box_reference_name(family, sector, variant, drive),
                 **{key: reference[key] for key in ("x", "t", "v0", "u", "n")})
        stored = loaded.get((variant, drive))
        if stored is None:
            result.append(blocks.missing_block(trajectory_id, "lw.independent", "D", "1", DISTANCE_TOL,
                                               why.get((variant, drive), "trajectory not available")))
            continue
        if stored["n"].shape != reference["n"].shape:
            result.append(blocks.scope_block(
                "lw.independent", "D", "1", float("nan"), DISTANCE_TOL, "max",
                reason=f"shape {stored['n'].shape}, the independent route gives "
                       f"{reference['n'].shape}", **blocks.ids_of(trajectory_id)))
            continue
        result.append(blocks.distance_block(trajectory_id, "lw.independent", stored["n"],
                                            reference["n"], stored))
        compared.append(trajectory_id)
    return result, compared


def lw_pair_blocks(family: str, sector: str, loaded: dict, why: dict) -> tuple[list[Block], dict]:
    """Compare the production box with the box twice its size for one system (lw_protocol.md).

    Mandatory: agreement at sample 0 for every drive, and agreement of the undriven runs at
    every sample. Measured and deciding nothing here: for L and W, the distance at every
    sample with its first samples above each level, the restricted distance on each set of
    central points, the mass the larger box holds beyond ±40.9 and ±12.9 bohr, the population
    at each box's walls, and the allowance of section 6 with the mass it is read from. One
    exact relation is shown beside them, as a test of the arithmetic: the distance is the
    restricted distance on the production grid plus the outside mass over 2N.
    """
    result, summary = [], {}
    n_electrons = schema.N_ELECTRONS[sector]
    grids = {variant: expected_grid(variant)[0] for variant in (*LW_VARIANTS, *LW_WINDOWS)}
    x_small, x_large = grids[LW_SMALL], grids[LW_LARGE]
    t = expected_grid(LW_SMALL)[1]
    dx_bohr = x_small[1] - x_small[0]
    pad = box.padding(x_small, x_large)
    label = f"{LW_SMALL}|{LW_LARGE}"
    for drive in LW_DRIVES:
        small, large = loaded.get((LW_SMALL, drive)), loaded.get((LW_LARGE, drive))
        if small is None or large is None:
            reason = "; ".join(f"{name}.{drive}: {why.get((name, drive), 'not available')}"
                               for name, held in ((LW_SMALL, small), (LW_LARGE, large)) if held is None)
            result += [pair_missing("lw.initial", family, sector, drive, label, "D at sample 0", "1",
                                    DISTANCE_TOL, reason),
                       pair_missing("lw.undriven", family, sector, drive, label, "D", "1",
                                    DISTANCE_TOL, reason) if drive == "Z" else
                       pair_missing("lw.distance", family, sector, drive, label, "D", "1", None,
                                    reason, mandatory=False)]
            continue
        d = box.pair_distance(small["n"], large["n"], pad, dx_bohr, n_electrons)
        result.append(pair_block("lw.initial", family, sector, drive, label, "D at sample 0", "1",
                                 d[:1], t, DISTANCE_TOL, "max"))
        if drive == "Z":
            result.append(pair_block("lw.undriven", family, sector, drive, label, "D", "1", d, t,
                                     DISTANCE_TOL, "max"))
            summary[drive] = {"max_d": float(d.max())}
            continue
        result.append(pair_block("lw.distance", family, sector, drive, label, "D", "1", d, t, None,
                                 "info", mandatory=False))
        entry: dict = {"max_d": float(d.max()), "time_of_max_au": float(t[int(d.argmax())]),
                       "final_d": float(d[-1]), "crossing": {}, "restricted": {}, "outside_mass": {},
                       "allowance": {}}
        for level in box.LEVELS:
            step, time_au = box.first_crossing(d, t, level)
            entry["crossing"][level_key(level)] = {"step": step, "time_au": time_au}
        for window in LW_WINDOWS:
            restricted = box.restricted_distance(
                small["n"], large["n"], box.padding(grids[window], x_small),
                box.padding(grids[window], x_large), dx_bohr, n_electrons)
            result.append(pair_block("lw.restricted", family, sector, drive, f"{label}@{window}",
                                     "D on the central points", "1", restricted, t, None, "info",
                                     mandatory=False))
            entry["restricted"][window] = {
                "points": int(grids[window].size), "max": float(restricted.max()),
                "time_of_max_au": float(t[int(restricted.argmax())])}
            if window == LW_SMALL:
                outside = box.outside_mass(large["n"], pad, dx_bohr)
                result.append(pair_block(
                    "lw.mass_relation", family, sector, drive, label,
                    "abs(D - D on the production grid - (mass outside) / 2N)", "1",
                    np.abs(d - restricted - outside / (2 * n_electrons)), t, box.EXACT_SLACK, "max",
                    mandatory=False))
        for inner in LW_PROBED:
            beyond = box.outside_mass(large["n"], box.padding(grids[inner], x_large), dx_bohr)
            result.append(pair_block("lw.escape", family, sector, drive, f"{LW_LARGE}@{inner}",
                                     "mass beyond the wall", "electrons", beyond, t, None, "info",
                                     mandatory=False))
            entry["outside_mass"][inner] = {"wall_bohr": VARIANTS[inner][1], "max": float(beyond.max()),
                                            "final": float(beyond[-1])}
            probe = box.return_probe(VARIANTS[LW_LARGE][1], VARIANTS[inner][1], VARIANTS["nom"][1],
                                     dx_bohr, float(t[-1]))
            if probe is None:
                entry["allowance"][inner] = {"needed": False, "time_au": None, "step": None,
                                             "from_bohr": None, "mass": 0.0, "bound": 0.0}
                continue
            frame = min(int(round(probe[0] / (t[1] - t[0]))), t.size - 1)
            mass = float(box.mass_beyond(large["n"][frame: frame + 1], x_large, probe[1])[0])
            entry["allowance"][inner] = {
                "needed": True, "time_au": float(t[frame]), "step": frame, "from_bohr": probe[1],
                "mass": mass, "bound": box.return_bound(mass, n_electrons)}
        entry["edge_population"] = {
            LW_SMALL: max(edge_population(small["n"], x_small, VARIANTS[LW_SMALL][1])),
            LW_LARGE: max(edge_population(large["n"], x_large, VARIANTS[LW_LARGE][1]))}
        summary[drive] = entry
    return result, summary


def stage_lw(run: Run, check_dir: Path,
             family_filter: tuple[str, ...] | None) -> tuple[list[Block], dict]:
    """Run every check of lw_protocol.md, section 4, and take the measurements of section 5."""
    table = pilot_table()
    family_ids = [family for family in SENTINELS
                  if family_filter is None or family in family_filter]
    result, extra = [], {"pairs": {}, "independent_cases": []}
    storage, tree = storage_blocks(run)
    result += storage
    extra["storage"] = tree
    independent_dir = check_dir / "independent"
    independent_dir.mkdir()

    for family in family_ids:
        row = table[family]
        for sector in SECTORS:
            loaded, why = {}, {}
            for variant in LW_VARIANTS:
                result += admission_blocks(run, schema.make_system_id(family, sector, variant))
                x, t = expected_grid(variant)
                for drive in LW_DRIVES:
                    trajectory_id = tid(family, sector, variant, drive)
                    stored = run.trajectory(trajectory_id)
                    loaded[variant, drive] = stored
                    if stored is None:
                        missing = absent(trajectory_id, run, "output.number",
                                         "abs(particle number - N)", "1", blocks.NUMBER_TOL)
                        why[variant, drive] = missing.reason
                        result.append(missing)
                        continue
                    result += blocks.output_blocks(trajectory_id, stored)
                    result += input_blocks(trajectory_id, stored, x, t,
                                           expected_v0(row["wells"], x),
                                           expected_pilot_drive(row, drive, variant))
                zero_id = tid(family, sector, variant, "Z")
                zero = loaded[variant, "Z"]
                if zero is None:
                    result.append(absent(zero_id, run, "stationarity"))
                else:
                    result.append(blocks.distance_block(zero_id, "stationarity", zero["n"],
                                                        zero["n"][0], zero))
            if lw_independent is not None:
                independent_result, compared = lw_independent_blocks(family, sector, loaded, why,
                                                                     independent_dir)
                result += independent_result
                extra["independent_cases"] += compared
            pairs, summary = lw_pair_blocks(family, sector, loaded, why)
            result += pairs
            extra["pairs"][f"{family}.{sector}"] = summary

    # Every case the reviewer froze has to be compared. One case would not do: a comparison box
    # that is secretly the smaller one makes the measured distance read zero, and only the
    # independent route on that box can tell (found by the reviewer with a list cut in half).
    frozen = lw_frozen_ids(family_ids)
    left_out = sorted(set(frozen) - set(extra["independent_cases"]))
    result.append(blocks.scope_block(
        "lw.independent_cases", "frozen cases compared with the independent route", "cases",
        len(frozen) - len(left_out), max(len(frozen), 1), "min",
        reason="lw_independent.py is not in this checkout" if lw_independent is None
        else ("not compared: " + ", ".join(left_out[:8])) if left_out else ""))
    extra["independent_frozen"] = frozen
    if lw_independent is not None:
        extra["kernels"] = dict(getattr(lw_independent, "KERNELS", {}))
        extra["independent_planned"] = [tid(*case) for case in lw_independent.CASES
                                        if case[0] in family_ids]
    extra["frozen_hashes"] = compare_frozen_hashes(independent_dir, LW_FROZEN_HASHES)
    return result, extra


# --------------------------------------------------------------------------------------------
# Stage v1
# --------------------------------------------------------------------------------------------

# Dataset v1, v1_protocol.md. The frozen family table, the production box, and the central
# points the first model reads, named by the box whose grid they are.
V1_TABLE = Path(__file__).with_name("v1_families.csv")
V1_PROTOCOL = generator.V1_PROTOCOL
V1_VARIANT = "g408"
V1_WINDOW = "nom"
V1_COLUMNS = "id,class,A1,c1,w1,A2,c2,w2,F,m,q,split"
V1_FROZEN_HASHES = Path(__file__).with_name("review") / "v1_independent_outputs.sha256"
# The sectors that have an independent route of their own. Every trajectory of them is compared.
V1_INDEPENDENT_SECTORS = ("1e",)
# Stored moments against the same sums over the stored density, in their own atomic units.
MOMENT_ATOL = 1e-10


def v1_table() -> dict[str, dict]:
    """Parse the frozen family table of Dataset v1, in file order.

    Returns family ID -> class, wells as (depth Ha, centre bohr, width bohr) triples, tilt F in
    Ha/bohr, pulse length m and second pulse start q in intervals, and the split.
    """
    lines = V1_TABLE.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] != V1_COLUMNS:
        raise RuntimeError(f"{V1_TABLE.name} does not start with {V1_COLUMNS}")
    table = {}
    for line in lines[1:]:
        cells = line.split(",")
        wells = [tuple(float(v) for v in cells[2:5])]
        if cells[5]:
            wells.append(tuple(float(v) for v in cells[5:8]))
        table[cells[0]] = {"class": cells[1], "wells": tuple(wells), "tilt": float(cells[8]),
                           "m": int(cells[9]), "q": int(cells[10]), "split": cells[11]}
    return table


def v1_sectors(sectors: tuple[str, ...] | None) -> tuple[str, ...]:
    """Return the sectors a phase of Dataset v1 is checked for, in the order of `SECTORS`."""
    if sectors is None:
        return SECTORS
    unknown = sorted(set(sectors) - set(SECTORS))
    if unknown or not sectors:
        raise ValueError(f"Not a selection of sectors: {list(sectors)}")
    return tuple(sector for sector in SECTORS if sector in sectors)


def v1_ids(family_filter: tuple[str, ...] | None,
           sectors: tuple[str, ...] | None = None) -> list[str]:
    """Return the trajectory IDs stage v1 plans for the families and sectors given, or for all."""
    return [tid(family, sector, V1_VARIANT, drive)
            for family in v1_table() if family_filter is None or family in family_filter
            for sector in v1_sectors(sectors) for drive in PILOT_DRIVES]


def v1_frozen_ids(planned: list[str]) -> list[str]:
    """Return the planned trajectories the reviewer froze an independent density for.

    Read from the committed list of hashes, the reviewer's own record of what it froze. None
    counts when the list is not in the checkout.
    """
    if not V1_FROZEN_HASHES.exists():
        return []
    names = {line.split()[-1] for line in V1_FROZEN_HASHES.read_text(encoding="utf-8").splitlines()
             if line.strip()}
    return [trajectory_id for trajectory_id in planned if trajectory_id in names]


def v1_frozen_hashes() -> dict[str, str]:
    """Return trajectory ID -> the hash the reviewer froze for its independent density."""
    if not V1_FROZEN_HASHES.exists():
        return {}
    return dict(reversed(line.split()) for line in
                V1_FROZEN_HASHES.read_text(encoding="utf-8").splitlines() if line.strip())


def v1_independent_block(trajectory_id: str, stored: dict,
                         covered: set[tuple[str, str, str, str]]) -> tuple[Block | None, str | None]:
    """Compare one stored density with the reviewer's independent route.

    `covered` holds the cases the route computes. Returns the block and the hash of the
    independent density, or (None, None) for a case outside them. The reference is computed
    in RAM and dropped.
    """
    case = schema.parse_trajectory_id(trajectory_id)
    if case not in covered:
        return None, None
    reference = v1_independent.reference(*case)
    digest = v1_independent.density_sha256(reference["n"])
    if stored["n"].shape != reference["n"].shape:
        return blocks.scope_block(
            "v1.independent", "D", "1", float("nan"), DISTANCE_TOL, "max",
            reason=f"shape {stored['n'].shape}, the independent route gives "
                   f"{reference['n'].shape}", **blocks.ids_of(trajectory_id)), digest
    return blocks.distance_block(trajectory_id, "v1.independent", stored["n"], reference["n"],
                                 stored), digest


def v1_reach_blocks(trajectory_id: str, stored: dict) -> tuple[list[Block], dict]:
    """Measure how far the density of one trajectory spreads. Decides nothing.

    The share of the electrons outside the central points of `V1_WINDOW` at each sample, and
    the largest population within EDGE_STRIP_BOHR of each wall at any time.
    """
    sector = blocks.ids_of(trajectory_id)["sector"]
    x, n = stored["x"], stored["n"]
    dx_bohr = x[1] - x[0]
    window_x, _ = expected_grid(V1_WINDOW)
    outside = np.abs(x) > np.abs(window_x).max() + 0.5 * dx_bohr
    share = dx_bohr * n[:, outside].sum(axis=1) / schema.N_ELECTRONS[sector]
    left, right = edge_population(n, x, VARIANTS[V1_VARIANT][1])
    result = [
        blocks.frame_block(trajectory_id, "v1.outside_window",
                           f"share of the electrons outside the central {window_x.size} points",
                           "1", share, stored["t"], None, "info", mandatory=False),
        blocks.value_block(trajectory_id, "v1.edge_population",
                           f"largest population within {EDGE_STRIP_BOHR:g} bohr of a wall",
                           "electrons", max(left, right), None, "info", mandatory=False),
    ]
    return result, {"max_outside_window": float(share.max()), "final_outside_window": float(share[-1]),
                    "max_edge_population": max(left, right)}


def v1_moment_blocks(trajectory_id: str, stored: dict) -> list[Block]:
    """Hold the stored moments and left population to the stored density.

    X = dx sum x n, X2 = dx sum x^2 n and N_left = dx sum of n over x < 0 are sums over the
    density of the same archive, so a stored value that differs is a wrong diagnostic. The
    reviewer found that nothing held them. The energies and the flux are not functions of the
    density and stay unchecked.
    """
    x, n = stored["x"], stored["n"]
    dx_bohr = x[1] - x[0]
    recomputed = {"X": dx_bohr * (n @ x), "X2": dx_bohr * (n @ x**2),
                  "N_left": dx_bohr * n[:, x < schema.X_CUT_BOHR].sum(axis=1)}
    worst = max(float(np.abs(stored[name] - values).max()) for name, values in recomputed.items())
    return [blocks.value_block(trajectory_id, "output.moments",
                               "max abs(stored X, X2, N_left - the same sums over n)", "a.u.",
                               worst, MOMENT_ATOL, "max")]


def v1_guard_blocks(run: Run, family: str, sector: str, row: dict,
                    explored: bool = True) -> list[Block]:
    """Two relations the reviewer derived that need no reference (review/v1_predictions.md).

    Reflection of the reversal drive, for a symmetric potential: B+ against reflected B-, an
    exact relation held to the density limit like T+ against T-. And, for one electron, the
    lattice sum rule at the first driven sample of each tilt: with s the sign of the tilt,
    (X[1] - X[0]) / (-s F dt^2 / 2) equals 1 - dx^2 E_kin[0] up to a term of order dt^2. It
    fixes the sign, the amplitude, the time step and the stencil from the stored arrays
    alone. The reviewer predicted agreement to 1e-3, which is its prediction and not a limit
    of the brief, so the measured departure is recorded and decides nothing.
    """
    result = []
    x, t = expected_grid(V1_VARIANT)
    v0 = expected_v0(row["wells"], x)
    if np.abs(v0 - v0[::-1]).max() <= INPUT_ATOL:
        plus_id = tid(family, sector, V1_VARIANT, "B+")
        plus, minus = run.trajectory(plus_id), run.trajectory(tid(family, sector, V1_VARIANT, "B-"))
        if plus is None or minus is None:
            result.append(absent(plus_id, run, "reflection.reversal"))
        else:
            result.append(blocks.distance_block(plus_id, "reflection.reversal", plus["n"],
                                                minus["n"][:, ::-1], plus))
    if sector != "1e" or not explored:
        return result
    dx_bohr, dt_au = x[1] - x[0], t[1] - t[0]
    for drive, sign in (("T+", 1.0), ("T-", -1.0), ("B+", 1.0), ("B-", -1.0)):
        trajectory_id = tid(family, sector, V1_VARIANT, drive)
        stored = run.trajectory(trajectory_id)
        if stored is None:
            continue
        ratio = (stored["X"][1] - stored["X"][0]) / (-sign * row["tilt"] * dt_au**2 / 2)
        expected = 1 - dx_bohr**2 * stored["E_kin"][0]
        result.append(blocks.value_block(
            trajectory_id, "v1.sum_rule", "abs(first-step response / lattice sum rule - 1)", "1",
            abs(ratio / expected - 1), None, "info", mandatory=False))
    return result


def v1_dataset_blocks(run: Run, table: dict, family_ids: list[str],
                      sectors: tuple[str, ...] = SECTORS) -> tuple[list[Block], dict]:
    """Hold the stored families to their frozen splits: nothing shared, nothing repeated.

    The comparison of section 6 of the brief on the initial densities stored here, each family
    with the split the table gives it. A pair closer than the duplicate limit is a failure. A
    pair inside the review band is counted and listed for a person to look at.
    """
    entries = []
    for family in family_ids:
        for sector in sectors:
            zero_id = tid(family, sector, V1_VARIANT, "Z")
            stored = run.trajectory(zero_id)
            if stored is None:
                continue
            entries.append({
                "family_id": family,
                "system_id": schema.make_system_id(family, sector, V1_VARIANT),
                "sector": sector, "split": table[family]["split"],
                "file_sha256": hashlib.sha256(run.archives[zero_id].read_bytes()).hexdigest(),
                "group": families.group_key(table[family]["wells"]), "x": stored["x"],
                "n0": stored["n"][0]})
    report = families.leak_report(entries)
    result = [
        blocks.scope_block("dataset.leaks", "overlaps and duplicates across the frozen splits",
                           "findings", leak_count(report), 0, "max"),
        blocks.scope_block("dataset.near_duplicates", "pairs for manual near-duplicate review",
                           "pairs", len(report["review"]), None, "info", mandatory=False),
    ]
    return result, {"leak_report": report,
                    "splits": {family: table[family]["split"] for family in family_ids}}


def stage_v1(run: Run, family_filter: tuple[str, ...] | None,
             sectors: tuple[str, ...] | None = None) -> tuple[list[Block], dict]:
    """Run the checks of v1_protocol.md, section 5, on a phase of Dataset v1 or a shard of it."""
    table = v1_table()
    sectors = v1_sectors(sectors)
    family_ids = [family for family in table if family_filter is None or family in family_filter]
    result, extra = [], {"separation": {}, "reach": {}, "sectors": list(sectors),
                         "independent_cases": [], "independent_hashes": {}}
    storage, tree = storage_blocks(run)
    result += storage
    extra["storage"] = tree
    held = generator.sha256_file(V1_TABLE)
    named = ((run.manifest or {}).get("header") or {}).get("families_sha256")
    result.append(blocks.scope_block(
        "v1.table", "the run names the family table this check reads", "1 = yes",
        1.0 if named == held else 0.0, 1, "min",
        reason="" if named == held else f"the run names {named}, the table here is {held}"))
    extra["families_sha256"] = held
    # A run made before sectors could be selected holds both and names none.
    declared = tuple(((run.manifest or {}).get("header") or {}).get("sectors") or SECTORS)
    result.append(blocks.scope_block(
        "v1.sectors", "the run holds the sectors this check was asked for", "1 = yes",
        1.0 if declared == sectors else 0.0, 1, "min",
        reason="" if declared == sectors
        else f"the run declares {list(declared)}, the check was asked for {list(sectors)}"))

    covered = set(v1_independent.cases()) if v1_independent is not None else set()
    quarantined = (run.record or {}).get("quarantined", {})
    not_admitted = (run.record or {}).get("not_admitted", {})
    x, t = expected_grid(V1_VARIANT)
    for family in family_ids:
        row = table[family]
        # The test split is sealed: its families get every mandatory check and no measure
        # that only describes the physics (v1_protocol.md, section 9).
        explored = row["split"] != "test"
        for sector in sectors:
            result += admission_blocks(run, schema.make_system_id(family, sector, V1_VARIANT))
        if family in quarantined:
            continue  # its admission blocks carry the failure and the coverage keeps its ID
        for sector in sectors:
            if tid(family, sector, V1_VARIANT, "Z") in not_admitted:
                continue  # this sector's admission block carries the failure
            for drive in PILOT_DRIVES:
                trajectory_id = tid(family, sector, V1_VARIANT, drive)
                stored = run.trajectory(trajectory_id)
                if stored is None:
                    result.append(absent(trajectory_id, run, "output.number",
                                         "abs(particle number - N)", "1", blocks.NUMBER_TOL))
                    continue
                result += blocks.output_blocks(trajectory_id, stored)
                result += input_blocks(trajectory_id, stored, x, t, expected_v0(row["wells"], x),
                                       expected_pilot_drive(row, drive, V1_VARIANT))
                result += v1_moment_blocks(trajectory_id, stored)
                if explored:
                    reach, summary = v1_reach_blocks(trajectory_id, stored)
                    result += reach
                    extra["reach"][trajectory_id] = summary
                independent_block, digest = v1_independent_block(trajectory_id, stored, covered)
                if independent_block is not None:
                    result.append(independent_block)
                    extra["independent_cases"].append(trajectory_id)
                    extra["independent_hashes"][trajectory_id] = digest
            result += pilot_symmetry_blocks(run, family, sector, row, V1_VARIANT)
            result += v1_guard_blocks(run, family, sector, row, explored)
            # How far B moves from its T afterwards is a measure of the physics: for a test
            # family it is not computed at all. The shared-history checks are.
            prefix, separation = branch_blocks(run, family, sector, row, V1_VARIANT, explored)
            result += prefix
            extra["separation"].update(separation)

    # Every stored trajectory of a sector that has an independent route has to be compared,
    # and has to be one the reviewer froze. The list of what to compare is the plan, not the
    # hash list, which a checkout could hold shortened (found by the reviewer).
    routed = tuple(sector for sector in sectors if sector in V1_INDEPENDENT_SECTORS)
    due = [trajectory_id for trajectory_id in (v1_ids(tuple(family_ids), routed) if routed else [])
           if trajectory_id not in not_admitted
           and schema.parse_trajectory_id(trajectory_id)[0] not in quarantined]
    left_out = sorted(set(due) - set(extra["independent_cases"]))
    result.append(blocks.scope_block(
        "v1.independent_cases", "planned trajectories compared with the independent route",
        "cases", len(due) - len(left_out), len(due), "min",
        reason="v1_independent.py is not in this checkout" if v1_independent is None and due
        else ("not compared: " + ", ".join(left_out[:8])) if left_out else ""))
    hashes = v1_frozen_hashes()
    unfrozen = sorted(set(due) - set(hashes))
    result.append(blocks.scope_block(
        "v1.independent_frozen", "planned trajectories the reviewer froze no density for", "cases",
        len(unfrozen), 0, "max", reason=", ".join(unfrozen[:8])))
    extra["independent_frozen"] = len(due) - len(unfrozen)
    states = [("not frozen" if trajectory_id not in hashes
               else "match" if hashes[trajectory_id] == digest else "differs")
              for trajectory_id, digest in extra.pop("independent_hashes").items()]
    extra["frozen_hashes"] = {state: states.count(state) for state in sorted(set(states))}
    if v1_independent is not None:
        extra["kernels"] = dict(getattr(v1_independent, "KERNELS", {}))

    dataset, audit = v1_dataset_blocks(run, table, family_ids, sectors)
    result += dataset
    extra["dataset"] = audit
    return result, extra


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
          pilot_dir: Path | None = None, family_filter: tuple[str, ...] | None = None,
          sectors: tuple[str, ...] | None = None) -> dict:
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
        elif stage == "box":
            expected = box_ids(family_filter)
            outcome["protocol_sha256"] = generator.sha256_file(PROTOCOL)
            result, extra = stage_box(run, pilot_dir, check_dir, family_filter)
        elif stage == "lw":
            expected = lw_ids(family_filter)
            outcome["protocol_sha256"] = generator.sha256_file(LW_PROTOCOL)
            result, extra = stage_lw(run, check_dir, family_filter)
        elif stage == "v1":
            if sectors is None:  # asked for none: check the run for the sectors it declares
                declared = ((run.manifest or {}).get("header") or {}).get("sectors") or record.get("sectors")
                sectors = tuple(declared) if declared else None
            expected = v1_ids(family_filter, sectors)
            outcome["protocol_sha256"] = generator.sha256_file(V1_PROTOCOL)
            result, extra = stage_v1(run, family_filter, sectors)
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
        # A reader of the table can then tell the file the check wrote from an edited one.
        outcome["residuals_sha256"] = generator.sha256_file(check_dir / "residuals.csv")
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
    parser.add_argument("--stage", required=True, choices=generator.STAGES)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, help="Stage b: the passed calibration run")
    parser.add_argument("--pilot", type=Path, help="Stage box: the passed pilot run")
    parser.add_argument("--families", help="Stages b, box, lw and v1: the families of a partial "
                                           "run")
    parser.add_argument("--shard", help="Stage v1: I/N, the shard the run was generated as")
    parser.add_argument("--sectors", help="Stage v1: the electron sectors the run was generated "
                                          "for, 1e, 2e or both. Default: those the run declares")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    if not (args.run_dir / "trajectories").is_dir():
        print(f"{args.run_dir} is not a run directory", file=sys.stderr)
        return 2
    family_filter = generator.parse_families(args.families)
    if args.shard:
        family_filter = generator.shard_families(args.stage, family_filter, args.shard)
    sectors = generator.parse_sectors(args.sectors)
    if sectors is not None and args.stage != "v1":
        parser.error("--sectors applies to stage v1 only")
    outcome = check(args.stage, args.run_dir, calibration_dir=args.calibration,
                    pilot_dir=args.pilot, family_filter=family_filter, sectors=sectors)
    print_summary(outcome)
    return 0 if outcome["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
