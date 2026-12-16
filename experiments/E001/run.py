"""Generate E001 trajectories with iDEA and store reduced data only.

Run from the project root, from a clean tree, with a fresh run directory:

    python experiments/E001/run.py --stage a --run-dir runs/E001/cal-001
    python experiments/E001/run.py --stage b --run-dir runs/E001/pilot-001 --calibration runs/E001/cal-001
    python experiments/E001/run.py --stage box --run-dir runs/E001/box-001 --pilot runs/E001/pilot-001
    python experiments/E001/run.py --stage v1 --run-dir runs/E001/v1-1e-001 --sectors 1e

Stage a is the calibration of section 3 of brief.md and stage b the pilot of section 4. Stage
box generates the larger boxes of box_protocol.md for the sentinel systems. Stage v1 generates
Dataset v1 of v1_protocol.md in phases: --sectors names the electron sectors a run holds, and
--shard I/N takes every N-th family starting at the I-th, so that N processes, each with its
own run directory, share the work. Each trajectory is
propagated in RAM, reduced to densities and diagnostics, and written as one archive through
the strict writer. No wavefunction reaches the disk. Hartree atomic units.

A run directory is written once. An interrupted run is continued with --resume, which audits
the archives already present, solves the ground states again and carries on. The manifest is
written only when every planned case is either stored or recorded as not admitted.

This module never reads a reference, an independent output or a check outcome, apart from
confirming that the calibration named by --calibration, or the pilot named by --pilot, passed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import platform
import resource
import shlex
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

# iDEA draws a progress bar for every propagation. tqdm reads this when it is first imported.
os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np  # noqa: E402
import scipy  # noqa: E402

import evidence  # noqa: E402
import families  # noqa: E402
import manifest  # noqa: E402
import recipes  # noqa: E402
import schema  # noqa: E402
import solver_idea  # noqa: E402
import validate  # noqa: E402
import writer  # noqa: E402

log = logging.getLogger("e001.run")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BRIEF = Path(__file__).with_name("brief.md")
PROTOCOL = Path(__file__).with_name("box_protocol.md")
LW_PROTOCOL = Path(__file__).with_name("lw_protocol.md")
V1_PROTOCOL = Path(__file__).with_name("v1_protocol.md")
# The stages that follow a protocol of their own, and the file that states it.
STAGE_PROTOCOL = {"box": PROTOCOL, "lw": LW_PROTOCOL, "v1": V1_PROTOCOL}
LOG_FORMAT = "%(asctime)s %(levelname)s %(message)s"
STAGES = ("a", "b", "box", "lw", "v1")
NOMINAL_VARIANT = "nom"
# The grid on which a failed admission in either sector quarantines the whole matched family.
# Dataset v1 is generated sector by sector, so there a failed admission costs only its own
# sector, and the other sector of the family stands (v1_protocol.md, section 4).
MATCHED_VARIANT = {"v1": None}
PREREQUISITE_KEYS = ("run_id", "manifest_sha256", "source_revision")


def sha256_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str | None:
    """Return the output of a Git command in the project, or None outside a repository."""
    try:
        result = subprocess.run(("git", *args), cwd=PROJECT_ROOT, capture_output=True, text=True,
                                check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def environment() -> dict:
    """Describe the interpreter, packages and host. Goes in run.json, never in the manifest."""
    thread_variables = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    return {
        "python": platform.python_version(),
        "packages": package_versions(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "thread_env": {name: os.environ.get(name) for name in thread_variables},
    }


def package_versions() -> dict[str, str]:
    """Return the versions of the packages that determine the numbers."""
    return {"iDEA-latest": importlib.metadata.version("iDEA-latest"), "numpy": np.__version__,
            "scipy": scipy.__version__}


def output_summary(reduced: dict[str, np.ndarray], x_bohr: np.ndarray, sector: str) -> dict:
    """Return the worst norm, particle-number and density values of one trajectory.

    Measured in RAM before the state's reduction is stored, for the run record. The checker
    recomputes them from the archive and makes the decision.
    """
    dx_bohr = x_bohr[1] - x_bohr[0]
    number = dx_bohr * reduced["n"].sum(axis=1)
    return {
        "max_norm_error": float(np.abs(reduced["norm2"] - 1).max()),
        "max_number_error": float(np.abs(number - schema.N_ELECTRONS[sector]).max()),
        "min_density_per_bohr": float(reduced["n"].min()),
    }


def passed_calibration(calibration_dir: Path) -> dict:
    """Return the provenance of a calibration run whose latest check passed, or raise.

    The pilot uses the calibration only as a prerequisite. Nothing from it enters a trajectory.
    "Latest" is the most recent attempt by number. An attempt that did not finish, a verdict
    other than PASS, or archives that changed since the check all withdraw the prerequisite
    (see evidence.py). Raises evidence.EvidenceError with the reason.
    """
    outcome = evidence.accepted_check(calibration_dir, "a")
    return {"run_id": outcome["run_id"], "check_id": outcome["check_id"],
            "manifest_sha256": outcome["manifest_sha256"],
            "source_revision": outcome["run_code_sha"]}


def passed_pilot(pilot_dir: Path, family_ids: Sequence[str]) -> dict:
    """Return the provenance of a pilot run whose latest check passed and covers `family_ids`.

    The box study reuses the pilot's nominal and wide trajectories of the sentinel systems.
    The generator only confirms that they stand: nothing from the pilot enters a trajectory.
    The same rule as for the calibration applies (see evidence.py), and a partial pilot counts
    only for the families it was run for. Raises evidence.EvidenceError with the reason.
    """
    outcome = evidence.accepted_check(pilot_dir, "b")
    covered = outcome.get("family_filter") or []
    uncovered = sorted(set(family_ids) - set(covered)) if covered else []
    if uncovered:
        raise evidence.EvidenceError(f"{pilot_dir}: its latest check, {outcome['check_id']}, was "
                                     f"run for {covered} and does not cover {uncovered}")
    return {"run_id": outcome["run_id"], "check_id": outcome["check_id"],
            "manifest_sha256": outcome["manifest_sha256"],
            "source_revision": outcome["run_code_sha"], "partial": bool(outcome.get("partial"))}


def plan(stage: str, family_filter: tuple[str, ...] | None,
         sectors: tuple[str, ...] | None = None) -> list[recipes.Case]:
    """Return the cases of a stage, restricted to some families when a filter is given.

    `sectors` restricts stage v1 to some electron sectors. No other stage takes it.
    """
    if sectors is not None and stage != "v1":
        raise ValueError("--sectors applies to stage v1 only")
    if stage == "b":
        return recipes.stage_b_cases(family_filter)
    if stage == "box":
        return recipes.box_cases(family_filter)
    if stage == "lw":
        return recipes.lw_cases(family_filter)
    if stage == "v1":
        return recipes.v1_cases(family_filter, sectors)
    if stage != "a":
        raise ValueError(f"Unknown stage {stage!r}. Expected one of {STAGES}")
    if family_filter:
        raise ValueError("--families applies to stages b, box, lw and v1 only")
    return recipes.stage_a_cases()


def shard_families(stage: str, family_filter: tuple[str, ...] | None, text: str) -> tuple[str, ...]:
    """Return the families of shard "I/N": every N-th family the stage plans, from the I-th.

    The families are counted in the order of the plan, after `family_filter`, so the N shards
    of a stage are disjoint and together hold every family. A shard is then an ordinary
    partial run for the families returned.
    """
    if stage != "v1":
        raise ValueError("--shard applies to stage v1 only")
    try:
        index, count = (int(part) for part in text.split("/"))
    except ValueError:
        raise ValueError(f"Not a shard: {text!r}. Expected I/N, for example 0/2") from None
    if not 0 <= index < count:
        raise ValueError(f"Not a shard: {text!r}. I must be at least 0 and less than N")
    ordered = list(dict.fromkeys(case.family_id for case in plan(stage, family_filter)))
    chosen = tuple(ordered[index::count])
    if not chosen:
        raise ValueError(f"Shard {text} of {len(ordered)} families is empty")
    return chosen


def existing_archives(trajectory_dir: Path) -> dict[str, dict]:
    """Audit the archives already in a run directory. Returns trajectory ID -> audit record.

    Raises if any archive fails its audit: a resumed run never builds on a damaged file and
    never deletes one.
    """
    found = {}
    for path in sorted(trajectory_dir.glob("*.npz")):
        audit = validate.audit_archive(path)
        if not audit["ok"]:
            raise RuntimeError(f"{path.name} fails its audit, so the run cannot resume: "
                               f"{audit['problems']}")
        found[schema.trajectory_id_from_archive_name(path.name)] = audit
    return found


def generate(cases: list[recipes.Case], run_dir: Path, run_id: str, record: dict,
             record_path: Path, matched_variant: str | None = NOMINAL_VARIANT) -> None:
    """Propagate and store every case not yet stored, family by family.

    A family whose ground state on `matched_variant` fails admission in either sector is
    quarantined whole: none of its trajectories is written and its ID is kept with the
    reasons. Another variant that fails admission loses only its own cases, and with
    `matched_variant` None that is the rule for every system. Updates `record` in place.
    """
    trajectory_dir = run_dir / "trajectories"
    stored = record["trajectories"]
    family_ids = list(dict.fromkeys(case.family_id for case in cases))
    for family_id in family_ids:
        family_cases = [case for case in cases if case.family_id == family_id]
        systems = list(dict.fromkeys((c.sector, c.variant) for c in family_cases))
        if all(schema.make_trajectory_id(schema.make_system_id(c.family_id, c.sector, c.variant),
                                         c.drive_id) in stored for c in family_cases):
            continue

        # Solve every ground state of the family first, so that a failed nominal admission in
        # one sector stops the matched family before anything is written for the other.
        prepared = {}
        for sector, variant in systems:
            system_id = schema.make_system_id(family_id, sector, variant)
            system = solver_idea.build_system(family_id, sector, variant)
            start = time.perf_counter()
            state, admission = solver_idea.ground_state(system)
            admission["wall_s"] = time.perf_counter() - start
            record["admissions"][system_id] = admission
            prepared[sector, variant] = (system, state, admission)
            log.info("Ground state %s: admitted %s, reasons %s", system_id, admission["admitted"],
                     admission["reasons"])

        failed_nominal = [schema.make_system_id(family_id, sector, variant)
                          for (sector, variant), (_, _, admission) in prepared.items()
                          if variant == matched_variant and not admission["admitted"]]
        if failed_nominal:
            reasons = {system_id: record["admissions"][system_id]["reasons"]
                       for system_id in failed_nominal}
            record["quarantined"][family_id] = reasons
            log.warning("Family %s is quarantined: %s", family_id, reasons)
            continue

        for case in family_cases:
            system_id = schema.make_system_id(case.family_id, case.sector, case.variant)
            trajectory_id = schema.make_trajectory_id(system_id, case.drive_id)
            if trajectory_id in stored:
                continue
            system, state, admission = prepared[case.sector, case.variant]
            if not admission["admitted"]:
                record["not_admitted"][trajectory_id] = admission["reasons"]
                continue
            u = recipes.drive(case.family_id, case.drive_id, case.variant)
            dt_au = recipes.VARIANTS[case.variant].dt_au
            start, cpu_start = time.perf_counter(), time.process_time()
            reduced = solver_idea.trajectory(system, state, u, dt_au)
            wall_s, cpu_s = time.perf_counter() - start, time.process_time() - cpu_start
            summary = output_summary(reduced, recipes.grid(case.variant), case.sector)
            file = writer.write_trajectory(trajectory_dir,
                                           solver_idea.payload(case, run_id, reduced))
            del reduced
            audit = validate.audit_archive(trajectory_dir / file["file"])
            if not audit["ok"]:
                raise RuntimeError(f"{file['file']} fails its audit after writing: "
                                   f"{audit['problems']}")
            stored[trajectory_id] = {**file, "role": case.role, "wall_s": wall_s, "cpu_s": cpu_s,
                                     "peak_rss_mib": peak_rss_mib(), **summary,
                                     "session": len(record["sessions"]) - 1}
            write_record(record_path, record)
            log.info("Stored %s in %.2f s: %s", trajectory_id, wall_s, summary)
        del prepared


def peak_rss_mib() -> float:
    """Return the peak resident memory of this process so far, in MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _prerequisite_identity(provenance: dict | None) -> dict | None:
    """Return what identifies a prerequisite run, leaving out the check that accepted it."""
    return None if provenance is None else {key: provenance.get(key) for key in PREREQUISITE_KEYS}


def resumable_record(record_path: Path, *, stage: str, run_id: str, code_sha: str | None,
                     family_filter: tuple[str, ...] | None, brief_sha256: str,
                     calibration: dict | None, found: dict[str, dict],
                     pilot: dict | None = None, sectors: tuple[str, ...] | None = None) -> dict:
    """Return the record of an interrupted run, or raise if this session may not continue it.

    A resumed run must be the same run: the same stage, run ID, family filter, brief,
    calibration, pilot and source revision as the session that started it. Otherwise one manifest
    would name a single revision for archives written by two. Every archive the record
    already lists must also still be on disk with the hash recorded for it. Raises
    RuntimeError naming the first difference, and changes nothing.
    """
    if not record_path.exists():
        raise RuntimeError(f"{record_path.parent} has no run record, so what its first session "
                           "ran cannot be established. Start a fresh run ID.")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    first = (record.get("sessions") or [{}])[0]
    expected = [
        ("stage", record.get("stage"), stage),
        ("run ID", record.get("run_id"), run_id),
        ("family filter", record.get("family_filter"), list(family_filter) if family_filter else None),
        ("brief SHA-256", record.get("brief_sha256"), brief_sha256),
        ("calibration", _prerequisite_identity(record.get("calibration")),
         _prerequisite_identity(calibration)),
        ("pilot", _prerequisite_identity(record.get("pilot")), _prerequisite_identity(pilot)),
        ("sectors", record.get("sectors"), list(sectors) if sectors else None),
        ("source revision", first.get("code_sha"), code_sha),
    ]
    for name, recorded, now in expected:
        if recorded != now:
            raise RuntimeError(f"Cannot resume {run_id}: its {name} was {recorded!r} and this "
                               f"session's is {now!r}. Start a fresh run ID.")
    missing = sorted(set(record["trajectories"]) - set(found))
    if missing:
        raise RuntimeError(f"The run record lists archives that are not on disk: {missing}")
    changed = sorted(trajectory_id for trajectory_id, entry in record["trajectories"].items()
                     if entry["sha256"] != found[trajectory_id]["sha256"])
    if changed:
        raise RuntimeError(f"Cannot resume {run_id}: archives differ from the hashes recorded "
                           f"for them: {changed}")
    return record


def build_manifest(cases: list[recipes.Case], record: dict, header: dict) -> dict:
    """Assemble the deterministic manifest from the stored trajectories."""
    rows = []
    for case in cases:
        system_id = schema.make_system_id(case.family_id, case.sector, case.variant)
        trajectory_id = schema.make_trajectory_id(system_id, case.drive_id)
        if trajectory_id not in record["trajectories"]:
            continue
        stored = record["trajectories"][trajectory_id]
        recipe = recipes.recipe(case)
        rows.append(manifest.trajectory_row(
            trajectory_id=trajectory_id, role=case.role,
            group=families.group_key(recipes.family_of(case.family_id).wells), recipe=recipe,
            # The undriven partner of a driven run. A zero-drive run has none.
            paired_z_id=None if case.drive_id == "Z" else recipe.get("paired_z_trajectory_id"),
            file={key: stored[key] for key in ("file", "sha256", "n_bytes")}))
    return manifest.build(header, rows)


def execute(stage: str, run_dir: Path, *, calibration_dir: Path | None = None,
            pilot_dir: Path | None = None, family_filter: tuple[str, ...] | None = None,
            resume: bool = False, allow_dirty: bool = False, command: str = "",
            sectors: tuple[str, ...] | None = None) -> dict:
    """Run one stage into `run_dir` and return the run record.

    `sectors` names the electron sectors of a phase of stage v1. None means both.

    Raises before creating anything if the tree is dirty, the run ID is malformed, the
    calibration or the pilot has not passed, or the directory exists without `resume`.
    """
    run_id = run_dir.name
    if schema.RUN_RE.fullmatch(run_id) is None:
        raise ValueError(f"Invalid run ID {run_id!r}")
    status = git("status", "--porcelain")
    code_dirty = None if status is None else bool(status)
    if code_dirty and not allow_dirty:
        raise RuntimeError("The working tree has uncommitted changes. Commit before measuring.")
    calibration = None
    if stage == "b":
        if calibration_dir is None:
            raise ValueError("Stage b needs --calibration, the run directory of a passed stage a")
        calibration = passed_calibration(calibration_dir)
    if stage == "v1":
        sectors = recipes.v1_sectors(sectors)
    cases = plan(stage, family_filter, sectors)
    pilot = None
    if stage == "box":
        if pilot_dir is None:
            raise ValueError("Stage box needs --pilot, the run directory of a passed stage b")
        pilot = passed_pilot(pilot_dir, list(dict.fromkeys(case.family_id for case in cases)))

    if run_dir.exists() and not resume:
        raise FileExistsError(f"{run_dir} exists. Use a fresh run ID, or --resume to continue it.")
    if resume and (run_dir / "manifest.json").exists():
        raise FileExistsError(f"{run_dir} already has a manifest. The run is complete.")
    (run_dir / "trajectories").mkdir(parents=True, exist_ok=resume)

    record_path = run_dir / "run.json"
    code_sha = git("rev-parse", "HEAD")
    brief_sha256 = sha256_file(BRIEF)
    found = existing_archives(run_dir / "trajectories")
    if resume:
        record = resumable_record(record_path, stage=stage, run_id=run_id, code_sha=code_sha,
                                  family_filter=family_filter, brief_sha256=brief_sha256,
                                  calibration=calibration, found=found, pilot=pilot,
                                  sectors=sectors)
    else:
        record = {"experiment": "E001", "stage": stage, "run_id": run_id, "sessions": [],
                  "admissions": {}, "quarantined": {}, "not_admitted": {}, "trajectories": {}}
    record["not_admitted"] = {}

    unknown = sorted(set(found) - set(record["trajectories"]))
    planned_roles = {schema.make_trajectory_id(schema.make_system_id(
        c.family_id, c.sector, c.variant), c.drive_id): c.role for c in cases}
    foreign = sorted(set(unknown) - set(planned_roles))
    if foreign:
        raise RuntimeError(f"{run_dir} holds archives this run does not plan, so it cannot "
                           f"resume: {foreign[:6]}")
    for trajectory_id in unknown:
        # Written by a session that died between storing the archive and saving its record.
        # The check above has already held this session to that session's source revision.
        audit = found[trajectory_id]
        record["trajectories"][trajectory_id] = {
            "file": audit["file"], "sha256": audit["sha256"], "n_bytes": audit["n_bytes"],
            "role": planned_roles[trajectory_id],
            "recovered_on_resume": True}

    session = {"command": command, "started_utc": utc_now(), "code_sha": code_sha,
               "code_dirty": code_dirty, "resumed": resume, "archives_found": len(found),
               **environment()}
    record["sessions"].append(session)
    record.update({"brief_sha256": brief_sha256, "calibration": calibration,
                   "family_filter": list(family_filter) if family_filter else None,
                   "partial": bool(family_filter), "planned_trajectories": len(cases),
                   "status": "running"})
    if stage == "box":
        record["pilot"] = pilot
    if stage in STAGE_PROTOCOL:
        record["protocol_sha256"] = sha256_file(STAGE_PROTOCOL[stage])
    if stage == "v1":
        record["families_sha256"] = sha256_file(recipes.V1_TABLE)
        record["sectors"] = list(sectors)
    # On disk before the first trajectory, and again after each one, so that a session that
    # dies leaves a record of what it was and what it had stored.
    write_record(record_path, record)

    file_handler = logging.FileHandler(run_dir / "log.txt", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    log.addHandler(file_handler)
    start, cpu_start = time.perf_counter(), time.process_time()
    try:
        log.info("Stage %s, run %s, code %s, dirty %s, %d cases, %d already stored", stage,
                 run_id, session["code_sha"], code_dirty, len(cases), len(found))
        generate(cases, run_dir, run_id, record, record_path,
                 MATCHED_VARIANT.get(stage, NOMINAL_VARIANT))
        header = {
            "manifest_version": manifest.MANIFEST_VERSION, "experiment": manifest.EXPERIMENT,
            "stage": stage, "run_id": run_id, "schema_version": schema.SCHEMA_VERSION,
            "brief_sha256": record["brief_sha256"], "source_revision": session["code_sha"],
            "solver": {"package": "iDEA-latest", "version": package_versions()["iDEA-latest"],
                       "method": "iDEA.methods.interacting", "stencil": recipes.STENCIL,
                       "electrons": dict(recipes.ELECTRONS)},
            "packages": {**package_versions(), "python": platform.python_version()},
            "seeds": {
                "ground_state": "unseeded: iDEA does not expose the start vector of "
                                "scipy.sparse.linalg.eigsh",
                "admission_eigensolve": "numpy PCG64, seed 0",
                "propagation": "deterministic: no random number is drawn",
                "split_seed": 20261214,
            },
            "units": "Hartree atomic units: bohr, a.u. of time, hartree, bohr^-1",
            "precision": "float64 stored, complex128 in memory",
            "interaction": recipes.INTERACTION_FORMULA,
            "partial": record["partial"], "family_filter": record["family_filter"],
            "calibration": calibration,
            "quarantined": record["quarantined"], "not_admitted": record["not_admitted"],
        }
        if stage == "box":
            header["pilot"] = pilot
        if stage in STAGE_PROTOCOL:
            header["protocol_sha256"] = record["protocol_sha256"]
        if stage == "v1":
            header["families_sha256"] = record["families_sha256"]
            header["sectors"] = record["sectors"]
        document = build_manifest(cases, record, header)
        record["manifest_sha256"] = manifest.write(run_dir / "manifest.json", document)
        record["status"] = "complete"
        log.info("Manifest %s with %d trajectories", record["manifest_sha256"],
                 len(record["trajectories"]))
    except BaseException as error:
        record["status"] = "stopped"
        session["error"] = f"{type(error).__name__}: {error}"
        log.exception("Run stopped")
        raise
    finally:
        session.update({"ended_utc": utc_now(), "wall_s": time.perf_counter() - start,
                        "cpu_s": time.process_time() - cpu_start, "peak_rss_mib": peak_rss_mib()})
        log.removeHandler(file_handler)
        file_handler.close()
        tree = validate.audit_run_tree(run_dir)
        record["disk"] = {
            "trajectory_bytes": sum(t["n_bytes"] for t in record["trajectories"].values()),
            "run_dir_bytes": tree["bytes"], "files": tree["files"],
            "wavefunction_files_written": tree["state_files"],
        }
        write_record(record_path, record)
    return record


def utc_now() -> str:
    """Return the current UTC time to the second, ISO 8601."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_record(path: Path, record: dict) -> None:
    """Replace run.json atomically. It is the one file of a run that a resume rewrites."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_families(text: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated family list, rejecting IDs no family table defines."""
    if not text:
        return None
    family_ids = tuple(part.strip() for part in text.split(",") if part.strip())
    unknown = [family_id for family_id in family_ids
               if family_id not in recipes.FAMILIES and family_id not in recipes.V1_FAMILIES]
    if unknown:
        raise ValueError(f"Unknown families {unknown}")
    return family_ids


def parse_sectors(text: str | None) -> tuple[str, ...] | None:
    """Parse a comma-separated list of electron sectors. None when nothing is given."""
    if not text:
        return None
    return recipes.v1_sectors([part.strip() for part in text.split(",") if part.strip()])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--run-dir", required=True, type=Path, help="Fresh run directory")
    parser.add_argument("--calibration", type=Path, help="Stage b: run directory of a passed "
                                                         "stage a")
    parser.add_argument("--pilot", type=Path, help="Stage box: run directory of a passed stage b")
    parser.add_argument("--families", help="Stages b, box, lw and v1: comma-separated family "
                                           "IDs, for a partial run")
    parser.add_argument("--shard", help="Stage v1: I/N, every N-th family starting at the I-th")
    parser.add_argument("--sectors", help="Stage v1: comma-separated electron sectors of this "
                                          "phase, 1e, 2e or both. Default both")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    family_filter = parse_families(args.families)
    if args.shard:
        family_filter = shard_families(args.stage, family_filter, args.shard)
    record = execute(args.stage, args.run_dir, calibration_dir=args.calibration,
                     pilot_dir=args.pilot, family_filter=family_filter,
                     sectors=parse_sectors(args.sectors), resume=args.resume,
                     command=shlex.join([sys.executable, *sys.argv]))
    stored, quarantined = len(record["trajectories"]), sorted(record["quarantined"])
    print(f"Run {record['run_id']}: {stored} of {record['planned_trajectories']} trajectories "
          f"stored, quarantined families {quarantined or 'none'}, "
          f"wavefunction files written {record['disk']['wavefunction_files_written']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
