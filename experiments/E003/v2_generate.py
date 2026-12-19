"""Generate Dataset v2 with iDEA: one electron, reduced data only, Hartree atomic units.

    python experiments/E003/v2_generate.py --preflight --run-id v2-h100-pre-001
    python experiments/E003/v2_generate.py --run-id v2-h100-001 [--h 0.1] [--families V1S001 ...]
    python experiments/E003/v2_generate.py --run-id v2-h100-001 --resume

Run directories live under `runs/E003/data/` of the project, or under `--out-root` for a trial
outside `runs/`. A run directory is written once: the tree must be clean, the directory must
not exist, and `--resume` continues an interrupted run, skipping every archive that verifies.
An existing archive is never replaced and never deleted.

What a trajectory is
--------------------
`v2_recipes` gives the grid, the static potential `v0`, the times and the drive `u` (K rows,
row k on [t_k, t_k+1)). The iDEA system is one electron (`electrons="u"`) on the v2 grid with
`stencil=3` passed explicitly, through `iDEA.methods.interacting` as E001 ran it. Then, from
E001 without change:

- `solver_idea.ground_state`: iDEA's ground state and E001's admission (residual, norm, node,
  phase, gap, ordering against an independent eigensolve). This module adds one check, zero
  initial link current, which a real ground state meets exactly.
- `solver_idea.trajectory`: `solver_idea.evolve` with `dt_au = h`, one exact
  `expm_multiply` step per interval with row 0 of `v_ptrb` unused and interval k in row k + 1,
  then `observables.reduce` in RAM. The state is dropped before anything is written.
- `writer.write_trajectory`: E001 schema `lqm-e001-v1`, sector `1e`, variant
  `v2_recipes.variant(h)`, trajectory ID `<family>.1e.<variant>.<drive>`, file name
  `schema.archive_name`, the keys of `schema.expected_keys("1e")`, all arrays float64.

No wavefunction is written anywhere, including temporary files. iDEA writes no file.

Outputs
-------
Generation: `trajectories/*.npz`, `log.txt` and `record.json`. The record holds the command,
the full Git revision, package versions, thread settings, h, the variant, the SHA-256 of
`v1_families.csv`, `v2_drives.csv` and `brief.md`, a manifest of every archive (SHA-256,
bytes, family, split, drive), admission records and timings. Pre-flight: `preflight.json`
only, from ground states held in RAM.

Test families carry integrity verdicts only: their admission records are cut to admitted,
reasons and the gap, in the run record and in the pre-flight summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
import sys
import time
from collections.abc import Sequence
from pathlib import Path

# iDEA draws a progress bar for every propagation. tqdm reads this when it is first imported.
os.environ.setdefault("TQDM_DISABLE", "1")

HERE = Path(__file__).resolve().parent
_E001 = HERE.parent / "E001"
if str(_E001) not in sys.path:
    sys.path.append(str(_E001))

import iDEA  # noqa: E402
import numpy as np  # noqa: E402

import blocks  # noqa: E402
import families as e001_families  # noqa: E402
import observables  # noqa: E402
import recipes  # noqa: E402
import run as e001_run  # noqa: E402
import schema  # noqa: E402
import solver_idea  # noqa: E402
import v2_recipes  # noqa: E402
import validate  # noqa: E402
import writer  # noqa: E402

log = logging.getLogger("e003.v2_generate")

PROJECT_ROOT = HERE.parents[1]
DEFAULT_OUT_ROOT = PROJECT_ROOT / "runs" / "E003" / "data"
BRIEF = HERE / "brief.md"
SECTOR = "1e"
RECORD = "record.json"
PREFLIGHT = "preflight.json"
LOG = "log.txt"

# A real ground state has exactly zero link current. Anything above this is not "at rest".
MAX_INITIAL_CURRENT_PER_AU = 1e-12

# What the pre-flight summary and the run record keep of a test family's admission.
SEALED_ADMISSION_KEYS = ("admitted", "reasons", "gap_ha")


# ---- the system and its ground state

def build_system(family_id: str) -> iDEA.system.System:
    """Return the iDEA system of a family on the v2 grid: one electron, three-point stencil.

    The interaction is passed because iDEA's `System` requires one. For one electron
    `iDEA.methods.interacting` replaces it by zero.
    """
    x = v2_recipes.grid()
    return iDEA.system.System(x, v2_recipes.static_potential(family_id), recipes.interaction(x),
                              electrons=recipes.ELECTRONS[SECTOR], stencil=recipes.STENCIL)


def initial_current(system: iDEA.system.System, state: iDEA.state.ManyBodyState) -> float | None:
    """Return max |j_link| of a state in a.u.^-1, from `observables.reduce`, or None if unusable."""
    psi = np.asarray(state.space)
    if psi.shape != (system.x.size,) or not np.isfinite(psi).all():
        return None
    return float(np.abs(observables.reduce(psi[None, :], system.x, SECTOR)["j_link"][0]).max())


def ground_state(family_id: str) -> tuple[iDEA.system.System, iDEA.state.ManyBodyState, dict]:
    """Solve and admit the ground state of a family. Returns the system, state and record.

    The record is E001's admission with `max_initial_current_per_au` added, and a "current"
    reason when it exceeds `MAX_INITIAL_CURRENT_PER_AU`. Never raises on a failed check.
    """
    system = build_system(family_id)
    state, admission = solver_idea.ground_state(system)
    add_current_check(admission, initial_current(system, state))
    return system, state, admission


def add_current_check(admission: dict, current: float | None) -> None:
    """Add the zero-initial-current check to an admission record, in place."""
    admission["max_initial_current_per_au"] = current
    admission["limits"]["max_initial_current_per_au"] = MAX_INITIAL_CURRENT_PER_AU
    if current is not None and current > MAX_INITIAL_CURRENT_PER_AU:
        admission["reasons"].append(f"current: the initial link current reaches {current:.3e} "
                                    f"a.u., more than {MAX_INITIAL_CURRENT_PER_AU:.0e}")
    admission["admitted"] = not admission["reasons"]


def public_admission(admission: dict, split: str) -> dict:
    """Return what a record keeps of an admission: all of it, or the verdict for a test family."""
    if split == "test":
        return {key: admission.get(key) for key in SEALED_ADMISSION_KEYS}
    return admission


# ---- one trajectory

def trajectory_id(family_id: str, drive_id: str, h_au: float) -> str:
    """Return `<family>.1e.<variant>.<drive>`."""
    system_id = schema.make_system_id(family_id, SECTOR, v2_recipes.variant(h_au))
    return schema.make_trajectory_id(system_id, drive_id)


def build_payload(family_id: str, drive_id: str, h_au: float, run_id: str,
                  reduced: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Assemble an archive payload: every key of `schema.expected_keys("1e")` and no other.

    The grid, static potential, times and drive come from `v2_recipes`, the observables from
    `reduced`, which must come from propagating `v2_recipes.drive_rows` of the same family,
    drive and step. Raises ValueError if `reduced` lacks a field or holds another.
    """
    keys = schema.expected_keys(SECTOR)
    from_recipe = ("x", "v0", "t", "u")
    wanted = set(keys) - set(schema.ID_FIELDS) - set(from_recipe)
    if set(reduced) != wanted:
        raise ValueError(f"Reduced fields do not match sector {SECTOR}: missing "
                         f"{sorted(wanted - set(reduced))}, unexpected "
                         f"{sorted(set(reduced) - wanted)}")
    tid = trajectory_id(family_id, drive_id, h_au)
    fields = {
        "schema_version": np.array(schema.SCHEMA_VERSION),
        "run_id": np.array(run_id),
        "family_id": np.array(family_id),
        "system_id": np.array(tid.rsplit(".", 1)[0]),
        "trajectory_id": np.array(tid),
        "drive_id": np.array(drive_id),
        "sector": np.array(SECTOR),
        "x": v2_recipes.grid(),
        "v0": v2_recipes.static_potential(family_id),
        "t": v2_recipes.times(h_au),
        "u": v2_recipes.drive_rows(family_id, drive_id, h_au),
        **reduced,
    }
    return {key: fields[key] for key in keys}


def verify_archive(path: Path, run_id: str, family_id: str, drive_id: str,
                   h_au: float) -> list[str]:
    """Return why an archive is not this run's trajectory, or an empty list if it verifies.

    It must pass `validate.audit_archive` (the schema, read back from the bytes), carry this
    run's ID and trajectory ID, and hold `x`, `t`, `v0` and `u` equal bit for bit to the recipe.
    """
    audit = validate.audit_archive(path)
    if not audit["ok"]:
        return list(audit["problems"])
    problems = []
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["run_id"][()]) != run_id:
            problems.append(f"run_id is {str(archive['run_id'][()])!r}, not {run_id!r}")
        expected_id = trajectory_id(family_id, drive_id, h_au)
        if str(archive["trajectory_id"][()]) != expected_id:
            problems.append(f"trajectory_id is {str(archive['trajectory_id'][()])!r}, "
                            f"not {expected_id!r}")
        for key, want in (("x", v2_recipes.grid()), ("t", v2_recipes.times(h_au)),
                          ("v0", v2_recipes.static_potential(family_id)),
                          ("u", v2_recipes.drive_rows(family_id, drive_id, h_au))):
            if not np.array_equal(archive[key], want):
                problems.append(f"{key} differs from the recipe")
    return problems


# ---- shared helpers

def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def input_hashes() -> dict[str, str]:
    """Return the SHA-256 of the three inputs every record names."""
    return {"families_sha256": sha256_file(v2_recipes.FAMILY_TABLE),
            "drives_sha256": sha256_file(v2_recipes.DRIVE_TABLE),
            "brief_sha256": sha256_file(BRIEF)}


def select_families(family_ids: Sequence[str] | None) -> list[tuple[int, str, str]]:
    """Return (ordinal, family, split) for the chosen families, in ordinal order.

    None means all 240. Raises ValueError for an unknown or repeated family.
    """
    ordered = v2_recipes.ordered_families()
    if family_ids is None:
        return ordered
    known = {family_id for _, family_id, _ in ordered}
    unknown = sorted(set(family_ids) - known)
    if unknown or len(set(family_ids)) != len(family_ids):
        raise ValueError(f"Not a list of distinct Dataset v2 families: unknown {unknown}, "
                         f"given {list(family_ids)}")
    return [entry for entry in ordered if entry[1] in set(family_ids)]


def code_state(allow_dirty: bool) -> tuple[str | None, bool | None]:
    """Return the full Git revision and whether the tree is dirty. Refuse a dirty tree."""
    status = e001_run.git("status", "--porcelain")
    dirty = None if status is None else bool(status)
    if dirty and not allow_dirty:
        raise RuntimeError("The working tree has uncommitted changes. Commit before generating.")
    return e001_run.git("rev-parse", "HEAD"), dirty


def session_header(command: str, code_sha: str | None, dirty: bool | None) -> dict:
    return {"command": command, "started_utc": e001_run.utc_now(), "code_sha": code_sha,
            "code_dirty": dirty, **e001_run.environment(),
            "tqdm_disable": os.environ.get("TQDM_DISABLE")}


def _check_run_id(run_id: str) -> None:
    if schema.RUN_RE.fullmatch(run_id) is None:
        raise ValueError(f"Invalid run ID {run_id!r}")


# ---- pre-flight

def preflight(run_id: str, family_ids: Sequence[str] | None = None, *,
              out_root: Path = DEFAULT_OUT_ROOT, allow_dirty: bool = False,
              command: str = "") -> dict:
    """Admit every chosen ground state in RAM, compare initial densities across splits, and
    write `preflight.json` into a fresh `out_root / run_id`. Returns the summary.

    Nothing but the summary is written, and only after every ground state is done.
    """
    _check_run_id(run_id)
    code_sha, dirty = code_state(allow_dirty)
    run_dir = Path(out_root) / run_id
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists. A pre-flight never replaces another.")
    chosen = select_families(family_ids)
    header = session_header(command, code_sha, dirty)
    start = time.perf_counter()
    admissions, splits, entries = {}, {}, []
    x = v2_recipes.grid()
    for _, family_id, split in chosen:
        system, state, admission = ground_state(family_id)
        admissions[family_id], splits[family_id] = admission, split
        if admission["admitted"]:
            n0 = observables.reduce(np.asarray(state.space)[None, :], x, SECTOR)["n"][0]
            system_id = schema.make_system_id(family_id, SECTOR, v2_recipes.variant())
            entries.append({"family_id": family_id, "system_id": system_id, "sector": SECTOR,
                            "split": split, "pilot": False, "file_sha256": system_id,
                            "group": e001_families.group_key(
                                v2_recipes.family_table().families[family_id].wells),
                            "x": x, "n0": n0})
        del system, state
        log.info("Pre-flight %s (%s): admitted %s %s", family_id, split, admission["admitted"],
                 admission["reasons"])
    summary = {
        "experiment": "E003", "what": "Dataset v2 pre-flight", "run_id": run_id,
        "session": {**header, "ended_utc": e001_run.utc_now(),
                    "wall_s": time.perf_counter() - start},
        **input_hashes(),
        "grid": {"n_points": v2_recipes.N_POINTS, "dx_bohr": v2_recipes.DX_BOHR,
                 "wall_bohr": v2_recipes.WALL_BOHR},
        "sector": SECTOR, "stencil": recipes.STENCIL,
        "family_filter": None if family_ids is None else [fid for _, fid, _ in chosen],
        **summarise(admissions, splits, entries),
    }
    run_dir.mkdir(parents=True)
    with (run_dir / PREFLIGHT).open("x", encoding="utf-8") as handle:
        json.dump(blocks.strict_json(summary), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    return summary


def summarise(admissions: dict[str, dict], splits: dict[str, str], entries: list[dict]) -> dict:
    """Return the pre-flight verdicts: admission counts, the smallest gap, the largest residual
    and initial current, and the closest pair of initial densities across splits by D.

    `admissions` and `splits` are keyed by family. `entries` are those `families.leak_report`
    takes, for admitted families. Test families keep their verdict and gap only.
    """
    report = e001_families.leak_report(entries)
    rejected = {fid: record["reasons"] for fid, record in admissions.items()
                if not record["admitted"]}
    gaps = {fid: record["gap_ha"] for fid, record in admissions.items()
            if record.get("gap_ha") is not None}
    smallest = min(gaps, key=gaps.get) if gaps else None
    closest = min((record["closest"] for record in report["comparisons"]),
                  key=lambda pair: pair["distance"], default=None)

    def largest(key: str) -> float | None:
        values = [record[key] for record in admissions.values() if record.get(key) is not None]
        return max(values) if values else None

    return {
        "systems": len(admissions), "admitted": len(admissions) - len(rejected),
        "not_admitted": rejected,
        "smallest_gap": None if smallest is None else {
            "family_id": smallest, "split": splits[smallest], "gap_ha": gaps[smallest]},
        "largest_residual_ha": largest("residual_ha"),
        "largest_initial_current_per_au": largest("max_initial_current_per_au"),
        "closest_pair_across_splits": closest,
        "leaks": {key: report[key] for key in ("ok", "overlap", "duplicates", "review",
                                               "comparisons", "duplicate_tol", "review_tol",
                                               "not_compared", "asymmetric_grids")},
        "ok": not rejected and report["ok"],
        "admissions": {fid: public_admission(record, splits[fid])
                       for fid, record in admissions.items()},
    }


# ---- generation

def plan(chosen: list[tuple[int, str, str]], h_au: float) -> list[tuple[str, str, str, str]]:
    """Return (trajectory ID, family, split, drive) in generation order: ordinal, then drive."""
    return [(trajectory_id(family_id, drive_id, h_au), family_id, split, drive_id)
            for _, family_id, split in chosen for drive_id in v2_recipes.DRIVES]


def execute(run_id: str, h_au: float = v2_recipes.DATASET_H_AU,
            family_ids: Sequence[str] | None = None, *, resume: bool = False,
            out_root: Path = DEFAULT_OUT_ROOT, allow_dirty: bool = False,
            command: str = "") -> dict:
    """Generate every planned trajectory not yet stored into `out_root / run_id`.

    Raises before creating anything if the run ID or step is invalid, the tree is dirty, the
    frozen drive table does not regenerate, or the directory exists without `resume`. With
    `resume` the run must be the same run (step, families, inputs and revision), and every
    archive already present must verify; an archive that does not stops the run untouched.
    Returns the run record.
    """
    _check_run_id(run_id)
    variant = v2_recipes.variant(h_au)
    chosen = select_families(family_ids)
    code_sha, dirty = code_state(allow_dirty)
    drift = v2_recipes.verify(v2_recipes.DRIVE_TABLE)
    if drift:
        raise RuntimeError(f"The frozen drive table does not regenerate: {drift}")
    run_dir = Path(out_root) / run_id
    if run_dir.exists() and not resume:
        raise FileExistsError(f"{run_dir} exists. Use a fresh run ID, or --resume to continue it.")
    if resume and not run_dir.is_dir():
        raise FileNotFoundError(f"{run_dir} does not exist, so there is nothing to resume")

    planned = plan(chosen, h_au)
    order = {tid: index for index, (tid, _, _, _) in enumerate(planned)}
    family_filter = None if family_ids is None else [fid for _, fid, _ in chosen]
    identity = {"run_id": run_id, "h_au": h_au, "variant": variant,
                "family_filter": family_filter, **input_hashes()}
    record_path = run_dir / RECORD
    if resume:
        record = _resumable_record(record_path, identity, code_sha)
    else:
        record = {
            "experiment": "E003", "what": "Dataset v2 generation", **identity,
            "sector": SECTOR, "schema_version": schema.SCHEMA_VERSION,
            "n_points": v2_recipes.N_POINTS, "n_intervals": v2_recipes.n_intervals(h_au),
            "drives": list(v2_recipes.DRIVES), "planned_trajectories": len(planned),
            "solver": {"package": "iDEA-latest",
                       "version": e001_run.package_versions()["iDEA-latest"],
                       "method": "iDEA.methods.interacting", "electrons": recipes.ELECTRONS[SECTOR],
                       "stencil": recipes.STENCIL, "dt_au": h_au,
                       "steps": "one expm_multiply per interval, v_ptrb row 0 unused, "
                                "interval k in row k + 1"},
            "seeds": {"ground_state": "unseeded: iDEA does not expose the start vector of "
                                      "scipy.sparse.linalg.eigsh",
                      "admission_eigensolve": "LAPACK eigh_tridiagonal, no random number",
                      "drive_draw": f"numpy PCG64, seed {v2_recipes.DRAW_SEED} + ordinal",
                      "propagation": "deterministic: no random number is drawn"},
            "units": "Hartree atomic units: bohr, a.u. of time, hartree, bohr^-1",
            "precision": "float64 stored, complex128 in memory",
            "sessions": [], "admissions": {}, "ground_state_timings": {}, "not_admitted": {},
            "manifest": [], "timings": {}, "status": "running", "disk": None,
        }
    (run_dir / "trajectories").mkdir(parents=True, exist_ok=resume)
    stored = _audit_existing(run_dir / "trajectories", record, planned, h_au)
    record["not_admitted"] = {}
    session = {**session_header(command, code_sha, dirty), "resumed": resume,
               "archives_found": len(stored)}
    record["sessions"].append(session)
    record["status"] = "running"
    e001_run.write_record(record_path, record)

    handler = logging.FileHandler(run_dir / LOG, encoding="utf-8")
    handler.setFormatter(logging.Formatter(e001_run.LOG_FORMAT))
    log.addHandler(handler)
    start, cpu_start = time.perf_counter(), time.process_time()
    try:
        log.info("Run %s, h %s a.u. (%s), code %s, dirty %s, %d planned, %d stored", run_id,
                 h_au, variant, code_sha, dirty, len(planned), len(stored))
        _generate(run_dir, record, record_path, planned, order, h_au, stored,
                  len(record["sessions"]) - 1)
        record["status"] = ("complete" if len(record["manifest"]) == len(planned)
                            else "incomplete")
    except BaseException as error:
        record["status"] = "stopped"
        session["error"] = f"{type(error).__name__}: {error}"
        log.exception("Run stopped")
        raise
    finally:
        session.update({"ended_utc": e001_run.utc_now(), "wall_s": time.perf_counter() - start,
                        "cpu_s": time.process_time() - cpu_start,
                        "peak_rss_mib": e001_run.peak_rss_mib()})
        log.removeHandler(handler)
        handler.close()
        record["disk"] = disk_audit(run_dir, record)
        if record["status"] == "complete" and not record["disk"]["ok"]:
            record["status"] = "failed_audit"
        e001_run.write_record(record_path, record)
    return record


def _generate(run_dir: Path, record: dict, record_path: Path,
              planned: list[tuple[str, str, str, str]], order: dict[str, int], h_au: float,
              stored: set[str], session_index: int) -> None:
    """Solve, propagate, reduce and write each family's trajectories not yet stored."""
    trajectory_dir = run_dir / "trajectories"
    family_ids = list(dict.fromkeys(family_id for _, family_id, _, _ in planned))
    for family_id in family_ids:
        todo = [(tid, split, drive_id) for tid, fid, split, drive_id in planned
                if fid == family_id and tid not in stored]
        if not todo:
            continue
        split = todo[0][1]
        system_id = schema.make_system_id(family_id, SECTOR, v2_recipes.variant(h_au))
        start = time.perf_counter()
        system, state, admission = ground_state(family_id)
        record["ground_state_timings"][system_id] = time.perf_counter() - start
        record["admissions"][system_id] = public_admission(admission, split)
        if not admission["admitted"]:
            for tid, _, _ in todo:
                record["not_admitted"][tid] = admission["reasons"]
            log.warning("%s is not admitted: %s", system_id, admission["reasons"])
            e001_run.write_record(record_path, record)
            continue
        for tid, _, drive_id in todo:
            u = v2_recipes.drive_rows(family_id, drive_id, h_au)
            start, cpu_start = time.perf_counter(), time.process_time()
            reduced = solver_idea.trajectory(system, state, u, h_au)
            wall_s, cpu_s = time.perf_counter() - start, time.process_time() - cpu_start
            file = writer.write_trajectory(
                trajectory_dir, build_payload(family_id, drive_id, h_au, record["run_id"], reduced))
            del reduced
            problems = verify_archive(trajectory_dir / file["file"], record["run_id"], family_id,
                                      drive_id, h_au)
            if problems:
                raise RuntimeError(f"{file['file']} does not verify after writing: {problems}")
            _add_entry(record, order, tid, family_id, split, drive_id, file)
            record["timings"][tid] = {"wall_s": wall_s, "cpu_s": cpu_s,
                                      "session": session_index}
            stored.add(tid)
            e001_run.write_record(record_path, record)
            log.info("Stored %s in %.3f s", tid, wall_s)
        del system, state


def _add_entry(record: dict, order: dict[str, int], tid: str, family_id: str, split: str,
               drive_id: str, file: dict, **extra) -> None:
    record["manifest"].append({"trajectory_id": tid, "file": file["file"],
                               "sha256": file["sha256"], "n_bytes": file["n_bytes"],
                               "family_id": family_id, "split": split, "drive_id": drive_id,
                               **extra})
    record["manifest"].sort(key=lambda entry: order[entry["trajectory_id"]])


def _resumable_record(record_path: Path, identity: dict, code_sha: str | None) -> dict:
    """Return the record of an interrupted run, or raise if this session may not continue it."""
    if not record_path.is_file():
        raise RuntimeError(f"{record_path.parent} has no {RECORD}, so what its first session ran "
                           "cannot be established. Start a fresh run ID.")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record.get("status") == "complete":
        raise FileExistsError(f"{record_path.parent} is complete. Nothing to resume.")
    differences = [f"{key} was {record.get(key)!r}, now {value!r}"
                   for key, value in identity.items() if record.get(key) != value]
    first = (record.get("sessions") or [{}])[0]
    if first.get("code_sha") != code_sha:
        differences.append(f"revision was {first.get('code_sha')!r}, now {code_sha!r}")
    if differences:
        raise RuntimeError(f"Cannot resume {identity['run_id']}: {'; '.join(differences)}. "
                           "Start a fresh run ID.")
    return record


def _audit_existing(trajectory_dir: Path, record: dict,
                    planned: list[tuple[str, str, str, str]], h_au: float) -> set[str]:
    """Verify every archive already in a run and return the trajectory IDs that stand.

    An archive must be planned, verify against the recipe and, if the manifest lists it, have
    the hash the manifest gives. A verified archive the manifest lacks (written by a session
    that died before saving its record) is added to it. Anything else raises: a resumed run
    never builds on a damaged or foreign file, and never deletes one.
    """
    by_id = {tid: (family_id, split, drive_id) for tid, family_id, split, drive_id in planned}
    order = {tid: index for index, tid in enumerate(by_id)}
    listed = {entry["trajectory_id"]: entry for entry in record["manifest"]}
    found = {}
    for path in sorted(trajectory_dir.glob("*.npz")):
        try:
            tid = schema.trajectory_id_from_archive_name(path.name)
        except ValueError:
            raise RuntimeError(f"{path.name} is not a trajectory archive name") from None
        if tid not in by_id:
            raise RuntimeError(f"{path.name} is not planned by this run")
        family_id, split, drive_id = by_id[tid]
        problems = verify_archive(path, record["run_id"], family_id, drive_id, h_au)
        if problems:
            raise RuntimeError(f"{path.name} does not verify, so the run cannot resume: {problems}")
        found[tid] = path
    missing = sorted(set(listed) - set(found))
    if missing:
        raise RuntimeError(f"The manifest lists archives that are not on disk: {missing}")
    for tid, path in found.items():
        digest = sha256_file(path)
        if tid in listed:
            if listed[tid]["sha256"] != digest:
                raise RuntimeError(f"{path.name} differs from the hash in the manifest")
            continue
        family_id, split, drive_id = by_id[tid]
        _add_entry(record, order, tid, family_id, split, drive_id,
                   {"file": path.name, "sha256": digest, "n_bytes": path.stat().st_size},
                   recovered_on_resume=True)
        log.warning("Recovered %s, written before its record was saved", path.name)
    return set(found)


def disk_audit(run_dir: Path, record: dict) -> dict:
    """Audit everything under a run directory: the layout, and no file that could hold a state.

    The layout is `record.json`, `log.txt` and `trajectories/*.npz` listed in the manifest.
    `wavefunction_files_written` counts files `validate.audit_scratch_tree` flags: complex,
    object or structured arrays, configuration-space shapes, pickles and unknown binaries.
    """
    screen = validate.audit_scratch_tree(run_dir)
    listed = {f"trajectories/{entry['file']}" for entry in record["manifest"]}
    problems = []
    for path in sorted(run_dir.rglob("*")):
        relative = path.relative_to(run_dir).as_posix()
        if path.is_dir() and relative == "trajectories":
            continue
        if relative not in {RECORD, LOG} | listed:
            problems.append(f"{relative}: not part of the run layout")
    trajectory_bytes = sum(entry["n_bytes"] for entry in record["manifest"])
    return {"ok": not problems and screen["state_files"] == 0, "layout_problems": problems,
            "files": screen["files"], "run_dir_bytes": screen["bytes"],
            "trajectory_bytes": trajectory_bytes,
            "trajectory_archives": screen["trajectory_archives"],
            "wavefunction_files_written": screen["state_files"]}


# ---- command line

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="Fresh run ID, for example v2-h100-001")
    parser.add_argument("--preflight", action="store_true",
                        help="Admit every ground state and compare initial densities, in RAM")
    parser.add_argument("--h", type=float, help="Time step in a.u.: 0.1 (default), 0.05 or 0.025")
    parser.add_argument("--families", nargs="+", help="Only these families, for a partial run")
    parser.add_argument("--resume", action="store_true", help="Continue an interrupted run")
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT,
                        help="Directory of run directories, default runs/E003/data of the project")
    args = parser.parse_args(argv)
    if args.preflight and (args.h is not None or args.resume):
        parser.error("--preflight takes neither --h nor --resume")
    logging.basicConfig(level=logging.INFO, format=e001_run.LOG_FORMAT)
    command = shlex.join([sys.executable, *(sys.argv if argv is None else ["v2_generate.py", *argv])])
    if args.preflight:
        summary = preflight(args.run_id, args.families, out_root=args.out_root, command=command)
        print(f"{summary['admitted']} of {summary['systems']} ground states admitted, smallest "
              f"gap {summary['smallest_gap']}, closest pair across splits "
              f"{summary['closest_pair_across_splits']}, leaks ok {summary['leaks']['ok']}. "
              f"Summary: {args.out_root / args.run_id / PREFLIGHT}")
        return 0 if summary["ok"] else 1
    h_au = v2_recipes.DATASET_H_AU if args.h is None else args.h
    record = execute(args.run_id, h_au, args.families, resume=args.resume,
                     out_root=args.out_root, command=command)
    print(f"Run {record['run_id']} ({record['variant']}): {len(record['manifest'])} of "
          f"{record['planned_trajectories']} trajectories stored, status {record['status']}, "
          f"not admitted {sorted(record['not_admitted']) or 'none'}, wavefunction files "
          f"written {record['disk']['wavefunction_files_written']}")
    return 0 if record["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
