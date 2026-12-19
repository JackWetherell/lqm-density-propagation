"""The check of a Dataset v2 run, section 6 of experiments/E003/v2_protocol.md.

    .venv/bin/python experiments/E003/v2_check.py --run runs/E003/data/v2-h100-001 --check-id check-001

Every trajectory of the run is checked, test families included, because integrity is
mandatory for all of them. For a test family only pass or fail is kept: no value, residual
or worst case of a test family is written, printed or returned. The output goes beside the
run, in `runs/E003/checks/<run-id>/<check-id>/`, so the run directory keeps its own layout.

The reference for the grid, the drive and both observables is the reviewer's independent
route, `v2_independent` (claude-numerics), which reads the family table and draws the drives
itself. Nothing here comes from the generator's recipe.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent / "E001") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "E001"))
import blocks  # noqa: E402
import validate  # noqa: E402

log = logging.getLogger(__name__)

DX_BOHR = 0.2
DRIVES = ("Z", "C", "P", "L", "D")
CHECKS = ("integrity", "grid_and_drive", "two_routes", "number", "initial_state", "stationarity",
          "timing", "delay_identities", "no_state_on_disk")
TABLE_COLUMNS = ("ordinal", "id", "class", "split", "s", "A", "J", "a_au", "b_au",
                 "slope_ha_per_bohr", "c_right_bohr", "c_left_bohr")

# Frozen by the reviewer (claude-numerics) in review/v2_predictions.md, SHA-256
# a08b788b2d609859ff5bfc091708599731a55816fd4df04a6f2091ad9f4e1703, before any trajectory of
# Dataset v2 existed. All absolute, float64. The check refuses to run while any is None.
TOLERANCES: dict[str, float | None] = {
    "grid_abs": 1e-12,           # x, t, v0, u against the independent construction
    "density_abs": 1e-10,        # max |n - n_ref|, bohr^-1
    "current_abs": 1e-10,        # max |j - j_ref|, a.u.
    "number_abs": 1e-10,         # max_k |dx sum n_k - 1|
    "initial_current_abs": 1e-14,  # max |j_0|, and frame 0 common to the five drives
    "z_drift_abs": 1e-10,        # max_k max_i |n_k - n_0| under Z
    "identity_abs": 1e-10,       # delay identities on the run's own arrays
    # The lead's, not the reviewer's: the first frame after a switch must differ from Z by more
    # than 100 times the two-route current tolerance, so a departure is never rounding.
    "onset_min": 1e-8,
}


def require_tolerances(tolerances: dict) -> None:
    missing = [name for name, value in tolerances.items() if value is None]
    if missing:
        raise RuntimeError(f"The reviewer's frozen tolerances are not recorded yet: {missing}")


def read_table(path: Path) -> dict[str, dict]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or tuple(rows[0]) != TABLE_COLUMNS:
        raise ValueError(f"{path} must have the columns {TABLE_COLUMNS}")
    return {row["id"]: row for row in rows}


def tables_agree(reviewer: list[dict], frozen: dict[str, dict]) -> bool:
    """Same families in the same order with equal values: strings and integers exactly, floats to 1e-12."""
    if [str(r["id"]) for r in reviewer] != list(frozen):
        return False
    for r in reviewer:
        f = frozen[str(r["id"])]
        for column in TABLE_COLUMNS:
            if column in ("id", "class", "split"):
                if str(r[column]) != f[column]:
                    return False
            elif column in ("ordinal", "s", "A", "J"):
                if int(r[column]) != int(f[column]):
                    return False
            elif abs(float(r[column]) - float(f[column])) > 1e-12:
                return False
    return True


def load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def family_checks(family: str, archives: dict[str, dict], reference: Callable, row: dict,
                  tolerances: dict) -> tuple[dict[str, bool], dict[str, float], list[str]]:
    """All value checks of one family's five trajectories. Returns pass flags, measures, reasons."""
    ok = {name: True for name in CHECKS if name not in ("integrity", "no_state_on_disk")}
    measures: dict[str, float] = {}
    reasons: list[str] = []

    def fail(check: str, why: str) -> None:
        ok[check] = False
        reasons.append(f"{family}: {check}: {why}")

    A, J = int(row["A"]), int(row["J"])
    for drive, a in archives.items():
        ref = reference(family, drive, allow_held_out=True)  # integrity of every split is mandatory
        grid = max(float(np.abs(a[key] - ref[key]).max()) for key in ("x", "t", "v0", "u"))
        measures[f"{drive}.grid_abs"] = grid
        if not grid <= tolerances["grid_abs"]:
            fail("grid_and_drive", f"{drive} grid or drive differs by {grid:.3e}")
        dn = float(np.abs(a["n"] - ref["n"]).max())
        dj = float(np.abs(a["j_link"] - ref["j_link"]).max())
        measures[f"{drive}.density_abs"], measures[f"{drive}.current_abs"] = dn, dj
        if not dn <= tolerances["density_abs"]:
            fail("two_routes", f"{drive} density differs by {dn:.3e}")
        if not dj <= tolerances["current_abs"]:
            fail("two_routes", f"{drive} current differs by {dj:.3e}")
        number = float(np.abs(DX_BOHR * a["n"].sum(axis=1) - 1.0).max())
        measures[f"{drive}.number_abs"] = number
        if not number <= tolerances["number_abs"]:
            fail("number", f"{drive} number error {number:.3e}")
        j0 = float(np.abs(a["j_link"][0]).max())
        measures[f"{drive}.initial_current_abs"] = j0
        if not j0 <= tolerances["initial_current_abs"]:
            fail("initial_state", f"{drive} initial current {j0:.3e}")
        if not np.array_equal(a["n"][0], archives["Z"]["n"][0]):
            fail("initial_state", f"{drive} starts from another n_0 than Z")
    z = archives["Z"]
    drift = float(np.abs(z["n"] - z["n"][0]).max())
    measures["Z.drift_abs"] = drift
    if not drift <= tolerances["z_drift_abs"]:
        fail("stationarity", f"Z drifts by {drift:.3e}")
    tol_n, tol_j = tolerances["density_abs"], tolerances["current_abs"]
    for drive, first in (("P", A), ("D", A), ("C", 0), ("L", 0)):
        a = archives[drive]
        before_n = float(np.abs(a["n"][: first + 1] - z["n"][: first + 1]).max())
        before_j = float(np.abs(a["j_link"][: first + 1] - z["j_link"][: first + 1]).max())
        after = float(np.abs(a["j_link"][first + 1] - z["j_link"][first + 1]).max())
        measures[f"{drive}.onset_change"] = after
        if not (before_n <= tol_n and before_j <= tol_j):
            fail("timing", f"{drive} departs from Z before frame {first + 1}")
        if not after > tolerances["onset_min"]:
            fail("timing", f"{drive} has not departed from Z at frame {first + 1} ({after:.3e})")
    for drive, sustained in (("P", "C"), ("D", "L")):
        a, s = archives[drive], archives[sustained]
        span = slice(A, J + 1)
        dn = float(np.abs(a["n"][span] - s["n"][: J + 1 - A]).max())
        dj = float(np.abs(a["j_link"][span] - s["j_link"][: J + 1 - A]).max())
        measures[f"{drive}.delay_density_abs"], measures[f"{drive}.delay_current_abs"] = dn, dj
        if not (dn <= tolerances["identity_abs"] and dj <= tolerances["identity_abs"]):
            fail("delay_identities", f"{drive} differs from {sustained} delayed by {A} frames ({dn:.3e}, {dj:.3e})")
    return ok, measures, reasons


def continuity_rms(a: dict, h_au: float) -> float:
    """RMS of the trapezoid continuity residual of a reference trajectory, recorded only."""
    j = np.concatenate([np.zeros_like(a["j_link"][:, :1]), a["j_link"], np.zeros_like(a["j_link"][:, :1])], axis=1)
    divergence = (j[:, 1:] - j[:, :-1]) / DX_BOHR
    residual = np.diff(a["n"], axis=0) / h_au + 0.5 * (divergence[1:] + divergence[:-1])
    return float(np.sqrt(np.mean(residual**2)))


def check(run_dir: Path, check_id: str, out_root: Path, *, reference: Callable, reviewer_table: list[dict],
          frozen_table: Path, tolerances: dict = TOLERANCES) -> dict:
    """Check one run and write `<out_root>/<run-id>/<check-id>/outcome.json`. Returns the outcome."""
    require_tolerances(tolerances)
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    out = Path(out_root) / run_dir.name / check_id
    if out.exists():
        raise FileExistsError(f"{out} exists. Use a fresh check ID.")
    table = read_table(frozen_table)
    table_agrees = tables_agree(reviewer_table, table)
    h_au = float(record["h_au"]) if "h_au" in record else 0.1
    manifest = {entry["trajectory_id"]: entry for entry in record["manifest"]}
    results: dict[str, dict] = {}
    reasons: list[str] = [] if table_agrees else ["the frozen drive table differs from the reviewer's"]
    by_split = {"train": {}, "validation": {}}
    residuals = {}
    for family, row in table.items():
        split = row["split"]
        flags = {name: True for name in CHECKS}
        archives = {}
        for drive in DRIVES:
            entries = [e for e in manifest.values() if e["family_id"] == family and e["drive_id"] == drive]
            path = run_dir / "trajectories" / entries[0]["file"] if len(entries) == 1 else None
            if path is None or not path.exists():
                flags["integrity"] = False
                reasons.append(f"{family}: integrity: {drive} is missing")
                continue
            audit = validate.audit_archive(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if not audit["ok"] or digest != entries[0]["sha256"]:
                flags["integrity"] = False
                reasons.append(f"{family}: integrity: {drive} " + ("fails the schema" if not audit["ok"] else "hash differs"))
                continue
            a = load(path)
            if any(np.iscomplexobj(v) for v in a.values()):
                flags["no_state_on_disk"] = False
                reasons.append(f"{family}: no_state_on_disk: {drive} holds a complex array")
            if str(a["family_id"][()]) != family or str(a["drive_id"][()]) != drive:
                flags["integrity"] = False
                reasons.append(f"{family}: integrity: {drive} carries other IDs")
            archives[drive] = a
        if len(archives) == len(DRIVES):
            ok, measures, why = family_checks(family, archives, reference, row, tolerances)
            flags.update(ok)
            if split == "test":       # sealed: which check failed, never by how much
                why = [f"{family}: {name}: failed" for name, good in ok.items() if not good]
            reasons.extend(why)
            if split in by_split:
                by_split[split][family] = measures
                residuals[family] = {drive: continuity_rms(a, h_au) for drive, a in archives.items()}
        else:
            for name in CHECKS:
                if name not in ("integrity", "no_state_on_disk"):
                    flags[name] = False
        results[family] = {"split": split, "passed": flags}
    screen = validate.audit_scratch_tree(run_dir)
    if screen["state_files"]:
        reasons.append(f"run directory: no_state_on_disk: {screen['state_files']} file(s) could hold a state")
    passed = {name: all(r["passed"][name] for r in results.values()) for name in CHECKS}
    passed["no_state_on_disk"] = passed["no_state_on_disk"] and screen["state_files"] == 0
    passed["drive_table"] = table_agrees
    verdict = "PASS" if all(passed.values()) else "REVIEW"
    worst = {}
    for split, families in by_split.items():
        keys = sorted({key for m in families.values() for key in m})
        worst[split] = {key: max(m[key] for m in families.values() if key in m) for key in keys}
    outcome = {"run_id": run_dir.name, "check_id": check_id, "verdict": verdict, "checks": passed,
               "tolerances": tolerances, "trajectories": 5 * len(results),
               "families": {"total": len(results), "failed": sorted(f for f, r in results.items() if not all(r["passed"].values()))},
               "reasons": reasons, "worst_train_validation": worst,
               "continuity_rms_train_validation": {"median": float(np.median([v for r in residuals.values() for v in r.values()])) if residuals else None,
                                                   "max": float(max((v for r in residuals.values() for v in r.values()), default=float("nan")))},
               "test_families": "pass or fail only"}
    out.mkdir(parents=True)
    (out / "outcome.json").write_text(json.dumps(blocks.strict_json(outcome), indent=1) + "\n", encoding="utf-8")
    return outcome


def main(argv: list[str] | None = None) -> int:
    import v2_independent  # the reviewer's route, imported only when a real check runs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--check-id", required=True)
    parser.add_argument("--out-root", type=Path, default=Path("runs/E003/checks"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    outcome = check(args.run, args.check_id, args.out_root, reference=v2_independent.reference,
                    reviewer_table=v2_independent.drive_table(), frozen_table=HERE / "v2_drives.csv")
    print(f"{outcome['verdict']}: {outcome['trajectories']} trajectories, "
          f"{len(outcome['families']['failed'])} families failed")
    for reason in outcome["reasons"][:20]:
        print("  " + reason)
    return 0 if outcome["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
