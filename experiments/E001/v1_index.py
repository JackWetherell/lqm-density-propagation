"""One index over the runs that hold Dataset v1 (v1_protocol.md, section 4).

    python experiments/E001/v1_index.py --out runs/E001/v1-index-001.json runs/E001/v1-1e-001

Dataset v1 is one dataset generated in phases: a run holds some electron sectors of some
families, and later runs add the rest. The index is what joins them. It lists every stored
trajectory with the run and file that hold it, gives each family its class, group and frozen
split from the table, and states for each family which sectors are stored, which were not
admitted and which have not been generated. A family with one sector stored and the other not
admitted is an incomplete pairing: its stored sector stays valid and the index says so.

A run enters the index only if it is a complete stage v1 run whose latest check is a current
PASS, made for the family table of this checkout and the archive schema in use. A trajectory
found in two runs is refused, because neither copy could then be called the dataset's.

The index holds IDs, hashes and counts. It holds no array and no path beyond a file name.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import check
import evidence
import families
import manifest
import recipes
import run as generator
import schema
import v1_sampling

INDEX_VERSION = "lqm-e001-v1-index-1"
STORED, NOT_ADMITTED, NOT_GENERATED, INCOMPLETE = ("stored", "not admitted", "not generated",
                                                   "incomplete")


def build(run_dirs: Sequence[Path]) -> dict:
    """Return the index over the given run directories. Raises ValueError naming what is wrong.

    Reads each run's record, manifest and latest check, and the frozen table. No archive is
    opened: that the files are the manifest's is what the run's check established.
    """
    rows, split_of = v1_sampling.read_table(recipes.V1_TABLE)
    table_sha256 = generator.sha256_file(recipes.V1_TABLE)
    runs, trajectories, holder = [], [], {}
    state: dict[tuple[str, str], dict] = {}
    for run_dir in run_dirs:
        loaded = check.load_run(Path(run_dir))
        record, document = loaded.record or {}, loaded.manifest
        if record.get("stage") != "v1" or record.get("status") != "complete" or document is None:
            raise ValueError(f"{loaded.run_id} is not a complete stage v1 run with a manifest")
        try:
            outcome = evidence.accepted_check(Path(run_dir), "v1")
        except evidence.EvidenceError as error:
            raise ValueError(f"{loaded.run_id} has no current passed check: {error}") from None
        header = document["header"]
        if header.get("families_sha256") != table_sha256:
            raise ValueError(f"{loaded.run_id} was made for another family table: "
                             f"{header.get('families_sha256')}, the table here is {table_sha256}")
        if header["schema_version"] != schema.SCHEMA_VERSION:
            raise ValueError(f"{loaded.run_id} has archive schema {header['schema_version']!r}, "
                             f"expected {schema.SCHEMA_VERSION!r}")
        sectors = list(header.get("sectors") or recipes.SECTORS)
        runs.append({"run_id": loaded.run_id, "manifest_sha256": manifest.sha256(document),
                     "source_revision": header["source_revision"], "sectors": sectors,
                     "check_id": outcome["check_id"], "partial": bool(header.get("partial")),
                     "trajectories": len(document["trajectories"])})
        planned = generator.plan("v1", tuple(header["family_filter"]) if header.get(
            "family_filter") else None, tuple(sectors))
        stored_ids = {row["trajectory_id"] for row in document["trajectories"]}
        not_admitted = set(header.get("not_admitted") or {}) | {
            trajectory_id for family_id in header.get("quarantined") or {}
            for trajectory_id in check.v1_ids((family_id,), tuple(sectors))}
        for case in planned:
            trajectory_id = check.tid(case.family_id, case.sector, case.variant, case.drive_id)
            entry = state.setdefault((case.family_id, case.sector),
                                     {"run_id": loaded.run_id, "stored": 0, "not_admitted": 0,
                                      "planned": 0})
            if entry["run_id"] != loaded.run_id:
                raise ValueError(f"{case.family_id} with {case.sector} is planned by both "
                                 f"{entry['run_id']} and {loaded.run_id}")
            entry["planned"] += 1
            entry["stored"] += trajectory_id in stored_ids
            entry["not_admitted"] += trajectory_id in not_admitted
        for row in document["trajectories"]:
            trajectory_id = row["trajectory_id"]
            if trajectory_id in holder:
                raise ValueError(f"{trajectory_id} is stored in both {holder[trajectory_id]} and "
                                 f"{loaded.run_id}")
            holder[trajectory_id] = loaded.run_id
            trajectories.append({
                "trajectory_id": trajectory_id, "family_id": row["family_id"],
                "sector": row["sector"], "drive_id": row["drive_id"],
                "split": split_of[row["family_id"]], "run_id": loaded.run_id,
                "file": row["file"], "sha256": row["sha256"], "n_bytes": row["n_bytes"]})

    family_rows = {}
    for row in rows:
        sectors = {}
        for sector in recipes.SECTORS:
            entry = state.get((row.family_id, sector))
            if entry is None:
                sectors[sector] = {"status": NOT_GENERATED}
            else:
                status = (STORED if entry["stored"] == entry["planned"]
                          else NOT_ADMITTED if entry["stored"] == 0 and entry["not_admitted"]
                          else INCOMPLETE)
                sectors[sector] = {"status": status, "run_id": entry["run_id"],
                                   "trajectories": entry["stored"]}
        family_rows[row.family_id] = {
            "class": row.cls, "split": split_of[row.family_id],
            "group": families.group_key(row.wells), "sectors": sectors,
            "paired": all(sectors[sector]["status"] == STORED for sector in recipes.SECTORS)}

    def count(sector: str, status: str) -> list[str]:
        return [family_id for family_id, family in family_rows.items()
                if family["sectors"][sector]["status"] == status]

    pairing = {
        "both_sectors_stored": sum(family["paired"] for family in family_rows.values()),
        "by_sector": {sector: {status: len(count(sector, status))
                               for status in (STORED, NOT_ADMITTED, NOT_GENERATED, INCOMPLETE)}
                      for sector in recipes.SECTORS},
        # One sector stored and the other refused at admission: the stored one stays valid.
        "incomplete_pairings": sorted(
            family_id for family_id, family in family_rows.items()
            if {family["sectors"][sector]["status"] for sector in recipes.SECTORS}
            == {STORED, NOT_ADMITTED}),
        "incomplete_sectors": {sector: count(sector, INCOMPLETE) for sector in recipes.SECTORS},
    }
    by_split: dict[str, dict[str, int]] = {}
    for entry in trajectories:
        by_split.setdefault(entry["sector"], {}).setdefault(entry["split"], 0)
        by_split[entry["sector"]][entry["split"]] += 1
    return {
        "index_version": INDEX_VERSION, "experiment": "E001", "dataset": "v1",
        "families_sha256": table_sha256, "schema_version": schema.SCHEMA_VERSION,
        "runs": sorted(runs, key=lambda item: item["run_id"]),
        "pairing": pairing,
        "counts": {"families": len(family_rows), "trajectories": len(trajectories),
                   "bytes": sum(entry["n_bytes"] for entry in trajectories),
                   "trajectories_by_sector_and_split": by_split},
        "families": family_rows,
        "trajectories": sorted(trajectories, key=lambda entry: entry["trajectory_id"]),
    }


def text(index: dict) -> str:
    """Return the canonical text of an index: sorted keys, one trailing newline."""
    return json.dumps(index, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Run directories of stage v1")
    parser.add_argument("--out", required=True, type=Path, help="Where to write the index")
    args = parser.parse_args(argv)
    index = build(args.run_dirs)
    with args.out.open("x", encoding="utf-8") as handle:  # an index is never replaced
        handle.write(text(index))
    pairing, counts = index["pairing"], index["counts"]
    print(f"{counts['trajectories']} trajectories of {len(index['runs'])} runs, "
          f"{pairing['both_sectors_stored']} of {counts['families']} families with both sectors, "
          f"incomplete pairings {pairing['incomplete_pairings'] or 'none'}. Index: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
