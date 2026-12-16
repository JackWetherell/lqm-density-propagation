"""Pre-flight for Dataset v1: every ground state admitted, every initial density compared, in RAM.

    python experiments/E001/v1_preflight.py --out runs/E001/v1-preflight-002 --sectors 1e

Before the long generation this answers two questions the generation would otherwise answer
only as it goes. Does every family of the frozen table pass the brief's admission in both
sectors on the production box? And do the frozen splits keep the systems apart: is any initial
density of one split a duplicate, or a near duplicate, of one in another split or of a pilot
family (section 6 of the brief)?

Each ground state is solved with the generator's own adapter, reduced to its initial density
and dropped. The densities stay in RAM for the comparison. One file is written, `summary.json`
in a fresh directory, holding numbers and IDs only: no state and no density.

Hartree atomic units.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")

import numpy as np  # noqa: E402

import blocks  # noqa: E402
import families  # noqa: E402
import recipes  # noqa: E402
import run as generator  # noqa: E402
import schema  # noqa: E402
import solver_idea  # noqa: E402
import v1_sampling  # noqa: E402

log = logging.getLogger("e001.v1_preflight")


def initial_density(family_id: str, sector: str, variant: str) -> tuple[np.ndarray, dict]:
    """Solve one ground state and return its density in bohr^-1 with its admission record.

    The density is the first frame of a one-interval undriven propagation, reduced by the
    same code as every stored trajectory. The state is dropped before returning.
    """
    system = solver_idea.build_system(family_id, sector, variant)
    state, admission = solver_idea.ground_state(system)
    x = recipes.grid(variant)
    reduced = solver_idea.trajectory(system, state, np.zeros((1, x.size)),
                                     recipes.VARIANTS[variant].dt_au)
    del state
    return reduced["n"][0], admission


def survey(family_ids: Sequence[str], split_of: dict[str, str | None],
           variant: str = recipes.V1_VARIANT,
           sectors: Sequence[str] | None = None) -> tuple[dict, list[dict]]:
    """Admit and reduce every listed family in the sectors given, both by default.

    `split_of` gives each family its split, or None for a pilot family. Returns the admission
    records by system ID and the entries `families.leak_report` takes. A family that is not
    admitted in a sector has no entry for that sector.
    """
    x = recipes.grid(variant)
    admissions, entries = {}, []
    for family_id in family_ids:
        for sector in recipes.v1_sectors(sectors):
            system_id = schema.make_system_id(family_id, sector, variant)
            n0, admission = initial_density(family_id, sector, variant)
            admissions[system_id] = admission
            if not admission["admitted"]:
                log.warning("%s is not admitted: %s", system_id, admission["reasons"])
                continue
            split = split_of[family_id]
            entries.append({"family_id": family_id, "system_id": system_id, "sector": sector,
                            "split": split, "pilot": split is None, "file_sha256": system_id,
                            "group": families.group_key(recipes.family_of(family_id).wells),
                            "x": x, "n0": n0})
        log.info("%s done", family_id)
    return admissions, entries


def summarise(admissions: dict, entries: list[dict]) -> dict:
    """Return the admission counts and the leak report as plain numbers and IDs."""
    report = families.leak_report(entries)
    rejected = {system_id: record["reasons"] for system_id, record in admissions.items()
                if not record["admitted"]}
    gaps = {system_id: record["gap_ha"] for system_id, record in admissions.items()
            if record.get("gap_ha") is not None}
    smallest = min(gaps, key=gaps.get) if gaps else None
    return {
        "systems": len(admissions), "admitted": len(admissions) - len(rejected),
        "not_admitted": rejected,
        "smallest_gap": None if smallest is None else {"system_id": smallest,
                                                       "gap_ha": gaps[smallest]},
        "largest_residual_ha": max((record["residual_ha"] for record in admissions.values()
                                    if record.get("residual_ha") is not None), default=None),
        "leaks": {"ok": report["ok"], "overlap": report["overlap"],
                  "duplicates": report["duplicates"], "review": report["review"],
                  "comparisons": report["comparisons"], "not_compared": report["not_compared"],
                  "duplicate_tol": report["duplicate_tol"], "review_tol": report["review_tol"]},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="Fresh directory for summary.json")
    parser.add_argument("--sectors", help="Comma-separated electron sectors to pre-flight, 1e, 2e "
                                          "or both. Default both")
    args = parser.parse_args(argv)
    sectors = recipes.v1_sectors(generator.parse_sectors(args.sectors))
    logging.basicConfig(level=logging.INFO, format=generator.LOG_FORMAT)
    args.out.mkdir(parents=True)  # a pre-flight never replaces another
    _, split_of = v1_sampling.read_table(recipes.V1_TABLE)
    split_of = {**split_of, **{family_id: None for family_id in recipes.PILOT_FAMILIES}}
    start = time.perf_counter()
    admissions, entries = survey([*recipes.V1_FAMILIES, *recipes.PILOT_FAMILIES], split_of,
                                 sectors=sectors)
    summary = {"experiment": "E001", "what": "Dataset v1 pre-flight",
               "code_sha": generator.git("rev-parse", "HEAD"),
               "code_dirty": bool(generator.git("status", "--porcelain")),
               "families_sha256": generator.sha256_file(recipes.V1_TABLE),
               "variant": recipes.V1_VARIANT, "sectors": list(sectors),
               "wall_s": time.perf_counter() - start,
               **summarise(admissions, entries), "admissions": admissions}
    with (args.out / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(blocks.strict_json(summary), handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    leaks = summary["leaks"]
    print(f"{summary['admitted']} of {summary['systems']} ground states admitted, "
          f"{len(leaks['duplicates'])} duplicate pairs, {len(leaks['review'])} pairs for review, "
          f"{len(leaks['overlap'])} overlaps. Summary: {args.out / 'summary.json'}")
    return 0 if not summary["not_admitted"] and leaks["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
