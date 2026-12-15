"""Draw the 240 families of Dataset v1 and their splits (v1_protocol.md, sections 2 and 3).

The table this module writes, `v1_families.csv`, is the record. Everything else reads the
table: the generator, the checker and the figures. NumPy does not promise the same random
stream in every release, so a test redraws the table under the installed NumPy and compares
it with the committed file, and a difference there means the file stands and the test names
the NumPy version.

    python experiments/E001/v1_sampling.py --out experiments/E001/v1_families.csv

The law
-------
Every value is drawn uniformly, and independently of every other, from a closed range on a
decimal lattice, so each number of the table is exact as printed: depths in steps of 0.01
hartree, centres and widths in steps of 0.01 bohr, tilts in steps of 0.001 hartree per bohr,
pulse length and second pulse start in steps of four intervals of 0.05 a.u. The ranges are
those the twelve pilot families span, class by class (`RANGES`, `PULSE`).

One generator, `numpy.random.Generator(numpy.random.PCG64(SEED))`, makes every draw. The
classes are taken in the order single, symmetric, asymmetric. Within a class candidates are
drawn one after another until `PER_CLASS` are accepted. A candidate takes its numbers in the
order of the table's columns, left to right, each by one call of `Generator.integers` on the
lattice with both ends included. A candidate is rejected, and the next one drawn, when

* its static potential, up to reflection, is that of a pilot family or of a family already
  accepted (the group key of `families.py`), or
* it is in the asymmetric class and its two wells are mirror images of each other.

Nothing is solved here. A family whose ground state later fails admission keeps its ID and
its split, stores nothing, and is not replaced.

Hartree atomic units: depths in hartree, centres and widths in bohr, tilts in hartree per
bohr.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

import numpy as np

import families

SEED = 20261215
# Section 6 of brief.md: the seed and the counts of the split.
SPLIT_SEED = 20261214
SPLIT_COUNTS = (56, 12, 12)
PER_CLASS = sum(SPLIT_COUNTS)
ID_PREFIX = {"single": "V1S", "symmetric": "V1D", "asymmetric": "V1A"}
COLUMNS = ("id", "class", "A1", "c1", "w1", "A2", "c2", "w2", "F", "m", "q", "split")


class Lattice(NamedTuple):
    """The values `k / per_unit` for every integer k from `low` to `high`, both included."""

    low: int
    high: int
    per_unit: int

    def draw(self, generator: np.random.Generator) -> float:
        return int(generator.integers(self.low, self.high, endpoint=True)) / self.per_unit


# Depth A in hartree, centre c in bohr (the distance from x = 0 for a double well) and width w
# in bohr of a well. Each range is the one the four pilot families of the class span, with the
# single well's centre range made symmetric about zero.
RANGES: dict[str, dict[str, Lattice]] = {
    "single": {"A": Lattice(220, 300, 100), "c": Lattice(-60, 60, 100),
               "w": Lattice(95, 150, 100)},
    "symmetric": {"A": Lattice(200, 240, 100), "c": Lattice(150, 210, 100),
                  "w": Lattice(95, 120, 100)},
    "asymmetric": {"A": Lattice(180, 250, 100), "c": Lattice(150, 210, 100),
                   "w": Lattice(95, 120, 100)},
}
# Tilt F in hartree per bohr, pulse length m and second pulse start q in intervals of 0.05 a.u.
# m and q are multiples of four, so every switch falls on a sample of a 0.20 a.u. time step.
PULSE = {"F": Lattice(20, 50, 1000), "m": Lattice(2, 10, 1), "q": Lattice(30, 60, 1)}
PULSE_STEP_INTERVALS = 4


class Row(NamedTuple):
    """One family: its wells as (depth, centre, width) triples and its pulse parameters."""

    family_id: str
    cls: str
    wells: tuple[tuple[float, float, float], ...]
    tilt_ha_per_bohr: float
    pulse_intervals: int
    second_pulse_start: int


def draw_wells(cls: str, generator: np.random.Generator) -> tuple[tuple[float, float, float], ...]:
    """Draw the wells of one candidate of a class."""
    ranges = RANGES[cls]
    if cls == "single":
        return ((ranges["A"].draw(generator), ranges["c"].draw(generator),
                 ranges["w"].draw(generator)),)
    if cls == "symmetric":
        depth, centre, width = (ranges[name].draw(generator) for name in ("A", "c", "w"))
        return ((depth, -centre, width), (depth, centre, width))
    left = [ranges[name].draw(generator) for name in ("A", "c", "w")]
    right = [ranges[name].draw(generator) for name in ("A", "c", "w")]
    return ((left[0], -left[1], left[2]), (right[0], right[1], right[2]))


def draw(excluded_groups: Iterable[str], seed: int = SEED) -> tuple[list[Row], list[dict]]:
    """Draw every family of Dataset v1. Returns the accepted rows and the rejected candidates.

    `excluded_groups` are the group keys of the pilot families. Each rejected candidate is
    returned with its class, wells and reason, so that a rejection is never silent.
    """
    generator = np.random.Generator(np.random.PCG64(seed))
    taken = set(excluded_groups)
    rows, rejected = [], []
    for cls in families.CLASS_ORDER:
        accepted = 0
        while accepted < PER_CLASS:
            wells = draw_wells(cls, generator)
            tilt = PULSE["F"].draw(generator)
            m = PULSE_STEP_INTERVALS * int(PULSE["m"].draw(generator))
            q = PULSE_STEP_INTERVALS * int(PULSE["q"].draw(generator))
            group = families.group_key(wells)
            mirror_image = cls == "asymmetric" and wells[0] == (wells[1][0], -wells[1][1],
                                                                wells[1][2])
            if group in taken or mirror_image:
                rejected.append({"class": cls, "wells": wells,
                                 "reason": "its two wells are mirror images" if mirror_image
                                 else "its potential is already taken, up to reflection"})
                continue
            taken.add(group)
            accepted += 1
            rows.append(Row(f"{ID_PREFIX[cls]}{accepted:03d}", cls, wells, tilt, m, q))
    return rows, rejected


def splits(rows: list[Row]) -> dict[str, str]:
    """Assign every family to train, validation or test by section 6 of brief.md."""
    by_class: dict[str, list[str]] = {cls: [] for cls in families.CLASS_ORDER}
    for row in rows:
        by_class[row.cls].append(row.family_id)
    group_of = {row.family_id: families.group_key(row.wells) for row in rows}
    return families.assign_splits(by_class, group_of=group_of, counts=SPLIT_COUNTS,
                                  seed=SPLIT_SEED)


def table_text(rows: list[Row], split_of: dict[str, str]) -> str:
    """Return the table as CSV text, one family per line, in the brief's column order."""
    lines = [",".join(COLUMNS)]
    for row in rows:
        cells = [f"{value:.2f}" for well in row.wells for value in well]
        cells += [""] * (6 - len(cells))
        lines.append(",".join([row.family_id, row.cls, *cells, f"{row.tilt_ha_per_bohr:.3f}",
                               str(row.pulse_intervals), str(row.second_pulse_start),
                               split_of[row.family_id]]))
    return "\n".join(lines) + "\n"


def read_table(path: Path) -> tuple[list[Row], dict[str, str]]:
    """Read a table written by `table_text`. Returns the rows and the split of each family."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    if not lines or tuple(lines[0].split(",")) != COLUMNS:
        raise ValueError(f"{path}: the first line must be {','.join(COLUMNS)}")
    rows, split_of = [], {}
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split(",")
        if len(cells) != len(COLUMNS):
            raise ValueError(f"{path}, line {number}: {len(cells)} cells, expected {len(COLUMNS)}")
        wells = [tuple(float(value) for value in cells[2:5])]
        if cells[5]:
            wells.append(tuple(float(value) for value in cells[5:8]))
        if cells[0] in split_of:
            raise ValueError(f"{path}, line {number}: family {cells[0]} is listed twice")
        rows.append(Row(cells[0], cells[1], tuple(wells), float(cells[8]), int(cells[9]),
                        int(cells[10])))
        split_of[cells[0]] = cells[11]
    return rows, split_of


def pilot_groups() -> list[str]:
    """Return the group keys of the twelve pilot families, which Dataset v1 must not repeat."""
    import recipes  # here, because recipes reads the table this module writes

    return [families.group_key(recipes.FAMILIES[family_id].wells)
            for family_id in recipes.PILOT_FAMILIES]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, type=Path, help="Where to write the table")
    args = parser.parse_args(argv)
    rows, rejected = draw(pilot_groups())
    with args.out.open("x", encoding="utf-8") as handle:  # a frozen table is never replaced
        handle.write(table_text(rows, splits(rows)))
    print(f"{len(rows)} families written to {args.out}, {len(rejected)} candidates rejected")
    for item in rejected:
        print(f"  rejected {item['class']} {item['wells']}: {item['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
