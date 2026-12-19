"""Recipes of Dataset v2: grid, times, families, the per-family drive draw and the five drives.

    python experiments/E003/v2_recipes.py --freeze     writes v2_drives.csv, never replaces it
    python experiments/E003/v2_recipes.py --verify     regenerates it in memory, exit 1 on any difference

Everything a Dataset v2 trajectory is made from is stated here once, as plain NumPy, from
section 2 of brief.md. Nothing here solves anything, and this module must not import iDEA.
Hartree atomic units and float64: positions in bohr, times in a.u., potentials in hartree,
slopes in hartree per bohr.

Grid
----
128 interior sites, `x[i] = (i - 63.5) * 0.2` bohr. The index is a half-integer, which is
exact in binary, so `x[127 - i] == -x[i]` holds bit for bit. iDEA's three-point stencil holds
the wavefunction at zero one spacing beyond each end, at +-12.9 bohr.

Time
----
`t[k] = k * h` for k = 0 ... K with K = 10 / h, for h = 0.1 (the dataset), 0.05 and 0.025 a.u.
(the temporal-refinement follow-up). Drive row k acts on the interval [t[k], t[k + 1]).

Every time this module compares is an integer number of ticks of 0.025 a.u., the finest
supported step: a step of h is 4, 2 or 1 ticks, a switch drawn as A intervals of 0.1 a.u. is at
4 A ticks, and row k starts at k times the step in ticks. The conditions `a <= t_k < b` are
therefore integer comparisons and no float rounding can move a switch by a row when h is
refined. On the supported steps `drive_rows(f, d, h)` equals `drive_rows(f, d, 0.1)` with each
row repeated 0.1 / h times, bit for bit.

Families and draw
-----------------
The 240 families of `experiments/E001/v1_families.csv`, refused unless the file has the SHA-256
the brief gives. Families are enumerated by split (train, validation, test) and in file order
within each split; the zero-based position is the ordinal. For ordinal i the brief's draw is

    rng = np.random.Generator(np.random.PCG64(20261218 + i))
    s = int(rng.choice([-1, 1]))
    A = 2 * int(rng.integers(2, 16))
    J = 2 * int(rng.integers(20, 41))

with switch times a = A * 0.1 a.u. and b = J * 0.1 a.u. The columns m and q play no role.

Drives, on interval rows k = 0 ... K - 1
----------------------------------------
    V(x)    = s * 2 * F * x                                    F from the table
    G(x, c) = 0.16 * exp(-(x - c)^2 / (2 * 0.55^2))            Ha
    G_R     = G(x, rightmost well centre + 0.5)
    G_L     = G(x, leftmost well centre - 0.5)                 one well: its centre for both

    Z  0                C  V                L  G_R
    P  V on a <= t_k < b, else 0
    D  0 for t_k < a, G_R on a <= t_k < b, G_R + G_L from b

The drive table
---------------
`v2_drives.csv` records the realised draw, one line per family in ordinal order, with the
columns of `COLUMNS`. A and J count intervals of 0.1 a.u. `a_au` and `b_au` are A / 10 and
J / 10 written from the integers, so they are exact decimals. `slope_ha_per_bohr` is 2 s F to
three decimals, and `c_right_bohr` and `c_left_bohr` are the centres of G_R and G_L, that is the
well centres with the 0.5 bohr offsets applied, to two decimals. The table's F and centres have
three and two decimals, so every printed value is the drive's float to within rounding.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
_E001 = HERE.parent / "E001"
if str(_E001) not in sys.path:
    sys.path.append(str(_E001))

import recipes  # noqa: E402

# Grid, section 2 of the brief.
N_POINTS = 128
DX_BOHR = 0.2
WALL_BOHR = 12.9
CENTRE_INDEX = 63.5  # (N_POINTS - 1) / 2

# Time. Every time compared in this module is an integer number of ticks.
TICK_AU = 0.025
DURATION_TICKS = 400  # 10 a.u.
DRAW_STEP_TICKS = 4  # A and J count intervals of 0.1 a.u.
DATASET_H_AU = 0.1
_STEP_TICKS = {0.1: 4, 0.05: 2, 0.025: 1}
_VARIANTS = {4: "v2h100", 2: "v2h050", 1: "v2h025"}

# Families and draw.
FAMILY_TABLE = _E001 / "v1_families.csv"
FAMILY_TABLE_SHA256 = "2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d"
SPLIT_ORDER = ("train", "validation", "test")
DRAW_SEED = 20261218

# Drives.
DRIVES = ("Z", "C", "P", "L", "D")
LOCAL_AMPLITUDE_HA = 0.16
LOCAL_WIDTH_BOHR = 0.55
LOCAL_OFFSET_BOHR = 0.5

# The frozen drive table.
DRIVE_TABLE = HERE / "v2_drives.csv"
COLUMNS = ("ordinal", "id", "class", "split", "s", "A", "J", "a_au", "b_au",
           "slope_ha_per_bohr", "c_right_bohr", "c_left_bohr")

assert all(ticks * TICK_AU == h for h, ticks in _STEP_TICKS.items())
assert DRAW_STEP_TICKS * TICK_AU == DATASET_H_AU


class FamilyTable(NamedTuple):
    """The verified family table: families by ID in file order, and the split of each."""

    families: dict[str, recipes.Family]
    split_of: dict[str, str]


class DriveParameters(NamedTuple):
    """The realised drive of one family. Times count intervals of 0.1 a.u."""

    ordinal: int
    family_id: str
    cls: str
    split: str
    s: int
    A: int
    J: int
    slope_ha_per_bohr: float
    c_right_bohr: float
    c_left_bohr: float


def load_family_table(path: Path = FAMILY_TABLE) -> FamilyTable:
    """Read a family table, refusing it unless its SHA-256 is `FAMILY_TABLE_SHA256`.

    The wells, tilt and class come from `recipes.read_family_table` and the split from the last
    column of the same bytes. Raises ValueError for a different file or a malformed split.
    """
    content = Path(path).read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if digest != FAMILY_TABLE_SHA256:
        raise ValueError(f"{path} has SHA-256 {digest}, not {FAMILY_TABLE_SHA256}. Dataset v2 "
                         "uses the frozen family table only")
    families = recipes.read_family_table(Path(path))
    lines = content.decode("utf-8").splitlines()
    if lines[0].split(",")[-1] != "split":
        raise ValueError(f"{path}: the last column must be split")
    split_of = {}
    for line in lines[1:]:
        cells = line.split(",")
        if cells[-1] not in SPLIT_ORDER:
            raise ValueError(f"{path}: family {cells[0]} has split {cells[-1]!r}")
        split_of[cells[0]] = cells[-1]
    if list(split_of) != list(families):
        raise ValueError(f"{path}: the families and the split column disagree")
    return FamilyTable(families, split_of)


@functools.lru_cache(maxsize=1)
def family_table() -> FamilyTable:
    """Return the verified table of `FAMILY_TABLE`, read once per process.

    `recipes.static_potential` reads E001's module copy of the same file. This checks that the
    copy holds exactly the verified families, so that the two cannot differ.
    """
    table = load_family_table(FAMILY_TABLE)
    if Path(recipes.V1_TABLE).resolve() != FAMILY_TABLE.resolve() \
            or recipes.V1_FAMILIES != table.families:
        raise ValueError("recipes.V1_FAMILIES does not hold the verified family table")
    return table


def grid() -> np.ndarray:
    """Return the 128 interior grid points in bohr, symmetric about zero bit for bit."""
    return (np.arange(N_POINTS) - CENTRE_INDEX) * DX_BOHR


def variant(h_au: float = DATASET_H_AU) -> str:
    """Return the variant name of a time step: v2h100, v2h050 or v2h025."""
    return _VARIANTS[_step_ticks(h_au)]


def n_intervals(h_au: float = DATASET_H_AU) -> int:
    """Return K, the number of intervals in 10 a.u. at step h."""
    return DURATION_TICKS // _step_ticks(h_au)


def times(h_au: float = DATASET_H_AU) -> np.ndarray:
    """Return the sample times `t[k] = k * h` in a.u., shape (K + 1,), from 0 to 10.

    At a common physical time the three supported steps give the same float bit for bit,
    because each step is the dataset step divided by a power of two.
    """
    return np.arange(n_intervals(h_au) + 1) * h_au


def ordered_families() -> list[tuple[int, str, str]]:
    """Return (ordinal, family ID, split) for the 240 families, in draw order.

    Split order train, validation, test, and file order within each split.
    """
    return list(_ordered())


@functools.lru_cache(maxsize=1)
def _ordered() -> tuple[tuple[int, str, str], ...]:
    table = family_table()
    ordered = [(family_id, split) for wanted in SPLIT_ORDER
               for family_id, split in table.split_of.items() if split == wanted]
    return tuple((ordinal, family_id, split) for ordinal, (family_id, split) in enumerate(ordered))


def draw(ordinal: int) -> tuple[int, int, int]:
    """Return (s, A, J) of a family ordinal, by the brief's draw. A and J count 0.1 a.u."""
    if not (isinstance(ordinal, (int, np.integer)) and 0 <= ordinal < len(_ordered())):
        raise ValueError(f"Not a family ordinal: {ordinal!r}")
    rng = np.random.Generator(np.random.PCG64(DRAW_SEED + int(ordinal)))
    s = int(rng.choice([-1, 1]))
    A = 2 * int(rng.integers(2, 16))
    J = 2 * int(rng.integers(20, 41))
    return s, A, J


def drive_parameters(family_id: str) -> DriveParameters:
    """Return the realised drive of a family: its draw, slope and Gaussian centres."""
    ordinal = _ordinal_of(family_id)
    family = family_table().families[family_id]
    s, A, J = draw(ordinal)
    centres = [centre for _, centre, _ in family.wells]
    return DriveParameters(
        ordinal=ordinal, family_id=family_id, cls=family.cls,
        split=family_table().split_of[family_id], s=s, A=A, J=J,
        # Evaluated left to right as the brief writes V = s * 2 * F * x.
        slope_ha_per_bohr=s * 2 * family.tilt_ha_per_bohr,
        c_right_bohr=max(centres) + LOCAL_OFFSET_BOHR,
        c_left_bohr=min(centres) - LOCAL_OFFSET_BOHR)


def static_potential(family_id: str) -> np.ndarray:
    """Return v0(x) = -sum_r A_r exp(-(x - c_r)^2 / (2 w_r^2)) in hartree on `grid()`."""
    _ordinal_of(family_id)  # refuses a family outside the verified table
    return recipes.static_potential(family_id, grid())


def drive_rows(family_id: str, drive_id: str, h_au: float = DATASET_H_AU) -> np.ndarray:
    """Return the drive per interval in hartree, shape (K, 128). Row k acts on [t_k, t_k+1)."""
    if drive_id not in DRIVES:
        raise ValueError(f"Unknown drive {drive_id!r}. Expected one of {DRIVES}")
    p = drive_parameters(family_id)
    step = _step_ticks(h_au)
    a_ticks, b_ticks = p.A * DRAW_STEP_TICKS, p.J * DRAW_STEP_TICKS
    if a_ticks % step or b_ticks % step:
        raise ValueError(f"The switches of {family_id} do not fall on a row boundary at h = {h_au}")
    start_ticks = np.arange(n_intervals(h_au)) * step  # integer start time of each row
    during = (start_ticks >= a_ticks) & (start_ticks < b_ticks)
    after = start_ticks >= b_ticks

    x = grid()
    tilt = p.slope_ha_per_bohr * x
    g_right = LOCAL_AMPLITUDE_HA * recipes.gaussian(x, p.c_right_bohr, LOCAL_WIDTH_BOHR)
    g_left = LOCAL_AMPLITUDE_HA * recipes.gaussian(x, p.c_left_bohr, LOCAL_WIDTH_BOHR)
    u = np.zeros((start_ticks.size, N_POINTS))
    if drive_id == "C":
        u[:] = tilt
    elif drive_id == "P":
        u[during] = tilt
    elif drive_id == "L":
        u[:] = g_right
    elif drive_id == "D":
        u[during] = g_right
        u[after] = g_right + g_left
    return u


def table_text() -> str:
    """Return the drive table as CSV text, one family per line in ordinal order."""
    lines = [",".join(COLUMNS)]
    for _, family_id, _ in ordered_families():
        p = drive_parameters(family_id)
        cells = [str(p.ordinal), p.family_id, p.cls, p.split, str(p.s), str(p.A), str(p.J),
                 _tenths(p.A), _tenths(p.J), _fixed(p.slope_ha_per_bohr, 3),
                 _fixed(p.c_right_bohr, 2), _fixed(p.c_left_bohr, 2)]
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"


def freeze(path: Path = DRIVE_TABLE) -> None:
    """Write the drive table. Creation is exclusive: an existing table is never replaced."""
    with Path(path).open("x", encoding="utf-8", newline="") as handle:
        handle.write(table_text())


def verify(path: Path = DRIVE_TABLE) -> list[str]:
    """Compare a table on disk with the one regenerated in memory, byte for byte.

    Returns the differences, empty when the bytes are equal. The first differing line is named.
    """
    expected = table_text().encode("utf-8")
    try:
        found = Path(path).read_bytes()
    except OSError as error:
        return [f"{path} cannot be read: {error.strerror or error}"]
    if found == expected:
        return []
    problems = [f"{path} differs from the regenerated table "
                f"({len(found)} bytes against {len(expected)})"]
    for number, (have, want) in enumerate(zip(found.split(b"\n"), expected.split(b"\n")), start=1):
        if have != want:
            problems.append(f"line {number}: found {have!r}, expected {want!r}")
            break
    return problems


def _step_ticks(h_au: float) -> int:
    for supported, ticks in _STEP_TICKS.items():
        if h_au == supported:  # exact on purpose: only the three literal steps are supported
            return ticks
    raise ValueError(f"Unsupported time step {h_au!r} a.u. Expected one of {sorted(_STEP_TICKS)}")


def _ordinal_of(family_id: str) -> int:
    ordinals = {fid: ordinal for ordinal, fid, _ in _ordered()}
    if family_id not in ordinals:
        raise ValueError(f"Not a Dataset v2 family: {family_id!r}")
    return ordinals[family_id]


def _tenths(count: int) -> str:
    """Return count / 10 as an exact decimal with one place, from the integer."""
    if count < 0:
        raise ValueError(f"Need a non-negative count, got {count}")
    return f"{count // 10}.{count % 10}"


def _fixed(value: float, places: int) -> str:
    """Format a value to fixed places, refusing one the format would not represent."""
    text = f"{value:.{places}f}"
    if abs(float(text) - value) > 1e-12:
        raise ValueError(f"{value!r} is not represented by {text} to within 1e-12")
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true", help=f"Write {DRIVE_TABLE.name}")
    action.add_argument("--verify", action="store_true",
                        help=f"Regenerate {DRIVE_TABLE.name} in memory and compare byte for byte")
    args = parser.parse_args(argv)
    if args.freeze:
        freeze(DRIVE_TABLE)
        print(f"Wrote {DRIVE_TABLE.name}, SHA-256 "
              f"{hashlib.sha256(DRIVE_TABLE.read_bytes()).hexdigest()}")
        return 0
    problems = verify(DRIVE_TABLE)
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"{DRIVE_TABLE.name} regenerates byte for byte, SHA-256 "
              f"{hashlib.sha256(DRIVE_TABLE.read_bytes()).hexdigest()}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
