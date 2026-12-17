"""Recipes of E001: grids, potentials, drives and case lists, from sections 2 to 4 of brief.md.

Everything a trajectory is made from is stated here once, as plain NumPy, so that the solver
adapter, the manifest and the tests read the same numbers. Nothing here solves anything, and
this module must not import iDEA. The three larger boxes and the case list of the box study
come from section 1 of box_protocol.md. The families of Dataset v1 are read from the frozen
table `v1_families.csv`, which `v1_sampling.py` wrote (v1_protocol.md).

Hartree atomic units and float64 throughout: positions in bohr, times in a.u., potentials and
energies in hartree, tilts in hartree per bohr.

Conventions
-----------
* A grid holds interior points only, `x[i] = (i - (G - 1) / 2) * dx`. The wavefunction is zero
  at the walls, which sit one spacing beyond each end, at `+-(G + 1) / 2 * dx`.
* A drive has shape (K, G). Row k is the potential applied to each electron on the interval
  from `t[k]` to `t[k + 1]`. Indices are zero-based.
* Pulse lengths and start indices (m and q of the brief) count intervals of the nominal time
  step, 0.05 a.u. A variant with a smaller time step repeats every nominal row.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Sequence

import numpy as np

import schema

# Fixed by section 2 of the brief.
STENCIL = 3
INTERACTION_FORMULA = "1 / (1 + |x - x'|)"
SECTORS = ("1e", "2e")
ELECTRONS = {"1e": "u", "2e": "ud"}  # iDEA's electron string for each sector
DT_NOMINAL_AU = 0.05

# Drives of the section 4 table.
LOCAL_AMPLITUDE_HA = 0.08
LOCAL_OFFSET_BOHR = 0.5
LOCAL_WIDTH_BOHR = 0.55
WELL_SCALE = 0.04
# Calibration drives of section 3.
UNIFORM_SHIFT_HA = 0.1
UNIFORM_INTERVALS = 20
DIAGNOSTIC_START_INTERVAL = 5

ROLES = ("calibration", "pilot", "resolution", "dataset")
PILOT_DRIVES = ("Z", "T+", "T-", "B+", "B-", "L", "W")
CALIBRATION_DRIVES = {"nom": ("Z", "T+", "T-", "T+U"), "red": ("Z", "T+", "T-"), "k40": ("D+",)}
SENTINELS = ("S3", "D3", "A3")
RESOLUTION_VARIANTS = ("wide", "fine", "hdt")
RESOLUTION_DRIVES = ("Z", "B+")
# Box study of box_protocol.md: the new boxes, and the drives the sentinels run on them.
BOX_VARIANTS = ("g208", "g408", "g808")
BOX_DRIVES = ("Z", "B+")
# L and W on the production box, lw_protocol.md: the production box and the box twice its size.
LW_VARIANTS = ("g408", "g808")
LW_DRIVES = ("Z", "L", "W")
# Dataset v1, v1_protocol.md: the frozen family table, the production box and the drives.
V1_TABLE = Path(__file__).with_name("v1_families.csv")
V1_VARIANT = "g408"
V1_DRIVES = PILOT_DRIVES
V1_CLASSES = ("single", "symmetric", "asymmetric")


class Variant(NamedTuple):
    """One grid and time step: G interior points, spacing, wall position, time step and K."""

    n_points: int
    dx_bohr: float
    wall_bohr: float
    dt_au: float
    n_intervals: int


VARIANTS: dict[str, Variant] = {
    "nom": Variant(128, 0.2, 12.9, 0.05, 640),
    "red": Variant(32, 25.8 / 33, 12.9, 0.05, 640),  # reduced grid of section 3, same walls
    "wide": Variant(168, 0.2, 16.9, 0.05, 640),  # 20 more sites at each end
    "fine": Variant(257, 0.1, 12.9, 0.05, 640),  # fine[1::2] are the nominal points
    "hdt": Variant(128, 0.2, 12.9, 0.025, 1280),  # every nominal drive row twice
    "k40": Variant(128, 0.2, 12.9, 0.05, 40),  # timing diagnostic of section 3
    # Box study of box_protocol.md. Each smaller grid is the central block of every larger.
    "g208": Variant(208, 0.2, 20.9, 0.05, 640),  # 40 more sites at each end
    "g408": Variant(408, 0.2, 40.9, 0.05, 640),  # 140 more sites at each end, reference only
    "g808": Variant(808, 0.2, 80.9, 0.05, 640),  # 340 more, certifies the reference only
}


class Family(NamedTuple):
    """One static potential with its drive parameters.

    `wells` holds (depth in hartree, centre in bohr, width in bohr) for each Gaussian well.
    `pulse_intervals` is m and `second_pulse_start` is q, both in nominal intervals. The
    calibration anchor has no second pulse.
    """

    family_id: str
    cls: str
    wells: tuple[tuple[float, float, float], ...]
    tilt_ha_per_bohr: float
    pulse_intervals: int
    second_pulse_start: int | None


# "CAL" is the anchor of section 3. The other twelve are the rows of the section 4 table.
FAMILIES: dict[str, Family] = {family.family_id: family for family in (
    Family("CAL", "calibration", ((2.0, -1.5, 1.10), (2.0, 1.5, 1.10)), 0.050, 20, None),
    Family("S1", "single", ((2.4, 0.0, 1.10),), 0.020, 20, 160),
    Family("S2", "single", ((2.8, -0.6, 0.95),), 0.035, 10, 240),
    Family("S3", "single", ((2.2, 0.5, 1.35),), 0.050, 20, 120),
    Family("S4", "single", ((3.0, 0.0, 1.50),), 0.025, 40, 200),
    Family("D1", "symmetric", ((2.0, -1.6, 1.00), (2.0, 1.6, 1.00)), 0.020, 20, 160),
    Family("D2", "symmetric", ((2.2, -1.9, 1.10), (2.2, 1.9, 1.10)), 0.035, 10, 240),
    Family("D3", "symmetric", ((2.4, -1.5, 0.95), (2.4, 1.5, 0.95)), 0.050, 20, 120),
    Family("D4", "symmetric", ((2.1, -2.1, 1.20), (2.1, 2.1, 1.20)), 0.025, 40, 200),
    Family("A1", "asymmetric", ((2.1, -1.6, 1.00), (1.8, 1.6, 1.10)), 0.020, 20, 160),
    Family("A2", "asymmetric", ((2.0, -1.9, 1.20), (2.3, 1.9, 1.00)), 0.035, 10, 240),
    Family("A3", "asymmetric", ((2.5, -1.5, 0.95), (2.1, 1.5, 1.05)), 0.050, 20, 120),
    Family("A4", "asymmetric", ((2.2, -2.1, 1.15), (1.9, 2.1, 1.20)), 0.025, 40, 200),
)}
PILOT_FAMILIES = tuple(family_id for family_id in FAMILIES if family_id != "CAL")


def read_family_table(path: Path) -> dict[str, Family]:
    """Read a family table in the column order of the brief's pilot table, in file order.

    The columns are id, class, A1, c1, w1, A2, c2, w2, F, m, q and then any others, which are
    ignored here (the Dataset v1 table adds the split). An empty second well means a single
    well. Raises ValueError for a repeated ID, an ID a pilot or calibration family holds, or
    a class Dataset v1 does not have.
    """
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    expected = "id,class,A1,c1,w1,A2,c2,w2,F,m,q"
    if not lines or not (lines[0] + ",").startswith(expected + ","):
        raise ValueError(f"{path}: the first line must start with {expected}")
    table: dict[str, Family] = {}
    for number, line in enumerate(lines[1:], start=2):
        cells = line.split(",")
        family_id, cls = cells[0], cells[1]
        wells = [tuple(float(value) for value in cells[2:5])]
        if cells[5]:
            wells.append(tuple(float(value) for value in cells[5:8]))
        if family_id in table or family_id in FAMILIES:
            raise ValueError(f"{path}, line {number}: family {family_id!r} is already defined")
        if cls not in V1_CLASSES:
            raise ValueError(f"{path}, line {number}: class {cls!r} is not one of {V1_CLASSES}")
        table[family_id] = Family(family_id, cls, tuple(wells), float(cells[8]), int(cells[9]),
                                  int(cells[10]))
    return table


# The 240 families of Dataset v1. Empty only while the table is first being written.
V1_FAMILIES: dict[str, Family] = read_family_table(V1_TABLE) if V1_TABLE.exists() else {}


class Case(NamedTuple):
    """One trajectory to generate: a family, a sector, a variant, a drive and why it is run."""

    family_id: str
    sector: str
    variant: str
    drive_id: str
    role: str


def grid(variant: str) -> np.ndarray:
    """Return the interior grid points of a variant in bohr, shape (G,).

    The points are symmetric about zero. The walls, where the wavefunction is zero, lie one
    spacing beyond each end and are not part of the grid.
    """
    v = _variant(variant)
    if abs((v.n_points + 1) / 2 * v.dx_bohr - v.wall_bohr) > 1e-12:
        raise ValueError(f"Variant {variant!r}: {v.n_points} points at {v.dx_bohr} bohr do not "
                         f"put the walls at {v.wall_bohr} bohr")
    return (np.arange(v.n_points) - (v.n_points - 1) / 2) * v.dx_bohr


def times(variant: str) -> np.ndarray:
    """Return the sample times of a variant in a.u., shape (K + 1,), starting at zero."""
    v = _variant(variant)
    return np.arange(v.n_intervals + 1) * v.dt_au


def gaussian(x_bohr: np.ndarray, centre_bohr: float, width_bohr: float) -> np.ndarray:
    """Return g(x, c, w) = exp(-(x - c)^2 / (2 w^2)), the Gaussian convention of section 4."""
    return np.exp(-((np.asarray(x_bohr, dtype=np.float64) - centre_bohr) ** 2)
                  / (2 * width_bohr**2))


def static_potential(family_id: str, x_bohr: np.ndarray) -> np.ndarray:
    """Return v0(x) = -sum_r A_r g(x, c_r, w_r) in hartree on the given points."""
    x = np.asarray(x_bohr, dtype=np.float64)
    v0 = np.zeros_like(x)
    for depth_ha, centre_bohr, width_bohr in family_of(family_id).wells:
        v0 -= depth_ha * gaussian(x, centre_bohr, width_bohr)
    return v0


def interaction(x_bohr: np.ndarray) -> np.ndarray:
    """Return W(x, x') = 1 / (1 + |x - x'|) in hartree, shape (G, G)."""
    x = np.asarray(x_bohr, dtype=np.float64)
    return 1.0 / (1.0 + np.abs(x[:, None] - x[None, :]))


def drive(family_id: str, drive_id: str, variant: str) -> np.ndarray:
    """Return the perturbation per electron by interval in hartree, shape (K, G).

    Row k acts on the interval from `t[k]` to `t[k + 1]` of `times(variant)`. Raises ValueError
    for a drive the brief does not define for this family or variant, and for a pulse that
    does not fit in the variant's time span.
    """
    x = grid(variant)
    repeats = _row_repeats(variant)
    u = np.zeros((_variant(variant).n_intervals // repeats, x.size))
    for _, profile, start, stop in _drive_terms(family_id, drive_id, variant, x):
        u[start:stop] += profile
    # A smaller time step leaves the piecewise-constant drive unchanged: each row repeats.
    return np.repeat(u, repeats, axis=0)


def stage_a_cases() -> list[Case]:
    """Return the sixteen calibration cases of E001a, grouped by sector and variant."""
    return [Case("CAL", sector, variant, drive_id, "calibration")
            for sector in SECTORS
            for variant, drive_ids in CALIBRATION_DRIVES.items()
            for drive_id in drive_ids]


def stage_b_cases(families: Sequence[str] | None = None) -> list[Case]:
    """Return the pilot cases of E001b, then the resolution study.

    Every pilot family runs the seven drives in both sectors on the nominal variant. The
    sentinels S3, D3 and A3 repeat Z and B+ on the wide, fine and half-step variants. With
    `families` given, only those families' cases are returned, a resolution case only if its
    family is listed. The order is that of the brief's table whatever the order of `families`,
    and cases sharing a family, sector and variant are adjacent, because they share a ground
    state.
    """
    if families is None:
        chosen = set(PILOT_FAMILIES)
    else:
        chosen = set(families)
        unknown = sorted(chosen - set(PILOT_FAMILIES))
        if unknown:
            raise ValueError(f"Not pilot families: {unknown}")
    pilot = [Case(family_id, sector, "nom", drive_id, "pilot")
             for family_id in PILOT_FAMILIES if family_id in chosen
             for sector in SECTORS
             for drive_id in PILOT_DRIVES]
    resolution = [Case(family_id, sector, variant, drive_id, "resolution")
                  for family_id in SENTINELS if family_id in chosen
                  for sector in SECTORS
                  for variant in RESOLUTION_VARIANTS
                  for drive_id in RESOLUTION_DRIVES]
    return pilot + resolution


def lw_cases(families: Sequence[str] | None = None) -> list[Case]:
    """Return the cases of the L and W validation of lw_protocol.md.

    Each sentinel runs Z, L and W in both sectors on `g408` and `g808`: 36 cases, none shared
    with another run. With `families` given, only those sentinels' cases are returned, and a
    family that is not a sentinel is refused. The order is sentinel, sector, variant, drive,
    so cases sharing a ground state are adjacent. The role is "resolution", so the manifest
    gains no new role.
    """
    if families is None:
        chosen = set(SENTINELS)
    else:
        chosen = set(families)
        unknown = sorted(chosen - set(SENTINELS))
        if unknown:
            raise ValueError(f"Not sentinel families: {unknown}")
    return [Case(family_id, sector, variant, drive_id, "resolution")
            for family_id in SENTINELS if family_id in chosen
            for sector in SECTORS
            for variant in LW_VARIANTS
            for drive_id in LW_DRIVES]


def v1_sectors(sectors: Sequence[str] | None = None) -> tuple[str, ...]:
    """Return the sectors a phase of Dataset v1 holds, in the order of `SECTORS`.

    None means both. Raises ValueError for an unknown sector, a repeated one or an empty list.
    """
    if sectors is None:
        return SECTORS
    chosen = tuple(sectors)
    unknown = sorted(set(chosen) - set(SECTORS))
    if unknown or not chosen or len(set(chosen)) != len(chosen):
        raise ValueError(f"Not a selection of sectors: {list(chosen)}. Expected one or more of "
                         f"{SECTORS}, each once")
    return tuple(sector for sector in SECTORS if sector in chosen)


def v1_cases(families: Sequence[str] | None = None,
             sectors: Sequence[str] | None = None) -> list[Case]:
    """Return the cases of Dataset v1 (v1_protocol.md, section 4).

    Every family of the frozen table runs the seven drives in each sector on the production
    box: 1,680 cases a sector for the 240 families. With `families` given, only those
    families' cases are returned, and with `sectors` only those sectors'. The order is that of
    the table whatever the order of `families`, and cases sharing a ground state are adjacent.
    A sector's cases are the same whether it is planned alone or with the other.
    """
    if not V1_FAMILIES:
        raise ValueError(f"{V1_TABLE.name} is missing or empty, so Dataset v1 has no family")
    chosen = set(V1_FAMILIES) if families is None else set(families)
    unknown = sorted(chosen - set(V1_FAMILIES))
    if unknown:
        raise ValueError(f"Not Dataset v1 families: {unknown}")
    return [Case(family_id, sector, V1_VARIANT, drive_id, "dataset")
            for family_id in V1_FAMILIES if family_id in chosen
            for sector in v1_sectors(sectors)
            for drive_id in V1_DRIVES]


def box_cases(families: Sequence[str] | None = None) -> list[Case]:
    """Return the cases of the box study of box_protocol.md that are not in the pilot.

    Each sentinel runs Z and B+ in both sectors on the three new boxes, `g208`, `g408` and
    `g808`: 36 cases. The nominal and wide boxes of the study are the pilot's and are not
    repeated here. With `families` given, only those sentinels' cases are returned, and a
    family that is not a sentinel is refused. The order is sentinel, sector, variant, drive,
    whatever the order of `families`, so cases sharing a family, sector and variant are
    adjacent, because they share a ground state. The role is "resolution", as for the pilot's
    own box comparison, so the manifest gains no new role.
    """
    if families is None:
        chosen = set(SENTINELS)
    else:
        chosen = set(families)
        unknown = sorted(chosen - set(SENTINELS))
        if unknown:
            raise ValueError(f"Not sentinel families: {unknown}")
    return [Case(family_id, sector, variant, drive_id, "resolution")
            for family_id in SENTINELS if family_id in chosen
            for sector in SECTORS
            for variant in BOX_VARIANTS
            for drive_id in BOX_DRIVES]


def recipe(case: Case) -> dict:
    """Return a JSON-serialisable description of a case for the manifest.

    It holds only what defines the trajectory, so two runs of the same case give the same
    dict. Lengths are in bohr, times in a.u. and energies in hartree. `pulse_intervals_m` and
    `second_pulse_start_q` count nominal intervals of 0.05 a.u. as in the brief's table, and
    `active_rows` gives the first and last row of `u` (inclusive) that each term occupies on
    this variant.
    """
    family = family_of(case.family_id)
    v = _variant(case.variant)
    if case.sector not in SECTORS:
        raise ValueError(f"Unknown sector {case.sector!r}. Expected one of {SECTORS}")
    if case.role not in ROLES:
        raise ValueError(f"Unknown role {case.role!r}. Expected one of {ROLES}")
    x = grid(case.variant)
    repeats = _row_repeats(case.variant)
    terms = _drive_terms(case.family_id, case.drive_id, case.variant, x)
    system_id = schema.make_system_id(case.family_id, case.sector, case.variant)
    # The diagnostic variant runs only D+, so it has no undriven partner on its own system.
    has_z = family.cls != "calibration" or "Z" in CALIBRATION_DRIVES.get(case.variant, ())
    return {
        "trajectory_id": schema.make_trajectory_id(system_id, case.drive_id),
        "system_id": system_id,
        "family_id": case.family_id,
        "class": family.cls,
        "sector": case.sector,
        "electrons": ELECTRONS[case.sector],
        "variant": case.variant,
        "drive_id": case.drive_id,
        "role": case.role,
        "units": "Hartree atomic units",
        "static_potential": {
            "formula": "v0(x) = -sum_r A_r exp(-(x - c_r)^2 / (2 w_r^2))",
            "wells": [{"depth_ha": depth, "centre_bohr": centre, "width_bohr": width}
                      for depth, centre, width in family.wells],
        },
        "interaction": INTERACTION_FORMULA,
        "stencil": STENCIL,
        "grid": {
            "formula": "x[i] = (i - (G - 1) / 2) * dx",
            "n_points": v.n_points,
            "dx_bohr": v.dx_bohr,
            "x_first_bohr": float(x[0]),
            "x_last_bohr": float(x[-1]),
            "wall_bohr": v.wall_bohr,
        },
        "time": {"dt_au": v.dt_au, "n_intervals": v.n_intervals, "row_repeats": repeats},
        "drive": {
            "tilt_ha_per_bohr": family.tilt_ha_per_bohr,
            "pulse_intervals_m": family.pulse_intervals,
            "second_pulse_start_q": family.second_pulse_start,
            "terms": [{"profile": label, "active_rows": [start * repeats, stop * repeats - 1]}
                      for label, _, start, stop in terms],
        },
        "paired_z_trajectory_id": schema.make_trajectory_id(system_id, "Z") if has_z else None,
    }


def _variant(variant: str) -> Variant:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}. Expected one of {sorted(VARIANTS)}")
    return VARIANTS[variant]


def family_of(family_id: str) -> Family:
    """Return a family by ID: the anchor, a pilot family or a family of Dataset v1."""
    if family_id in FAMILIES:
        return FAMILIES[family_id]
    if family_id in V1_FAMILIES:
        return V1_FAMILIES[family_id]
    raise ValueError(f"Unknown family {family_id!r}. Expected one of {sorted(FAMILIES)} or a "
                     f"family of {V1_TABLE.name}")



def _row_repeats(variant: str) -> int:
    """Return how many rows of a variant's drive cover one nominal interval of 0.05 a.u."""
    v = _variant(variant)
    repeats = round(DT_NOMINAL_AU / v.dt_au)
    if repeats < 1 or abs(repeats * v.dt_au - DT_NOMINAL_AU) > 1e-12 or v.n_intervals % repeats:
        raise ValueError(f"Variant {variant!r}: the time step {v.dt_au} a.u. does not divide "
                         f"the nominal {DT_NOMINAL_AU} a.u. into whole rows")
    return repeats


def _drive_terms(family_id: str, drive_id: str, variant: str,
                 x_bohr: np.ndarray) -> list[tuple[str, np.ndarray, int, int]]:
    """Return the terms of a drive as (label, profile in hartree, start, stop).

    The drive is the sum of the profiles, each on the nominal intervals start <= k < stop.
    """
    family = family_of(family_id)
    tilt = family.tilt_ha_per_bohr * x_bohr
    m = family.pulse_intervals
    if family.cls == "calibration":
        terms = {
            "Z": [],
            "T+": [("+F x", tilt, 0, m)],
            "T-": [("-F x", -tilt, 0, m)],
            "T+U": [("+F x", tilt, 0, m),
                    (f"+{UNIFORM_SHIFT_HA} Ha at every x", np.full(x_bohr.size, UNIFORM_SHIFT_HA),
                     0, UNIFORM_INTERVALS)],
            "D+": [("+F x", tilt, DIAGNOSTIC_START_INTERVAL, DIAGNOSTIC_START_INTERVAL + m)],
        }
        if drive_id == "D+" and variant != "k40":
            raise ValueError("Drive 'D+' is the timing diagnostic and exists only on 'k40'")
    else:
        q = family.second_pulse_start
        centre_bohr = max(centre for _, centre, _ in family.wells) + LOCAL_OFFSET_BOHR
        local = LOCAL_AMPLITUDE_HA * gaussian(x_bohr, centre_bohr, LOCAL_WIDTH_BOHR)
        terms = {
            "Z": [],
            "T+": [("+F x", tilt, 0, m)],
            "T-": [("-F x", -tilt, 0, m)],
            "B+": [("+F x", tilt, 0, m), ("-F x", -tilt, q, q + m)],
            "B-": [("-F x", -tilt, 0, m), ("+F x", tilt, q, q + m)],
            "L": [(f"+{LOCAL_AMPLITUDE_HA} g(x, cR + {LOCAL_OFFSET_BOHR}, {LOCAL_WIDTH_BOHR}) Ha",
                   local, 0, m)],
            "W": [(f"+{WELL_SCALE} v0(x)", WELL_SCALE * static_potential(family_id, x_bohr), 0, m)],
        }
    if drive_id not in terms:
        raise ValueError(f"Drive {drive_id!r} is not defined for family {family_id!r}. "
                         f"Expected one of {sorted(terms)}")
    n_nominal = _variant(variant).n_intervals // _row_repeats(variant)
    for label, _, start, stop in terms[drive_id]:
        if not 0 <= start < stop <= n_nominal:
            raise ValueError(f"Drive {drive_id!r} of family {family_id!r}: the pulse {label!r} on "
                             f"intervals {start} to {stop - 1} does not fit in the "
                             f"{n_nominal} nominal intervals of variant {variant!r}")
    return terms[drive_id]
