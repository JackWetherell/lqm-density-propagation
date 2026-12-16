"""Shared fixtures for the E001 tests: the whole pipeline on grids small enough to run in seconds.

The entry points take their sizes from three tables written by three authors: `recipes.VARIANTS`
(the generator), `check.VARIANTS` with the pilot table of brief.md (the checker) and
`independent.VARIANTS` (the reviewer's route). `apply_tiny` shrinks all three consistently, so a
test exercises the real code paths of every stage on 32 grid points and 28 intervals. The box
study adds the reviewer's `box_independent` tables, shrunk the same way.

Nothing here writes a wavefunction. The tiny runs go through the same strict writer as the
official ones, into pytest's temporary directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("TQDM_DISABLE", "1")

WALL_BOHR = 12.9
TINY_POINTS, TINY_INTERVALS = 32, 28
PULSE_SHRINK = 10  # the pilot's pulse lengths and start indices are divided by this


def apply_tiny(patch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Shrink every grid, time span and pilot pulse, in all three modules that state them.

    The walls stay at 12.9 bohr, which the reviewer's route requires. The nominal grid becomes
    the brief's reduced grid (32 points), and the other variants keep their relation to it:
    `wide` adds four sites at each end, `fine` halves the spacing, `hdt` halves the time step.
    The boxes of the box study add eight (`g208`), sixteen (`g408`) and thirty-two (`g808`)
    sites at each end.
    The calibration pulses are literals of the brief (intervals 0 to 19, and 5 to 24 of 40),
    so every calibration variant keeps at least that many intervals.
    """
    import check
    import independent
    import readout
    import recipes

    # The tiny runs end at 1.4 a.u., so the report's horizons shrink with them.
    patch.setattr(readout, "HORIZONS_AU", (0.5, 1.0, 1.4))
    patch.setattr(readout, "FINAL_HORIZON_AU", 1.4)

    dx = 2 * WALL_BOHR / (TINY_POINTS + 1)
    pad = 4
    tiny = {
        "nom": (TINY_POINTS, dx, WALL_BOHR, 0.05, TINY_INTERVALS),
        "red": (16, 2 * WALL_BOHR / 17, WALL_BOHR, 0.05, TINY_INTERVALS),
        "wide": (TINY_POINTS + 2 * pad, dx, WALL_BOHR + pad * dx, 0.05, TINY_INTERVALS),
        "fine": (2 * TINY_POINTS + 1, dx / 2, WALL_BOHR, 0.05, TINY_INTERVALS),
        "hdt": (TINY_POINTS, dx, WALL_BOHR, 0.025, 2 * TINY_INTERVALS),
        "k40": (TINY_POINTS, dx, WALL_BOHR, 0.05, 40),
        "g208": (TINY_POINTS + 4 * pad, dx, WALL_BOHR + 2 * pad * dx, 0.05, TINY_INTERVALS),
        "g408": (TINY_POINTS + 8 * pad, dx, WALL_BOHR + 4 * pad * dx, 0.05, TINY_INTERVALS),
        "g808": (TINY_POINTS + 16 * pad, dx, WALL_BOHR + 8 * pad * dx, 0.05, TINY_INTERVALS),
    }
    try:  # the reviewer's route for the box study, absent from a checkout made before its freeze
        import box_independent
    except ImportError:
        box_independent = None
    for name, (points, spacing, wall, dt, intervals) in tiny.items():
        patch.setitem(recipes.VARIANTS, name, recipes.Variant(points, spacing, wall, dt, intervals))
        patch.setitem(check.VARIANTS, name, (points, wall, dt, intervals))
        if name in independent.VARIANTS:
            patch.setitem(independent.VARIANTS, name,
                          independent.Variant(n_points=points, dx_bohr=spacing, n_intervals=intervals))
        if box_independent is not None and name in box_independent.VARIANTS:
            patch.setitem(box_independent.VARIANTS, name,
                          independent.Variant(n_points=points, dx_bohr=spacing, n_intervals=intervals))
    if box_independent is not None:
        import dataclasses

        patch.setattr(box_independent, "FAMILIES", {
            family_id: dataclasses.replace(
                family, pulse_intervals=family.pulse_intervals // PULSE_SHRINK,
                second_pulse_start=family.second_pulse_start // PULSE_SHRINK)
            for family_id, family in box_independent.FAMILIES.items()})

    rows = ["id,class,A1,c1,w1,A2,c2,w2,F,m,q"]
    for family_id in recipes.PILOT_FAMILIES:
        family = recipes.FAMILIES[family_id]
        m, q = family.pulse_intervals // PULSE_SHRINK, family.second_pulse_start // PULSE_SHRINK
        patch.setitem(recipes.FAMILIES, family_id,
                      family._replace(pulse_intervals=m, second_pulse_start=q))
        wells = [f"{value:g}" for well in family.wells for value in well]
        wells += [""] * (6 - len(wells))
        rows.append(",".join([family_id, family.cls, *wells, f"{family.tilt_ha_per_bohr:g}",
                              str(m), str(q)]))
    brief = tmp_path / "brief.md"
    brief.write_text("Tiny pilot table for tests.\n\n```csv\n" + "\n".join(rows) + "\n```\n",
                     encoding="utf-8")
    patch.setattr(check, "BRIEF", brief)


@pytest.fixture
def tiny_tables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Apply the tiny tables for one test."""
    apply_tiny(monkeypatch, tmp_path)


@pytest.fixture(scope="session")
def tiny_runs(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run and check both stages once on the tiny tables. Returns paths and outcomes.

    The tables are restored before the fixture returns. A test that calls the checker or the
    report generator on these runs again asks for `tiny_tables` as well.
    """
    import check
    import run

    root = tmp_path_factory.mktemp("e001-tiny")
    runs = root / "runs"
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, root)
        calibration_dir, pilot_dir = runs / "cal-t01", runs / "pilot-t01"
        calibration_record = run.execute("a", calibration_dir, allow_dirty=True, command="test")
        calibration_outcome = check.check("a", calibration_dir)
        pilot_record = run.execute("b", pilot_dir, calibration_dir=calibration_dir,
                                   allow_dirty=True, command="test")
        pilot_outcome = check.check("b", pilot_dir, calibration_dir=calibration_dir)
    return {"root": root, "calibration_dir": calibration_dir, "pilot_dir": pilot_dir,
            "calibration_record": calibration_record, "calibration_outcome": calibration_outcome,
            "pilot_record": pilot_record, "pilot_outcome": pilot_outcome}


@pytest.fixture(scope="session")
def tiny_box(tiny_runs: dict) -> dict:
    """Run and check the box stage once on the tiny tables, against the tiny pilot.

    Returns the entries of `tiny_runs` with the box run's directory, record and outcome.
    """
    import check
    import run

    box_dir = tiny_runs["root"] / "runs" / "box-t01"
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, tiny_runs["root"])
        record = run.execute("box", box_dir, pilot_dir=tiny_runs["pilot_dir"], allow_dirty=True,
                             command="test")
        outcome = check.check("box", box_dir, pilot_dir=tiny_runs["pilot_dir"])
    return {**tiny_runs, "box_dir": box_dir, "box_record": record, "box_outcome": outcome}


@pytest.fixture(scope="session")
def tiny_lw(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run and check the L and W stage once on the tiny tables (lw_protocol.md).

    Returns the root of the tiny tables, the run directory, the run record and the outcome.
    """
    import check
    import run

    root = tmp_path_factory.mktemp("e001-tiny-lw")
    run_dir = root / "runs" / "lw-t01"
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny(patch, root)
        record = run.execute("lw", run_dir, allow_dirty=True, command="test")
        outcome = check.check("lw", run_dir)
    return {"root": root, "run_dir": run_dir, "record": record, "outcome": outcome}


V1_TINY_FAMILIES = ("V1S001", "V1D001", "V1A002")


def apply_tiny_v1(patch: pytest.MonkeyPatch, tmp_path: Path,
                  family_ids: tuple[str, ...] = V1_TINY_FAMILIES) -> Path:
    """Apply the tiny tables and a Dataset v1 table of a few families with shrunk pulses.

    The rows are those of the frozen table, with pulse lengths and start indices divided by
    PULSE_SHRINK so that they fit the tiny time span. The generator and the checker are both
    pointed at the tiny table. Returns its path.
    """
    import check
    import recipes
    import v1_sampling

    apply_tiny(patch, tmp_path)
    rows, split_of = v1_sampling.read_table(recipes.V1_TABLE)
    tiny_rows = [row._replace(pulse_intervals=max(1, row.pulse_intervals // PULSE_SHRINK),
                              second_pulse_start=row.second_pulse_start // PULSE_SHRINK)
                 for row in rows if row.family_id in family_ids]
    table = tmp_path / "v1_families.csv"
    table.write_text(v1_sampling.table_text(tiny_rows, split_of), encoding="utf-8")
    patch.setattr(recipes, "V1_TABLE", table)
    patch.setattr(recipes, "V1_FAMILIES", recipes.read_family_table(table))
    patch.setattr(check, "V1_TABLE", table)
    try:  # the reviewer's route reads the table itself
        import v1_independent
    except ImportError:
        pass
    else:
        patch.setattr(v1_independent, "TABLE", table)
    return table


@pytest.fixture
def tiny_v1_tables(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Apply the tiny tables and the tiny Dataset v1 table for one test."""
    return apply_tiny_v1(monkeypatch, tmp_path)


@pytest.fixture(scope="session")
def tiny_v1(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Run and check stage v1 once on the tiny tables, one family of each class.

    Returns the root of the tiny tables, the run directory, the run record and the outcome.
    """
    import check
    import run

    root = tmp_path_factory.mktemp("e001-tiny-v1")
    run_dir = root / "runs" / "v1-t01"
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny_v1(patch, root)
        record = run.execute("v1", run_dir, allow_dirty=True, command="test")
        outcome = check.check("v1", run_dir)
    return {"root": root, "run_dir": run_dir, "record": record, "outcome": outcome}


@pytest.fixture(scope="session")
def tiny_v1_phased(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Generate the tiny Dataset v1 in two phases, one electron first, each run checked.

    Returns the root of the tiny tables and, for each sector, its run directory, record and
    outcome under the keys `1e` and `2e`.
    """
    import check
    import run

    root = tmp_path_factory.mktemp("e001-tiny-v1-phased")
    phases = {}
    with pytest.MonkeyPatch.context() as patch:
        apply_tiny_v1(patch, root)
        for sector in ("1e", "2e"):
            run_dir = root / "runs" / f"v1-t{sector}"
            record = run.execute("v1", run_dir, sectors=(sector,), allow_dirty=True,
                                 command="test")
            outcome = check.check("v1", run_dir, sectors=(sector,))
            phases[sector] = {"run_dir": run_dir, "record": record, "outcome": outcome}
    return {"root": root, **phases}


@pytest.fixture
def copy_run(tmp_path: Path):
    """Return a function that copies a run directory, without its checks, for a test to damage."""
    import shutil

    def copy(run_dir: Path, name: str = "copy-001") -> Path:
        target = tmp_path / name
        shutil.copytree(run_dir, target, ignore=shutil.ignore_patterns("checks", "readout"))
        return target

    return copy


@pytest.fixture
def rewrite_archive():
    """Return a function that changes fields of a stored archive in place.

    Used on copies only, to plant an error in reduced data. `change` receives the dict of
    arrays and edits it.
    """
    import numpy as np

    import schema

    def rewrite(run_dir: Path, trajectory_id: str, change) -> None:
        path = run_dir / "trajectories" / schema.archive_name(trajectory_id)
        with np.load(path, allow_pickle=False) as archive:
            fields = {key: archive[key].copy() for key in archive.files}
        change(fields)
        np.savez(path, **fields)

    return rewrite


@pytest.fixture
def clone_run(tmp_path: Path):
    """Return a function that copies a run directory whole, its checks included."""
    import shutil

    def clone(run_dir: Path, name: str) -> Path:
        target = tmp_path / name
        shutil.copytree(run_dir, target)
        return target

    return clone


@pytest.fixture
def refresh_manifest():
    """Return a function that rewrites a copied run's manifest to match its archives.

    This mimics a generator that stored a wrong trajectory honestly: the archive and the
    manifest agree with each other, so only a check of the physics can notice.
    """
    import manifest

    def refresh(run_dir: Path) -> None:
        document = manifest.load(run_dir / "manifest.json")
        for row in document["trajectories"]:
            row.update(manifest.file_record(run_dir / "trajectories" / row["file"]))
        (run_dir / "manifest.json").unlink()
        manifest.write(run_dir / "manifest.json", manifest.build(document["header"],
                                                                 document["trajectories"]))

    return refresh
