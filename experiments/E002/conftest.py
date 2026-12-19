"""Synthetic fixtures for the E002 tests. No test here reads a stored test family.

Every access rule is tested on a synthetic run directory with two training families, one
validation family and one test family. The test family's archives are garbage bytes that
cannot be loaded, and an audit hook records every file a test opens, so a reader that got
past the seal would be seen twice over.

`experiments/E001` is put on `sys.path` here, because the E001 modules are flat and the data
layer imports them by their bare names.

The synthetic trajectories are causal by construction: the response at frame j + 1 is a
function of the drive rows up to j. A reversal therefore equals its tilt through frame q and
parts from it at frame q + 1, as the stored trajectories do.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
E001 = HERE.parent / "E001"
for _path in (HERE, E001):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

import data  # noqa: E402
import schema  # noqa: E402
import v1_sampling  # noqa: E402

DRIVES = data.DRIVES
GARBAGE = b"sealed: these bytes are not an archive and cannot be loaded\n" * 8


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "slow: reads the stored run, about two minutes")


# ---- every file opened, by audit hook

_opened: list[str] | None = None


def _audit(event: str, args: tuple) -> None:
    if _opened is not None and event == "open":
        _opened.append(str(args[0]))


sys.addaudithook(_audit)


@pytest.fixture
def opened():
    """Record the path of every file opened while the test runs."""
    global _opened
    _opened = []
    try:
        yield _opened
    finally:
        _opened = None


# ---- synthetic physics

class Family(NamedTuple):
    family_id: str
    cls: str
    wells: tuple[tuple[float, float, float], ...]
    tilt_ha_per_bohr: float
    m: int
    q: int
    split: str


FAMILIES = (
    Family("TRA1", "single", ((2.50, -0.20, 1.20),), 0.030, 8, 120, "train"),
    Family("TRA2", "asymmetric", ((2.00, -1.80, 1.00), (2.20, 1.70, 1.10)), 0.040, 20, 200,
           "train"),
    Family("VAL1", "symmetric", ((2.10, -1.80, 1.00), (2.10, 1.80, 1.00)), 0.025, 12, 160,
           "validation"),
    Family("TST1", "single", ((2.80, 0.30, 1.40),), 0.045, 16, 180, "test"),
)


def grid(n_points: int) -> np.ndarray:
    return (np.arange(n_points) - (n_points - 1) / 2) * data.DX_BOHR


def potential(x: np.ndarray, family: Family) -> np.ndarray:
    return -sum(depth * np.exp(-(x - centre) ** 2 / (2 * width**2))
                for depth, centre, width in family.wells)


def ground(x: np.ndarray, family: Family) -> np.ndarray:
    shape = sum(np.exp(-(x - centre) ** 2 / width**2) for _, centre, width in family.wells)
    shape = shape + 0.001 * np.exp(-x**2 / (2 * 12.0**2))  # a little charge outside the crop
    return shape / (data.DX_BOHR * shape.sum())


def drive(x: np.ndarray, family: Family, drive_id: str, n_intervals: int) -> np.ndarray:
    tilt = family.tilt_ha_per_bohr * x
    centre = max(centre for _, centre, _ in family.wells) + 0.5
    local = 0.08 * np.exp(-(x - centre) ** 2 / (2 * 0.55**2))
    m, q = family.m, family.q
    terms = {"Z": [], "T+": [(tilt, 0, m)], "T-": [(-tilt, 0, m)],
             "B+": [(tilt, 0, m), (-tilt, q, q + m)], "B-": [(-tilt, 0, m), (tilt, q, q + m)],
             "L": [(local, 0, m)], "W": [(0.04 * potential(x, family), 0, m)]}
    u = np.zeros((n_intervals, x.size))
    for profile, start, stop in terms[drive_id]:
        u[start:stop] += profile
    return u


def response(x: np.ndarray, n0: np.ndarray, u: np.ndarray) -> np.ndarray:
    """A causal stand-in for the induced density: frame j + 1 depends on rows 0 ... j of u.

    It moves no charge in total, y sums to zero over the grid, and it leaves n0 + y positive.
    """
    centre = data.DX_BOHR * (x * n0).sum()
    shape = n0 * (x - centre)
    weight = n0 * (x - centre + 1.0)
    amplitude = np.zeros(u.shape[0] + 1)
    for j in range(u.shape[0]):
        amplitude[j + 1] = 0.9 * amplitude[j] + 0.002 * data.DX_BOHR * (u[j] @ weight)
    return amplitude[:, None] * shape[None, :]


def make_stack(families: tuple[Family, ...] = FAMILIES[:2], split: str = "train",
               n_intervals: int = data.N_INTERVALS, n_points: int = data.N_CENTRAL) -> dict:
    """Return a stack in memory with the keys and the order of `data.Source.stack`."""
    x = grid(n_points)
    families = tuple(sorted(families, key=lambda family: family.family_id))
    ids, classes, drives, family_index, m, q, y, u, v0, n0 = ([] for _ in range(10))
    for position, family in enumerate(families):
        for drive_id in DRIVES:
            ids.append(f"{family.family_id}.1e.g408.{drive_id}")
            classes.append(family.cls)
            drives.append(drive_id)
            family_index.append(position)
            m.append(family.m)
            q.append(family.q)
            v0.append(potential(x, family))
            n0.append(ground(x, family))
            u.append(drive(x, family, drive_id, n_intervals))
            y.append(response(x, n0[-1], u[-1]))
    order = sorted(range(len(ids)), key=ids.__getitem__)
    pick = lambda values: [values[index] for index in order]  # noqa: E731
    return {"split": split, "run_id": "synthetic", "trajectory_ids": pick(ids),
            "family_ids": [family.family_id for family in families],
            "family_index": np.array(pick(family_index), dtype=np.int64),
            "classes": pick(classes), "drives": pick(drives),
            "m": np.array(pick(m), dtype=np.int64), "q": np.array(pick(q), dtype=np.int64),
            "x": x, "t": np.arange(n_intervals + 1) * data.DT_AU, "dx_bohr": data.DX_BOHR,
            "dt_au": data.DT_AU, "y": np.array(pick(y)), "u": np.array(pick(u)),
            "v0": np.array(pick(v0)), "n0": np.array(pick(n0))}


def marker_stack(n_trajectories: int = 3, n_intervals: int = data.N_INTERVALS,
                 n_points: int = data.N_CENTRAL) -> dict:
    """Return a stack in which every row of y and of u states its trajectory, row and column.

    y[i, j, c] = 100 + 1000 i + j + c / 1000 and u[i, j, c] = 500000 + 1000 i + j + c / 1000.
    No value is zero, so a padded cell cannot be mistaken for a row, and frame 0 is not
    zero, so padding by a copy of frame 0 is told apart from padding by zero.
    """
    i = np.arange(n_trajectories)[:, None, None]
    c = np.arange(n_points)[None, None, :] / 1000
    stack = make_stack(FAMILIES[:1], n_intervals=n_intervals, n_points=n_points)
    stack["y"] = 100.0 + 1000 * i + np.arange(n_intervals + 1)[None, :, None] + c
    stack["u"] = 500000.0 + 1000 * i + np.arange(n_intervals)[None, :, None] + c
    for key in ("trajectory_ids", "classes", "drives"):
        stack[key] = stack[key][:n_trajectories]
    for key in ("family_index", "m", "q", "v0", "n0"):
        stack[key] = stack[key][:n_trajectories]
    return stack


# ---- a synthetic run directory

class Run(NamedTuple):
    """A synthetic source: its three paths, its pins and the arrays its archives were made of."""

    run_dir: Path
    index_path: Path
    table_path: Path
    pins: data.Pins
    full: dict[str, dict[str, np.ndarray]]

    @property
    def paths(self) -> tuple[Path, Path, Path]:
        return self.run_dir, self.index_path, self.table_path


RUN_ID = "syn-1e-001"
REVISION = "0123456789abcdef0123456789abcdef01234567"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def archive_arrays(family: Family, drive_id: str) -> dict[str, np.ndarray]:
    """Return the stored arrays of one synthetic trajectory on the whole grid of 408 points."""
    x = grid(data.N_POINTS)
    n0 = ground(x, family)
    u = drive(x, family, drive_id, data.N_INTERVALS)
    j_link = (np.arange(data.N_FRAMES)[:, None] + np.arange(data.N_POINTS - 1)[None, :] / 1000)
    return {"x": x, "v0": potential(x, family), "t": np.arange(data.N_FRAMES) * data.DT_AU,
            "u": u, "n": n0[None, :] + response(x, n0, u), "j_link": j_link}


def write_archive(path: Path, trajectory_id: str, arrays: dict[str, np.ndarray],
                  run_id: str = RUN_ID) -> None:
    family_id, sector, variant, drive_id = schema.parse_trajectory_id(trajectory_id)
    ids = {"schema_version": schema.SCHEMA_VERSION, "run_id": run_id, "family_id": family_id,
           "system_id": f"{family_id}.{sector}.{variant}", "trajectory_id": trajectory_id,
           "drive_id": drive_id, "sector": sector}
    np.savez(path, **{key: np.array(value) for key, value in ids.items()}, **arrays)


def pins_of(run_dir: Path, index_path: Path, table_path: Path) -> data.Pins:
    """Return pins that match the files as they are now, as a forger of all three would."""
    _, split_of = v1_sampling.read_table(table_path)
    return data.Pins(
        run_id=RUN_ID, source_revision=REVISION[:7], table_sha256=sha256_file(table_path),
        index_sha256=sha256_file(index_path), manifest_sha256=sha256_file(run_dir / "manifest.json"),
        families=tuple((split, sum(value == split for value in split_of.values()))
                       for split in data.SPLITS))


def write_documents(root: Path, families: tuple[Family, ...] = FAMILIES) -> None:
    """Write table.csv, index.json and run/manifest.json from the archives under `root`."""
    rows = [v1_sampling.Row(family.family_id, family.cls, family.wells, family.tilt_ha_per_bohr,
                            family.m, family.q) for family in families]
    split_of = {family.family_id: family.split for family in families}
    (root / "table.csv").write_text(v1_sampling.table_text(rows, split_of), encoding="utf-8")
    table_sha256 = sha256_file(root / "table.csv")
    trajectories = []
    for family in families:
        for drive_id in DRIVES:
            trajectory_id = f"{family.family_id}.1e.g408.{drive_id}"
            name = schema.archive_name(trajectory_id)
            content = (root / "run" / "trajectories" / name).read_bytes()
            trajectories.append({
                "trajectory_id": trajectory_id, "family_id": family.family_id, "sector": "1e",
                "drive_id": drive_id, "split": family.split, "run_id": RUN_ID, "file": name,
                "sha256": hashlib.sha256(content).hexdigest(), "n_bytes": len(content)})
    trajectories.sort(key=lambda entry: entry["trajectory_id"])
    manifest = {"header": {"run_id": RUN_ID, "families_sha256": table_sha256,
                           "source_revision": REVISION},
                "trajectories": [{key: entry[key] for key in
                                  ("trajectory_id", "family_id", "file", "sha256", "n_bytes")}
                                 for entry in trajectories]}
    write_json(root / "run" / "manifest.json", manifest)
    index = {"families_sha256": table_sha256,
             "runs": [{"run_id": RUN_ID, "manifest_sha256": sha256_file(root / "run" / "manifest.json"),
                       "source_revision": REVISION}],
             "families": {family.family_id: {"class": family.cls, "split": family.split}
                          for family in families},
             "trajectories": trajectories}
    write_json(root / "index.json", index)


def write_json(path: Path, document: dict) -> None:
    Path(path).write_text(json.dumps(document, sort_keys=True, separators=(",", ":")),
                          encoding="utf-8")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_at(root: Path, full: dict) -> Run:
    paths = (root / "run", root / "index.json", root / "table.csv")
    return Run(*paths, pins_of(*paths), full)


def write_run(root: Path, families: tuple[Family, ...] = FAMILIES) -> Run:
    """Write a synthetic source under `root`. Archives of a test family are garbage bytes."""
    directory = root / "run" / "trajectories"
    directory.mkdir(parents=True)
    full = {}
    for family in families:
        for drive_id in DRIVES:
            trajectory_id = f"{family.family_id}.1e.g408.{drive_id}"
            path = directory / schema.archive_name(trajectory_id)
            if family.split == "test":
                path.write_bytes(GARBAGE + trajectory_id.encode())
            else:
                full[trajectory_id] = archive_arrays(family, drive_id)
                write_archive(path, trajectory_id, full[trajectory_id])
    write_documents(root, families)
    return run_at(root, full)


def clone_run(base: Run, root: Path) -> Run:
    """Return a copy of a run whose documents are files and whose archives are links.

    A test edits the documents, or replaces a link by a file of its own, and leaves the base
    run as it was. Call `repin` when the pins should follow the edit.
    """
    directory = root / "run" / "trajectories"
    directory.mkdir(parents=True)
    for path in sorted((base.run_dir / "trajectories").iterdir()):
        (directory / path.name).symlink_to(path)
    shutil.copy(base.run_dir / "manifest.json", root / "run" / "manifest.json")
    shutil.copy(base.index_path, root / "index.json")
    shutil.copy(base.table_path, root / "table.csv")
    return Run(root / "run", root / "index.json", root / "table.csv", base.pins, base.full)


def repin(run: Run) -> Run:
    return run._replace(pins=pins_of(*run.paths))


def replace_archive(run: Run, trajectory_id: str, arrays: dict[str, np.ndarray]) -> None:
    """Put a new archive in place of a link and bring the three documents up to date."""
    name = schema.archive_name(trajectory_id)
    path = run.run_dir / "trajectories" / name
    path.unlink()
    write_archive(path, trajectory_id, arrays)
    content = path.read_bytes()
    for document_path, key in ((run.run_dir / "manifest.json", None), (run.index_path, "runs")):
        document = read_json(document_path)
        for entry in document["trajectories"]:
            if entry["file"] == name:
                entry["sha256"], entry["n_bytes"] = hashlib.sha256(content).hexdigest(), len(content)
        if key:
            document["runs"][0]["manifest_sha256"] = sha256_file(run.run_dir / "manifest.json")
        write_json(document_path, document)


@pytest.fixture(scope="session")
def base_run(tmp_path_factory: pytest.TempPathFactory):
    """The synthetic source, written once a session and removed after it. Read only."""
    root = tmp_path_factory.mktemp("e002-synthetic")
    yield write_run(root)
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def run_copy(base_run: Run, tmp_path: Path) -> Run:
    """A copy of the synthetic source that a test may edit. Removed after the test."""
    yield clone_run(base_run, tmp_path / "copy")
    shutil.rmtree(tmp_path / "copy", ignore_errors=True)


@pytest.fixture(scope="session")
def source(base_run: Run) -> data.Source:
    return data.Source(*base_run.paths, pins=base_run.pins)


@pytest.fixture(scope="session")
def loaded(source: data.Source) -> dict[str, dict]:
    """The training and validation stacks of the synthetic source."""
    return {split: source.stack(split) for split in data.ALLOWED}


@pytest.fixture(scope="session")
def synth() -> types.SimpleNamespace:
    """The helpers of this file, for the tests."""
    return types.SimpleNamespace(
        FAMILIES=FAMILIES, Family=Family, GARBAGE=GARBAGE, RUN_ID=RUN_ID, grid=grid,
        potential=potential, ground=ground, drive=drive, response=response,
        make_stack=make_stack, marker_stack=marker_stack, archive_arrays=archive_arrays,
        write_archive=write_archive, write_documents=write_documents, write_json=write_json,
        read_json=read_json, write_run=write_run, clone_run=clone_run, repin=repin,
        replace_archive=replace_archive, sha256_file=sha256_file, pins_of=pins_of, run_at=run_at,
        E001=E001)


# ---- the stored run, for the slow test

def main_checkout() -> Path:
    """Return the main checkout, which holds `runs/`. A worktree has none."""
    common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    return Path(common).parent


@pytest.fixture(scope="session")
def official_paths() -> tuple[Path, Path, Path]:
    """The stored run, the committed index and the family table, or a skip when the run is absent."""
    run_dir = main_checkout() / "runs" / "E001" / data.OFFICIAL.run_id
    if not (run_dir / "manifest.json").is_file():
        pytest.skip(f"The run {data.OFFICIAL.run_id} is not on this machine")
    return run_dir, E001 / "report-v1-1e" / "index.json", E001 / "v1_families.csv"
