"""Synthetic fixtures for the E003 data tests. No test here reads a stored run.

Every rule is tested on synthetic runs of Dataset v2 written by E001's strict writer: seven
made-up families, three training, two validation and two test, each with the five drives of
the brief on its grid of 128 sites and K = 100 intervals of h = 0.1 a.u. The family table and
the drive table have the real columns.

In a sealed run the test archives are made unreadable (mode 000) once the index has hashed
them, and an audit hook records every file a test opens, so a reader that got past the seal
would be seen twice over. An open run keeps them readable, for the tests of the index builder,
which must hash them.

The synthetic dynamics are causal by construction: frame k + 1 is a function of the drive rows
up to k, and a system that has not yet been driven stays exactly at rest. So P and D equal Z
bit for bit through frame A and part from it at frame A + 1, as stored trajectories do to
rounding. The density keeps its particle number and stays positive, and the current starts at
exactly zero. Nothing else about them is physical.

`experiments/E001` and `experiments/E003` are put on `sys.path` here. Tests reach the helpers
through the `synth` fixture and never import this file.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
E001 = HERE.parent / "E001"
for _path in (HERE, E001):
    if str(_path) not in sys.path:
        sys.path.append(str(_path))

import e3_data  # noqa: E402
import schema  # noqa: E402
import v1_sampling  # noqa: E402
import v2_index  # noqa: E402
import writer  # noqa: E402

RUN_ID = "syn-v2-001"
VARIANT = "v2h100"
H = v2_index.VARIANTS[VARIANT].h
K = v2_index.VARIANTS[VARIANT].n_intervals
X = e3_data.X_BOHR
DX = e3_data.DX_BOHR
DRIVES = v2_index.DRIVES


# ---- every file opened, by audit hook

_opened: list[str] | None = None


def _audit(event: str, args: tuple) -> None:
    if _opened is not None and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        _opened.append(os.fsdecode(args[0]))


sys.addaudithook(_audit)


@pytest.fixture
def opened():
    """Record the path of every file opened while the test runs, failed attempts included."""
    global _opened
    _opened = []
    try:
        yield _opened
    finally:
        _opened = None


# ---- synthetic families and trajectories

class Family(NamedTuple):
    """A made-up family: wells as (depth Ha, centre bohr, width bohr), the tilt F in Ha/bohr,
    its split, and the sign s and switch indices A and J of its drives."""

    family_id: str
    cls: str
    wells: tuple[tuple[float, float, float], ...]
    F: float
    split: str
    s: int
    A: int
    J: int


# Training, validation and test, in that order, as the drive table enumerates them.
FAMILIES = (
    Family("TS01", "single", ((2.48, -0.19, 1.23),), 0.023, "train", 1, 4, 40),
    Family("TD01", "symmetric", ((2.10, -1.80, 1.00), (2.10, 1.80, 1.00)), 0.031, "train", -1,
           30, 80),
    Family("TA01", "asymmetric", ((2.00, -1.70, 1.00), (2.30, 1.90, 1.10)), 0.044, "train", 1,
           12, 56),
    Family("VS01", "single", ((2.82, 0.32, 1.42),), 0.045, "validation", -1, 8, 60),
    Family("VA01", "asymmetric", ((1.90, -1.60, 0.98), (2.40, 2.00, 1.05)), 0.028, "validation",
           1, 20, 44),
    Family("XS01", "single", ((2.94, -0.26, 0.99),), 0.036, "test", 1, 16, 72),
    Family("XD01", "symmetric", ((2.20, -1.95, 1.10), (2.20, 1.95, 1.10)), 0.040, "test", -1,
           24, 48),
)


def trajectory_id(family: Family, drive: str) -> str:
    return f"{family.family_id}.1e.{VARIANT}.{drive}"


def potential(family: Family) -> np.ndarray:
    return -sum(depth * np.exp(-(X - centre) ** 2 / (2 * width**2))
                for depth, centre, width in family.wells)


def ground(family: Family) -> np.ndarray:
    shape = sum(np.exp(-(X - centre) ** 2 / (2 * width**2)) for _, centre, width in family.wells)
    return shape / (DX * shape.sum())


def drive_rows(family: Family, drive: str) -> np.ndarray:
    """The drive table of section 2 of the brief, (K, 128) hartree."""
    tilt = family.s * 2 * family.F * X
    centres = [centre for _, centre, _ in family.wells]
    bump = lambda c: 0.16 * np.exp(-(X - c) ** 2 / (2 * 0.55**2))  # noqa: E731
    right, left = bump(max(centres) + 0.5), bump(min(centres) - 0.5)
    u = np.zeros((K, X.size))
    if drive == "C":
        u[:] = tilt
    elif drive == "P":
        u[family.A:family.J] = tilt
    elif drive == "L":
        u[:] = right
    elif drive == "D":
        u[family.A:family.J] = right
        u[family.J:] = right + left
    elif drive != "Z":
        raise ValueError(drive)
    return u


def evolve(n0: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A causal stand-in for the dynamics: frame k + 1 depends on drive rows 0 to k only."""
    centre = DX * (X @ n0)
    moved = n0 * (X - centre)  # sums to zero, so the particle number is kept
    link = np.sqrt(n0[:-1] * n0[1:])
    n, j = np.empty((u.shape[0] + 1, X.size)), np.empty((u.shape[0] + 1, X.size - 1))
    a = b = 0.0
    n[0], j[0] = n0, 0.0
    for k in range(u.shape[0]):
        a = 0.9 * a + DX * (u[k] @ moved)
        b = 0.8 * b + 0.05 * DX * (u[k] @ (n0 * X))
        n[k + 1] = n0 + 0.02 * np.tanh(a) * moved  # |0.02 (x - centre)| < 1 keeps n positive
        j[k + 1] = 0.01 * np.tanh(b) * link
    return n, j


def arrays(family: Family, drive: str) -> dict[str, np.ndarray]:
    """The arrays of one synthetic trajectory: x, t, v0, u, n and j."""
    u = drive_rows(family, drive)
    n, j = evolve(ground(family), u)
    return {"x": X.copy(), "t": np.arange(K + 1) * H, "v0": potential(family), "u": u, "n": n,
            "j": j}


def payload(family: Family, drive: str, run_id: str = RUN_ID) -> dict[str, np.ndarray]:
    """The archive payload of one trajectory, as the E001 writer takes it."""
    tid = trajectory_id(family, drive)
    data = arrays(family, drive)
    n = data["n"]
    ids = {"schema_version": schema.SCHEMA_VERSION, "run_id": run_id,
           "family_id": family.family_id, "system_id": tid.rsplit(".", 1)[0],
           "trajectory_id": tid, "drive_id": drive, "sector": "1e"}
    return {**{key: np.array(value) for key, value in ids.items()},
            "x": data["x"], "v0": data["v0"], "t": data["t"], "u": data["u"], "n": n,
            "j_link": data["j"], "norm2": DX * n.sum(axis=1), "X": DX * (n @ X),
            "X2": DX * (n @ X**2), "N_left": DX * n[:, X < 0].sum(axis=1),
            "E_kin": np.zeros(K + 1), "E_int": np.zeros(K + 1)}


def make_stack(families: tuple[Family, ...], split: str = "train") -> dict:
    """A stack in memory with the keys and order of `Source.stack`, written to no file."""
    ids = sorted(trajectory_id(family, drive) for family in families for drive in DRIVES)
    by_id = {trajectory_id(family, drive): (family, drive)
             for family in families for drive in DRIVES}
    rows = [(by_id[tid], arrays(*by_id[tid])) for tid in ids]
    return {"split": split, "run_id": RUN_ID, "index_digest": "0" * 64, "h": H,
            "trajectory_ids": ids, "family": [family.family_id for (family, _), _ in rows],
            "class": [family.cls for (family, _), _ in rows],
            "drive": [drive for (_, drive), _ in rows],
            "s": np.array([family.s for (family, _), _ in rows], dtype=np.int64),
            "A": np.array([family.A for (family, _), _ in rows], dtype=np.int64),
            "J": np.array([family.J for (family, _), _ in rows], dtype=np.int64),
            "x": X.copy(), "t": np.arange(K + 1) * H,
            **{key: np.array([data[key] for _, data in rows]) for key in ("n", "j", "v0", "u")}}


def markers(n_intervals: int = K) -> dict[str, np.ndarray]:
    """Arrays in which every value states where it came from, all exact in float64.

        n[k, i] = 100 + k + i / 1024      j[k, i] = 300 + k + i / 1024
        u[k, i] = 1000 + k + i / 1024     v0[i] = 5000 + i / 1024

    So v0 + u[k] = 6000 + k + 2 i / 1024, a preparation potential (5000 + i / 1024) cannot
    pass for an interval's, frame 0 is not zero, and a reversed site axis shows.
    """
    k = np.arange(n_intervals + 1)[:, None]
    site = np.arange(e3_data.N_SITES)[None, :] / 1024
    return {"n": 100.0 + k + site, "j": 300.0 + k + site[:, :-1],
            "u": 1000.0 + k[:-1] + site, "v0": 5000.0 + site[0]}


# ---- tables and runs on disk

def family_table_text(families: tuple[Family, ...]) -> str:
    rows = [v1_sampling.Row(family.family_id, family.cls, family.wells, family.F, 8, 120)
            for family in families]
    return v1_sampling.table_text(rows, {family.family_id: family.split for family in families})


def drive_table_text(families: tuple[Family, ...]) -> str:
    lines = [",".join(v2_index.DRIVE_COLUMNS)]
    for ordinal, family in enumerate(families):
        centres = [centre for _, centre, _ in family.wells]
        lines.append(f"{ordinal},{family.family_id},{family.cls},{family.split},{family.s},"
                     f"{family.A},{family.J},{family.A * H:.1f},{family.J * H:.1f},"
                     f"{2 * family.s * family.F:.3f},{max(centres) + 0.5:.2f},"
                     f"{min(centres) - 0.5:.2f}")
    return "\n".join(lines) + "\n"


class Run(NamedTuple):
    """A synthetic run: its paths, the keyword arguments of its tables, and its payloads."""

    root: Path
    run_dir: Path
    index_path: Path
    tables: dict
    payloads: dict[str, dict[str, np.ndarray]]
    families: tuple[Family, ...]

    def source(self) -> e3_data.Source:
        return e3_data.Source(self.run_dir, self.index_path, **self.tables)

    def verify(self) -> dict:
        return e3_data.verify_source(self.index_path, self.run_dir, **self.tables)

    def build(self) -> dict:
        return v2_index.build(self.run_dir, **self.tables)

    def index(self) -> dict:
        return json.loads(self.index_path.read_text(encoding="utf-8"))

    def archive(self, tid: str) -> Path:
        return self.run_dir / v2_index.TRAJECTORIES / schema.archive_name(tid)

    def test_archives(self) -> list[Path]:
        return [self.archive(trajectory_id(family, drive)) for family in self.families
                if family.split == "test" for drive in DRIVES]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_layout(root: Path) -> tuple[Path, Path]:
    """The run directory and the index path of a synthetic run under `root`."""
    return root / "runs" / "E003" / "data" / RUN_ID, root / "dataset-v2" / "index.json"


def seal(path: Path) -> None:
    """Make an archive unreadable. As root this would not stop a read, so say so."""
    os.chmod(path, 0)
    if os.geteuid() != 0:
        assert not os.access(path, os.R_OK), f"{path} is still readable"


def write_run(root: Path, families: tuple[Family, ...] = FAMILIES, *, sealed: bool = True) -> Run:
    """Write a synthetic run, its two tables and its index under `root`."""
    run_dir, index_path = run_layout(root)
    (run_dir / v2_index.TRAJECTORIES).mkdir(parents=True)
    (run_dir / v2_index.RECORD).write_text(json.dumps({"run_id": RUN_ID, "synthetic": True}),
                                           encoding="utf-8")
    payloads = {}
    for family in families:
        for drive in DRIVES:
            payloads[trajectory_id(family, drive)] = payload(family, drive)
            writer.write_trajectory(run_dir / v2_index.TRAJECTORIES,
                                    payloads[trajectory_id(family, drive)])
    (root / "v1_families.csv").write_text(family_table_text(families), encoding="utf-8")
    (root / "v2_drives.csv").write_text(drive_table_text(families), encoding="utf-8")
    tables = {"family_table": root / "v1_families.csv", "drive_table": root / "v2_drives.csv",
              "family_table_sha256": sha256_file(root / "v1_families.csv")}
    v2_index.write(v2_index.build(run_dir, **tables), index_path)
    run = Run(root, run_dir, index_path, tables, payloads, tuple(families))
    if sealed:
        for path in run.test_archives():
            seal(path)
    return run


def clone_run(base: Run, root: Path, *, links: bool = True) -> Run:
    """Return a copy of a run that a test may edit, leaving the base as it was.

    The record, the tables and the index are copied. The archives are symbolic links to the
    base's, so sealed archives stay sealed, unless `links` is off, when they are copied (the
    base must then be open).
    """
    run_dir, index_path = run_layout(root)
    (run_dir / v2_index.TRAJECTORIES).mkdir(parents=True)
    index_path.parent.mkdir(parents=True)
    for path in sorted((base.run_dir / v2_index.TRAJECTORIES).iterdir()):
        target = run_dir / v2_index.TRAJECTORIES / path.name
        if links:
            target.symlink_to(path)
        else:
            shutil.copyfile(path, target)
    shutil.copyfile(base.run_dir / v2_index.RECORD, run_dir / v2_index.RECORD)
    shutil.copyfile(base.index_path, index_path)
    tables = dict(base.tables)
    for key in ("family_table", "drive_table"):
        tables[key] = root / Path(base.tables[key]).name
        shutil.copyfile(base.tables[key], tables[key])
    return Run(root, run_dir, index_path, tables, base.payloads, base.families)


def edit_index(run: Run, edit: Callable[[dict], None], *, redigest: bool = True) -> None:
    """Change the run's index in place. With `redigest`, as a forger would, the digest follows."""
    index = run.index()
    edit(index)
    if redigest:
        index["header"]["digest"] = v2_index.digest(index)
    run.index_path.write_text(v2_index.text(index), encoding="utf-8")


def replace_archive(run: Run, tid: str, *, payload: dict | None = None, data: bytes | None = None,
                    follow: bool = True) -> None:
    """Put new content in place of an archive. Exactly one of `payload` and `data` is given.

    A payload is written with `np.savez`, bypassing the writer, so that a test can plant what
    the writer refuses. With `follow`, the index takes the new hash and size, and its digest
    follows, as a forger of the index would do. A test archive is sealed again.
    """
    path = run.archive(tid)
    path.unlink()
    if payload is not None:
        with path.open("xb") as handle:
            np.savez(handle, **payload)
    else:
        path.write_bytes(data)
    if follow:
        content = path.read_bytes()

        def update(index: dict) -> None:
            for entry in index["trajectories"]:
                if entry["trajectory_id"] == tid:
                    entry["sha256"] = hashlib.sha256(content).hexdigest()
                    entry["n_bytes"] = len(content)
            index["header"]["counts"]["bytes"] = sum(entry["n_bytes"]
                                                     for entry in index["trajectories"])
        edit_index(run, update)
    if path in run.test_archives():
        seal(path)


# ---- fixtures

@pytest.fixture(scope="session")
def base_run(tmp_path_factory: pytest.TempPathFactory):
    """The sealed synthetic run, written once a session and removed after it. Read only."""
    root = tmp_path_factory.mktemp("e003-sealed")
    yield write_run(root)
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(scope="session")
def open_run(tmp_path_factory: pytest.TempPathFactory):
    """The same run with its test archives readable, for the index builder. Read only."""
    root = tmp_path_factory.mktemp("e003-open")
    yield write_run(root, sealed=False)
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def run_copy(base_run: Run, tmp_path: Path):
    """A copy of the sealed run whose documents a test may edit. Archives are links."""
    yield clone_run(base_run, tmp_path / "copy")
    shutil.rmtree(tmp_path / "copy", ignore_errors=True)


@pytest.fixture
def open_copy(open_run: Run, tmp_path: Path):
    """A copy of the open run with its own archive files, which a test may change."""
    yield clone_run(open_run, tmp_path / "open-copy", links=False)
    shutil.rmtree(tmp_path / "open-copy", ignore_errors=True)


@pytest.fixture(scope="session")
def source(base_run: Run) -> e3_data.Source:
    return base_run.source()


@pytest.fixture(scope="session")
def stacks(source: e3_data.Source) -> dict[str, dict]:
    """The training and validation stacks of the sealed run."""
    return {split: source.stack(split) for split in e3_data.ALLOWED}


@pytest.fixture(scope="session")
def synth() -> types.SimpleNamespace:
    """The helpers of this file, for the tests."""
    return types.SimpleNamespace(
        RUN_ID=RUN_ID, VARIANT=VARIANT, H=H, K=K, X=X, DX=DX, DRIVES=DRIVES, FAMILIES=FAMILIES,
        Family=Family, trajectory_id=trajectory_id, potential=potential, ground=ground,
        drive_rows=drive_rows, evolve=evolve, arrays=arrays, payload=payload,
        make_stack=make_stack, markers=markers, family_table_text=family_table_text,
        drive_table_text=drive_table_text, write_run=write_run, clone_run=clone_run,
        edit_index=edit_index, replace_archive=replace_archive, sha256_file=sha256_file,
        seal=seal, run_layout=run_layout)
