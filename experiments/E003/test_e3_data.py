"""Tests of the E003 data layer, on the synthetic runs of conftest.py.

The seal is shown three ways: the test archives of the sealed run cannot be read (mode 000),
an audit hook records every file a test opens, and the tests assert that no test archive is
among them. The input rows and the targets are held to contracts written from the marker
formulas alone, and every contract is shown to fail on builders with one planted fault.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os

import numpy as np
import pytest

import e3_data
import v2_index

pytestmark = pytest.mark.filterwarnings("error")

TEST_FAMILIES = ("XS01", "XD01")
SITE = np.arange(e3_data.N_SITES) / 1024


def sealed_paths_in(opened: list[str]) -> list[str]:
    return [path for path in opened if os.path.basename(path).split(".")[0] in TEST_FAMILIES]


def npz_in(opened: list[str]) -> list[str]:
    return [path for path in opened if path.endswith(".npz")]


def one(stack: dict, tid: str) -> dict:
    """The arrays of one trajectory of a stack."""
    i = stack["trajectory_ids"].index(tid)
    return {key: stack[key][i] for key in ("n", "j", "v0", "u")} | {
        key: stack[key][i] for key in ("family", "drive", "A", "J")}


def by_hand(stack: dict, tid: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = one(stack, tid)
    return e3_data.tokens(t["n"], t["j"], t["v0"], t["u"]), t, np.concatenate(
        (t["n"], t["j"]), axis=-1)


# ---- verify_source

def test_verify_source_passes_and_counts(base_run, opened):
    record = base_run.verify()
    header = base_run.index()["header"]
    assert record["ok"] and record["test_archives_opened"] == 0
    assert (record["run_id"], record["variant"], record["h"], record["n_intervals"]) == (
        "syn-v2-001", "v2h100", 0.1, 100)
    assert record["index_digest"] == header["digest"]
    assert record["family_table_sha256"] == header["family_table"]["sha256"]
    assert record["drive_table_sha256"] == header["drive_table"]["sha256"]
    assert record["families"] == {"train": 3, "validation": 2, "test": 2}
    assert record["archives_hashed"] == {"train": 15, "validation": 10, "test": 0}
    assert record["sealed"] == ["test"] and record["sealed_archives_checked_by_size"] == 10
    assert len(npz_in(opened)) == 25 and len(set(npz_in(opened))) == 25
    assert sealed_paths_in(opened) == []
    assert json.loads(json.dumps(record)) == record


def test_the_instruments_of_the_seal_work(base_run, opened):
    """The test archives cannot be read, and the hook sees an attempt, failed or not."""
    for path in base_run.test_archives():
        if os.geteuid() != 0:
            with pytest.raises(PermissionError):
                path.read_bytes()
    assert len(sealed_paths_in(opened)) == 10


def test_making_a_source_opens_no_archive(base_run, opened):
    base_run.source()
    assert npz_in(opened) == []


def test_an_allowed_archive_changed_by_one_byte_fails_its_hash(run_copy, synth):
    tid = "VA01.1e.v2h100.D"
    content = bytearray(run_copy.archive(tid).read_bytes())
    content[len(content) // 3] ^= 0x10
    synth.replace_archive(run_copy, tid, data=bytes(content), follow=False)
    with pytest.raises(e3_data.SourceError, match="SHA-256"):
        run_copy.verify()


def test_a_test_archive_is_checked_by_size_and_presence_only(run_copy, synth, opened):
    """A same-size change to a test archive is not seen, by design. A size change is."""
    tid = "XS01.1e.v2h100.P"
    size = run_copy.archive(tid).stat().st_size
    synth.replace_archive(run_copy, tid, data=b"\0" * size, follow=False)
    opened.clear()  # the planted write is the test's own
    assert run_copy.verify()["ok"]
    assert sealed_paths_in(opened) == []
    synth.replace_archive(run_copy, tid, data=b"\0" * (size + 1), follow=False)
    opened.clear()
    with pytest.raises(e3_data.SourceError, match=f"has {size + 1} bytes"):
        run_copy.verify()
    assert sealed_paths_in(opened) == []


def test_a_missing_or_an_extra_file_is_refused(run_copy, opened):
    run_copy.archive("XD01.1e.v2h100.Z").unlink()
    with pytest.raises(e3_data.SourceError, match="differ on 1 names"):
        run_copy.verify()
    with pytest.raises(e3_data.SourceError, match="differ on 1 names"):
        run_copy.source()
    assert npz_in(opened) == []


def test_an_unexpected_file_is_refused(run_copy):
    (run_copy.run_dir / "trajectories" / "psi.npy").write_bytes(b"\x93NUMPY")
    with pytest.raises(e3_data.SourceError, match="differ on 1 names"):
        run_copy.verify()


def test_another_run_directory_is_refused(run_copy):
    renamed = run_copy.run_dir.rename(run_copy.run_dir.with_name("syn-v2-002"))
    with pytest.raises(e3_data.SourceError, match="index is of run 'syn-v2-001'"):
        e3_data.verify_source(run_copy.index_path, renamed, **run_copy.tables)


def test_a_stale_digest_and_changed_tables_are_refused(run_copy, synth):
    synth.edit_index(run_copy, lambda index: index["trajectories"][0].update(split="test"),
                     redigest=False)
    with pytest.raises(e3_data.SourceError, match="digest"):
        run_copy.verify()


@pytest.mark.parametrize("table, message", [("family_table", "pinned"),
                                            ("drive_table", "header differs")])
def test_a_table_with_one_byte_added_is_refused(run_copy, table, message):
    path = run_copy.tables[table]
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n", 1))
    with pytest.raises(e3_data.SourceError, match=message):
        run_copy.verify()


def test_swapped_arguments_are_named(base_run):
    with pytest.raises(e3_data.SourceError, match="takes"):
        e3_data.verify_source(base_run.run_dir, base_run.index_path, **base_run.tables)
    with pytest.raises(e3_data.SourceError, match="takes"):
        e3_data.Source(base_run.index_path, base_run.run_dir, **base_run.tables)


def test_the_official_defaults_are_the_committed_tables():
    import inspect

    for function in (e3_data.verify_source, e3_data.Source.__init__):
        defaults = {name: parameter.default for name, parameter
                    in inspect.signature(function).parameters.items()
                    if parameter.default is not inspect.Parameter.empty}
        assert defaults == {"family_table": v2_index.FAMILY_TABLE,
                            "drive_table": v2_index.DRIVE_TABLE,
                            "family_table_sha256": v2_index.FAMILY_TABLE_SHA256}


# ---- the seal

def test_the_test_split_is_sealed_before_any_file_is_opened(source, opened):
    for call in (lambda: source.stack("test"), lambda: source.trajectory_ids("test"),
                 lambda: source.load("XS01.1e.v2h100.C"), lambda: source.load("XD01.1e.v2h100.Z")):
        with pytest.raises(e3_data.Sealed):
            call()
    assert opened == []


def test_the_second_guard_refuses_a_test_entry(source, opened):
    entry = source._documents.entries["XD01.1e.v2h100.P"]
    with pytest.raises(e3_data.Sealed):
        e3_data._archive_bytes(source._documents, entry)
    assert opened == []


def test_sealed_is_the_class_e002_uses():
    import v1_windows

    assert e3_data.Sealed is v1_windows.Sealed and issubclass(e3_data.Sealed, RuntimeError)


def test_what_is_not_a_split_or_a_trajectory_is_refused(source):
    for call in (lambda: source.stack("dev"), lambda: source.load("TS01.1e.v2h100.W"),
                 lambda: source.load(7)):
        with pytest.raises(e3_data.SourceError):
            call()


# ---- loading and stacking

def test_a_stack_holds_the_archives_as_written(stacks, base_run, synth):
    families = {family.family_id: family for family in synth.FAMILIES}
    for split, count in (("train", 15), ("validation", 10)):
        stack = stacks[split]
        assert tuple(stack) == e3_data.STACK_KEYS
        assert stack["split"] == split and stack["h"] == 0.1
        assert (stack["run_id"], stack["index_digest"]) == (
            "syn-v2-001", base_run.index()["header"]["digest"])
        ids = stack["trajectory_ids"]
        assert ids == sorted(ids) and len(ids) == count
        assert stack["n"].shape == (count, 101, 128) and stack["j"].shape == (count, 101, 127)
        assert stack["v0"].shape == (count, 128) and stack["u"].shape == (count, 100, 128)
        for key in ("n", "j", "v0", "u", "x", "t"):
            assert stack[key].dtype == np.float64
        for key in ("s", "A", "J"):
            assert stack[key].dtype == np.int64
        for i, tid in enumerate(ids):
            family = families[tid.split(".")[0]]
            assert family.split == split
            assert (stack["family"][i], stack["class"][i], stack["drive"][i]) == (
                family.family_id, family.cls, tid.split(".")[-1])
            assert (stack["s"][i], stack["A"][i], stack["J"][i]) == (family.s, family.A, family.J)
            payload = base_run.payloads[tid]
            for key, stored in (("n", "n"), ("j", "j_link"), ("v0", "v0"), ("u", "u")):
                assert np.array_equal(stack[key][i], payload[stored])
        assert np.array_equal(stack["x"], synth.X) and np.array_equal(stack["t"],
                                                                       np.arange(101) * 0.1)


def test_one_trajectory_has_its_keys(source):
    loaded = source.load("VA01.1e.v2h100.C")
    assert tuple(loaded) == e3_data.TRAJECTORY_KEYS
    assert (loaded["family"], loaded["class"], loaded["split"], loaded["drive"]) == (
        "VA01", "asymmetric", "validation", "C")


def test_the_same_source_gives_the_same_stack(base_run, stacks):
    again = base_run.source().stack("validation")
    for key, value in stacks["validation"].items():
        assert np.array_equal(again[key], value) if isinstance(value, np.ndarray) else (
            again[key] == value)


def test_an_archive_is_held_to_its_hash_when_loaded(run_copy, synth):
    source = run_copy.source()
    tid = "TS01.1e.v2h100.L"
    content = bytearray(run_copy.archive(tid).read_bytes())
    content[-100] ^= 0x01
    synth.replace_archive(run_copy, tid, data=bytes(content), follow=False)
    with pytest.raises(e3_data.SourceError, match="SHA-256"):
        source.load(tid)


def _shift_late(payload):
    payload["u"] = np.concatenate((np.zeros_like(payload["u"][:1]), payload["u"][:-1]))


def _shift_early(payload):
    payload["u"] = np.concatenate((payload["u"][1:], payload["u"][-1:]))


def _set(key, value):
    def change(payload):
        payload[key] = value(payload) if callable(value) else value
    return change


def _object_array(payload):
    values = np.empty(payload["n"].shape, dtype=object)
    values[...] = 0.0
    payload["n"] = values


def _poke(key, index, value):
    def change(payload):
        payload[key] = payload[key].copy()
        payload[key][index] = value
    return change


ARCHIVE_FAULTS = {
    "the arrays of another drive": (None, "the archive's trajectory_id"),
    "another run": (_set("run_id", np.array("other-run")), "the archive's run_id"),
    "an ID stored as bytes": (_set("trajectory_id", np.array(b"VS01.1e.v2h100.P")),
                              "the archive's trajectory_id"),
    "a float32 density": (_set("n", lambda p: p["n"].astype(np.float32)), "not float64"),
    "a byte-swapped density": (_set("n", lambda p: p["n"].astype(">f8")), "not float64"),
    "an object array": (_object_array, "cannot be read"),
    "a frame missing": (_set("n", lambda p: p["n"][:-1]), "shape"),
    "a NaN": (_poke("n", (5, 5), np.nan), "not finite"),
    "a shifted grid": (_set("x", lambda p: p["x"] + 0.1), "x is not the grid"),
    "another time step": (_set("t", lambda p: p["t"] * 0.5), "t is not"),
    "charge lost": (_set("n", lambda p: p["n"] * 0.99), "particle number"),
    "a negative density": (_poke("n", (3, 0), -1e-9), "lowest density"),
    "the drive one row late": (_shift_late, "switches at intervals \\(9, 61\\)"),
    "the drive one row early": (_shift_early, "switches at intervals \\(7, 59\\)"),
    "an extra key": (_set("psi", np.zeros((101, 128), dtype=np.complex128)), "keys"),
    "a missing key": (lambda payload: payload.pop("E_kin"), "keys"),
}


@pytest.mark.parametrize("fault", sorted(ARCHIVE_FAULTS))
def test_an_archive_that_is_not_as_required_is_refused(run_copy, synth, fault):
    """The index follows each planted archive, so only the reader's own checks can catch it."""
    tid = "VS01.1e.v2h100.P"  # A = 8, J = 60
    family = next(family for family in synth.FAMILIES if family.family_id == "VS01")
    change, message = ARCHIVE_FAULTS[fault]
    if change is None:
        payload = synth.payload(family, "L")
    else:
        payload = synth.payload(family, "P")
        change(payload)
    synth.replace_archive(run_copy, tid, payload=payload)
    with pytest.raises(e3_data.SourceError, match=message):
        run_copy.source().load(tid)


def test_a_file_that_is_not_an_archive_is_refused(run_copy, synth):
    synth.replace_archive(run_copy, "VS01.1e.v2h100.Z", data=b"not an archive")
    with pytest.raises(e3_data.SourceError, match="cannot be read"):
        run_copy.source().load("VS01.1e.v2h100.Z")


def test_two_static_potentials_in_one_family_are_refused(run_copy, synth):
    family = next(family for family in synth.FAMILIES if family.family_id == "VA01")
    payload = synth.payload(family, "Z")
    payload["v0"] = payload["v0"] + 1e-12
    synth.replace_archive(run_copy, "VA01.1e.v2h100.Z", payload=payload)
    source = run_copy.source()
    source.load("VA01.1e.v2h100.Z")  # alone it is a valid trajectory
    with pytest.raises(e3_data.SourceError, match="different static potentials"):
        source.stack("validation")


def test_every_stored_drive_switches_where_its_table_says(stacks):
    for stack in stacks.values():
        for i, drive in enumerate(stack["drive"]):
            found = tuple(np.flatnonzero(e3_data.switch_mask(stack["u"][i])))
            assert found == e3_data.expected_switches(drive, stack["A"][i], stack["J"][i])
    with pytest.raises(ValueError):
        e3_data.expected_switches("W", 4, 40)


# ---- input rows: by hand

def test_the_slices():
    assert (e3_data.DENSITY, e3_data.CURRENT, e3_data.POTENTIAL, e3_data.STATE) == (
        slice(0, 128), slice(128, 255), slice(255, 383), slice(0, 255))
    assert (e3_data.N_SITES, e3_data.N_LINKS, e3_data.STATE_WIDTH, e3_data.ROW_WIDTH) == (
        128, 127, 255, 383)
    assert np.allclose(e3_data.X_BOHR[[0, 63, 64, 127]], [-12.7, -0.1, 0.1, 12.7], rtol=0,
                       atol=1e-12)


def test_the_first_a_middle_and_the_last_row_by_hand(stacks):
    X, t, state = by_hand(stacks["train"], "TS01.1e.v2h100.P")
    n, j, v0, u = t["n"], t["j"], t["v0"], t["u"]
    assert X.shape == (101, 383) and X.dtype == np.float64
    assert np.array_equal(X[0], np.concatenate((n[0], j[0], v0)))
    assert np.array_equal(X[50], np.concatenate((n[49], j[49], v0 + u[49])))
    assert np.array_equal(X[100], np.concatenate((n[99], j[99], v0 + u[99])))
    for row, frame in ((0, 0), (50, 49), (100, 99)):
        assert X[row, 0] == n[frame, 0] and X[row, 127] == n[frame, 127]
        assert X[row, 128] == j[frame, 0] and X[row, 254] == j[frame, 126]
    assert X[0, 255] == v0[0] and X[0, 382] == v0[127]
    assert X[50, 255] == v0[0] + u[49, 0] and X[100, 382] == v0[127] + u[99, 127]

    Y, rates = e3_data.targets(n, j, 0.1)
    assert Y.shape == rates.shape == (100, 255) and rates.dtype == np.float64
    assert np.array_equal(Y[0], np.concatenate((n[1], j[1])))
    assert np.array_equal(Y[49], np.concatenate((n[50], j[50])))
    assert np.array_equal(Y[99], np.concatenate((n[100], j[100])))
    assert np.array_equal(rates[0], (state[1] - state[0]) / 0.1)
    assert np.array_equal(rates[49], (state[50] - state[49]) / 0.1)
    assert np.array_equal(rates[99], (state[100] - state[99]) / 0.1)


def test_the_marker_rows_by_hand(synth):
    m = synth.markers()
    X = e3_data.tokens(m["n"], m["j"], m["v0"], m["u"])
    # Preparation: frame 0 and the static potential alone.
    assert (X[0, 0], X[0, 127], X[0, 128], X[0, 254]) == (100.0, 100 + 127 / 1024, 300.0,
                                                          300 + 126 / 1024)
    assert (X[0, 255], X[0, 382]) == (5000.0, 5000 + 127 / 1024)
    # Interval 0: frame 0 again, with the drive of interval 0.
    assert (X[1, 0], X[1, 128], X[1, 255], X[1, 382]) == (100.0, 300.0, 6000.0, 6000 + 254 / 1024)
    # Interval 50 and the last interval, 99.
    assert (X[51, 0], X[51, 128], X[51, 255]) == (150.0, 350.0, 6050.0)
    assert (X[100, 0], X[100, 254], X[100, 255], X[100, 382]) == (
        199.0, 399 + 126 / 1024, 6099.0, 6099 + 254 / 1024)


def test_the_preparation_and_the_first_interval_start_from_rest(stacks):
    """X[0] = [n0, 0, v0] and X[1] = [n0, 0, v0 + u0] for every trajectory."""
    zero = np.zeros(127)
    for stack in stacks.values():
        for i, drive in enumerate(stack["drive"]):
            n, j, v0, u = (stack[key][i] for key in ("n", "j", "v0", "u"))
            assert np.array_equal(j[0], zero)
            X = e3_data.tokens(n, j, v0, u)
            assert np.array_equal(X[0], np.concatenate((n[0], zero, v0)))
            assert np.array_equal(X[1], np.concatenate((n[0], zero, v0 + u[0])))
            # The two rows differ only where the drive is on from the start.
            assert np.array_equal(X[0], X[1]) == (drive in ("Z", "P", "D"))


@pytest.mark.parametrize("drive", ["P", "D"])
def test_z_and_a_delayed_drive_share_their_first_rows(stacks, drive):
    """Rows 0 to A coincide bit for bit and row A + 1 differs: only its potential at first."""
    for family in ("TS01", "TD01", "TA01"):
        XZ, z, _ = by_hand(stacks["train"], f"{family}.1e.v2h100.Z")
        XD, d, _ = by_hand(stacks["train"], f"{family}.1e.v2h100.{drive}")
        A = d["A"]
        assert np.array_equal(XZ[:2], XD[:2])
        assert np.array_equal(XZ[:A + 1], XD[:A + 1])
        assert np.array_equal(XZ[A + 1, e3_data.STATE], XD[A + 1, e3_data.STATE])
        assert not np.array_equal(XZ[A + 1, e3_data.POTENTIAL], XD[A + 1, e3_data.POTENTIAL])
        assert not np.array_equal(XZ[A + 2, e3_data.STATE], XD[A + 2, e3_data.STATE])
        YZ, YD = (e3_data.targets(t["n"], t["j"], 0.1).Y for t in (z, d))
        assert np.array_equal(YZ[:A], YD[:A]) and not np.array_equal(YZ[A], YD[A])


# ---- input rows: the contract and its broken builders

def marker_row(r: int) -> np.ndarray:
    """Row r of X for `synth.markers()`, written from the marker formulas alone."""
    frame = max(r - 1, 0)
    potential = 5000.0 + SITE if r == 0 else 6000.0 + (r - 1) + 2 * SITE
    return np.concatenate((100.0 + frame + SITE, 300.0 + frame + SITE[:-1], potential))


def row_contract(build, markers: dict) -> list[int]:
    """Return the rows of `build(n, j, v0, u)` that are not the marker rows. Empty passes."""
    X = build(markers["n"], markers["j"], markers["v0"], markers["u"])
    rows = markers["u"].shape[0] + 1
    if X.shape != (rows, 383):
        return [-1]
    return [r for r in range(rows) if not np.array_equal(X[r], marker_row(r))]


def _rows(prep_state, prep_v, interval_state, interval_v):
    prep = np.concatenate((prep_state, prep_v))[None]
    return np.concatenate((prep, np.concatenate((interval_state, interval_v), axis=-1)))


def _state(n, j):
    return np.concatenate((n, j), axis=-1)


BROKEN_BUILDERS = {
    "drive one row late": lambda n, j, v0, u: _rows(
        _state(n, j)[0], v0, _state(n, j)[:-1], v0 + np.concatenate((0 * u[:1], u[:-1]))),
    "drive one row early": lambda n, j, v0, u: _rows(
        _state(n, j)[0], v0, _state(n, j)[:-1], v0 + np.concatenate((u[1:], u[-1:]))),
    "state one row late, the target as input": lambda n, j, v0, u: _rows(
        _state(n, j)[0], v0, _state(n, j)[1:], v0 + u),
    "state one row early": lambda n, j, v0, u: _rows(
        _state(n, j)[0], v0, np.concatenate((_state(n, j)[:1], _state(n, j)[:-2])), v0 + u),
    "a driven preparation": lambda n, j, v0, u: _rows(
        _state(n, j)[0], v0 + u[0], _state(n, j)[:-1], v0 + u),
    "a preparation from the last frame": lambda n, j, v0, u: _rows(
        _state(n, j)[-1], v0, _state(n, j)[:-1], v0 + u),
    "the drive without the static potential": lambda n, j, v0, u: _rows(
        _state(n, j)[0], v0, _state(n, j)[:-1], u),
    "the density's sites reversed": lambda n, j, v0, u: _rows(
        _state(n, j)[0], v0, _state(n[:, ::-1], j)[:-1], v0 + u),
}


def test_the_rows_keep_the_contract(synth):
    assert row_contract(e3_data.tokens, synth.markers()) == []
    assert row_contract(e3_data.tokens, synth.markers(1)) == []


@pytest.mark.parametrize("fault", sorted(BROKEN_BUILDERS))
def test_a_builder_with_one_fault_breaks_the_contract(synth, fault):
    assert row_contract(BROKEN_BUILDERS[fault], synth.markers()) != []


def test_a_stack_gives_the_rows_of_each_trajectory(stacks):
    stack = stacks["train"]
    X = e3_data.tokens(stack["n"], stack["j"], stack["v0"], stack["u"])
    assert X.shape == (15, 101, 383)
    for i in range(15):
        assert np.array_equal(X[i], e3_data.tokens(stack["n"][i], stack["j"][i],
                                                   stack["v0"][i], stack["u"][i]))


def test_a_prefix_gives_the_first_rows_as_a_rollout_needs(stacks):
    """Frames 0 to k and drive rows 0 to k give rows 0 to k + 1 of the whole trajectory."""
    t = one(stacks["validation"], "VA01.1e.v2h100.D")
    X = e3_data.tokens(t["n"], t["j"], t["v0"], t["u"])
    for k in range(100):
        prefix = e3_data.tokens(t["n"][:k + 1], t["j"][:k + 1], t["v0"], t["u"][:k + 1])
        assert np.array_equal(prefix, X[:k + 2])


def test_nothing_later_reaches_an_earlier_row(stacks):
    """Poison every frame after k and every drive row after k: rows 0 to k + 1 are unchanged."""
    t = one(stacks["train"], "TA01.1e.v2h100.P")
    X = e3_data.tokens(t["n"], t["j"], t["v0"], t["u"])
    for k in range(100):
        n, j, u = t["n"].copy(), t["j"].copy(), t["u"].copy()
        n[k + 1:], j[k + 1:], u[k + 1:] = np.nan, np.nan, np.nan
        poisoned = e3_data.tokens(n, j, t["v0"], u)
        assert np.array_equal(poisoned[:k + 2], X[:k + 2])
        assert np.isnan(poisoned[k + 2:]).all(axis=-1).all() if k < 99 else True


def test_the_rows_are_new_arrays(synth):
    m = synth.markers()
    X = e3_data.tokens(m["n"], m["j"], m["v0"], m["u"])
    assert not any(np.shares_memory(X, m[key]) for key in m)


def test_rows_refuse_what_they_cannot_build(synth):
    m = synth.markers(4)
    n, j, v0, u = m["n"], m["j"], m["v0"], m["u"]
    with pytest.raises(TypeError, match="float64"):
        e3_data.tokens(n.astype(np.float32), j, v0, u)
    for args in ((n, j[:, :-1], v0, u), (n, j, v0[:-1], u), (n[:3], j[:3], v0, u),
                 (np.concatenate((n, n[:1])), np.concatenate((j, j[:1])), v0, u),
                 (n[:1], j[:1], v0, u[:0]), (n, j[:-1], v0, u), (n[None], j[None], v0, u[None]),
                 (n[None], j[None], v0[None, None], u[None]), (n[0], j[0], v0, u[0])):
        with pytest.raises(ValueError):
            e3_data.tokens(*args)


def test_positions():
    assert e3_data.positions(100).tolist() == [0, 0] + list(range(1, 100))
    assert e3_data.positions(100).dtype == np.int64 and e3_data.positions(1).tolist() == [0, 0]
    for bad, error in ((0, ValueError), (2.0, TypeError), (True, TypeError)):
        with pytest.raises(error):
            e3_data.positions(bad)


# ---- targets

def quadratic_markers(n_intervals: int = 100) -> dict[str, np.ndarray]:
    """n[k, i] = 100 + k^2 + i / 1024 and j[k, i] = 300 + k^2 + i / 1024: rates name k."""
    k = np.arange(n_intervals + 1)[:, None] ** 2
    return {"n": 100.0 + k + SITE, "j": 300.0 + k + SITE[:-1]}


def target_contract(build, h: float = 0.1) -> list[str]:
    """Return what `build(n, j, h)` gets wrong on the quadratic markers. Empty passes."""
    m = quadratic_markers()
    Y, rates = build(m["n"], m["j"], h)
    problems = []
    if Y.shape != (100, 255) or rates.shape != (100, 255):
        return ["shape"]
    for k in range(100):
        later = (k + 1) ** 2
        if not np.array_equal(Y[k], np.concatenate((100.0 + later + SITE,
                                                    300.0 + later + SITE[:-1]))):
            problems.append(f"Y[{k}]")
        if not np.array_equal(rates[k], np.full(255, np.float64(2 * k + 1) / h)):
            problems.append(f"rates[{k}]")
    return problems


BROKEN_TARGETS = {
    "the current state as target": lambda n, j, h: e3_data.Targets(
        _state(n, j)[:-1], np.diff(_state(n, j), axis=0) / h),
    "rates one interval late": lambda n, j, h: e3_data.Targets(
        _state(n, j)[1:], np.concatenate((0 * _state(n, j)[:1],
                                          np.diff(_state(n, j), axis=0)[:-1])) / h),
    "rates not divided by h": lambda n, j, h: e3_data.Targets(
        _state(n, j)[1:], np.diff(_state(n, j), axis=0)),
    "rates with the wrong sign": lambda n, j, h: e3_data.Targets(
        _state(n, j)[1:], -np.diff(_state(n, j), axis=0) / h),
    "rates across sites": lambda n, j, h: e3_data.Targets(
        _state(n, j)[1:], np.diff(_state(n, j), axis=1) / h),
}


def test_the_targets_keep_the_contract():
    assert target_contract(e3_data.targets) == []
    assert target_contract(e3_data.targets, 0.025) == []


@pytest.mark.parametrize("fault", sorted(BROKEN_TARGETS))
def test_targets_with_one_fault_break_the_contract(fault):
    assert target_contract(BROKEN_TARGETS[fault]) != []


def test_exact_rates_rebuild_the_next_state(stacks):
    for stack in stacks.values():
        state = np.concatenate((stack["n"], stack["j"]), axis=-1)
        Y, rates = e3_data.targets(stack["n"], stack["j"], 0.1)
        assert Y.shape == rates.shape == (len(state), 100, 255)
        assert np.abs(state[:, :-1] + 0.1 * rates - Y).max() <= 1e-15


def test_targets_refuse_what_they_cannot_build(synth):
    m = quadratic_markers(3)
    n, j = m["n"], m["j"]
    with pytest.raises(TypeError, match="float64"):
        e3_data.targets(n.astype(np.float32), j, 0.1)
    for h, error in ((0.0, ValueError), (-0.1, ValueError), (np.nan, ValueError),
                     (np.inf, ValueError), (True, TypeError), ("0.1", TypeError)):
        with pytest.raises(error):
            e3_data.targets(n, j, h)
    for args in ((n[:1], j[:1], 0.1), (n, j[:-1], 0.1), (n, n, 0.1), (n[0], j[0], 0.1)):
        with pytest.raises(ValueError):
            e3_data.targets(*args)


# ---- scales

def test_the_scales_by_hand(stacks, source):
    stack = stacks["train"]
    scales = e3_data.fit_scales(stack, 0.1)
    X = e3_data.tokens(stack["n"], stack["j"], stack["v0"], stack["u"])
    rates = e3_data.targets(stack["n"], stack["j"], 0.1).rates
    rms = lambda values: float(np.sqrt(np.mean(np.square(values))))  # noqa: E731
    expected = {"s_n": rms(rates[..., :128]), "s_j": rms(rates[..., 128:]),
                "sigma_n": rms(X[..., :128]), "sigma_j": rms(X[..., 128:255]),
                "sigma_v": rms(X[..., 255:])}
    for name, value in expected.items():
        assert getattr(scales, name) == pytest.approx(value, rel=1e-14, abs=0)
    # Over the rows the network sees: n[0] twice and n[100] never, not over stored frames.
    rows = np.concatenate((stack["n"][:, :1], stack["n"][:, :-1]), axis=1)
    assert scales.sigma_n == pytest.approx(rms(rows), rel=1e-14, abs=0)
    assert scales.sigma_n != pytest.approx(rms(stack["n"]), rel=1e-9, abs=0)
    # The undriven trajectories are counted: their zero rates lower the rate scales.
    driven = [i for i, drive in enumerate(stack["drive"]) if drive != "Z"]
    assert scales.s_n < rms(rates[driven][..., :128])
    assert (scales.h, scales.run_id, scales.index_digest) == (0.1, "syn-v2-001",
                                                              source.index_digest)
    assert (scales.n_families, scales.n_trajectories) == (3, 15)
    assert scales.train_families_sha256 == hashlib.sha256(
        b'["TA01","TD01","TS01"]').hexdigest() == e3_data.families_sha256(stack["family"])


def test_scales_refuse_every_split_but_training(stacks):
    for stack in (stacks["validation"], dict(stacks["train"], split="test"),
                  {key: value for key, value in stacks["train"].items() if key != "split"}):
        with pytest.raises(ValueError, match="training split only"):
            e3_data.fit_scales(stack, 0.1)


def test_scales_refuse_another_h(stacks):
    with pytest.raises(ValueError, match="not the stack's"):
        e3_data.fit_scales(stacks["train"], 0.05)


def test_a_planted_validation_trajectory_does_not_move_the_scales(run_copy, synth, stacks):
    reference = e3_data.fit_scales(stacks["train"], 0.1)
    family = next(family for family in synth.FAMILIES if family.family_id == "VS01")
    payload = synth.payload(family, "C")
    payload["j_link"] = payload["j_link"] * 1000.0
    payload["v0"] = payload["v0"] * 3.0
    synth.replace_archive(run_copy, "VS01.1e.v2h100.C", payload=payload)
    for tid in ("VS01.1e.v2h100.Z", "VS01.1e.v2h100.P", "VS01.1e.v2h100.L", "VS01.1e.v2h100.D"):
        other = synth.payload(family, tid.split(".")[-1])
        other["v0"] = other["v0"] * 3.0
        synth.replace_archive(run_copy, tid, payload=other)
    source = run_copy.source()
    planted = source.stack("validation")
    assert np.array_equal(planted["j"][planted["trajectory_ids"].index("VS01.1e.v2h100.C")],
                          payload["j_link"])  # the plant is in the source
    again = e3_data.fit_scales(source.stack("train"), 0.1)
    numbers = lambda scales: {key: value for key, value in scales.to_dict().items()  # noqa: E731
                              if key != "index_digest"}
    assert numbers(again) == numbers(reference)

    # The control: the same change to a training trajectory moves the current scales.
    trained = next(family for family in synth.FAMILIES if family.family_id == "TS01")
    payload = synth.payload(trained, "C")
    payload["j_link"] = payload["j_link"] * 1000.0
    synth.replace_archive(run_copy, "TS01.1e.v2h100.C", payload=payload)
    moved = e3_data.fit_scales(run_copy.source().stack("train"), 0.1)
    assert moved.s_j > reference.s_j and moved.sigma_j > reference.sigma_j
    assert (moved.s_n, moved.sigma_n, moved.sigma_v) == (reference.s_n, reference.sigma_n,
                                                         reference.sigma_v)


def test_scales_do_not_depend_on_the_order(stacks):
    stack = stacks["train"]
    order = np.random.default_rng(20261218).permutation(len(stack["trajectory_ids"]))
    permuted = dict(stack)
    for key in ("n", "j", "v0", "u", "s", "A", "J"):
        permuted[key] = stack[key][order]
    for key in ("trajectory_ids", "family", "class", "drive"):
        permuted[key] = [stack[key][i] for i in order]
    assert e3_data.fit_scales(permuted, 0.1) == e3_data.fit_scales(stack, 0.1)


def test_scales_refuse_values_they_cannot_use(stacks):
    stack = dict(stacks["train"])
    stack["n"] = stack["n"].copy()
    stack["n"][2, 7, 7] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        e3_data.fit_scales(stack, 0.1)
    still = dict(stacks["train"], j=np.zeros_like(stacks["train"]["j"]))
    with pytest.raises(ValueError, match="positive finite"):
        e3_data.fit_scales(still, 0.1)


def test_the_scales_save_and_load(stacks, tmp_path):
    scales = e3_data.fit_scales(stacks["train"], 0.1)
    path = scales.save(tmp_path / "scales.json")
    assert e3_data.Scales.load(path) == scales
    assert json.loads(path.read_text(encoding="utf-8")) == scales.to_dict()
    with pytest.raises(FileExistsError):
        scales.save(path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        scales.s_n = 1.0


@pytest.mark.parametrize("edit", [
    lambda d: d.pop("sigma_v"), lambda d: d.update(note="x"), lambda d: d.update(s_n=-1.0),
    lambda d: d.update(s_j=0.0), lambda d: d.update(sigma_n=1), lambda d: d.update(version="v0"),
    lambda d: d.update(index_digest="abc"), lambda d: d.update(run_id="Run 1"),
    lambda d: d.update(h=0.0), lambda d: d.update(n_trajectories=0)])
def test_scales_that_are_not_a_record_are_refused(stacks, tmp_path, edit):
    document = e3_data.fit_scales(stacks["train"], 0.1).to_dict()
    edit(document)
    path = tmp_path / "scales.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        e3_data.Scales.load(path)


# ---- switches and phases

PHASE_LETTERS = {"q": "quiet", "o": "onset", "s": "switch", "f": "free"}


def drive_by_hand(drive: str, n_intervals: int = 10, A: int = 3, J: int = 7) -> np.ndarray:
    """The drive table of the brief on four sites, with V, G_R and G_L made up."""
    V, right, left = np.array([-2.0, -1.0, 1.0, 2.0]), np.array([0.0, 0.0, 0.1, 0.3]), np.array(
        [0.3, 0.1, 0.0, 0.0])
    u = np.zeros((n_intervals, 4))
    if drive == "C":
        u[:] = V
    elif drive == "P":
        u[A:J] = V
    elif drive == "L":
        u[:] = right
    elif drive == "D":
        u[A:J] = right
        u[J:] = right + left
    return u


@pytest.mark.parametrize("drive, switches, phases", [
    ("Z", "..........", "qqqqqqqqqq"),
    ("C", "x.........", "offfffffff"),
    ("P", "...x...x..", "qqqofffsff"),
    ("L", "x.........", "offfffffff"),
    ("D", "...x...x..", "qqqofffsff"),
])
def test_switches_and_phases_by_hand(drive, switches, phases):
    u = drive_by_hand(drive)
    assert e3_data.switch_mask(u).tolist() == [c == "x" for c in switches]
    assert e3_data.phase(u).tolist() == [PHASE_LETTERS[c] for c in phases]
    assert tuple(np.flatnonzero(e3_data.switch_mask(u))) == e3_data.expected_switches(drive, 3, 7)


def test_a_drive_that_changes_every_interval_and_one_ulp_of_change():
    u = np.arange(1.0, 6.0)[:, None] * np.ones((1, 3))
    assert e3_data.phase(u).tolist() == ["onset", "switch", "switch", "switch", "switch"]
    u = drive_by_hand("C")
    u[5, 2] = np.nextafter(u[5, 2], np.inf)
    assert np.flatnonzero(e3_data.switch_mask(u)).tolist() == [0, 5, 6]


def test_phases_of_a_stack(stacks):
    stack = stacks["train"]
    labels = e3_data.phase(stack["u"])
    assert labels.shape == (15, 100)
    for i in range(15):
        assert labels[i].tolist() == e3_data.phase(stack["u"][i]).tolist()
        counts = {name: int((labels[i] == name).sum()) for name in e3_data.PHASES}
        A, drive = int(stack["A"][i]), stack["drive"][i]
        assert counts == {"Z": {"quiet": 100, "onset": 0, "switch": 0, "free": 0},
                          "C": {"quiet": 0, "onset": 1, "switch": 0, "free": 99},
                          "L": {"quiet": 0, "onset": 1, "switch": 0, "free": 99},
                          "P": {"quiet": A, "onset": 1, "switch": 1, "free": 98 - A},
                          "D": {"quiet": A, "onset": 1, "switch": 1, "free": 98 - A}}[drive]
    with pytest.raises(ValueError):
        e3_data.switch_mask(np.zeros(5))
