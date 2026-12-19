"""Tests of the Dataset v2 index, on the synthetic runs of conftest.py.

Every refusal is paired with the fault it must catch. The tests of the builder use the open
run, whose test archives are readable, because building the index is the one step that hashes
them. No test parses a test archive.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile

import numpy as np
import pytest

import v1_sampling
import v2_index

pytestmark = pytest.mark.filterwarnings("error")


def drive_rows_of(run) -> tuple[str, list[list[str]]]:
    lines = run.tables["drive_table"].read_text(encoding="utf-8").splitlines()
    return lines[0], [line.split(",") for line in lines[1:]]


def write_drive_rows(run, header: str, rows: list[list[str]]) -> None:
    run.tables["drive_table"].write_text("\n".join([header] + [",".join(row) for row in rows])
                                         + "\n", encoding="utf-8")


# ---- the pinned table

def test_the_pinned_family_table_is_that_of_the_brief():
    """The committed table carries the brief's SHA-256 and 168, 36 and 36 families."""
    content = v2_index.FAMILY_TABLE.read_bytes()
    assert hashlib.sha256(content).hexdigest() == v2_index.FAMILY_TABLE_SHA256
    assert v2_index.FAMILY_TABLE_SHA256 == (
        "2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d")
    _, split_of = v1_sampling.read_table(v2_index.FAMILY_TABLE)
    assert [sum(value == split for value in split_of.values()) for split in v2_index.SPLITS] == [
        168, 36, 36]


def test_the_official_paths_and_the_known_variant():
    assert v2_index.FAMILY_TABLE.parts[-2:] == ("E001", "v1_families.csv")
    assert v2_index.DRIVE_TABLE.parts[-2:] == ("E003", "v2_drives.csv")
    assert v2_index.INDEX_PATH.parts[-3:] == ("E003", "dataset-v2", "index.json")
    assert v2_index.VARIANTS == {"v2h100": (0.1, 100)}
    assert v2_index.DRIVES == ("Z", "C", "P", "L", "D")


# ---- what the index holds

def test_every_trajectory_is_listed_with_the_parameters_of_its_tables(open_run, synth):
    index = open_run.index()
    entries = index["trajectories"]
    expected_ids = sorted(synth.trajectory_id(family, drive)
                          for family in synth.FAMILIES for drive in synth.DRIVES)
    assert [entry["trajectory_id"] for entry in entries] == expected_ids
    family_of = {family.family_id: family for family in synth.FAMILIES}
    for entry in entries:
        family = family_of[entry["family_id"]]
        assert set(entry) == set(v2_index.ENTRY_KEYS)
        assert entry["trajectory_id"] == f"{family.family_id}.1e.v2h100.{entry['drive_id']}"
        assert (entry["class"], entry["split"]) == (family.cls, family.split)
        assert (entry["s"], entry["A"], entry["J"]) == (family.s, family.A, family.J)
        assert entry["file"] == f"trajectories/{entry['trajectory_id']}.npz"


def test_by_hand_one_entry(open_run):
    entry = next(entry for entry in open_run.index()["trajectories"]
                 if entry["trajectory_id"] == "TD01.1e.v2h100.P")
    path = open_run.run_dir / "trajectories" / "TD01.1e.v2h100.P.npz"
    assert {key: entry[key] for key in ("family_id", "class", "split", "drive_id", "s", "A", "J",
                                        "file")} == {
        "family_id": "TD01", "class": "symmetric", "split": "train", "drive_id": "P", "s": -1,
        "A": 30, "J": 80, "file": "trajectories/TD01.1e.v2h100.P.npz"}
    assert entry["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert entry["n_bytes"] == path.stat().st_size


def test_the_header(open_run, synth):
    index = open_run.index()
    header = index["header"]
    assert header["run_id"] == synth.RUN_ID
    assert (header["variant"], header["h"], header["n_intervals"], header["n_sites"]) == (
        "v2h100", 0.1, 100, 128)
    assert (header["sector"], header["schema_version"]) == ("1e", "lqm-e001-v1")
    assert header["drives"] == ["Z", "C", "P", "L", "D"]
    assert header["family_table"] == {"file": "v1_families.csv",
                                      "sha256": synth.sha256_file(open_run.tables["family_table"])}
    assert header["drive_table"] == {"file": "v2_drives.csv",
                                     "sha256": synth.sha256_file(open_run.tables["drive_table"])}
    assert header["counts"] == {
        "families": {"train": 3, "validation": 2, "test": 2},
        "trajectories": {"train": 15, "validation": 10, "test": 10},
        "bytes": sum(path.stat().st_size for path in (open_run.run_dir / "trajectories").iterdir())}
    assert header["digest"] == v2_index.digest(index)


def test_the_digest_is_the_canonical_json_without_itself(open_run):
    index = open_run.index()
    body = json.loads(json.dumps(index))
    del body["header"]["digest"]
    by_hand = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                        ensure_ascii=False).encode("utf-8")).hexdigest()
    assert index["header"]["digest"] == by_hand
    # Layout does not matter: the indented file and the compact text have one digest.
    assert v2_index.digest(json.loads(json.dumps(index))) == by_hand
    assert open_run.index_path.read_text(encoding="utf-8") == v2_index.text(index)


def test_building_twice_gives_the_same_index(open_run):
    first, second = open_run.build(), open_run.build()
    assert v2_index.text(first) == v2_index.text(second) == open_run.index_path.read_text(
        encoding="utf-8")


@pytest.mark.parametrize("tid", ["TS01.1e.v2h100.C", "XD01.1e.v2h100.L"])
def test_one_byte_of_an_archive_changes_its_hash_and_the_digest(open_copy, tid):
    """A training archive and a test archive alike: the index hashes the bytes of both."""
    before = open_copy.build()
    path = open_copy.archive(tid)
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 0x01
    path.write_bytes(bytes(content))
    after = open_copy.build()
    changed = [b["trajectory_id"] for a, b in zip(before["trajectories"], after["trajectories"])
               if a != b]
    assert changed == [tid]
    assert after["header"]["counts"]["bytes"] == before["header"]["counts"]["bytes"]
    assert after["header"]["digest"] != before["header"]["digest"]


def test_building_parses_no_archive(open_copy, monkeypatch, opened):
    """Test archives of garbage bytes are indexed, and no archive reader is ever called."""
    garbage = {}
    for path in open_copy.test_archives():
        garbage[path.name] = b"not an archive: " + path.name.encode()
        path.write_bytes(garbage[path.name])

    def refuse(*args, **kwargs):
        raise AssertionError("an archive was parsed")

    monkeypatch.setattr(np, "load", refuse)
    monkeypatch.setattr(zipfile, "ZipFile", refuse)
    opened.clear()  # the garbage was written above: count only what the build opens
    index = open_copy.build()
    for entry in index["trajectories"]:
        name = entry["file"].split("/")[1]
        if name in garbage:
            assert entry["sha256"] == hashlib.sha256(garbage[name]).hexdigest()
    archives = [path for path in opened if path.endswith(".npz")]
    assert sorted(os.path.basename(path) for path in archives) == sorted(
        entry["file"].split("/")[1] for entry in index["trajectories"])


# ---- refusals of the run directory and the tables

def test_a_missing_archive_is_refused(open_copy):
    open_copy.archive("VS01.1e.v2h100.D").unlink()
    with pytest.raises(v2_index.IndexRefused, match="lacks 1 archives"):
        open_copy.build()


def test_an_unexpected_file_is_refused(open_copy):
    (open_copy.run_dir / "trajectories" / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(v2_index.IndexRefused, match="1 unexpected files"):
        open_copy.build()


def test_an_archive_of_another_variant_is_refused(open_copy):
    path = open_copy.archive("VS01.1e.v2h100.D")
    path.rename(path.with_name("VS01.1e.v2h050.D.npz"))
    with pytest.raises(v2_index.IndexRefused, match="lacks 1 archives"):
        open_copy.build()


def test_a_directory_without_a_record_is_refused(open_copy):
    (open_copy.run_dir / "record.json").unlink()
    with pytest.raises(v2_index.IndexRefused, match="not a run directory"):
        open_copy.build()


def test_a_directory_whose_name_is_not_a_run_id_is_refused(open_copy):
    renamed = open_copy.run_dir.rename(open_copy.run_dir.with_name("Not_A_Run"))
    with pytest.raises(v2_index.IndexRefused, match="not a run ID"):
        v2_index.build(renamed, **open_copy.tables)


def test_an_unknown_variant_is_refused(open_copy):
    with pytest.raises(v2_index.IndexRefused, match="Unknown variant"):
        v2_index.build(open_copy.run_dir, variant="v2h050", **open_copy.tables)


def test_a_family_table_that_is_not_the_pinned_one_is_refused(open_copy):
    tables = dict(open_copy.tables, family_table_sha256="0" * 64)
    with pytest.raises(v2_index.IndexRefused, match="pinned"):
        v2_index.build(open_copy.run_dir, **tables)


def test_a_family_moved_to_another_split_in_the_family_table_is_refused(open_copy, synth):
    """Changing the table breaks its pin. Re-pinned, it disagrees with the drive table."""
    path = open_copy.tables["family_table"]
    path.write_text(path.read_text(encoding="utf-8").replace(",test\n", ",train\n", 1),
                    encoding="utf-8")
    with pytest.raises(v2_index.IndexRefused, match="pinned"):
        open_copy.build()
    tables = dict(open_copy.tables, family_table_sha256=synth.sha256_file(path))
    with pytest.raises(v2_index.IndexRefused, match="the drive table says"):
        v2_index.build(open_copy.run_dir, **tables)


def _set(row: int, column: str, value: str):
    def edit(rows):
        rows[row][v2_index.DRIVE_COLUMNS.index(column)] = value
        return rows
    return edit


DRIVE_TABLE_FAULTS = {
    "header": (None, "the first line must be"),
    "A not an integer": (_set(0, "A", "4.0"), "must be integers"),
    "s not a sign": (_set(1, "s", "2"), "not \\+1 or -1"),
    "unknown split": (_set(2, "split", "dev"), "is not one of"),
    "family twice": (_set(1, "id", "TS01"), "listed twice"),
    "ordinals with a gap": (_set(6, "ordinal", "9"), "ordinals are not"),
    "missing family": (lambda rows: rows[:-1], "differ on 1 families"),
    "another class": (_set(0, "class", "symmetric"), "the drive table says"),
    "another split": (_set(3, "split", "train"), "the drive table says"),
    "A not before J": (_set(0, "A", "40"), "0 < A < J < 100"),
    "J at the end": (_set(0, "J", "100"), "0 < A < J < 100"),
    "A at zero": (_set(0, "A", "0"), "0 < A < J < 100"),
    "short line": (lambda rows: [rows[0][:-1]] + rows[1:], "cells, expected 12"),
}


@pytest.mark.parametrize("fault", sorted(DRIVE_TABLE_FAULTS))
def test_a_faulty_drive_table_is_refused(open_copy, fault):
    edit, message = DRIVE_TABLE_FAULTS[fault]
    header, rows = drive_rows_of(open_copy)
    if edit is None:
        header = header.replace("slope_ha_per_bohr", "slope")
    else:
        rows = edit(rows)
    write_drive_rows(open_copy, header, rows)
    with pytest.raises(v2_index.IndexRefused, match=message):
        open_copy.build()


def test_the_drive_table_as_written_parses(open_run, synth):
    rows = v2_index.read_drive_table(open_run.tables["drive_table"])
    assert list(rows) == [family.family_id for family in synth.FAMILIES]
    assert rows["VA01"] == v2_index.DriveRow(4, "VA01", "asymmetric", "validation", 1, 20, 44)


# ---- writing

def test_an_index_is_never_replaced(open_run, tmp_path):
    index = open_run.build()
    path = v2_index.write(index, tmp_path / "dataset-v2" / "index.json")
    text = path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        v2_index.write(dict(index, header={**index["header"], "run_id": "other"}), path)
    assert path.read_text(encoding="utf-8") == text


def test_the_command_writes_the_index(open_copy, tmp_path, monkeypatch, capsys):
    built = v2_index.build
    monkeypatch.setattr(v2_index, "build", lambda run_dir, variant: built(
        run_dir, variant=variant, **open_copy.tables))
    out = tmp_path / "index.json"
    assert v2_index.main([str(open_copy.run_dir), "--out", str(out)]) == 0
    index = json.loads(out.read_text(encoding="utf-8"))
    assert index == open_copy.index()
    assert index["header"]["digest"] in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        v2_index.main([str(open_copy.run_dir), "--out", str(out)])


# ---- checking an index against its tables

def test_check_accepts_the_built_index(open_run):
    v2_index.check(open_run.index(), **open_run.tables)


def _entry(tid: str, key: str, value):
    def edit(index):
        for entry in index["trajectories"]:
            if entry["trajectory_id"] == tid:
                entry[key] = value
    return edit


def _header(key: str, value):
    def edit(index):
        index["header"][key] = value
    return edit


FORGERIES = {
    "a test family moved to validation": (_entry("XS01.1e.v2h100.C", "split", "validation"),
                                          "not what the tables give"),
    "a class changed": (_entry("TS01.1e.v2h100.Z", "class", "symmetric"),
                        "not what the tables give"),
    "a switch index changed": (_entry("TS01.1e.v2h100.P", "A", 5), "not what the tables give"),
    "a sign changed": (_entry("TS01.1e.v2h100.C", "s", -1), "not what the tables give"),
    "a file renamed": (_entry("TS01.1e.v2h100.C", "file", "trajectories/TS01.1e.v2h100.L.npz"),
                       "not what the tables give"),
    "a malformed hash": (_entry("TS01.1e.v2h100.C", "sha256", "abc"), "no SHA-256"),
    "a size of zero": (_entry("TS01.1e.v2h100.C", "n_bytes", 0), "no size"),
    "a size that is a boolean": (_entry("TS01.1e.v2h100.C", "n_bytes", True), "no size"),
    "an extra key": (_entry("TS01.1e.v2h100.C", "note", "x"), "exactly the keys"),
    "an entry dropped": (lambda index: index["trajectories"].pop(3), "lists 34 trajectories"),
    "two entries swapped": (lambda index: index["trajectories"].insert(
        0, index["trajectories"].pop(1)), "not what the tables give"),
    "another h": (_header("h", 0.05), "header differs"),
    "another K": (_header("n_intervals", 200), "header differs"),
    "another drive table": (lambda index: index["header"]["drive_table"].update(sha256="0" * 64),
                            "header differs"),
    "a family count changed": (lambda index: index["header"]["counts"]["families"].update(
        test=1), "header differs"),
    "a byte count changed": (lambda index: index["header"]["counts"].update(bytes=1),
                             "counts 1 bytes"),
    "a malformed run ID": (_header("run_id", "Run 1"), "not a run ID"),
    "an unknown variant": (_header("variant", "v2h050"), "Unknown variant"),
}


@pytest.mark.parametrize("forgery", sorted(FORGERIES))
def test_a_forged_index_with_a_matching_digest_is_refused(run_copy, synth, forgery):
    edit, message = FORGERIES[forgery]
    synth.edit_index(run_copy, edit)
    with pytest.raises(v2_index.IndexRefused, match=message):
        v2_index.check(v2_index.read(run_copy.index_path), **run_copy.tables)


def test_an_edit_without_a_new_digest_is_refused(run_copy, synth):
    synth.edit_index(run_copy, _entry("XS01.1e.v2h100.C", "split", "validation"), redigest=False)
    with pytest.raises(v2_index.IndexRefused, match="digest"):
        v2_index.check(v2_index.read(run_copy.index_path), **run_copy.tables)


@pytest.mark.parametrize("content", ['{"header": {"h": NaN}, "trajectories": []}', "[1, 2"])
def test_reading_refuses_what_is_not_a_json_index(tmp_path, content):
    path = tmp_path / "index.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(v2_index.IndexRefused):
        v2_index.read(path)


def test_check_refuses_what_is_not_an_index(open_run):
    for value in ([], {"header": {}}, {"header": [], "trajectories": []},
                  {"header": {}, "trajectories": [], "extra": 1}):
        with pytest.raises(v2_index.IndexRefused):
            v2_index.check(value, **open_run.tables)
