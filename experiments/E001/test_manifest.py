"""Tests of the deterministic manifest against section 5 of brief.md.

The archives are synthetic and live in pytest's temporary directory. Expected serialisations
are written out by hand.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import manifest
import schema
import synthetic

BRIEF_SHA256 = "0f" * 32
REVISION = "ab" * 20
GROUP = "g1:2.0@0.0~0.64"


def header() -> dict:
    return {
        "manifest_version": "lqm-e001-manifest-v1",
        "experiment": "E001",
        "run_id": "syn-001",
        "schema_version": "lqm-e001-v1",
        "brief_sha256": BRIEF_SHA256,
        "source_revision": REVISION,
        "solver": {"package": "iDEA-latest", "version": "1.1.0", "stencil": 3},
        "packages": {"numpy": "2.4.6", "python": "3.11.4"},
        "seeds": {"eigensolver": "unseeded: iDEA does not expose the start vector"},
        "units": "Hartree atomic units: bohr, a.u. of time, hartree, bohr⁻¹",
        "interaction": {"form": "1 / (1 + |x - y|)", "strength_ha_bohr": 1.0},
    }


def recipe(drive: str) -> dict:
    return {"wells_ha_bohr_bohr": [[2.0, 0.0, 0.64]], "n_points": 16, "dx_bohr": 0.2,
            "n_intervals": 12, "dt_au": 0.05, "drive": drive,
            "tilt_ha_per_bohr": 0.0 if drive == "Z" else 0.05, "pulse_intervals": [0, 4]}


def make_run(root: Path, run_id: str = "syn-001") -> tuple[Path, list[dict]]:
    """Write six synthetic archives and return the run directory with their manifest rows."""
    run = root / run_id
    (run / "trajectories").mkdir(parents=True)
    rows = []
    for sector in ("1e", "2e"):
        for drive in ("Z", "T+", "T-"):
            tilt = {"Z": 0.0, "T+": 0.05, "T-": -0.05}[drive]
            payload = synthetic.make_trajectory(sector, drive_id=drive, run_id=run_id,
                                                tilt_ha_per_bohr=tilt)
            trajectory_id = str(payload["trajectory_id"])
            path = run / "trajectories" / schema.archive_name(trajectory_id)
            np.savez(path, **payload)
            rows.append(manifest.trajectory_row(
                trajectory_id=trajectory_id, role="pilot", group=GROUP, recipe=recipe(drive),
                paired_z_id=None if drive == "Z" else f"X1.{sector}.syn.Z",
                file=manifest.file_record(path)))
    return run, rows


def test_required_header_keys_cover_section_5():
    # Recipe, grids, pulse indices, paired Z ID, group and file hashes are per row. The rest
    # of the list in section 5 has to be in the header.
    assert manifest.REQUIRED_HEADER_KEYS == (
        "manifest_version", "experiment", "run_id", "schema_version", "brief_sha256",
        "source_revision", "solver", "packages", "seeds", "units", "interaction")
    assert manifest.ROW_KEYS == (
        "trajectory_id", "system_id", "family_id", "sector", "variant", "drive_id", "role",
        "group", "paired_z_id", "recipe", "file", "sha256", "n_bytes")
    assert manifest.ROLES == ("calibration", "pilot", "resolution", "dataset")


def test_file_record_holds_name_hash_and_size_and_no_directory(tmp_path):
    path = tmp_path / "deep" / "X1.2e.syn.Z.npz"
    path.parent.mkdir()
    path.write_bytes(b"abc")
    # SHA-256 of "abc" is the standard test vector.
    assert manifest.file_record(path) == {
        "file": "X1.2e.syn.Z.npz", "n_bytes": 3,
        "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"}


def test_canonical_bytes_written_out_by_hand():
    row = manifest.trajectory_row(
        trajectory_id="S1.2e.nom.T+", role="pilot", group="g1:2.4@0.0~1.1",
        recipe={"wells": ((2.4, 0.0, 1.1),), "dt_au": 0.05, "m": 20},
        paired_z_id="S1.2e.nom.Z",
        file={"file": "S1.2e.nom.Tp.npz", "sha256": "11" * 32, "n_bytes": 2048})
    zero = manifest.trajectory_row(
        trajectory_id="S1.2e.nom.Z", role="pilot", group="g1:2.4@0.0~1.1", recipe={"m": 0},
        paired_z_id=None, file={"file": "S1.2e.nom.Z.npz", "sha256": "22" * 32, "n_bytes": 1024})
    expected = (
        '{"header":{'
        f'"brief_sha256":"{BRIEF_SHA256}","experiment":"E001",'
        '"interaction":{"form":"1 / (1 + |x - y|)","strength_ha_bohr":1.0},'
        '"manifest_version":"lqm-e001-manifest-v1",'
        '"packages":{"numpy":"2.4.6","python":"3.11.4"},'
        '"run_id":"syn-001","schema_version":"lqm-e001-v1",'
        '"seeds":{"eigensolver":"unseeded: iDEA does not expose the start vector"},'
        '"solver":{"package":"iDEA-latest","stencil":3,"version":"1.1.0"},'
        f'"source_revision":"{REVISION}",'
        '"units":"Hartree atomic units: bohr, a.u. of time, hartree, bohr⁻¹"},'
        '"trajectories":['
        '{"drive_id":"T+","family_id":"S1","file":"S1.2e.nom.Tp.npz","group":"g1:2.4@0.0~1.1",'
        '"n_bytes":2048,"paired_z_id":"S1.2e.nom.Z",'
        '"recipe":{"dt_au":0.05,"m":20,"wells":[[2.4,0.0,1.1]]},"role":"pilot","sector":"2e",'
        f'"sha256":"{"11" * 32}","system_id":"S1.2e.nom","trajectory_id":"S1.2e.nom.T+",'
        '"variant":"nom"},'
        '{"drive_id":"Z","family_id":"S1","file":"S1.2e.nom.Z.npz","group":"g1:2.4@0.0~1.1",'
        '"n_bytes":1024,"paired_z_id":null,"recipe":{"m":0},"role":"pilot","sector":"2e",'
        f'"sha256":"{"22" * 32}","system_id":"S1.2e.nom","trajectory_id":"S1.2e.nom.Z",'
        '"variant":"nom"}]}'
    ).encode("utf-8")
    built = manifest.build(header(), [zero, row])
    assert manifest.canonical_bytes(built) == expected
    assert manifest.sha256(built) == hashlib.sha256(expected).hexdigest()
    assert [entry["trajectory_id"] for entry in built["trajectories"]] == [
        "S1.2e.nom.T+", "S1.2e.nom.Z"]


def test_hash_does_not_depend_on_row_order_or_dict_order(tmp_path):
    _, rows = make_run(tmp_path)
    reference = manifest.sha256(manifest.build(header(), rows))

    reversed_header = dict(reversed(list(header().items())))
    reversed_header["solver"] = dict(reversed(list(reversed_header["solver"].items())))
    shuffled = [dict(reversed(list(row.items()))) for row in rows[::-1]]
    for row in shuffled:
        row["recipe"] = dict(reversed(list(row["recipe"].items())))
    assert list(shuffled[0]) != list(rows[-1])
    assert manifest.sha256(manifest.build(reversed_header, shuffled)) == reference
    # Tuples and lists are the same JSON array.
    with_tuples = [dict(row, recipe=dict(row["recipe"], pulse_intervals=(0, 4))) for row in rows]
    assert manifest.sha256(manifest.build(header(), with_tuples)) == reference


def test_same_files_in_another_directory_give_the_same_hash(tmp_path):
    # np.savez is deterministic, so the two runs hold the same bytes under different paths.
    run_a, rows_a = make_run(tmp_path / "a")
    run_b, rows_b = make_run(tmp_path / "b")
    built_a, built_b = manifest.build(header(), rows_a), manifest.build(header(), rows_b)
    assert manifest.sha256(built_a) == manifest.sha256(built_b)
    assert str(tmp_path).encode() not in manifest.canonical_bytes(built_a)
    assert manifest.verify(run_b, built_a) == []


def _change_row(index, **changes):
    def change(head, rows):
        rows[index] = dict(rows[index], **changes)
    return change


def _change_recipe(head, rows):
    rows[1] = dict(rows[1], recipe=dict(rows[1]["recipe"], tilt_ha_per_bohr=0.0500001))


def _change_group(head, rows):
    rows[:] = [dict(row, group="g1:another") for row in rows]


def _change_header(key, value):
    def change(head, rows):
        head[key] = value
    return change


CHANGES = {
    "file hash": _change_row(2, sha256="33" * 32),
    "file size": _change_row(2, n_bytes=1),
    "recipe value": _change_recipe,
    "group": _change_group,
    "role": _change_row(0, role="calibration"),
    "paired Z ID": _change_row(1, paired_z_id=None),
    "brief hash": _change_header("brief_sha256", "0e" * 32),
    "source revision": _change_header("source_revision", "ac" * 20),
    "package version": _change_header("packages", {"numpy": "2.4.7", "python": "3.11.4"}),
    "seed": _change_header("seeds", {"split": 20261214}),
    "extra header key": _change_header("precision", "float64 and complex128"),
}


@pytest.mark.parametrize("what", CHANGES)
def test_hash_changes_with_any_content(tmp_path, what):
    _, rows = make_run(tmp_path)
    head = header()
    reference = manifest.sha256(manifest.build(head, rows))
    CHANGES[what](head, rows)
    assert manifest.sha256(manifest.build(head, rows)) != reference


@pytest.mark.parametrize("key, value", [
    ("started_utc", "2026-12-14T03:00:00+00:00"),
    ("note", "generated 2026-12-14T03:00:00Z on the pilot branch"),
    ("note", "generated 2026-12-14 03:00 UTC"),
    ("stamp", "20261214T030000Z"),
    ("interpreter", "/usr/local/venv/bin/python"),
    ("command", "python run.py"),
    ("note", "python experiments/E001/run.py --run-dir=/data/runs/E001/cal-001"),
    ("note", "~/projects/lqm"),
    ("note", "C:\\Users\\someone\\lqm"),
    ("hostname", "holly"),
    ("platform", "Linux"),
    ("timings_s", {"ground_state": 1.5}),
    ("wall_s", 12.0),
    ("solver", {"package": "iDEA-latest", "version": "1.1.0", "elapsed": 3.0}),
    ("seeds", {"eigensolver": "unseeded", "drawn": ["2026-12-14T03:00:00"]}),
])
def test_header_rejects_timestamps_paths_hosts_and_timings(key, value):
    assert manifest.build(header(), [])["header"]["run_id"] == "syn-001"
    with pytest.raises(ValueError):
        manifest.build(header() | {key: value}, [])


@pytest.mark.parametrize("value", [
    "Ha/bohr", "1 / (1 + |x - y|)", "1/(1+|x-y|)", "https://github.com/iDEA-org/iDEA",
    "g1:2.1@-1.6~1.0|1.8@1.6~1.1", "-F x (P[k] - Q[k])", "Revision 1"])
def test_header_accepts_text_that_only_resembles_a_path_or_a_time(value):
    assert manifest.build(header() | {"note": value}, [])["header"]["note"] == value


def test_package_names_are_not_screened_as_field_names():
    # "date" and "host" are refused as field names. As package names they are data.
    packages = {"numpy": "2.4.6", "python-dateutil": "2.9.0", "date-utils": "1.0", "host": "0.1"}
    assert manifest.build(header() | {"packages": packages}, [])["header"]["packages"] == packages
    with pytest.raises(ValueError):
        manifest.build(header() | {"versions": {"date-utils": "1.0"}}, [])
    # A path stays a path wherever it is, as a value or as a key.
    with pytest.raises(ValueError):
        manifest.build(header() | {"packages": {"numpy": "/opt/site-packages/numpy"}}, [])
    with pytest.raises(ValueError):
        manifest.build(header() | {"sources": {"/opt/recipes/s1.json": "used"}}, [])


def test_upper_case_ids_that_key_a_dict_are_not_field_names():
    # UTC and HOST are valid family IDs, and a dict of quarantined cases may be keyed by them.
    quarantined = {"UTC.2e.nom.Z": ["gap below 1e-4 Ha"], "HOST": ["unresolved ordering"]}
    built = manifest.build(header() | {"quarantined": quarantined}, [])
    assert built["header"]["quarantined"] == quarantined
    with pytest.raises(ValueError):
        manifest.build(header() | {"quarantined": {"host": ["unresolved ordering"]}}, [])


@pytest.mark.parametrize("bad", ["/scratch/recipes/s1.json", "2026-12-14T03:00:00Z"])
def test_recipe_rejects_a_path_or_a_timestamp(bad):
    with pytest.raises(ValueError):
        manifest.trajectory_row(
            trajectory_id="S1.2e.nom.Z", role="pilot", group=GROUP, recipe={"source": bad},
            paired_z_id=None,
            file={"file": "S1.2e.nom.Z.npz", "sha256": "11" * 32, "n_bytes": 8})


@pytest.mark.parametrize("key", manifest.REQUIRED_HEADER_KEYS)
def test_every_required_header_key_is_required(key):
    incomplete = header()
    del incomplete[key]
    with pytest.raises(ValueError, match="lacks the required keys"):
        manifest.build(incomplete, [])
    with pytest.raises(ValueError):
        manifest.build(header() | {key: ""}, [])


@pytest.mark.parametrize("key, value", [
    ("manifest_version", "lqm-e001-manifest-v0"), ("experiment", "E000"),
    ("schema_version", "lqm-e001-v0"), ("run_id", "Run 1"), ("brief_sha256", "0f" * 31),
    ("brief_sha256", "0F" * 32), ("source_revision", "6e5c9d7"), ("packages", "numpy 2.4.6")])
def test_header_values_are_checked(key, value):
    with pytest.raises(ValueError):
        manifest.build(header() | {key: value}, [])


def good_row(**changes) -> dict:
    arguments = dict(
        trajectory_id="S1.2e.nom.T+", role="pilot", group=GROUP, recipe={"m": 20},
        paired_z_id=None, file={"file": "S1.2e.nom.Tp.npz", "sha256": "11" * 32, "n_bytes": 8})
    return manifest.trajectory_row(**(arguments | changes))


@pytest.mark.parametrize("changes", [
    {"recipe": {"tilt": float("nan")}},
    {"recipe": {"tilt": float("inf")}},
    {"recipe": {"wells": [[2.4, float("-inf"), 1.1]]}},
])
def test_non_finite_numbers_are_rejected(changes):
    assert good_row()["recipe"] == {"m": 20}
    with pytest.raises(ValueError, match="non-finite"):
        good_row(**changes)
    with pytest.raises(ValueError, match="non-finite"):
        manifest.build(header() | {"note": changes["recipe"]}, [])


@pytest.mark.parametrize("changes", [
    {"recipe": {"x": np.arange(3.0)}},
    {"recipe": {"m": np.int64(20)}},
    {"recipe": {1: "integer key"}},
    {"recipe": {"when": object()}},
])
def test_values_that_are_not_json_data_are_rejected(changes):
    with pytest.raises(TypeError):
        good_row(**changes)


@pytest.mark.parametrize("changes", [
    {"trajectory_id": "s1.2e.nom.T+"},
    {"role": "production"},
    {"group": ""},
    {"recipe": {}},
    {"file": {"file": "S1.2e.nom.Tm.npz", "sha256": "11" * 32, "n_bytes": 8}},
    {"file": {"file": "/somewhere/S1.2e.nom.Tp.npz", "sha256": "11" * 32, "n_bytes": 8}},
    {"file": {"file": "S1.2e.nom.Tp.npz", "sha256": "11" * 31, "n_bytes": 8}},
    {"file": {"file": "S1.2e.nom.Tp.npz", "sha256": "11" * 32, "n_bytes": 0}},
    {"file": {"file": "S1.2e.nom.Tp.npz", "sha256": "11" * 32, "n_bytes": 8, "path": "x"}},
    {"paired_z_id": "S1.1e.nom.Z"},      # another sector
    {"paired_z_id": "S2.2e.nom.Z"},      # another family
    {"paired_z_id": "S1.2e.wide.Z"},     # another grid
    {"paired_z_id": "S1.2e.nom.T-"},     # not a zero drive
])
def test_malformed_rows_are_rejected(changes):
    with pytest.raises(ValueError):
        good_row(**changes)


def test_a_zero_drive_row_cannot_pair_with_itself():
    with pytest.raises(ValueError):
        good_row(trajectory_id="S1.2e.nom.Z", paired_z_id="S1.2e.nom.Z",
                 file={"file": "S1.2e.nom.Z.npz", "sha256": "11" * 32, "n_bytes": 8})


def test_build_rejects_duplicates_and_dangling_references(tmp_path):
    _, rows = make_run(tmp_path)
    assert len(manifest.build(header(), rows)["trajectories"]) == 6
    with pytest.raises(ValueError, match="more than once"):
        manifest.build(header(), rows + rows[:1])
    with pytest.raises(ValueError, match="share a sha256"):
        manifest.build(header(), rows[:1] + [dict(rows[1], sha256=rows[0]["sha256"])] + rows[2:])
    # A driven row whose zero-drive partner is not in the manifest.
    with pytest.raises(ValueError, match="not in the manifest"):
        manifest.build(header(), rows[1:])
    # One family with two group keys.
    with pytest.raises(ValueError, match="two group keys"):
        manifest.build(header(), rows[:5] + [dict(rows[5], group="g1:other")])
    # A row edited by hand so that a derived column disagrees with its trajectory ID.
    with pytest.raises(ValueError):
        manifest.build(header(), rows[:5] + [dict(rows[5], sector="1e")])
    with pytest.raises(ValueError):
        manifest.build(header(), rows[:5] + [{key: rows[5][key] for key in list(rows[5])[:-1]}])


def test_canonical_bytes_refuses_a_manifest_that_build_did_not_make(tmp_path):
    _, rows = make_run(tmp_path)
    built = manifest.build(header(), rows)
    unsorted = {"header": built["header"], "trajectories": built["trajectories"][::-1]}
    with pytest.raises(ValueError, match="sorted"):
        manifest.canonical_bytes(unsorted)
    with pytest.raises(ValueError):
        manifest.sha256({"header": built["header"]})


def test_write_creates_once_and_load_returns_the_same_manifest(tmp_path):
    _, rows = make_run(tmp_path)
    built = manifest.build(header(), rows)
    path = tmp_path / "manifest.json"
    digest = manifest.write(path, built)
    assert digest == manifest.sha256(built)
    # The file is the canonical serialisation, so hashing the file gives the manifest hash.
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert manifest.load(path) == built
    assert json.loads(path.read_text(encoding="utf-8"))["header"]["units"].endswith("bohr⁻¹")

    other = manifest.build(header() | {"seeds": {"split": 20261214}}, rows)
    with pytest.raises(FileExistsError):
        manifest.write(path, other)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest


def test_load_rejects_an_edited_or_non_finite_file(tmp_path):
    _, rows = make_run(tmp_path)
    built = manifest.build(header(), rows)
    text = manifest.canonical_bytes(built).decode("utf-8")
    for name, edited in {
        "nan.json": text.replace('"tilt_ha_per_bohr":0.05', '"tilt_ha_per_bohr":NaN', 1),
        "stamped.json": text.replace('"experiment":"E001"',
                                     '"experiment":"E001","started_utc":"2026-12-14T03:00:00Z"'),
        "role.json": text.replace('"role":"pilot"', '"role":"benchmark"', 1),
    }.items():
        assert edited != text
        (tmp_path / name).write_text(edited, encoding="utf-8")
        with pytest.raises(ValueError):
            manifest.load(tmp_path / name)


def test_verify_passes_on_the_run_it_describes(tmp_path):
    run, rows = make_run(tmp_path)
    assert manifest.verify(run, manifest.build(header(), rows)) == []


def test_verify_catches_a_modified_file(tmp_path):
    run, rows = make_run(tmp_path)
    built = manifest.build(header(), rows)
    path = run / "trajectories" / "X1.2e.syn.Tp.npz"
    payload = synthetic.make_trajectory("2e", drive_id="T+", run_id="syn-001")
    payload["n"] = payload["n"] * (1 + 1e-12)  # still a valid archive of the same size
    path.unlink()
    np.savez(path, **payload)
    problems = manifest.verify(run, built)
    assert len(problems) == 1 and "X1.2e.syn.Tp.npz: SHA-256" in problems[0]


def test_verify_catches_a_truncated_file(tmp_path):
    run, rows = make_run(tmp_path)
    path = run / "trajectories" / "X1.1e.syn.Z.npz"
    path.write_bytes(path.read_bytes()[:-100])
    problems = manifest.verify(run, manifest.build(header(), rows))
    assert any("bytes, manifest says" in problem for problem in problems)
    assert any("SHA-256" in problem for problem in problems)


def test_verify_catches_a_missing_file(tmp_path):
    run, rows = make_run(tmp_path)
    (run / "trajectories" / "X1.1e.syn.Tm.npz").unlink()
    assert manifest.verify(run, manifest.build(header(), rows)) == [
        "trajectories/X1.1e.syn.Tm.npz: listed in the manifest and missing"]


def test_verify_catches_an_unlisted_file(tmp_path):
    run, rows = make_run(tmp_path)
    built = manifest.build(header(), rows)
    extra = synthetic.make_trajectory("2e", drive_id="L", run_id="syn-001")
    np.savez(run / "trajectories" / "X1.2e.syn.L.npz", **extra)
    (run / "trajectories" / "notes.txt").write_text("stray\n", encoding="utf-8")
    assert manifest.verify(run, built) == [
        "trajectories/X1.2e.syn.L.npz: not listed in the manifest",
        "trajectories/notes.txt: not listed in the manifest"]


def test_verify_catches_an_archive_that_fails_the_audit_even_when_its_hash_is_listed(tmp_path):
    run, rows = make_run(tmp_path)
    path = run / "trajectories" / "X1.2e.syn.Tm.npz"
    payload = synthetic.make_trajectory("2e", drive_id="T-", run_id="syn-001")
    payload["extra"] = np.zeros(3)
    path.unlink()
    np.savez(path, **payload)
    relisted = [manifest.trajectory_row(
        trajectory_id=row["trajectory_id"], role=row["role"], group=row["group"],
        recipe=row["recipe"], paired_z_id=row["paired_z_id"],
        file=manifest.file_record(run / "trajectories" / row["file"])) for row in rows]
    problems = manifest.verify(run, manifest.build(header(), relisted))
    assert problems == [
        "trajectories/X1.2e.syn.Tm.npz: unexpected key 'extra' (float64, shape (3,))"]


def test_verify_catches_archives_of_another_run(tmp_path):
    run, rows = make_run(tmp_path, run_id="syn-002")
    problems = manifest.verify(run, manifest.build(header(), rows))
    assert len(problems) == 6 and all("run ID 'syn-002'" in problem for problem in problems)


def test_verify_reports_an_invalid_manifest_instead_of_raising(tmp_path):
    run, _ = make_run(tmp_path)
    assert manifest.verify(run, {"header": {}, "trajectories": []})[0].startswith(
        "manifest is not valid")
