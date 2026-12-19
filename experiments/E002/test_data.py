"""Tests of the E002b data layer, on synthetic data. One slow test reads the stored run.

Each rule comes with a planted fault that the same check has to catch: a tampered document,
a one-fault copy of a function, or an archive made wrong on purpose.
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

import data
import sampler
import schema
import v1_sampling
import windows

TEST_FAMILY = "TST1"
TEST_ID = "TST1.1e.g408.T+"


def opened_test_archives(opened: list[str]) -> list[str]:
    return [path for path in opened if TEST_FAMILY in path.rsplit("/", 1)[-1]]


# ---- the pins and the source

def test_the_official_pins_are_those_of_the_task():
    assert data.OFFICIAL == data.Pins(
        run_id="v1-1e-001", source_revision="de9818b",
        table_sha256="2ec30b4c87cfa7836a54047ad8996c96b9ecdc9d12a5ed20087b42df7c8b8a8d",
        index_sha256="3b2bb55bf6df16cacccca651de80d554a49f91107da14af34c3b2b0e68d76912",
        manifest_sha256="6e10ace8434c21759964e844ee48ca7b6e6f85da4b49110a4f32f1eaf5bf4973",
        families=(("train", 168), ("validation", 36), ("test", 36)), sector="1e", variant="g408")
    assert data.ALLOWED == data.Source.allowed == ("train", "validation")
    assert data.CROP == slice(140, 268) and data.LINK_CROP == slice(140, 267)


def test_the_committed_table_and_index_carry_the_pinned_hashes(synth):
    """The two tracked documents, hashed here without the run. Neither is an archive."""
    table = (synth.E001 / "v1_families.csv").read_bytes()
    index = (synth.E001 / "report-v1-1e" / "index.json").read_bytes()
    assert hashlib.sha256(table).hexdigest() == data.OFFICIAL.table_sha256
    assert hashlib.sha256(index).hexdigest() == data.OFFICIAL.index_sha256


def test_verify_source_passes_and_counts(base_run, opened):
    record = data.verify_source(*base_run.paths, pins=base_run.pins)
    assert record["ok"] is True
    assert record["families"] == {"train": 2, "validation": 1, "test": 1}
    assert record["trajectories"] == {"train": 14, "validation": 7, "test": 7}
    assert record["archives_hashed"] == {"train": 14, "validation": 7, "test": 0}
    assert record["test_archives_opened"] == 0 and record["sealed"] == ["test"]
    assert record["bytes_hashed"] == sum(
        (base_run.run_dir / "trajectories" / schema.archive_name(trajectory_id)).stat().st_size
        for trajectory_id in base_run.full)
    json.dumps(record, allow_nan=False)
    assert len([path for path in opened if path.endswith(".npz")]) == 21
    assert opened_test_archives(opened) == []


def test_verify_source_without_hashing_opens_no_archive(base_run, opened):
    record = data.verify_source(*base_run.paths, hash_archives=False, pins=base_run.pins)
    assert record["archives_hashed"] == {"train": 0, "validation": 0, "test": 0}
    assert [path for path in opened if path.endswith(".npz")] == []


def test_the_official_pins_refuse_the_synthetic_run(base_run):
    with pytest.raises(data.SourceError, match="family table"):
        data.verify_source(*base_run.paths)


def edit_json(path, change):
    document = json.loads(path.read_text(encoding="utf-8"))
    change(document)
    path.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")), encoding="utf-8")


@pytest.mark.parametrize("which", ["table", "index", "manifest"])
def test_a_document_that_changed_fails_its_pin(run_copy, which):
    path = {"table": run_copy.table_path, "index": run_copy.index_path,
            "manifest": run_copy.run_dir / "manifest.json"}[which]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(data.SourceError, match="SHA-256"):
        data.verify_source(*run_copy.paths, pins=run_copy.pins)
    with pytest.raises(data.SourceError, match="SHA-256"):
        data.Source(*run_copy.paths, pins=run_copy.pins)


def relabel(family_id, split):
    def change(document):
        for entry in document["trajectories"]:
            if entry["family_id"] == family_id:
                entry["split"] = split
        document["families"][family_id]["split"] = split
    return change


def test_a_leaked_test_family_in_the_index_is_refused(run_copy, synth, opened):
    """The index calls the test family training and the forger has re-pinned the index."""
    edit_json(run_copy.index_path, relabel(TEST_FAMILY, "train"))
    forged = synth.repin(run_copy)
    with pytest.raises(data.SourceError, match="the table puts family TST1 in 'test'"):
        data.verify_source(*forged.paths, pins=forged.pins)
    with pytest.raises(data.SourceError, match="the table puts"):
        data.Source(*forged.paths, pins=forged.pins)
    assert opened_test_archives(opened) == []


def test_a_leaked_test_family_in_the_table_fails_the_table_pin(run_copy, synth, opened):
    """Table and index both call the test family training. Only the pin of the table is left."""
    text = run_copy.table_path.read_text()
    assert text.count(",test\n") == 1
    run_copy.table_path.write_text(text.replace(",test\n", ",train\n"))
    edit_json(run_copy.index_path, relabel(TEST_FAMILY, "train"))
    table_sha256 = synth.sha256_file(run_copy.table_path)
    manifest_path = run_copy.run_dir / "manifest.json"
    edit_json(manifest_path, lambda document: document["header"].update(families_sha256=table_sha256))
    edit_json(run_copy.index_path, lambda document: (
        document.update(families_sha256=table_sha256),
        document["runs"][0].update(manifest_sha256=synth.sha256_file(manifest_path))))
    # with every pin brought up to date the forgery is a consistent source of its own
    forged = synth.repin(run_copy).pins
    assert data.Source(*run_copy.paths, pins=forged).split_of(TEST_FAMILY) == "train"
    # and the pin of the table, which a forger of the files cannot move, refuses it
    pins = forged._replace(table_sha256=run_copy.pins.table_sha256)
    with pytest.raises(data.SourceError, match="family table"):
        data.Source(*run_copy.paths, pins=pins)
    with pytest.raises(data.SourceError, match="family table"):
        data.verify_source(*run_copy.paths, pins=pins)
    assert opened_test_archives(opened) == []


def test_a_family_in_two_splits_is_refused(run_copy, synth):
    def change(document):
        entry = next(entry for entry in document["trajectories"]
                     if entry["trajectory_id"] == "VAL1.1e.g408.Z")
        entry["split"] = "train"
    edit_json(run_copy.index_path, change)
    forged = synth.repin(run_copy)
    with pytest.raises(data.SourceError, match="VAL1"):
        data.verify_source(*forged.paths, pins=forged.pins)


def test_a_family_with_six_drives_is_refused(run_copy, synth):
    name = "TRA2.1e.g408.W.npz"

    def drop(document):
        document["trajectories"] = [entry for entry in document["trajectories"]
                                    if entry["file"] != name]
    (run_copy.run_dir / "trajectories" / name).unlink()
    edit_json(run_copy.run_dir / "manifest.json", drop)
    edit_json(run_copy.index_path, drop)
    edit_json(run_copy.index_path, lambda document: document["runs"][0].update(
        manifest_sha256=synth.sha256_file(run_copy.run_dir / "manifest.json")))
    forged = synth.repin(run_copy)
    with pytest.raises(data.SourceError, match="Family TRA2 has the drives"):
        data.verify_source(*forged.paths, pins=forged.pins)


def test_other_family_counts_than_the_pinned_are_refused(base_run):
    pins = base_run.pins._replace(families=(("train", 1), ("validation", 2), ("test", 1)))
    with pytest.raises(data.SourceError, match="families, pinned"):
        data.verify_source(*base_run.paths, pins=pins)


def test_an_index_and_a_manifest_that_disagree_are_refused(run_copy, synth, opened):
    """The hash of a test archive differs between the two documents. No archive is opened."""
    def change(document):
        entry = next(entry for entry in document["trajectories"]
                     if entry["trajectory_id"] == TEST_ID)
        entry["sha256"] = "0" * 64
    edit_json(run_copy.index_path, change)
    forged = synth.repin(run_copy)
    with pytest.raises(data.SourceError, match="manifest and the index differ on 1 files"):
        data.verify_source(*forged.paths, pins=forged.pins)
    assert [path for path in opened if path.endswith(".npz")] == []


def test_a_file_the_index_does_not_list_is_refused(run_copy):
    (run_copy.run_dir / "trajectories" / "TST1.1e.g408.X.npz").write_bytes(b"extra")
    with pytest.raises(data.SourceError, match="directory and the index differ on 1 names"):
        data.verify_source(*run_copy.paths, pins=run_copy.pins)


def test_a_changed_archive_fails_its_hash(run_copy):
    path = run_copy.run_dir / "trajectories" / "TRA1.1e.g408.L.npz"
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 1
    path.unlink()
    path.write_bytes(bytes(content))
    data.verify_source(*run_copy.paths, hash_archives=False, pins=run_copy.pins)
    with pytest.raises(data.SourceError, match="TRA1.1e.g408.L.npz has SHA-256"):
        data.verify_source(*run_copy.paths, pins=run_copy.pins)
    source = data.Source(*run_copy.paths, pins=run_copy.pins)
    with pytest.raises(data.SourceError, match="has SHA-256"):
        source.load("TRA1.1e.g408.L")
    with pytest.raises(data.SourceError, match="has SHA-256"):
        source.stack("train")


def test_the_same_source_gives_the_same_record_and_stack(base_run, loaded):
    first = data.verify_source(*base_run.paths, pins=base_run.pins)
    assert data.verify_source(*base_run.paths, pins=base_run.pins) == first
    again = data.Source(*base_run.paths, pins=base_run.pins).stack("validation")
    for key, value in loaded["validation"].items():
        np.testing.assert_array_equal(again[key], value)


# ---- the seal

def test_the_test_split_is_sealed_before_any_file_is_opened(base_run, opened):
    source = data.Source(*base_run.paths, pins=base_run.pins)
    requests = [lambda: source.stack("test"), lambda: source.trajectory_ids("test"),
                lambda: source.family_ids("test"), lambda: source.family(TEST_FAMILY),
                lambda: source.load(TEST_ID), lambda: source.load(TEST_ID, check_sha256=False)]
    for request in requests:
        with pytest.raises(data.Sealed):
            request()
    assert source.split_of(TEST_FAMILY) == "test"
    assert [path for path in opened if path.endswith(".npz")] == []


def test_the_seal_is_what_keeps_the_garbage_out(base_run, opened):
    """The planted fault: a reader with the seal taken off opens a test archive and fails."""
    class Unsealed(data.Source):
        def _allowed_entry(self, trajectory_id):
            return self._documents.entries[trajectory_id]

    source = Unsealed(*base_run.paths, pins=base_run.pins)
    with pytest.raises(data.Sealed):  # the second guard, behind the one taken off
        source.load(TEST_ID)
    assert opened_test_archives(opened) == []
    path = base_run.run_dir / "trajectories" / schema.archive_name(TEST_ID)
    with pytest.raises(Exception):  # and the bytes themselves are no archive
        np.load(path, allow_pickle=False)
    assert len(opened_test_archives(opened)) == 1  # the hook sees an archive that is opened


def test_what_is_not_a_trajectory_id_is_refused(source):
    for request in ("TRA1.1e.g408.Z.npz", "../TST1.1e.g408.Z", "TRA1", "", None, 3):
        with pytest.raises(data.SourceError, match="not a trajectory ID"):
            source.load(request)
    with pytest.raises(data.SourceError, match="Unknown split"):
        source.stack("pilot")
    with pytest.raises(data.SourceError, match="not a family"):
        source.split_of("V1S001")


# ---- one trajectory and the crop

def test_a_trajectory_is_the_central_128_points_as_stored(source, base_run):
    for trajectory_id in ("TRA1.1e.g408.B+", "VAL1.1e.g408.L"):
        one, full = source.load(trajectory_id), base_run.full[trajectory_id]
        assert tuple(one) == data.TRAJECTORY_KEYS
        shapes = {"x": (128,), "v0": (128,), "n0": (128,), "y": (641, 128), "u": (640, 128),
                  "j_link": (641, 127), "t": (641,)}
        assert {key: one[key].shape for key in shapes} == shapes
        assert all(one[key].dtype == np.float64 for key in shapes)
        assert one["x"][0] == pytest.approx(-12.7, abs=1e-12)
        assert one["x"][-1] == pytest.approx(12.7, abs=1e-12)
        np.testing.assert_array_equal(one["x"], full["x"][140:268])
        np.testing.assert_array_equal(one["v0"], full["v0"][140:268])
        np.testing.assert_array_equal(one["u"], full["u"][:, 140:268])
        np.testing.assert_array_equal(one["n0"], full["n"][0, 140:268])
        np.testing.assert_array_equal(one["y"], full["n"][:, 140:268] - full["n"][0, 140:268])
        # the links inside the crop join points 140 ... 267: columns 140 ... 266
        np.testing.assert_array_equal(one["j_link"], full["j_link"][:, 140:267])
        np.testing.assert_array_equal(one["t"], full["t"])
        assert not one["y"][0].any()
        assert not any(np.shares_memory(one[key], full[key]) for key in ("x", "v0", "u", "t"))
    family, one = source.family("TRA1"), source.load("TRA1.1e.g408.B+")
    assert (one["family_id"], one["system_id"], one["drive_id"]) == ("TRA1", "TRA1.1e.g408", "B+")
    assert (one["class"], one["split"], one["m"], one["q"]) == ("single", "train", 8, 120)
    assert (family["class"], family["m"], family["q"]) == ("single", 8, 120)
    assert len(family["trajectory_ids"]) == 7


def test_the_crop_is_not_renormalised(source, base_run):
    one, full = source.load("TRA2.1e.g408.T+"), base_run.full["TRA2.1e.g408.T+"]
    inside = data.DX_BOHR * (one["n0"] + one["y"]).sum(axis=1)
    whole = data.DX_BOHR * full["n"].sum(axis=1)
    np.testing.assert_allclose(whole, 1.0, atol=1e-12)
    np.testing.assert_allclose(inside, data.DX_BOHR * full["n"][:, 140:268].sum(axis=1), atol=1e-15)
    assert (inside < 0.9999).all() and (inside > 0.99).all()  # the charge outside stays outside


def broken(arrays, fault):
    arrays = {key: value.copy() for key, value in arrays.items()}
    if fault == "float32":
        arrays["n"] = arrays["n"].astype(np.float32)
    elif fault == "byte order":
        arrays["u"] = arrays["u"].astype(">f8")
    elif fault == "not finite":
        arrays["u"][5, 200] = np.nan
    elif fault == "renormalised":
        arrays["n"] /= data.DX_BOHR * arrays["n"][:, 140:268].sum(axis=1, keepdims=True)
    elif fault == "negative":
        arrays["n"][9, 0] = -1e-9
    elif fault == "narrow grid":
        arrays = {"x": arrays["x"][1:-1], "v0": arrays["v0"][1:-1], "t": arrays["t"],
                  "u": arrays["u"][:, 1:-1], "n": arrays["n"][:, 1:-1],
                  "j_link": arrays["j_link"][:, 1:-1]}
    elif fault == "shifted grid":
        arrays["x"] = arrays["x"] + data.DX_BOHR
    elif fault == "short":
        arrays.update(t=arrays["t"][:-1], u=arrays["u"][:-1], n=arrays["n"][:-1],
                      j_link=arrays["j_link"][:-1])
    elif fault == "half step":
        arrays["t"] = arrays["t"] / 2
    return arrays


@pytest.mark.parametrize("fault, message", [
    ("float32", "not float64"), ("byte order", "not float64"), ("not finite", "not finite"),
    ("renormalised", "particle number"), ("negative", "lowest density"),
    ("narrow grid", "shape"), ("shifted grid", "x is not the grid"), ("short", "shape"),
    ("half step", "t is not")])
def test_an_archive_that_is_not_as_stored_is_refused(run_copy, synth, fault, message):
    trajectory_id = "TRA1.1e.g408.T-"
    synth.replace_archive(run_copy, trajectory_id, broken(run_copy.full[trajectory_id], fault))
    forged = synth.repin(run_copy)
    source = data.Source(*forged.paths, pins=forged.pins)
    with pytest.raises(data.SourceError, match=message):
        source.load(trajectory_id)
    source.load("TRA1.1e.g408.T+")


def test_an_archive_of_another_trajectory_under_the_name_is_refused(run_copy, synth):
    """The bytes are a valid archive and the documents list their hash, but the IDs inside differ."""
    path = run_copy.run_dir / "trajectories" / "TRA1.1e.g408.Tm.npz"
    synth.replace_archive(run_copy, "TRA1.1e.g408.T-", run_copy.full["TRA1.1e.g408.T-"])
    synth.write_archive(path, "TRA1.1e.g408.T+", run_copy.full["TRA1.1e.g408.T+"])
    source = data.Source(*run_copy.paths, pins=synth.repin(run_copy).pins)
    with pytest.raises(data.SourceError, match="has SHA-256"):
        source.load("TRA1.1e.g408.T-")
    with pytest.raises(data.SourceError, match="are not the index's"):
        source.load("TRA1.1e.g408.T-", check_sha256=False)


# ---- stacks

def test_a_stack_is_in_sorted_order_with_parallel_lists(source, loaded, synth):
    stack = loaded["train"]
    assert tuple(stack) == data.STACK_KEYS == tuple(synth.make_stack())
    ids = stack["trajectory_ids"]
    assert ids == sorted(ids) == list(source.trajectory_ids("train")) and len(ids) == 14
    assert ids[:7] == [f"TRA1.1e.g408.{drive}" for drive in ("B+", "B-", "L", "T+", "T-", "W", "Z")]
    assert stack["family_ids"] == ["TRA1", "TRA2"]
    assert stack["family_index"].tolist() == [0] * 7 + [1] * 7
    assert stack["drives"] == [trajectory_id.rsplit(".", 1)[1] for trajectory_id in ids]
    assert stack["classes"] == ["single"] * 7 + ["asymmetric"] * 7
    assert stack["m"].tolist() == [8] * 7 + [20] * 7 and stack["q"].tolist() == [120] * 7 + [200] * 7
    assert stack["split"] == "train" and stack["dx_bohr"] == 0.2 and stack["dt_au"] == 0.05
    shapes = {"y": (14, 641, 128), "u": (14, 640, 128), "v0": (14, 128), "n0": (14, 128),
              "x": (128,), "t": (641,), "family_index": (14,), "m": (14,), "q": (14,)}
    assert {key: stack[key].shape for key in shapes} == shapes
    assert all(stack[key].dtype == np.float64 for key in ("y", "u", "v0", "n0", "x", "t"))
    for position in (0, 6, 13):
        one = source.load(ids[position])
        for key in ("y", "u", "v0", "n0"):
            np.testing.assert_array_equal(stack[key][position], one[key])
    assert loaded["validation"]["trajectory_ids"] == list(source.trajectory_ids("validation"))
    assert loaded["validation"]["split"] == "validation" and len(loaded["validation"]["y"]) == 7


def test_the_memory_of_a_stack():
    train, validation = data.stack_bytes(1176), data.stack_bytes(252)
    assert train == {"float64": 1_545_019_392, "float32": 772_509_696}
    assert validation == {"float64": 331_075_584, "float32": 165_537_792}
    assert train["float64"] == 8 * 1176 * (641 * 128 + 640 * 128 + 2 * 128)


def test_two_potentials_in_one_family_are_refused(run_copy, synth):
    arrays = {key: value.copy() for key, value in run_copy.full["TRA2.1e.g408.W"].items()}
    arrays["v0"][150] += 1e-9
    synth.replace_archive(run_copy, "TRA2.1e.g408.W", arrays)
    forged = synth.repin(run_copy)
    with pytest.raises(data.SourceError, match="different static potentials"):
        data.Source(*forged.paths, pins=forged.pins).stack("train")


# ---- scales

def scales_contract(fit, synth):
    """What `fit_scales` owes. A fitter with one fault has to fail it."""
    stack = synth.make_stack()
    scales = fit(stack)
    assert set(scales) == {"y_rms", "u_rms", "v0_rms"}
    assert all(type(value) is float for value in scales.values())
    # the definition, written out again: no centring, every row, one potential a family
    assert scales["y_rms"] == pytest.approx(math.sqrt(np.mean(stack["y"] ** 2)), rel=1e-12)
    assert scales["u_rms"] == pytest.approx(math.sqrt(np.mean(stack["u"] ** 2)), rel=1e-12)
    assert scales["v0_rms"] == pytest.approx(math.sqrt(np.mean(stack["v0"][[0, 7]] ** 2)), rel=1e-12)
    # zero stays zero and a constant offset is not removed
    shifted = dict(stack, v0=stack["v0"] + 3.0)
    assert fit(shifted)["v0_rms"] == pytest.approx(
        math.sqrt(np.mean((stack["v0"][[0, 7]] + 3.0) ** 2)), rel=1e-12)
    # one potential a family: a family with fewer trajectories keeps its full weight
    fewer = {key: (value[:9] if key in ("y", "u", "v0", "n0", "family_index", "m", "q",
                                        "trajectory_ids", "classes", "drives") else value)
             for key, value in stack.items()}
    assert fit(fewer)["v0_rms"] == scales["v0_rms"]
    # the order of the trajectories does not matter, to the last bit
    order = np.random.default_rng(5).permutation(14)
    permuted = dict(stack, **{key: np.asarray(stack[key])[order]
                              for key in ("y", "u", "v0", "n0", "family_index")})
    assert fit(permuted) == scales


def test_the_scales_are_root_mean_squares_without_centring(synth):
    scales_contract(data.fit_scales, synth)


def centred(stack):
    """One fault: a standard deviation in place of a root mean square."""
    true = data.fit_scales(stack)
    return dict(true, v0_rms=float(np.std(stack["v0"][np.unique(stack["family_index"],
                                                              return_index=True)[1]])))


def per_trajectory(stack):
    """One fault: the potential counted once a trajectory."""
    return dict(data.fit_scales(stack), v0_rms=float(np.sqrt(np.mean(stack["v0"] ** 2))))


def driven_rows_only(stack):
    """One fault: the zero rows of the drive left out."""
    u = stack["u"][np.any(stack["u"] != 0, axis=2)]
    return dict(data.fit_scales(stack), u_rms=float(np.sqrt(np.mean(u**2))))


@pytest.mark.parametrize("faulty", [centred, per_trajectory, driven_rows_only])
def test_a_faulty_scale_fails_the_contract(synth, faulty):
    with pytest.raises(AssertionError):
        scales_contract(faulty, synth)


def test_scales_refuse_every_split_but_training(loaded, synth):
    data.fit_scales(loaded["train"])
    for stack in (loaded["validation"], synth.make_stack(split="test"),
                  synth.make_stack(split="validation")):
        with pytest.raises(ValueError, match="training split only"):
            data.fit_scales(stack)


def test_a_validation_value_cannot_move_the_scales(run_copy, synth, loaded):
    """Every validation archive is made a thousand times larger. The scales do not move a bit."""
    before = data.fit_scales(loaded["train"])
    for trajectory_id, arrays in run_copy.full.items():
        if trajectory_id.startswith("VAL1"):
            n0 = arrays["n"][:1]
            loud = dict(arrays, v0=1000 * arrays["v0"], u=1000 * arrays["u"],
                        n=n0 + 3 * (arrays["n"] - n0))
            synth.replace_archive(run_copy, trajectory_id, loud)
    forged = synth.repin(run_copy)
    source = data.Source(*forged.paths, pins=forged.pins)
    assert data.fit_scales(source.stack("train")) == before
    assert np.abs(source.stack("validation")["u"]).max() > 100 * np.abs(loaded["validation"]["u"]).max()


def test_scales_refuse_values_that_are_not_finite(synth):
    stack = synth.make_stack()
    stack["y"][3, 17, 5] = np.inf
    with pytest.raises(ValueError, match="not finite"):
        data.fit_scales(stack)
    with pytest.raises(ValueError, match="positive"):
        data.fit_scales(dict(synth.make_stack(), u=np.zeros((14, 640, 128))))


# ---- windows: the index logic

def test_the_starts_of_a_call_and_of_a_pair():
    assert data.call_starts() == range(0, 633) and data.pair_starts() == range(0, 632)
    assert len(data.pair_starts()) * 1176 == 743_232  # section 4 of the brief
    assert data.pair_starts(9) == range(0, 1) and data.call_starts(8) == range(0, 1)
    with pytest.raises(ValueError):
        data.pair_starts(8)


def test_the_index_of_a_pair():
    first = data.pair_index(0)
    assert first.hist.tolist() == [0] * 8
    assert first.exists.tolist() == [False] * 7 + [True] and first.padded == 7
    assert first.future.tolist() == list(range(1, 9)) and first.target.tolist() == list(range(1, 10))
    third = data.pair_index(3)
    assert third.hist.tolist() == [0, 0, 0, 0, 0, 1, 2, 3] and third.padded == 4
    assert third.exists.tolist() == [False] * 4 + [True] * 4
    full = data.pair_index(7)
    assert full.hist.tolist() == list(range(8)) and full.padded == 0 and full.exists.all()
    last = data.pair_index(631)
    assert last.hist.tolist() == list(range(624, 632)) and last.padded == 0
    assert last.future.tolist() == list(range(632, 640))  # the last drive row is 639
    assert last.target.tolist() == list(range(632, 641))  # the last frame is 640
    batch = data.pair_index(np.array([0, 3, 631]))
    assert batch.hist.shape == (3, 8) and batch.future.shape == (3, 8) and batch.target.shape == (3, 9)
    assert batch.padded.tolist() == [7, 4, 0]
    np.testing.assert_array_equal(batch.hist[1], third.hist)
    every = data.pair_index(np.arange(632))
    assert every.padded.tolist() == [max(0, 7 - k) for k in range(632)]
    assert (every.hist <= np.arange(632)[:, None]).all() and every.hist.min() == 0
    assert every.future.max() == 639 and every.target.max() == 640


def test_the_index_of_one_call():
    last = data.call_index(632)
    assert last.future.tolist() == list(range(633, 640)) and last.target.tolist() == list(range(633, 641))
    assert last.hist.tolist() == list(range(625, 633))
    pair, call = data.pair_index(40), data.call_index(40)
    np.testing.assert_array_equal(call.hist, pair.hist)
    np.testing.assert_array_equal(call.future, pair.future[data.CALL_A_FUTURE])
    np.testing.assert_array_equal(call.target, pair.target[data.CALL_A_TARGET])
    # call B is the call that starts one frame later
    later = data.call_index(41)
    np.testing.assert_array_equal(later.hist[:-1], pair.hist[1:])
    assert later.hist[-1] == pair.future[data.CALL_B_NEWEST_DRIVE] == 41
    np.testing.assert_array_equal(later.future, pair.future[data.CALL_B_FUTURE])
    np.testing.assert_array_equal(later.target, pair.target[data.CALL_B_TARGET])


@pytest.mark.parametrize("k", [-1, 632, 640, np.array([5, 632]), np.array([-1, 5])])
def test_a_pair_outside_its_starts_raises(k):
    with pytest.raises(ValueError, match="outside 0 to 631"):
        data.pair_index(k)


def test_a_call_outside_its_starts_raises():
    data.call_index(632)
    for k in (-1, 633):
        with pytest.raises(ValueError, match="outside 0 to 632"):
            data.call_index(k)


@pytest.mark.parametrize("k", [3.0, True, np.array([1.0, 2.0]), "3", None])
def test_a_start_that_is_not_an_integer_raises(k):
    with pytest.raises(TypeError):
        data.pair_index(k)


def test_which_later_drive_rows_a_forecast_may_see():
    mask = data.horizon_drive_mask()
    assert mask.shape == (8, 7) and mask.dtype == bool
    for horizon in range(1, 9):  # forecast h sees rows k + 1 ... k + h - 1
        assert mask[horizon - 1].tolist() == [True] * (horizon - 1) + [False] * (8 - horizon)
    # a change to u[k + 4] may reach forecasts 5 to 8 and no earlier one (section 2 of the brief)
    assert mask[:, 3].tolist() == [False] * 4 + [True] * 4


# ---- windows: the content

def marker_y(i, rows):
    return 100.0 + 1000 * i + np.asarray(rows)[:, None] + np.arange(128)[None, :] / 1000


def marker_u(i, rows):
    return 500000.0 + 1000 * i + np.asarray(rows)[:, None] + np.arange(128)[None, :] / 1000


def pair_contract(build, synth):
    """What a pair owes, read from a stack whose every row states where it came from."""
    stack = synth.marker_stack()
    for i, k in [(0, 0), (1, 1), (2, 6), (0, 7), (1, 8), (2, 300), (0, 630), (1, 631)]:
        one = build(stack, i, k)
        assert set(one) == {"y_hist", "u_hist", "tau", "u_future", "y_target", "padded"}
        padded = max(0, 7 - k)
        assert one["padded"] == padded
        assert one["y_hist"].shape == one["u_hist"].shape == one["u_future"].shape == (8, 128)
        assert one["y_target"].shape == (9, 128) and one["tau"].shape == (8,)
        # frames before 0: a zero response and a zero drive, and not a copy of frame 0
        assert not one["y_hist"][:padded].any() and not one["u_hist"][:padded].any()
        rows = np.arange(max(0, k - 7), k + 1)
        np.testing.assert_array_equal(one["y_hist"][padded:], marker_y(i, rows))
        np.testing.assert_array_equal(one["u_hist"][padded:], marker_u(i, rows))
        np.testing.assert_array_equal(one["u_future"], marker_u(i, np.arange(k + 1, k + 9)))
        np.testing.assert_array_equal(one["y_target"], marker_y(i, np.arange(k + 1, k + 10)))
        np.testing.assert_array_equal(one["tau"], np.arange(-7, 1) * 0.05)
        assert one["tau"][-1] == 0.0
    for i, k in [(0, -1), (0, 632), (0, 640), (0, -633), (3, 5), (-1, 5)]:
        try:
            build(stack, i, k)
        except (ValueError, IndexError):
            continue
        raise AssertionError(f"the pair of trajectory {i} at k = {k} came back and did not raise")


def test_a_pair_holds_the_rows_it_names(synth):
    pair_contract(data.pair, synth)
    pair_contract(lambda stack, i, k: {key: value[0] for key, value in data.pair_batch(
        stack, np.array([i]), np.array([k])).items()}, synth)


def wrapped(stack, i, k):
    """One fault: the history indexed without a guard, so a negative row wraps to the end."""
    one = data.pair(stack, i, k)
    rows = np.arange(k - 7, k + 1)
    return dict(one, y_hist=stack["y"][i][rows], u_hist=stack["u"][i][rows])


def padded_with_frame_zero(stack, i, k):
    """One fault: the rows before frame 0 hold frame 0 of the response, not zero."""
    one = data.pair(stack, i, k)
    return dict(one, y_hist=stack["y"][i][np.maximum(np.arange(k - 7, k + 1), 0)])


def one_frame_late(stack, i, k):
    """One fault: the history ends at frame k + 1, which is the first target."""
    one = data.pair(stack, i, k)
    return dict(one, y_hist=np.concatenate([one["y_hist"][1:], one["y_target"][:1]]))


def drive_one_row_early(stack, i, k):
    """One fault: the later drive rows start at k, not at k + 1."""
    one = data.pair(stack, i, k)
    return dict(one, u_future=np.concatenate([one["u_hist"][-1:], one["u_future"][:-1]]))


def cut_short(stack, i, k):
    """One fault: slices with no guard, so a start past the end comes back short."""
    if k < 0 or i < 0 or i >= len(stack["y"]):
        raise ValueError
    if k <= 631:
        return data.pair(stack, i, k)
    return {"y_hist": stack["y"][i, k - 7: k + 1], "u_hist": stack["u"][i, k - 7: k + 1],
            "tau": np.arange(-7, 1) * 0.05, "u_future": stack["u"][i, k + 1: k + 9],
            "y_target": stack["y"][i, k + 1: k + 10], "padded": max(0, 7 - k)}


def any_trajectory(stack, i, k):
    """One fault: a trajectory index outside the stack wraps round."""
    return data.pair(stack, i % len(stack["y"]), k)


@pytest.mark.parametrize("faulty", [wrapped, padded_with_frame_zero, one_frame_late,
                                    drive_one_row_early, cut_short, any_trajectory])
def test_a_faulty_pair_fails_the_contract(synth, faulty):
    with pytest.raises(AssertionError):
        pair_contract(faulty, synth)


def test_the_first_and_the_last_pair(loaded):
    stack = loaded["train"]
    i = stack["trajectory_ids"].index("TRA2.1e.g408.B+")
    first = data.pair(stack, i, 0)
    # at rest: eight zero rows of response, seven zero rows of drive and u[0] on the newest
    assert first["padded"] == 7 and not first["y_hist"].any() and not first["u_hist"][:7].any()
    np.testing.assert_array_equal(first["u_hist"][7], stack["u"][i, 0])
    assert first["u_hist"][7].any()
    np.testing.assert_array_equal(first["y_target"], stack["y"][i, 1:10])
    last = data.pair(stack, i, 631)
    np.testing.assert_array_equal(last["y_target"][-1], stack["y"][i, -1])
    np.testing.assert_array_equal(last["u_future"][-1], stack["u"][i, -1])
    np.testing.assert_array_equal(last["y_hist"], stack["y"][i, 624:632])
    with pytest.raises(ValueError, match="cannot start at k = 632"):
        data.pair(stack, i, 632)
    for bad in (3.0, True, None):
        with pytest.raises(TypeError):
            data.pair(stack, i, bad)
        with pytest.raises(TypeError):
            data.pair(stack, bad, 5)


def test_the_history_reads_nothing_after_frame_k(loaded):
    """Future frames by content: everything after k is made NaN, and the inputs do not change."""
    stack = loaded["train"]
    i = stack["trajectory_ids"].index("TRA1.1e.g408.B-")
    for k in (0, 3, 7, 119, 120, 400, 631):
        poisoned = dict(stack, y=stack["y"].copy(), u=stack["u"].copy())
        poisoned["y"][:, k + 1:] = np.nan
        clean, dirty = data.pair(stack, i, k), data.pair(poisoned, i, k)
        np.testing.assert_array_equal(clean["y_hist"], dirty["y_hist"])
        np.testing.assert_array_equal(clean["u_hist"], dirty["u_hist"])
        np.testing.assert_array_equal(clean["u_future"], dirty["u_future"])
        assert np.isnan(dirty["y_target"]).all() and np.isfinite(dirty["y_hist"]).all()
        # and the history reads no drive row after k
        poisoned["u"][:, k + 1:] = np.nan
        np.testing.assert_array_equal(clean["u_hist"], data.pair(poisoned, i, k)["u_hist"])


def test_the_history_is_the_window_of_e001_on_the_response(loaded):
    """E001's window pads with frame 0, and frame 0 of the response is zero."""
    stack = loaded["validation"]
    for i in (0, 3, 6):
        assert not stack["y"][i, 0].any()
        for k in (0, 1, 6, 7, 8, 200, 631):
            one = data.pair(stack, i, k)
            old = windows.window(stack["y"][i], stack["u"][i], k, 8, dt_au=stack["dt_au"])
            np.testing.assert_array_equal(one["y_hist"], old.n_in)
            np.testing.assert_array_equal(one["u_hist"], old.u_in)
            np.testing.assert_array_equal(one["tau"], old.relative_time_au)
            assert one["padded"] == old.n_padded
            np.testing.assert_array_equal(one["y_target"][0], windows.target(stack["y"][i], k, 1))
            np.testing.assert_array_equal(one["y_target"][8], windows.target(stack["y"][i], k, 9))


def test_a_pair_is_a_copy(loaded):
    stack = loaded["train"]
    for k in (0, 300):
        one = data.pair(stack, 2, k)
        for key in ("y_hist", "u_hist", "u_future", "y_target"):
            assert not np.shares_memory(one[key], stack["y"])
            assert not np.shares_memory(one[key], stack["u"])


def test_a_batch_equals_the_reference_bit_for_bit(loaded):
    stack = loaded["train"]
    generator = np.random.default_rng(11)
    i = np.concatenate([generator.integers(0, 14, 200), [0, 13, 5, 5]])
    k = np.concatenate([generator.integers(0, 632, 200), [0, 631, 3, 7]])
    batch = data.pair_batch(stack, i, k)
    assert batch["y_hist"].shape == (204, 8, 128) and batch["y_target"].shape == (204, 9, 128)
    assert batch["padded"].dtype == np.int64 and batch["tau"].shape == (204, 8)
    for position in range(len(i)):
        one = data.pair(stack, int(i[position]), int(k[position]))
        for key, value in one.items():
            np.testing.assert_array_equal(batch[key][position], value)
            assert np.asarray(batch[key][position]).dtype == np.asarray(value).dtype
    for bad_i, bad_k in [(np.array([14]), np.array([0])), (np.array([-1]), np.array([0])),
                         (np.array([0]), np.array([632])), (np.array([0, 1]), np.array([0]))]:
        with pytest.raises(ValueError):
            data.pair_batch(stack, bad_i, bad_k)


def test_a_pair_keeps_the_dtype_of_the_stack(synth):
    stack = synth.make_stack()
    single = dict(stack, y=stack["y"].astype(np.float32), u=stack["u"].astype(np.float32))
    one = data.pair(single, 4, 2)
    batch = data.pair_batch(single, np.array([4]), np.array([2]))
    for key in ("y_hist", "u_hist", "u_future", "y_target"):
        assert one[key].dtype == batch[key].dtype == np.float32
        np.testing.assert_array_equal(one[key], batch[key][0])
        np.testing.assert_array_equal(one[key], data.pair(stack, 4, 2)[key].astype(np.float32))
    assert one["tau"].dtype == np.float64


def test_a_reversal_and_its_tilt_share_every_pair_that_ends_by_q(loaded):
    """Section 3 of the brief: the two part at frame q + 1 and no pair with k + 9 <= q differs."""
    stack = loaded["train"]
    tilt = stack["trajectory_ids"].index("TRA1.1e.g408.T+")
    reversal = stack["trajectory_ids"].index("TRA1.1e.g408.B+")
    q = int(stack["q"][tilt])
    same, parted = data.pair(stack, tilt, q - 9), data.pair(stack, reversal, q - 9)
    assert all(np.array_equal(same[key], parted[key]) for key in same)
    same, parted = data.pair(stack, tilt, q - 8), data.pair(stack, reversal, q - 8)
    np.testing.assert_array_equal(same["u_future"][:7], parted["u_future"][:7])  # rows up to q - 1
    assert not np.array_equal(same["u_future"][7], parted["u_future"][7])  # row q
    assert not np.array_equal(same["y_target"][8], parted["y_target"][8])  # frame q + 1
    np.testing.assert_array_equal(same["y_target"][:8], parted["y_target"][:8])
    # at k = q - 1 the two calls A have equal inputs and may first differ at frame q + 1
    same, parted = data.pair(stack, tilt, q - 1), data.pair(stack, reversal, q - 1)
    np.testing.assert_array_equal(same["y_hist"], parted["y_hist"])
    np.testing.assert_array_equal(same["u_hist"], parted["u_hist"])
    np.testing.assert_array_equal(same["y_target"][0], parted["y_target"][0])
    assert not np.array_equal(same["u_future"][0], parted["u_future"][0])
    assert not np.array_equal(same["y_target"][1], parted["y_target"][1])


# ---- the stored run

@pytest.mark.slow
def test_the_stored_run(official_paths, opened):
    """Brief check 01 on the stored run, and the stacks of training and validation."""
    record = data.verify_source(*official_paths)
    assert record["ok"] and record["run_id"] == "v1-1e-001"
    assert record["families"] == {"train": 168, "validation": 36, "test": 36}
    assert record["trajectories"] == {"train": 1176, "validation": 252, "test": 252}
    assert record["archives_hashed"] == {"train": 1176, "validation": 252, "test": 0}
    source = data.Source(*official_paths)
    sealed = {family_id for family_id, split in v1_sampling.read_table(official_paths[2])[1].items()
              if split == "test"}
    assert len(sealed) == 36
    for split, n_trajectories in (("validation", 252), ("train", 1176)):
        stack = source.stack(split)
        assert stack["y"].shape == (n_trajectories, 641, 128)
        assert stack["u"].shape == (n_trajectories, 640, 128)
        assert stack["v0"].shape == stack["n0"].shape == (n_trajectories, 128)
        assert stack["y"].nbytes + stack["u"].nbytes + stack["v0"].nbytes + stack["n0"].nbytes \
            == data.stack_bytes(n_trajectories)["float64"]
        assert len(stack["family_ids"]) == n_trajectories // 7
        assert np.bincount(stack["family_index"]).tolist() == [7] * (n_trajectories // 7)
        assert not sealed & set(stack["family_ids"])
        assert not stack["y"][:, 0].any()
        assert np.isfinite(stack["y"]).all() and np.isfinite(stack["u"]).all()
        if split == "train":
            scales = data.fit_scales(stack)
            assert all(math.isfinite(value) and value > 0 for value in scales.values())
            # the sampler holds every stored drive to the table and every reversal to its tilt
            schedule = sampler.Sampler(stack)
            description = schedule.describe(schedule.epoch(0, 42))
            assert description["pairs"] == 131_712 and description["batches_of_128"] == 1029
            assert description["pairs_per_family"] == {"min": 784, "max": 784}
            assert description["eligible_starts"] == 743_232
            assert schedule.reversals == 336
        else:
            with pytest.raises(ValueError, match="training split only"):
                data.fit_scales(stack)
        del stack
    with pytest.raises(data.Sealed):
        source.stack("test")
    names = {path.rsplit("/", 1)[-1] for path in opened if path.endswith(".npz")}
    assert len(names) == 1428
    assert not {name for name in names if name.split(".")[0] in sealed}
